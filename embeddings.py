"""Build and read the local CLIP embedding cache."""

import argparse
from contextlib import closing
import hashlib
from importlib.metadata import version
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
import sys

from prepare import positive_int


SCHEMA = """
CREATE TABLE IF NOT EXISTS metadata (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    encoder TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS images (
    image_id TEXT PRIMARY KEY,
    path TEXT NOT NULL UNIQUE,
    sha256 TEXT NOT NULL,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS regions (
    image_id TEXT NOT NULL REFERENCES images(image_id),
    region_set TEXT NOT NULL,
    x0 INTEGER NOT NULL CHECK (x0 >= 0),
    y0 INTEGER NOT NULL CHECK (y0 >= 0),
    x1 INTEGER NOT NULL CHECK (x1 > x0),
    y1 INTEGER NOT NULL CHECK (y1 > y0),
    embedding BLOB NOT NULL,
    PRIMARY KEY (image_id, region_set, x0, y0, x1, y1)
);
"""


def encoder_config(args):
    from retrieve import CHECKPOINTS

    if args.model_dir is None:
        raise ValueError("The embedding cache requires --model-dir for checkpoint verification")
    path = args.model_dir
    packages = ["torch", "transformers", "pillow", "numpy"]
    if args.device == "openvino-gpu":
        packages.append("openvino")
    files = sorted(
        file for file in path.iterdir()
        if file.is_file() and file.suffix in (".bin", ".json", ".safetensors", ".txt")
    )
    if not any(file.suffix in (".bin", ".safetensors") for file in files):
        raise ValueError(f"No checkpoint weights in {path}")
    hashes = {}
    for file in files:
        with file.open("rb") as source:
            hashes[file.name] = hashlib.file_digest(source, "sha256").hexdigest()
    dimension = json.loads((path / "config.json").read_text(encoding="utf-8"))["projection_dim"]
    return {
        "schema": 1,
        "model": CHECKPOINTS["clip"][0],
        "checkpoint_files_sha256": hashes,
        "dimension": dimension,
        "embedding_format": "L2-normalized little-endian float32",
        "image_input": "Pillow RGB, raw JPEG orientation, CLIPImageProcessor",
        "device": args.device,
        "openvino_precision": args.openvino_precision if args.device == "openvino-gpu" else None,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "versions": {name: version(name) for name in packages},
    }


class EmbeddingCache:
    def __init__(self, path, config, writable=False):
        self.path = path.resolve()
        mode = "rwc" if writable else "ro"
        self.connection = sqlite3.connect(f"{self.path.as_uri()}?mode={mode}", uri=True)
        try:
            self.connection.execute("PRAGMA foreign_keys = ON")
            if writable:
                self.connection.executescript(SCHEMA)
                with self.connection:
                    self.connection.execute(
                        "INSERT OR IGNORE INTO metadata VALUES (1, ?)", (json.dumps(config),),
                    )
            row = self.connection.execute("SELECT encoder FROM metadata WHERE id = 1").fetchone()
            if row is None:
                raise ValueError("The embedding cache has no encoder metadata")
            self.config = json.loads(row[0])
            keys = config if writable else (
                "schema", "model", "checkpoint_files_sha256", "dimension", "embedding_format", "image_input",
            )
            if any(self.config.get(key) != config[key] for key in keys):
                raise ValueError("Embedding cache settings differ from the selected checkpoint or encoder settings")
        except BaseException:
            self.close()
            raise

    def close(self):
        self.connection.close()

    def relative_path(self, file):
        return Path(os.path.relpath(Path(file).resolve(), self.path.parent)).as_posix()

    def image_records(self):
        return {
            image_id: (path, sha256)
            for image_id, path, sha256 in self.connection.execute("SELECT image_id, path, sha256 FROM images")
        }

    def check_gallery(self, gallery, records, verified=None):
        for item in gallery:
            record = records.get(item["image_id"])
            if record is None:
                raise ValueError(f"Missing embedding for {item['image_id']}. Run embeddings.py first.")
            if record[0] != self.relative_path(item["file"]):
                raise ValueError(f"Image path differs from cache for {item['image_id']}")
            if verified is not None and item["image_id"] not in verified:
                with Path(item["file"]).open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if digest != record[1]:
                    raise ValueError(f"JPEG content differs from cache for {item['image_id']}")
                verified.add(item["image_id"])

    def vector(self, blob):
        import numpy as np

        if len(blob) != 4 * self.config["dimension"]:
            raise ValueError("Unexpected embedding size in cache")
        return np.frombuffer(blob, dtype="<f4")

    def gallery_vectors(self, gallery):
        import numpy as np

        vectors = []
        for item in gallery:
            row = self.connection.execute(
                "SELECT embedding FROM images WHERE image_id = ?", (item["image_id"],),
            ).fetchone()
            if row is None:
                raise ValueError(f"Missing embedding for {item['image_id']}. Run embeddings.py first.")
            vectors.append(self.vector(row[0]))
        return np.stack(vectors)

    def region_vectors(self, image_id, region_set):
        rows = self.connection.execute(
            """SELECT x0, y0, x1, y1, embedding FROM regions
               WHERE image_id = ? AND region_set = ? ORDER BY x0, y0, x1, y1""",
            (image_id, region_set),
        )
        return [(tuple(row[:4]), self.vector(row[4])) for row in rows]


def gallery_batches(manifest, batch_size):
    seen = {}
    for query in manifest["queries"]:
        gallery = query["gallery"]
        for start in range(0, len(gallery), batch_size):
            batch = []
            for item in gallery[start:start + batch_size]:
                image_id, file = item["image_id"], item["file"]
                if image_id in seen:
                    if seen[image_id] != file:
                        raise ValueError(f"Conflicting paths for {image_id}")
                    continue
                seen[image_id] = file
                batch.append((image_id, file))
            if batch:
                yield batch


def load_image(file):
    from PIL import Image

    data = Path(file).read_bytes()
    with Image.open(BytesIO(data)) as source:
        return source.convert("RGB"), hashlib.sha256(data).hexdigest()


def blobs(encoder, images, dimension):
    import numpy as np

    values = encoder.image_batch(images)
    if (
        values.shape != (len(images), dimension)
        or not np.isfinite(values).all()
        or not np.allclose(np.linalg.norm(values, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Encoder returned an invalid or unnormalized embedding")
    return [vector.astype("<f4", copy=False).tobytes() for vector in values]


def build_images(cache, batches, get_encoder, on_batch_saved=None):
    records = cache.image_records()
    pending = []
    reused = 0
    for batch in batches:
        new = []
        for image_id, file in batch:
            relative = cache.relative_path(file)
            if image_id in records:
                with Path(file).open("rb") as source:
                    digest = hashlib.file_digest(source, "sha256").hexdigest()
                if records[image_id] != (relative, digest):
                    raise ValueError(f"Image source differs from the cached source for {image_id}")
                reused += 1
            else:
                new.append((image_id, file, relative))
        if new:
            pending.append(new)
    total = reused + sum(map(len, pending))
    print(f"Whole images: {reused:,}/{total:,} verified in cache", flush=True)
    if not pending:
        return
    encoder = get_encoder()
    count = reused
    next_report = count + 256
    for batch in pending:
        images, rows = [], []
        for image_id, file, relative in batch:
            image, digest = load_image(file)
            images.append(image)
            rows.append((image_id, relative, digest, *image.size))
        vectors = blobs(encoder, images, cache.config["dimension"])
        with cache.connection:
            cache.connection.executemany(
                "INSERT INTO images VALUES (?, ?, ?, ?, ?, ?)",
                ((*row, vector) for row, vector in zip(rows, vectors, strict=True)),
            )
        count += len(rows)
        if on_batch_saved is not None:
            on_batch_saved(count, total)
        if count >= next_report or count == total:
            print(f"Whole images: {count:,}/{total:,} saved", flush=True)
            next_report = count + 256


def build_regions(cache, path, args, get_encoder):
    from collections import defaultdict

    regions = defaultdict(set)
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            region_set = row["region_set"]
            box = row["bbox_xyxy"]
            if not isinstance(region_set, str) or not region_set.strip():
                raise ValueError("Each region requires a non-empty region_set")
            if not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box):
                raise ValueError("bbox_xyxy must contain four integer pixel coordinates")
            regions[row["image_id"]].add((region_set, *box))
    records = {}
    for image_id, proposals in regions.items():
        record = cache.connection.execute(
            "SELECT path, sha256, width, height FROM images WHERE image_id = ?", (image_id,),
        ).fetchone()
        if record is None:
            raise ValueError(f"No cached parent image for {image_id}")
        records[image_id] = record
        width, height = record[2:]
        for _, x0, y0, x1, y1 in proposals:
            if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
                raise ValueError(f"Region {(x0, y0, x1, y1)} exceeds {width}x{height} image {image_id}")

    saved = 0
    for image_id, proposals in regions.items():
        present = set(cache.connection.execute(
            "SELECT region_set, x0, y0, x1, y1 FROM regions WHERE image_id = ?", (image_id,),
        ))
        pending = sorted(proposals - present)
        if not pending:
            continue
        relative, expected_hash, _, _ = records[image_id]
        image, digest = load_image(cache.path.parent / relative)
        if digest != expected_hash:
            raise ValueError(f"Region source differs from cached parent image {image_id}")
        encoder = get_encoder()
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            crops = [image.crop(region[1:]) for region in batch]
            vectors = blobs(encoder, crops, cache.config["dimension"])
            with cache.connection:
                cache.connection.executemany(
                    "INSERT INTO regions VALUES (?, ?, ?, ?, ?, ?, ?)",
                    ((image_id, *row, vector) for row, vector in zip(batch, vectors, strict=True)),
                )
            saved += len(batch)
    print(f"Region embeddings saved: {saved:,}", flush=True)


def build(args):
    from retrieve import ClipEncoder

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    config = encoder_config(args)
    encoder = None

    def get_encoder():
        nonlocal encoder
        if encoder is None:
            encoder = ClipEncoder(args.model_dir, args.device, args.threads, precision=args.openvino_precision)
        return encoder

    with closing(EmbeddingCache(args.cache, config, writable=True)) as cache:
        if args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            if manifest.get("schema_version") != 1 or not manifest.get("queries"):
                raise ValueError("Expected a non-empty manifest written by prepare.py")
            build_images(cache, gallery_batches(manifest, args.batch_size), get_encoder)
        if args.regions:
            build_regions(cache, args.regions, args, get_encoder)
        if cache.connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
            raise ValueError("The embedding cache failed SQLite's integrity check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Gallery manifest for whole-image embeddings")
    parser.add_argument("--regions", type=Path, help="JSONL region proposals for cached parent images")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "openvino-gpu"), default="cpu")
    parser.add_argument("--openvino-precision", choices=("f32", "f16"), default="f32")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--threads", type=positive_int, default=4)
    args = parser.parse_args()
    if not args.manifest and not args.regions:
        parser.error("Specify --manifest, --regions, or both")
    try:
        build(args)
    except (OSError, ValueError, KeyError, ImportError, sqlite3.Error) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
