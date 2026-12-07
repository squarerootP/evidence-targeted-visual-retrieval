"""Extract and embed the Visual-RAG galleries outside the pinned pilot."""

import argparse
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace
from zipfile import ZIP_STORED, ZipFile

from embeddings import EmbeddingCache, build_images, encoder_config, gallery_batches
from prepare import extract, positive_int, prepare, save_image, selected_annotations, write_json
from retrieve import CHECKPOINTS, ClipEncoder


ANNOTATION_URL = (
    "https://raw.githubusercontent.com/visual-rag/visual-rag/"
    "a8621e063113a42b54a448ec560e272eeb8622fe/v2_anno.jsonl"
)
ANNOTATION_SHA256 = "83e0f5572219c3cb648b7919c6c1cce56ae53ef221acc649da9b1b0bf26fcfe8"
MISSING_ENTRY = (
    20,
    "09651_Plantae_Tracheophyta_Magnoliopsida_Saxifragales_Saxifragaceae_Darmera_peltata/"
    "e787b9e1-3586-4d33-95a4-99bc9d20a0cc.jpg",
)
JPEG_SHARD_SIZE = 1_500
EMBEDDING_CHECKPOINT_SIZE = 4_096
CACHE_NAME = "clip-remaining-colab.sqlite3"


def copy_atomic(source, target):
    pending = target.with_name(target.name + ".partial")
    shutil.copyfile(source, pending)
    pending.replace(target)


def jpeg_shards(images, image_ids, directory, work):
    restored = set()
    for archive in sorted(directory.glob("jpeg-*.zip")):
        missing = []
        with ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                image_id = entry.filename
                if image_id not in image_ids or image_id in restored or entry.file_size == 0:
                    raise ValueError(f"Invalid image in {archive.name}: {image_id}")
                path = images / image_id
                if not path.is_file() or path.stat().st_size != entry.file_size:
                    missing.append(image_id)
                restored.add(image_id)
        if missing:
            local = work / archive.name
            shutil.copyfile(archive, local)
            with ZipFile(local) as bundle:
                for image_id in missing:
                    with bundle.open(image_id) as source:
                        save_image(source, images / image_id)
            local.unlink()
    return restored


def download_images(args, image_ids, checkpoint_dir, work, *, omit_entry=None):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    restored = jpeg_shards(args.images, image_ids, checkpoint_dir, work)
    print(f"Drive already has {len(restored):,}/{len(image_ids):,} JPEGs.", flush=True)
    if restored == image_ids:
        return
    pending = []

    def flush():
        if not pending:
            return
        suffix = hashlib.sha256("\n".join(pending).encode()).hexdigest()[:16]
        local = work / f"jpeg-{suffix}.zip"
        with ZipFile(local, "w", compression=ZIP_STORED) as bundle:
            for image_id in pending:
                bundle.write(args.images / image_id, image_id)
        copy_atomic(local, checkpoint_dir / local.name)
        local.unlink()
        restored.update(pending)
        pending.clear()
        print(f"Saved {len(restored):,}/{len(image_ids):,} JPEGs to Drive.", flush=True)

    def checkpoint(image_id):
        pending.append(image_id)
        if len(pending) >= JPEG_SHARD_SIZE:
            flush()

    try:
        for image_id in sorted(image_ids - restored):
            if (args.images / image_id).is_file():
                checkpoint(image_id)
        if restored.union(pending) != image_ids:
            extract(args, on_image_saved=checkpoint, omit_entry=omit_entry)
    finally:
        flush()
    if restored != image_ids:
        raise ValueError(f"Missing {len(image_ids - restored):,} JPEGs in the Drive checkpoints")


def validate_cache(cache, image_ids, complete):
    if cache.connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
        raise ValueError("The embedding checkpoint failed SQLite's integrity check")
    if cache.connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise ValueError("The embedding checkpoint has an invalid region reference")
    records = cache.image_records()
    if records.keys() - image_ids or (complete and records.keys() != image_ids):
        raise ValueError("The cache image IDs differ from the selected galleries")
    return len(records)


def encode_images(args, manifest, image_ids, destination, work, checkpoint_hashes):
    config = encoder_config(args)
    if config["checkpoint_files_sha256"] != checkpoint_hashes:
        raise ValueError("CLIP files differ from the checkpoint used for the pilot")
    remote = destination / CACHE_NAME
    local = args.cache
    # A rerun in the same VM may have a newer local cache than the last Drive snapshot.
    restored = remote.is_file() and not local.is_file()
    if restored:
        copy_atomic(remote, local)
    encoder = None

    def get_encoder():
        nonlocal encoder
        if encoder is None:
            encoder = ClipEncoder(args.model_dir, "cuda", args.threads)
        return encoder

    if local.is_file():
        with closing(EmbeddingCache(local, config)) as cache:
            if validate_cache(cache, image_ids, complete=False) == len(image_ids):
                if not restored:
                    copy_atomic(local, remote)
                return remote

    with closing(EmbeddingCache(local, config, writable=True)) as cache:
        last_count = validate_cache(cache, image_ids, complete=False)
        last_time = monotonic()
        snapshot = work / CACHE_NAME

        def publish(count, total, force=False):
            nonlocal last_count, last_time
            if not force and count - last_count < EMBEDDING_CHECKPOINT_SIZE and monotonic() - last_time < 600:
                return
            with closing(sqlite3.connect(snapshot)) as backup:
                cache.connection.backup(backup)
            copy_atomic(snapshot, remote)
            snapshot.unlink()
            last_count, last_time = count, monotonic()
            print(f"Saved {count:,}/{total:,} embeddings to Drive.", flush=True)

        try:
            build_images(cache, gallery_batches(manifest, args.batch_size), get_encoder, on_batch_saved=publish)
        finally:
            count = validate_cache(cache, image_ids, complete=False)
            if count > last_count:
                publish(count, len(image_ids), force=True)
        count = validate_cache(cache, image_ids, complete=True)
        if not remote.is_file() or count != last_count:
            publish(count, len(image_ids), force=True)
    return remote


def main():
    from urllib.request import urlopen
    from huggingface_hub import snapshot_download
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-dir", required=True, type=Path)
    parser.add_argument("--batch-size", default=32, type=positive_int)
    cli = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before running this notebook.")
    print(f"GPU: {torch.cuda.get_device_name()}", flush=True)
    root = Path.cwd()
    data = root / "data"
    data.mkdir(exist_ok=True)
    cli.drive_dir.mkdir(parents=True, exist_ok=True)
    lock = json.loads((root / "remaining-lock.json").read_text(encoding="utf-8"))
    annotations = data / "v2_anno.jsonl"
    if not annotations.is_file():
        with urlopen(ANNOTATION_URL, timeout=60) as source:
            save_image(source, annotations)
    query_ids = set(lock["query_ids"])
    args = SimpleNamespace(
        annotations=annotations, query_id=sorted(query_ids), images=data / "inat21",
        archive=None, max_bytes=None, workers=8, first_complete=False,
        output=root / "remaining-manifest.json", command="prepare", available_only=False,
        cache=data / CACHE_NAME, device="cuda", openvino_precision="f32",
        batch_size=cli.batch_size, threads=4,
    )
    rows, digest = selected_annotations(args, MISSING_ENTRY)
    if digest != ANNOTATION_SHA256 or digest != lock["annotation_sha256"]:
        raise ValueError("Annotation file differs from the pinned Visual-RAG release")
    image_ids = {image_id for row in rows for image_id in row.labels}
    if len(rows) != 274 or len(image_ids) != 71_408:
        raise ValueError("Unexpected remaining gallery selection")
    print("Query 20 omits one nonexistent negative path confirmed against iNat21 train metadata.", flush=True)
    with TemporaryDirectory(dir=root) as temporary:
        work = Path(temporary)
        download_images(args, image_ids, cli.drive_dir / "jpeg-checkpoints", work, omit_entry=MISSING_ENTRY)
        prepare(args, omit_entry=MISSING_ENTRY)
        manifest = json.loads(args.output.read_text(encoding="utf-8"))
        checkpoint, revision = CHECKPOINTS["clip"]
        args.model_dir = Path(snapshot_download(
            repo_id=checkpoint, revision=revision, allow_patterns=list(lock["checkpoint_files_sha256"]),
        ))
        remote = encode_images(args, manifest, image_ids, cli.drive_dir, work, lock["checkpoint_files_sha256"])
    copy_atomic(args.output, cli.drive_dir / args.output.name)
    write_json(root / "completion.json", {
        "queries": len(query_ids), "images": len(image_ids), "cache": str(remote),
        "annotation_sha256": digest,
        "omitted_annotation_entry": manifest["omitted_annotation_entry"],
    })
    copy_atomic(root / "completion.json", cli.drive_dir / "completion.json")
    print(f"Completed {len(query_ids)} galleries. Embeddings saved to {remote}", flush=True)


if __name__ == "__main__":
    main()
