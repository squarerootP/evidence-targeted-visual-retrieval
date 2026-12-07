"""Find and cache the image regions used by the HuLiRAG-inspired reranker."""

from contextlib import closing
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, floor
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import numpy as np
from PIL import Image

from colab_remaining import copy_atomic
from embeddings import blobs


DINO = "IDEA-Research/grounding-dino-tiny"
DINO_REVISION = "a2bb814dd30d776dcf7e30523b00659f4f141c71"
BOX_THRESHOLD = 0.30
TEXT_THRESHOLD = 0.25


def grid_boxes(size):
    width, height = size
    # Four overlapping tiles and one center crop.
    crop_w, crop_h = max(1, ceil(width * 0.65)), max(1, ceil(height * 0.65))
    dx, dy = width - crop_w, height - crop_h
    starts = [(0, 0), (dx, 0), (0, dy), (dx, dy), (dx // 2, dy // 2)]
    return list(dict.fromkeys((x, y, x + crop_w, y + crop_h) for x, y in starts))


class Grounder:
    def __init__(self, device):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(DINO, revision=DINO_REVISION, use_fast=False)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            DINO, revision=DINO_REVISION, use_safetensors=True,
        ).to(device).eval()

    def boxes(self, image, phrase):
        inputs = self.processor(
            images=image, text=phrase.lower().rstrip(".?! ") + ".", return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            output = self.model(**inputs)
        detections = self.processor.post_process_grounded_object_detection(
            output, inputs.input_ids, threshold=BOX_THRESHOLD, text_threshold=TEXT_THRESHOLD,
            target_sizes=[(image.height, image.width)],
        )[0]
        boxes = []
        for index in detections["scores"].argsort(descending=True).tolist()[:2]:
            x0, y0, x1, y1 = detections["boxes"][index].tolist()
            width, height = image.size
            box = (max(0, floor(x0)), max(0, floor(y0)), min(width, ceil(x1)), min(height, ceil(y1)))
            if box[0] < box[2] and box[1] < box[3] and box not in boxes:
                boxes.append(box)
        return boxes


class JpegSource:
    def __init__(self, drive, images, extra_roots=()):
        self.roots = (*extra_roots, Path("/content/visual-rag-pilot/data/inat21"),
                      Path("/content/visual-rag-remaining/data/inat21"))
        self.images = images
        self.archives = {}
        self.active_path = None
        self.active_archive = None
        missing = {image_id for image_id in images
                   if not any((root / image_id).is_file() for root in self.roots)}
        paths = [drive / "inat21-pilot.zip"]
        paths.extend(sorted((drive / "remaining-274/jpeg-checkpoints").glob("jpeg-*.zip")))
        for path in paths:
            if not missing:
                break
            if path.is_file():
                with ZipFile(path) as archive:
                    found = missing.intersection(archive.namelist())
                self.archives.update({image_id: path for image_id in found})
                missing.difference_update(found)
        if missing:
            raise FileNotFoundError(
                f"Missing {len(missing):,} shortlisted JPEGs. Expected the existing Colab image folders "
                f"or {drive / 'inat21-pilot.zip'} and the remaining JPEG checkpoints. Example: {min(missing)}"
            )

    def open(self, image_id):
        for root in self.roots:
            file = root / image_id
            if file.is_file():
                data = file.read_bytes()
                break
        else:
            archive = self.archives[image_id]
            if archive != self.active_path:
                self.close()
                self.active_archive = ZipFile(archive)
                self.active_path = archive
            data = self.active_archive.read(image_id)
        if sha256(data).hexdigest() != self.images[image_id]:
            raise ValueError(f"JPEG differs from the original image cache: {image_id}")
        with Image.open(BytesIO(data)) as image:
            return image.convert("RGB")

    def close(self):
        if self.active_archive is not None:
            self.active_archive.close()
            self.active_archive = None
            self.active_path = None


def open_region_cache(local, remote, settings):
    if remote.is_file():
        copy_atomic(remote, local)
    connection = sqlite3.connect(local)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.executescript("""
                CREATE TABLE IF NOT EXISTS settings (id INTEGER PRIMARY KEY, config TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS parents (image_id TEXT PRIMARY KEY, sha256 TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS crops (
                    image_id TEXT NOT NULL REFERENCES parents(image_id),
                    phrase TEXT NOT NULL,
                    xyxy TEXT NOT NULL,
                    source TEXT NOT NULL,
                    vector BLOB NOT NULL,
                    PRIMARY KEY (image_id, phrase, xyxy)
                );
            """)
            connection.execute("INSERT OR IGNORE INTO settings VALUES (1, ?)", (json.dumps(settings),))
        stored = json.loads(connection.execute("SELECT config FROM settings WHERE id = 1").fetchone()[0])
        if stored != settings:
            raise ValueError("Region cache settings differ from this run")
    except BaseException:
        connection.close()
        raise
    return connection


def fill_regions(connection, jobs, drive, work, destination, encoder, dimension, method, local_jpegs=()):
    existing = set(connection.execute(
        "SELECT DISTINCT crops.image_id, crops.phrase, parents.sha256 "
        "FROM crops JOIN parents USING (image_id)"
    ))
    # Commit all crops for a parent/phrase together so that resuming never reads a partial set.
    missing = {key: digest for key, digest in jobs.items() if (*key, digest) not in existing}
    if not missing:
        return
    parents = dict(connection.execute("SELECT image_id, sha256 FROM parents"))
    for image_id, phrase in missing:
        if image_id in parents and parents[image_id] != missing[(image_id, phrase)]:
            raise ValueError(f"Region cache has different source bytes for {image_id}")
    photos = JpegSource(drive, {key[0]: digest for key, digest in missing.items()}, local_jpegs)
    grounder = Grounder(encoder.device) if method == "grounded" else None
    # Group reads from the same Drive ZIP and reuse the decoded image for multiple phrases.
    ordered = sorted(missing, key=lambda key: (str(photos.archives.get(key[0], "")), key))
    pending_rows, pending_crops = [], []
    last_image_id, image = None, None
    archive_copy = work / "regions-snapshot.sqlite3"

    def commit():
        if not pending_rows:
            return
        vectors = []
        for start in range(0, len(pending_crops), 32):
            vectors.extend(blobs(encoder, pending_crops[start:start + 32], dimension))
        with connection:
            connection.executemany("INSERT OR IGNORE INTO parents VALUES (?, ?)",
                                   ((row[0], row[1]) for row in pending_rows))
            connection.executemany("INSERT INTO crops VALUES (?, ?, ?, ?, ?)",
                ((image_id, phrase, json.dumps(box), source, vector)
                 for (image_id, _, phrase, box, source), vector in zip(pending_rows, vectors, strict=True)))
        pending_rows.clear()
        pending_crops.clear()

    def checkpoint():
        with closing(sqlite3.connect(archive_copy)) as backup:
            connection.backup(backup)
        copy_atomic(archive_copy, destination)

    committed = 0
    try:
        for count, (image_id, phrase) in enumerate(ordered, 1):
            if image_id != last_image_id:
                image = photos.open(image_id)
                last_image_id = image_id
            boxes = grounder.boxes(image, phrase) if grounder else []
            source = "grounded" if boxes else ("grid_fallback" if grounder else "grid")
            boxes = boxes or grid_boxes(image.size)
            for box in boxes:
                pending_rows.append((image_id, missing[(image_id, phrase)], phrase, box, source))
                pending_crops.append(image.crop(box))
            if len(pending_crops) >= 128 or count == len(ordered):
                commit()
                if count - committed >= 500 or count == len(ordered):
                    checkpoint()
                    committed = count
                    print(f"Saved regions for {count:,}/{len(ordered):,} new image/prompt pairs", flush=True)
    finally:
        photos.close()
        # Publish completed transactions if an interruption occurs during the next batch.
        if connection.execute("SELECT count(*) FROM crops").fetchone()[0] > 0 and committed != len(ordered):
            checkpoint()


def region_matches(connection, image_id, phrase, query_vector):
    boxes = connection.execute(
        "SELECT xyxy, source, vector FROM crops WHERE image_id = ? AND phrase = ? ORDER BY xyxy",
        (image_id, phrase),
    ).fetchall()
    if not boxes:
        raise ValueError(f"No cached crops for {image_id} with phrase {phrase!r}")
    matrix = np.stack([np.frombuffer(vector, dtype="<f4") for _, _, vector in boxes])
    scores = matrix @ query_vector
    if not np.isfinite(scores).all():
        raise ValueError(f"Invalid region embedding for {image_id}")
    best = int(scores.argmax())
    box, source, _ = boxes[best]
    return float(scores[best]), json.loads(box), source
