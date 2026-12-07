"""Prepare the released Visual-RAG v2 retrieval benchmark."""

import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import tarfile
from tempfile import NamedTemporaryFile

from archive_stream import open_remote_archive


INAT_TRAIN = "https://ml-inat-competition-datasets.s3.amazonaws.com/2021/train.tar.gz"
IMAGE_ID = re.compile(r"[0-9]{5}_[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.jpg")


@dataclass(frozen=True)
class Query:
    id: int
    species: str
    question: str
    labels: dict[str, int]


def load_annotations(path, query_ids=None):
    rows = []
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for line_number, line in enumerate(source, 1):
            digest.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            labels = row["images"]
            valid = isinstance(labels, dict) and labels and all(
                IMAGE_ID.fullmatch(image_id) and type(label) is int and label in (0, 1)
                for image_id, label in labels.items()
            )
            question = row["question"]
            species = row["sn"]
            if not valid or not any(labels.values()):
                raise ValueError(f"Invalid image labels at annotation line {line_number}")
            if not all(isinstance(text, str) and text.strip() for text in (question, species)):
                raise ValueError(f"Missing species or question at annotation line {line_number}")
            rows.append(Query(line_number, species, question, labels))
    if query_ids:
        requested = set(query_ids)
        unknown = requested.difference(row.id for row in rows)
        if unknown:
            raise ValueError(f"Unknown query IDs: {sorted(unknown)}")
        rows = [row for row in rows if row.id in requested]
    if not rows:
        raise ValueError("No queries selected")
    return rows, digest.hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            json.dump(data, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
        except BaseException:
            temporary.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def image_path(root, image_id):
    for candidate in (root / image_id, root / "train" / image_id):
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate.resolve()
    return None


def audit(rows, annotation_hash, root):
    image_ids = {image_id for row in rows for image_id in row.labels}
    found = {image_id: image_path(root, image_id) for image_id in sorted(image_ids)}
    counts = [len(row.labels) for row in rows]
    complete = [row.id for row in rows if all(found[image_id] for image_id in row.labels)]
    return {
        "annotation_sha256": annotation_hash,
        "queries": len(rows),
        "species": len({row.species for row in rows}),
        "gallery_entries": sum(counts),
        "unique_images": len(image_ids),
        "min_gallery_size": min(counts),
        "max_gallery_size": max(counts),
        "clue_entries": sum(sum(row.labels.values()) for row in rows),
        "mixed_folder_query_ids": [
            row.id for row in rows if len({image_id.split("/")[0] for image_id in row.labels}) > 1
        ],
        "unique_images_available": sum(path is not None for path in found.values()),
        "complete_query_ids": complete,
        "missing_images_sample": [key for key, path in found.items() if path is None][:10],
    }, found


def selected_annotations(args, omit_entry):
    rows, digest = load_annotations(args.annotations, args.query_id)
    if omit_entry is not None:
        query_id, image_id = omit_entry
        for i, row in enumerate(rows):
            if row.id == query_id and image_id in row.labels:
                labels = {key: label for key, label in row.labels.items() if key != image_id}
                if not any(labels.values()):
                    raise ValueError(f"Omitting {image_id} would leave query {query_id} without clues")
                rows[i] = replace(row, labels=labels)
                break
        else:
            raise ValueError(f"Cannot omit {image_id} from query {query_id}")
    return rows, digest


def prepare(args, *, omit_entry=None):
    rows, digest = selected_annotations(args, omit_entry)
    report, found = audit(rows, digest, args.images)
    print(json.dumps(report, indent=2))
    if args.command == "audit":
        if args.output:
            write_json(args.output, report)
        return
    complete = set(report["complete_query_ids"])
    if not args.available_only and len(complete) != len(rows):
        raise ValueError("Some selected galleries are incomplete. See the audit above.")
    manifest = {
        "schema_version": 1,
        "annotation_sha256": digest,
        "selected_query_count": len(rows),
        "queries": [
            {
                "id": row.id,
                "species": row.species,
                "question": row.question,
                "gallery": [
                    {
                        "image_id": image_id,
                        "file": str(found[image_id]),
                        "relevant": row.labels[image_id],
                    }
                    for image_id in sorted(row.labels)
                ],
            }
            for row in rows if row.id in complete
        ],
    }
    if omit_entry is not None:
        manifest["omitted_annotation_entry"] = dict(zip(("query_id", "image_id"), omit_entry, strict=True))
    write_json(args.output, manifest)


@contextmanager
def open_archive(path, max_bytes, workers):
    if path:
        with path.open("rb") as source:
            yield source
        return
    with open_remote_archive(INAT_TRAIN, max_bytes, workers) as source:
        yield source


def save_image(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            shutil.copyfileobj(source, temporary)
        except BaseException:
            temporary.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def extract(args, on_image_saved=None, *, omit_entry=None):
    rows, digest = selected_annotations(args, omit_entry)
    _, found = audit(rows, digest, args.images)
    needed = {image_id for image_id, path in found.items() if path is None}
    per_query = Counter({
        row.id: sum(image_id in needed for image_id in row.labels) for row in rows
    })
    affected_queries = {}
    for row in rows:
        for image_id in row.labels.keys() & needed:
            affected_queries.setdefault(image_id, []).append(row.id)
    if args.first_complete and any(count == 0 for count in per_query.values()):
        print("A complete gallery is already available.")
        return
    if not needed:
        print("All selected images are already available.")
        return

    print(f"Looking for {len(needed):,} images", flush=True)
    try:
        with open_archive(args.archive, args.max_bytes, args.workers) as source:
            with tarfile.open(fileobj=source, mode="r|gz", bufsize=262144) as archive:
                for member in archive:
                    image_id = member.name.removeprefix("./").removeprefix("train/")
                    if not member.isfile() or not member.size or image_id not in needed:
                        continue
                    with archive.extractfile(member) as image:
                        save_image(image, args.images / image_id)
                    if on_image_saved is not None:
                        on_image_saved(image_id)
                    needed.remove(image_id)
                    for query_id in affected_queries[image_id]:
                        per_query[query_id] -= 1
                        if per_query[query_id] == 0:
                            print(f"Gallery complete for query {query_id}", flush=True)
                            if args.first_complete:
                                return
                    if not needed:
                        return
    except tarfile.ReadError as exc:
        if not args.max_bytes:
            raise
        raise ValueError(f"Archive byte limit reached with {len(needed):,} images still missing") from exc
    raise ValueError(f"Archive ended with {len(needed):,} images still missing")


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Use a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("audit", "extract", "prepare"):
        command = commands.add_parser(name)
        command.add_argument("--annotations", type=Path, required=True)
        command.add_argument("--images", type=Path, required=True)
        command.add_argument("--query-id", type=positive_int, action="append")
        if name != "extract":
            command.add_argument("--output", type=Path, required=name == "prepare")
            if name == "prepare":
                command.add_argument("--available-only", action="store_true",
                                     help="Prepare only complete galleries while the archive is arriving")
        else:
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--archive", type=Path, help="Local iNat21 train.tar.gz")
            source.add_argument("--download", action="store_true", help="Stream the official iNat21 archive")
            command.add_argument("--max-bytes", type=positive_int, help="Optional limit for remote streaming")
            command.add_argument("--workers", type=int, choices=range(1, 9), default=4,
                                 help="Concurrent archive requests, from 1 to 8")
            command.add_argument("--first-complete", action="store_true", help="Stop after one complete gallery")
    args = parser.parse_args()
    try:
        if args.command == "extract":
            if args.max_bytes and args.archive:
                parser.error("--max-bytes is only available with --download")
            extract(args)
        else:
            prepare(args)
    except (OSError, KeyError, ValueError, tarfile.TarError) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
