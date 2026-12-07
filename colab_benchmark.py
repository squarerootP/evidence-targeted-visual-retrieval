"""Score Visual-RAG with the pinned CLIP checkpoint and the saved image caches."""

import argparse
from contextlib import closing, ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

from colab_remaining import ANNOTATION_SHA256, ANNOTATION_URL, CACHE_NAME, MISSING_ENTRY, copy_atomic
from embeddings import EmbeddingCache, encoder_config
from prepare import save_image, selected_annotations, write_json
from retrieve import CHECKPOINTS, CUTOFFS, ClipEncoder, macro_average, rank, retrieval_metrics


PILOT_CACHE = "clip-pilot-colab.sqlite3"
OUTPUT_NAME = "visual-rag-374-clip.json"
PAPER_URL = "https://arxiv.org/html/2502.16636v2#S5.T2"
PAPER_CLIP = {
    "recall": (2.81, 10.26, 16.70, 25.54, 33.16),
    "hit": (24.33, 53.74, 67.65, 77.54, 82.62),
    "hit_count": (0.24, 1.01, 1.84, 3.18, 4.38),
    "ndcg": (24.33, 25.97, 30.98, 39.21, 46.25),
}


def evaluate(rows, cache_by_query, encoder):
    results = []
    for row in rows:
        image_ids = sorted(row.labels)
        gallery = [{"image_id": image_id} for image_id in image_ids]
        cache = cache_by_query[row.id]
        ranked = rank(encoder.question(row.question), cache.gallery_vectors(gallery))
        top = [
            {"rank": position, "image_id": image_ids[index], "score": score,
             "relevant": row.labels[image_ids[index]]}
            for position, (index, score) in enumerate(ranked[:max(CUTOFFS)], 1)
        ]
        clue_count = sum(row.labels.values())
        results.append({
            "id": row.id, "species": row.species, "question": row.question,
            "gallery_size": len(gallery), "clue_count": clue_count, "ranking": top,
            "metrics": retrieval_metrics([item["relevant"] for item in top], clue_count, CUTOFFS),
        })
        if len(results) % 50 == 0 or len(results) == len(rows):
            print(f"Scored {len(results)}/{len(rows)} queries", flush=True)
    return results


def compare_with_paper(metrics):
    comparison = {}
    for index, cutoff in enumerate(CUTOFFS):
        entries = {}
        for name, values in PAPER_CLIP.items():
            scale = 1 if name == "hit_count" else 100
            actual = metrics[str(cutoff)][name] * scale
            expected = values[index]
            entries[name] = {"run": actual, "paper": expected, "run_minus_paper": actual - expected}
        comparison[str(cutoff)] = entries
    return comparison


def main():
    from urllib.request import urlopen

    from huggingface_hub import snapshot_download
    import faiss

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-dir", required=True, type=Path)
    parser.add_argument("--pilot-cache", type=Path)
    args = parser.parse_args()
    drive = args.drive_dir
    pilot_source = args.pilot_cache or drive / PILOT_CACHE
    session_pilot = Path("/content/visual-rag-pilot/data") / PILOT_CACHE
    if args.pilot_cache is None and not pilot_source.is_file() and session_pilot.is_file():
        pilot_source = session_pilot
    remaining_source = drive / "remaining-274" / CACHE_NAME
    for path in (pilot_source, remaining_source):
        if not path.is_file():
            raise FileNotFoundError(f"Place the completed image cache at {path} and rerun.")

    lock = json.loads(Path("remaining-lock.json").read_text(encoding="utf-8"))
    remaining_ids = set(lock["query_ids"])
    annotation_path = Path("v2_anno.jsonl")
    if not annotation_path.is_file():
        with urlopen(ANNOTATION_URL, timeout=60) as source:
            save_image(source, annotation_path)
    rows, digest = selected_annotations(
        SimpleNamespace(annotations=annotation_path, query_id=None), MISSING_ENTRY,
    )
    if digest != ANNOTATION_SHA256 or digest != lock["annotation_sha256"]:
        raise ValueError("Annotation file differs from the pinned Visual-RAG release")
    if len(rows) != 374 or len(remaining_ids) != 274 or remaining_ids - {row.id for row in rows}:
        raise ValueError("Unexpected benchmark query selection")

    checkpoint, revision = CHECKPOINTS["clip"]
    model = Path(snapshot_download(
        repo_id=checkpoint, revision=revision, allow_patterns=list(lock["checkpoint_files_sha256"]),
    ))
    config = encoder_config(SimpleNamespace(
        model_dir=model, device="cpu", openvino_precision="f32", batch_size=1, threads=4,
    ))
    if config["checkpoint_files_sha256"] != lock["checkpoint_files_sha256"]:
        raise ValueError("CLIP files differ from the checkpoint used to encode the images")

    faiss.omp_set_num_threads(1)
    start = perf_counter()
    with TemporaryDirectory(dir=Path.cwd()) as work, ExitStack() as stack:
        cache_by_query = {}
        encoders = {}
        for name, source, selected, expected in (
            ("pilot", pilot_source, [r for r in rows if r.id not in remaining_ids], 26_937),
            ("remaining", remaining_source, [r for r in rows if r.id in remaining_ids], 71_408),
        ):
            print(f"Copying {name} vectors from Drive to the runtime", flush=True)
            local = Path(work) / f"{name}.sqlite3"
            copy_atomic(source, local)
            cache = stack.enter_context(closing(EmbeddingCache(local, config)))
            if cache.connection.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise ValueError(f"The {name} cache failed SQLite's integrity check")
            keys = {key for row in selected for key in row.labels}
            if len(keys) != expected or cache.image_records().keys() != keys:
                raise ValueError(f"The {name} cache does not contain the exact {expected:,} image IDs")
            encoders[name] = cache.config
            cache_by_query.update({row.id: cache for row in selected})

        encoder = ClipEncoder(model, "cpu", 4, compile_vision=False)
        results = evaluate(rows, cache_by_query, encoder)

    metrics = macro_average(results, CUTOFFS)
    comparison = compare_with_paper(metrics)
    elapsed = perf_counter() - start
    payload = {
        "query_count": len(rows), "unique_image_count": len({key for row in rows for key in row.labels}),
        "annotation_sha256": digest,
        "omitted_annotation_entry": {"query_id": MISSING_ENTRY[0], "image_id": MISSING_ENTRY[1]},
        "query_encoder": config, "image_encoders": encoders,
        "cutoffs": CUTOFFS, "macro_metrics": metrics, "queries": results,
        "paper": {"url": PAPER_URL, "table": 2, "model": "CLIP"},
        "comparison_units": "Percent for recall, hit and nDCG. Hit count is clues per query.",
        "comparison": comparison, "seconds_including_cache_copy_and_model_load": elapsed,
    }
    local_output = Path(OUTPUT_NAME)
    write_json(local_output, payload)
    copy_atomic(local_output, drive / OUTPUT_NAME)
    print("Each cell is our CLIP run / paper Table 2.", flush=True)
    print("Query 20 omits the nonexistent negative JPEG path recorded in the output.", flush=True)
    print("k   Recall %       Hit %          Mean hit count  nDCG %", flush=True)
    for cutoff, values in comparison.items():
        pairs = [f"{entry['run']:.2f} / {entry['paper']:.2f}" for entry in values.values()]
        print(f"{cutoff:>2}  " + "  ".join(f"{pair:<14}" for pair in pairs), flush=True)
    print(f"Saved {drive / OUTPUT_NAME}", flush=True)


if __name__ == "__main__":
    main()
