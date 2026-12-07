"""Run Visual-RAG v2 image retrieval and evaluate ranked evidence."""

import argparse
from contextlib import closing, nullcontext
import hashlib
from importlib.metadata import version
from math import fsum, log2
import json
from pathlib import Path
import sqlite3
import sys

from prepare import positive_int, write_json
from vlm2vec import ADAPTER, BASE, IMAGE_PROMPT, Vlm2VecEncoder


CHECKPOINTS = {
    "clip": ("openai/clip-vit-large-patch14-336", "ce19dc912ca5cd21c8a653c79e251e808ccabcd1"),
    "bge-vl": ("BAAI/BGE-VL-large", "40fb48217f521df22a2a5bf15edd52ed1146ef05"),
    "vlm2vec": ADAPTER,
}
CUTOFFS = (1, 5, 10, 20, 30)


def ndcg_at_k(labels, ideal_clue_count, k):
    """Score binary relevance against an ideal ranking with the specified clue count."""
    dcg = fsum(label / log2(rank + 1) for rank, label in enumerate(labels[:k], 1))
    ideal = fsum(1 / log2(rank + 1) for rank in range(1, min(k, ideal_clue_count) + 1))
    return dcg / ideal if ideal else 0.0


def retrieval_metrics(labels, clue_count, cutoffs):
    metrics = {}
    for k in cutoffs:
        retrieved = labels[:k]
        count = sum(retrieved)
        metrics[str(k)] = {
            "recall": count / clue_count,
            "ndcg": ndcg_at_k(retrieved, clue_count, k),
            "hit": int(count > 0),
            "hit_count": count,
        }
    return metrics


def macro_average(results, cutoffs):
    return {
        str(k): {
            name: fsum(row["metrics"][str(k)][name] for row in results) / len(results)
            for name in ("recall", "ndcg", "hit", "hit_count")
        }
        for k in cutoffs
    }


def compile_openvino_vision(model, precision):
    import openvino as ov
    import torch

    class VisionProjection(torch.nn.Module):
        def __init__(self, clip):
            super().__init__()
            self.vision_model = clip.vision_model
            self.visual_projection = clip.visual_projection

        def forward(self, pixels):
            pooled = self.vision_model(pixel_values=pixels).pooler_output
            return self.visual_projection(pooled)

    size = model.config.vision_config.image_size
    vision = VisionProjection(model).eval()
    with torch.inference_mode():
        graph = ov.convert_model(vision, example_input=torch.zeros(1, 3, size, size))
    graph.reshape({0: [-1, 3, size, size]})
    return ov.Core().compile_model(graph, "GPU", {"INFERENCE_PRECISION_HINT": precision})


class ClipEncoder:
    def __init__(self, model_dir, device, threads, model_name="clip", precision="f32", compile_vision=True):
        import torch
        from transformers import CLIPImageProcessor, CLIPModel, CLIPTokenizerFast

        self.torch = torch
        self.device = "cpu" if device == "openvino-gpu" else device
        torch.set_num_threads(threads)
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable")
        checkpoint, revision = CHECKPOINTS[model_name]
        if model_dir:
            checkpoint = str(model_dir.resolve())
        options = {"local_files_only": True} if model_dir else {"revision": revision}
        self.tokenizer = CLIPTokenizerFast.from_pretrained(checkpoint, **options)
        self.processor = CLIPImageProcessor.from_pretrained(checkpoint, **options)
        self.model, info = CLIPModel.from_pretrained(checkpoint, output_loading_info=True, **options)
        if info["missing_keys"] or info["mismatched_keys"]:
            raise ValueError(f"The checkpoint did not load all encoder weights: {info}")
        self.model = self.model.to(self.device).eval()
        self.openvino = (
            compile_openvino_vision(self.model, precision)
            if device == "openvino-gpu" and compile_vision else None
        )

    def _normalize(self, features):
        return self.torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()

    def _project(self, inputs, encode):
        with self.torch.inference_mode():
            features = encode(**inputs.to(self.device))
            return self._normalize(features)

    def question(self, text):
        inputs = self.tokenizer(
            [text],
            truncation=True,
            max_length=self.model.config.text_config.max_position_embeddings,
            return_tensors="pt",
        )
        return self._project(inputs, self.model.get_text_features)

    def image_batch(self, images):
        inputs = self.processor(images=images, return_tensors="pt")
        if self.openvino is None:
            return self._project(inputs, self.model.get_image_features)
        features = self.openvino(inputs["pixel_values"].numpy())[0].copy()
        return self._normalize(self.torch.from_numpy(features))

    def images(self, files, batch_size):
        import numpy as np
        from PIL import Image

        batches = []
        for start in range(0, len(files), batch_size):
            images = []
            for path in files[start:start + batch_size]:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            batches.append(self.image_batch(images))
        return np.concatenate(batches)


def rank(query_vector, image_vectors):
    import faiss
    import numpy as np

    if not np.isfinite(query_vector).all() or not np.isfinite(image_vectors).all():
        raise ValueError("Encoder produced a non-finite embedding")
    index = faiss.IndexFlatIP(image_vectors.shape[1])
    index.add(image_vectors)
    scores, indices = index.search(query_vector, index.ntotal)
    # Resolve exact score ties by gallery order, which is sorted by image ID.
    order = np.lexsort((indices[0], -scores[0]))
    return [(int(indices[0][i]), float(scores[0][i])) for i in order]


def query_fingerprint(query):
    serialized = json.dumps(query, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def load_results(output, config, fingerprints):
    with output.open(encoding="utf-8") as source:
        checkpoint = json.load(source)
    if any(checkpoint.get(key) != value for key, value in config.items()):
        raise ValueError("The saved result has different retrieval settings. Use a separate output file.")
    results = {}
    for row in checkpoint["queries"]:
        query_id = row["id"]
        if (
            query_id in results
            or query_id not in fingerprints
            or row["gallery_sha256"] != fingerprints[query_id]
        ):
            raise ValueError(f"Saved gallery {query_id} is missing or differs from the current manifest")
        results[query_id] = row
    if len(results) != checkpoint["query_count"]:
        raise ValueError("The saved result has an inconsistent query count")
    return results


def save_results(output, config, results, queries, cutoffs, selected_query_count):
    ordered = [results[query["id"]] for query in queries if query["id"] in results]
    write_json(output, {
        **config,
        "query_count": len(ordered),
        "planned_query_count": len(queries),
        "selected_query_count": selected_query_count,
        "macro_metrics": macro_average(ordered, cutoffs),
        "queries": ordered,
    })


def run(args):
    if args.embedding_cache:
        from embeddings import EmbeddingCache, encoder_config

        if args.model != "clip":
            raise ValueError("--embedding-cache is available with --model clip")
        if args.embedding_cache.resolve() == args.output.resolve():
            raise ValueError("Use a different path for retrieval results and the embedding cache")
        context = closing(EmbeddingCache(args.embedding_cache, encoder_config(args)))
    else:
        if args.verify_cache_images:
            raise ValueError("--verify-cache-images requires --embedding-cache")
        context = nullcontext()
    with context as cache:
        run_retrieval(args, cache)


def run_retrieval(args, cache):
    with args.manifest.open(encoding="utf-8") as source:
        manifest = json.load(source)
    if manifest.get("schema_version") != 1 or not manifest.get("queries"):
        raise ValueError("Expected a non-empty manifest written by prepare.py")
    queries = manifest["queries"]
    selected_query_count = manifest.get("selected_query_count", len(queries))
    cutoffs = sorted(set(args.ks))
    model, revision = CHECKPOINTS[args.model]
    packages = ["torch", "transformers", "faiss-cpu", "pillow"]
    if args.model == "vlm2vec":
        if args.device == "openvino-gpu":
            raise ValueError("VLM2Vec supports the cpu and cuda backends")
        packages.extend(["peft", "accelerate"])
    elif args.base_model_dir:
        raise ValueError("--base-model-dir is available with --model vlm2vec")
    if args.device == "openvino-gpu":
        packages.append("openvino")
    config = {
        "schema_version": 1,
        "annotation_sha256": manifest["annotation_sha256"],
        "model": model,
        "model_revision": revision if args.model_dir is None else None,
        "local_model_dir": str(args.model_dir.resolve()) if args.model_dir else None,
        "device": args.device,
        "openvino_precision": args.openvino_precision if args.device == "openvino-gpu" else None,
        "batch_size": args.batch_size,
        "threads": args.threads,
        "cutoffs": cutoffs,
        "versions": {package: version(package) for package in packages},
        "index": "faiss.IndexFlatIP on L2-normalized float32 embeddings",
    }
    if args.model == "vlm2vec":
        config["base_model"] = BASE[0]
        config["base_revision"] = BASE[1] if args.base_model_dir is None else None
        config["local_base_dir"] = str(args.base_model_dir.resolve()) if args.base_model_dir else None
        config["candidate_instruction"] = IMAGE_PROMPT
    if cache is None:
        fingerprints = {query["id"]: query_fingerprint(query) for query in queries}
    else:
        config["embedding_cache_encoder"] = cache.config
        records = cache.image_records()
        verified = set() if args.verify_cache_images else None
        fingerprints = {}
        for query in queries:
            gallery = query["gallery"]
            cache.check_gallery(gallery, records, verified)
            fingerprints[query["id"]] = query_fingerprint({
                "query": query,
                "image_sha256": [records[item["image_id"]][1] for item in gallery],
            })
    if len(fingerprints) != len(queries):
        raise ValueError("The manifest contains duplicate query IDs")
    results = load_results(args.output, config, fingerprints) if args.resume and args.output.exists() else {}
    pending = [query for query in queries if query["id"] not in results]
    if results:
        save_results(args.output, config, results, queries, cutoffs, selected_query_count)
    if not pending:
        print(f"All {len(queries)} queries have already been scored.", flush=True)
        return

    if args.model == "vlm2vec":
        encoder = Vlm2VecEncoder(args.model_dir, args.base_model_dir, args.device, args.threads)
    else:
        encoder = ClipEncoder(
            args.model_dir, args.device, args.threads, args.model, args.openvino_precision,
            compile_vision=cache is None,
        )
    print(f"Loaded {model} on {args.device}", flush=True)

    for query in pending:
        gallery = query["gallery"]
        clue_count = sum(image["relevant"] for image in gallery)
        if not clue_count:
            raise ValueError(f"Query {query['id']} has no clue images")
        action = "Encoding" if cache is None else "Ranking cached"
        print(
            f"{action} gallery {len(results) + 1}/{len(queries)}"
            f" for query {query['id']} ({len(gallery)} images)",
            flush=True,
        )
        query_vector = encoder.question(query["question"])
        if cache is None:
            image_vectors = encoder.images([image["file"] for image in gallery], args.batch_size)
        else:
            image_vectors = cache.gallery_vectors(gallery)
        ranked = rank(query_vector, image_vectors)[:max(cutoffs)]
        top = [
            {
                "rank": position,
                "image_id": gallery[i]["image_id"],
                "score": score,
                "relevant": gallery[i]["relevant"],
            }
            for position, (i, score) in enumerate(ranked, 1)
        ]
        results[query["id"]] = {
            "id": query["id"],
            "gallery_sha256": fingerprints[query["id"]],
            "species": query["species"],
            "question": query["question"],
            "gallery_size": len(gallery),
            "clue_count": clue_count,
            "metrics": retrieval_metrics([image["relevant"] for image in top], clue_count, cutoffs),
            "ranking": top,
        }
        # Persist completed queries so a long run still leaves usable results if interrupted.
        save_results(args.output, config, results, queries, cutoffs, selected_query_count)
        print(f"Scored query {query['id']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=CHECKPOINTS, default="clip")
    parser.add_argument("--model-dir", type=Path, help="Local copy of the selected checkpoint")
    parser.add_argument("--embedding-cache", type=Path, help="Read whole-image CLIP vectors from this cache")
    parser.add_argument("--verify-cache-images", action="store_true", help="Check JPEG hashes before using an imported cache")
    parser.add_argument("--base-model-dir", type=Path, help="Local Qwen2-VL base checkpoint for VLM2Vec")
    parser.add_argument("--device", choices=("cpu", "cuda", "openvino-gpu"), default="cpu")
    parser.add_argument("--openvino-precision", choices=("f32", "f16"), default="f32")
    parser.add_argument("--batch-size", type=positive_int, default=8)
    parser.add_argument("--threads", type=positive_int, default=4)
    parser.add_argument("--ks", type=positive_int, nargs="+", default=CUTOFFS)
    parser.add_argument("--resume", action="store_true", help="Reuse completed queries from a compatible output file")
    try:
        run(parser.parse_args())
    except (OSError, ValueError, KeyError, ImportError, sqlite3.Error) as exc:
        sys.exit(f"Error: {exc}")


if __name__ == "__main__":
    main()
