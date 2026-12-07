"""Save original Visual-RAG question embeddings using a local CLIP checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from embeddings import encoder_config
from prepare import positive_int
from retrieve import ClipEncoder


def save_queries(manifest_path, model_dir, output, threads):
    import numpy as np

    if output.suffix != ".npz" or output.resolve() == manifest_path.resolve():
        raise ValueError("Use a separate .npz file for the output")
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or not manifest.get("queries"):
        raise ValueError("Expected a non-empty gallery manifest from prepare.py")

    queries = manifest["queries"]
    ids = [query["id"] for query in queries]
    questions = [query["question"] for query in queries]
    if any(type(query_id) is not int for query_id in ids) or len(ids) != len(set(ids)):
        raise ValueError("Expected unique integer query IDs")
    if any(not isinstance(text, str) or not text.strip() for text in questions):
        raise ValueError("Expected non-empty question text")

    settings = argparse.Namespace(
        model_dir=model_dir, device="cpu", openvino_precision="f32", batch_size=1, threads=threads,
    )
    config = encoder_config(settings)
    encoder = ClipEncoder(model_dir, "cpu", threads, compile_vision=False)
    vectors = np.concatenate([encoder.question(text) for text in questions])
    if (
        vectors.shape != (len(queries), config["dimension"])
        or vectors.dtype != np.float32
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("The encoder returned invalid question embeddings")

    metadata = {
        "schema_version": 1,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "annotation_sha256": manifest["annotation_sha256"],
        "text_input": "Original question, CLIPTokenizerFast with checkpoint context length",
        "encoder": config,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            np.savez_compressed(
                temporary,
                query_ids=np.asarray(ids, dtype=np.int64),
                questions=np.asarray(questions),
                embeddings=vectors.astype("<f4", copy=False),
                metadata=np.asarray(json.dumps(metadata)),
            )
        except BaseException:
            temporary.close()
            pending.unlink(missing_ok=True)
            raise
    try:
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Saved {len(ids)} question embeddings ({config['dimension']} dimensions) to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", default=4, type=positive_int)
    args = parser.parse_args()
    try:
        save_queries(args.manifest, args.model_dir, args.output, args.threads)
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Error: {error}")


if __name__ == "__main__":
    main()
