# Upstream data

Run `python scripts/fetch_annotations.py` from the repository root. It obtains `v2_anno.jsonl` from Visual-RAG commit `a8621e063113a42b54a448ec560e272eeb8622fe` and checks SHA-256 `83e0f5572219c3cb648b7919c6c1cce56ae53ef221acc649da9b1b0bf26fcfe8`.

Query IDs are one-based line numbers. The historical evaluation excludes one nonexistent negative path for query 20, as recorded by `MISSING_ENTRY` in `colab_remaining.py`; its positive image is retained. The original annotation file is never rewritten.

Photographs must be obtained separately from iNaturalist 2021 under their original terms. `prepare.py` can stream the official archive and retain benchmark images. The archive is large (approximately 224 GiB compressed); numerical replay from the included score arrays does not require it. Image databases, photographs and model weights are excluded from Git.
