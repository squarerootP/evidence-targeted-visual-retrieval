# Evidence-targeted visual retrieval

Companion code and evaluation records for **Evidence-Targeted Retrieval with Frozen Vision–Language Models: A Controlled Study on Visual-RAG**. We retrieve clue-bearing photographs from species-specific Visual-RAG v2 galleries. The pipeline combines whole-question CLIP similarities with anatomical and viewpoint phrases for candidate selection and reranking. Some configurations also use fixed crops.

## Results and scope

All configurations below were evaluated on the same 374 Visual-RAG v2 questions. Recall@10 and Hit@10 are averaged across questions.

| Configuration | Candidates | Question weight | Crop pooling | Recall@10 | Hit@10 |
|---|---:|---:|---|---:|---:|
| Reproduced CLIP question ranking | Full gallery | 1.00 | None | 16.7084% | 67.6471% |
| A: original reference | 30 | 0.50 | Maximum of five | 23.4795% | 77.0053% |
| B: expanded targets and candidates | 30 | 0.50 | Maximum of five | 23.8133% | 77.8075% |
| C: expanded crop-free | 60 | 0.25 | None | 24.1496% | 77.2727% |
| D: expanded targets and top-two crops | 30 | 0.50 | Mean of strongest two among five | 24.2025% | 78.3422% |

Benchmark results informed the vocabulary, caption policy, and configuration search, so these comparisons are exploratory. The 344 questions excluded from caption-policy development had been examined in earlier benchmark work. The archive includes a species-grouped diagnostic for configuration selection. Configurations C and D differ in their candidate budgets, fusion weights, and use of crops. D achieves 0.0530 percentage points higher Recall@10, with a paired 95% interval from −1.8052 to +1.9697 points. The evaluation measures retrieval against clue-image labels.

## Reproduce the numerical checks without a GPU

Python 3.12 is recommended. From the repository root:

```sh
python -m pip install -r requirements-replay.txt
python scripts/fetch_annotations.py
python scripts/paper_results.py
python scripts/validate_release.py
```

The validators reconstruct rankings from included cosine arrays where available, recompute metrics and paired bootstrap intervals, check frozen controls and worker checksums, and verify learned-fusion folds/gradients and timing aggregates. They cover 58,718 follow-up query/configuration records plus 1,870 candidate-rebuild records. Timing validation recomputes recorded aggregates; it does not reproduce hardware measurements. Logs are written to `validation-output/`. The annotation download is the only network step in this workflow. See [reproduction details](docs/REPRODUCING.md).

## Repository map

- [Pipeline settings](configs/paper_pipelines.json) and [retrieval implementation](hulirag.py)
- [Fixed crops and regional scoring](hulirag_regions.py)
- [Caption gate and archived evidence captions](experiments/caption_style/full_gate_2026-11-18/)
- [Frozen phrase plans and reference rankings](experiments/idf_2026-11-19/)
- [Archived comparisons and numerical validators](experiments/)

## Data, models and timing

Annotations and images originate from [Visual-RAG](https://github.com/visual-rag/visual-rag/tree/a8621e063113a42b54a448ec560e272eeb8622fe) and [iNaturalist 2021](https://github.com/visipedia/inat_comp/tree/master/2021#data). This repository distributes no photographs, full image-embedding databases, or model weights. Fetch annotations from upstream and obtain photographs under their original terms. See [data notes](data/README.md) and [third-party notices](THIRD_PARTY_NOTICES.md).

The image encoder is CLIP ViT-L/14-336 at revision `ce19dc912ca5cd21c8a653c79e251e808ccabcd1`. Selective captions use frozen Qwen2.5-3B-Instruct; exact revision, prompt and frozen outputs are in the archived protocols. Models remain frozen in A–D; the separate learned-fusion control trains only the score fuser.

The T4 sample measured 115.7 ms/photo for whole-image preparation and 698.0 ms/photo for whole image plus five crops. Warm fresh-text retrieval medians were 22.6 ms (A), 21.9 ms (C) and 23.9 ms (D). These measurements exclude model/cache loading, uncached caption generation and answering. Preparation uses 32 sampled photographs; complete-gallery times in the paper are explicitly labeled extrapolations.

## Rights and attribution

The original code is provided for inspection. The authors have granted no open-source license. Contact the authors about other uses. Upstream data, models, and libraries retain their own terms. See [third-party notices](THIRD_PARTY_NOTICES.md).
