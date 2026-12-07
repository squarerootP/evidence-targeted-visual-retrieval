"""Run HuLiRAG-inspired evidence reranking on the Visual-RAG v2 galleries."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, ExitStack
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
from urllib.request import urlopen

import numpy as np

from colab_benchmark import PILOT_CACHE
from colab_remaining import ANNOTATION_SHA256, ANNOTATION_URL, CACHE_NAME, MISSING_ENTRY, copy_atomic
from embeddings import EmbeddingCache, encoder_config
from hulirag_regions import BOX_THRESHOLD, DINO, DINO_REVISION, TEXT_THRESHOLD, fill_regions, open_region_cache, region_matches
from hulirag_rewrite import SETTINGS as MODEL_REWRITE_SETTINGS, rewrite_queries
from prepare import positive_int, save_image, selected_annotations, write_json
from retrieve import CHECKPOINTS, CUTOFFS, ClipEncoder, macro_average, rank, retrieval_metrics


PART = re.compile(
    r"\b(?:wing covers?|wing tips?|wing edges?|primary (?:flight )?feathers?|tail feathers?|"
    r"seed capsules?|seed coats?|seed pods?|flower petals?|flower buds?|ray florets?|"
    r"fruit surfaces?|bulb surfaces?|leaf (?:edges?|margins?|veins?|surfaces?|blades?)|"
    r"(?:antenna|antennae|stamen) tips?|dorsal fins?|pectoral fins?|tail fins?|"
    r"hindwings?|forewings?|wings?|elytra|antennae|antennas?|pedipalps?|mandibles?|"
    r"abdomen|abdomens|thorax|heads?|mouths?|beaks?|bills?|eyes?|belly|back|tails?|"
    r"feet|claws?|talons?|legs?|larva(?:e|l)?|caterpillars?|pupa(?:e)?|fins?|gills?|"
    r"stamens?|anthers?|pistils?|stigmas?|sepals?|petals?|calyx|inflorescences?|"
    r"florets?|flowers?|fruits?|berries|seeds?|pods?|stems?|leaves|leaf|roots?|"
    r"bulbs?|sori|spores?|spines?|hairs?|scales?|ridges?|bark|shells?|feathers?)\b",
    re.IGNORECASE,
)
VIEW = re.compile(
    r"\b(?:underside|underneath|dorsal|ventral|upper\s*side|upper surface|"
    r"lower surface|side view|front view|rear view|top view|close[- ]?up|"
    r"in flight|flying|(?:wings? (?:are )?spread)|spread wings?|inside)\b", re.IGNORECASE,
)
ANNOTATION_NOTE = re.compile(r"\((?:scientific name|explanation|requires?\b)[^)]*\)", re.IGNORECASE)
METHODS = ("original_clip", "rewrite_whole_image", "rewrite_regions")


def evidence_phrases(question):
    # Extract only visible nouns and viewpoints explicitly present in the question.
    clean = ANNOTATION_NOTE.sub("", question).lower()
    parts = list(PART.finditer(clean))
    modifiers = list(VIEW.finditer(clean))
    attached = defaultdict(list)
    for view in modifiers:
        if parts:
            closest = min(
                range(len(parts)),
                key=lambda i: max(0, view.start() - parts[i].end(), parts[i].start() - view.end()),
            )
            attached[closest].append(view.group())
    phrases = []
    for index, part in enumerate(parts):
        views = list(dict.fromkeys(attached[index]))
        if all(not re.search(rf"\b{re.escape(part.group())}\b", view) for view in views):
            views.append(part.group())
        phrase = " ".join(views)
        if phrase not in phrases:
            phrases.append(phrase)
    return phrases[:4] or [question]


def split_pilot(pilot_rows):
    groups = defaultdict(list)
    for row in pilot_rows:
        phylum = min(row.labels).split("_")[2]
        groups[phylum].append(row)
    quota = {group: len(rows) * 30 / len(pilot_rows) for group, rows in groups.items()}
    count = {group: int(n) for group, n in quota.items()}
    remainder = sorted(groups, key=lambda group: (-(quota[group] - count[group]), group))
    for group in remainder[:30 - sum(count.values())]:
        count[group] += 1
    dev = set()
    for group, rows in groups.items():
        ordered = sorted(rows, key=lambda row: sha256(f"visual-rag-dev-v1/{row.species}".encode()).digest())
        dev.update(row.id for row in ordered[:count[group]])
    return dev


def percentiles(values):
    # Equal values share a percentile. Higher scores always receive higher percentiles.
    unique, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    if len(unique) == 1:
        return np.full(len(values), 0.5)
    return ((np.cumsum(counts) - (counts + 1) / 2) / (len(values) - 1))[inverse]


def shortlist(row, image_cache, encoder, phrases, candidate_count, model_plan=None):
    image_ids = sorted(row.labels)
    vectors = image_cache.gallery_vectors([{"image_id": key} for key in image_ids])
    ranked = rank(encoder.question(row.question), vectors)
    indexes, similarities = zip(*ranked[:candidate_count])
    all_phrases = dict.fromkeys(phrases)
    if model_plan is not None:
        all_phrases.update(dict.fromkeys(feature["phrase"] for feature in model_plan["features"]))
    phrase_vectors = {phrase: encoder.question(phrase)[0] for phrase in all_phrases}
    return {
        "row": row, "phrases": phrases, "phrase_vectors": phrase_vectors,
        "model_plan": model_plan, "candidate_vectors": vectors[list(indexes)],
        "candidate_ids": [image_ids[index] for index in indexes],
        "tail_ids": [image_ids[index] for index, _ in ranked[candidate_count:candidate_count + max(CUTOFFS)]],
        "tail_scores": [score for _, score in ranked[candidate_count:candidate_count + max(CUTOFFS)]],
        "original_scores": np.asarray(similarities),
    }


def feature_scores(item, connection, method, phrases):
    vectors = np.stack([item["phrase_vectors"][phrase] for phrase in phrases])
    whole = item["candidate_vectors"] @ vectors.T
    local, evidence = [], []
    for image_id in item["candidate_ids"]:
        responses = [
            region_matches(connection, image_id, phrase if method == "grounded" else "", vector)
            for phrase, vector in zip(phrases, vectors, strict=True)
        ]
        local.append([score for score, _, _ in responses])
        evidence.append([
            {"phrase": phrase, "score": score, "bbox_xyxy": box, "source": source}
            for phrase, (score, box, source) in zip(phrases, responses, strict=True)
        ])
    return whole, np.asarray(local), evidence


def blend_scores(global_rank, whole, local, region_weight, weights=None):
    if weights is None:
        rewrite_rank = percentiles(whole.mean(axis=1))
        local_rank = percentiles(local.mean(axis=1))
    else:
        rewrite_rank = percentiles(np.average(whole, axis=1, weights=weights))
        local_rank = percentiles(np.average(local, axis=1, weights=weights))
    # Hold the original question weight fixed. Regions replace part of the rewrite signal.
    rewrite_blend = 0.5 * global_rank + 0.5 * rewrite_rank
    region_blend = 0.5 * global_rank + 0.5 * ((1 - region_weight) * rewrite_rank + region_weight * local_rank)
    return rewrite_blend, region_blend


def score_shortlist(item, connection, method, weight):
    row, image_ids = item["row"], item["candidate_ids"]
    original = item["original_scores"]
    global_rank = percentiles(original)
    whole, local, evidence = feature_scores(item, connection, method, item["phrases"])
    scores_by_method = dict(zip(METHODS, (original, *blend_scores(global_rank, whole, local, weight)), strict=True))
    regions_by_method = {"rewrite_regions": evidence}
    model_plan = item["model_plan"]
    if model_plan is not None:
        features = model_plan["features"]
        phrases = [feature["phrase"] for feature in features]
        importance = [feature["importance"] for feature in features]
        if phrases != item["phrases"]:
            whole, local, model_evidence = feature_scores(item, connection, method, phrases)
        else:
            model_evidence = evidence
        equal_whole, equal_regions = blend_scores(global_rank, whole, local, weight)
        # Keep exactly the same scores when the model assigns no preference among features.
        weights = importance if len(set(importance)) > 1 else None
        weighted_whole, weighted_regions = blend_scores(global_rank, whole, local, weight, weights)
        scores_by_method.update(
            model_equal_whole=equal_whole, model_weighted_whole=weighted_whole,
            model_equal_regions=equal_regions, model_weighted_regions=weighted_regions,
        )
        regions_by_method.update(model_equal_regions=model_evidence, model_weighted_regions=model_evidence)
    results = {}
    for name, scores in scores_by_method.items():
        order = np.argsort(-scores, kind="stable")
        ranking = [
            {"image_id": image_ids[i], "score": float(scores[i]), "relevant": row.labels[image_ids[i]]}
            for i in order[:max(CUTOFFS)]
        ]
        # The original ordering is retained beyond the reranked shortlist.
        if len(ranking) < max(CUTOFFS):
            ranking.extend(
                {"image_id": image_id, "original_clip_score": score, "relevant": row.labels[image_id]}
                for image_id, score in zip(item["tail_ids"], item["tail_scores"], strict=True)
                if len(ranking) < max(CUTOFFS)
            )
        for position, result in enumerate(ranking, 1):
            result["rank"] = position
        if name in regions_by_method:
            for result, index in zip(ranking, order):
                result["regions"] = regions_by_method[name][index]
        results[name] = {
            "ranking": ranking,
            "metrics": retrieval_metrics([result["relevant"] for result in ranking], sum(row.labels.values()), CUTOFFS),
        }
    result = {
        "id": row.id, "species": row.species, "question": row.question,
        "evidence_phrases": item["phrases"], "gallery_size": len(row.labels),
        "clues_in_gallery": sum(row.labels.values()),
        "clues_in_shortlist": sum(row.labels[image_id] for image_id in image_ids),
        "region_sources": dict(Counter(region["source"] for group in evidence for region in group)),
        "methods": results,
    }
    if model_plan is not None:
        total = sum(importance)
        result["model_rewrite"] = {
            "source": model_plan["source"],
            "features": [{**feature, "weight": feature["importance"] / total} for feature in features],
        }
    return result


def summarize(rows):
    methods = {name: macro_average([row["methods"][name] for row in rows], CUTOFFS) for name in rows[0]["methods"]}
    changes = {}
    for comparison, before, after in (
        ("rewrite_vs_clip", "original_clip", "rewrite_whole_image"),
        ("regions_vs_rewrite", "rewrite_whole_image", "rewrite_regions"),
        ("regions_vs_clip", "original_clip", "rewrite_regions"),
        ("model_vs_rules_whole", "rewrite_whole_image", "model_equal_whole"),
        ("model_vs_rules_regions", "rewrite_regions", "model_equal_regions"),
        ("model_weights_whole", "model_equal_whole", "model_weighted_whole"),
        ("model_weights_regions", "model_equal_regions", "model_weighted_regions"),
        ("model_regions_vs_whole", "model_weighted_whole", "model_weighted_regions"),
    ):
        if after not in methods:
            continue
        changes[comparison] = {}
        for metric in ("recall", "hit"):
            differences = np.asarray([
                row["methods"][after]["metrics"]["10"][metric] - row["methods"][before]["metrics"]["10"][metric]
                for row in rows
            ])
            choices = np.random.default_rng(2026).integers(len(rows), size=(2000, len(rows)))
            interval = np.quantile(differences[choices].mean(axis=1), (0.025, 0.975))
            changes[comparison][f"{metric}@10"] = {
                "delta_pp": float(differences.mean() * 100),
                "paired_bootstrap_95_ci_pp": (interval * 100).tolist(),
            }
    summary = {
        "query_count": len(rows), "metrics": methods, "paired_changes": changes,
        "shortlist_recall_ceiling": float(np.mean([
            row["clues_in_shortlist"] / row["clues_in_gallery"] for row in rows
        ])),
        "shortlist_hit_ceiling": float(np.mean([row["clues_in_shortlist"] > 0 for row in rows])),
    }
    if "model_equal_whole" in methods:
        plans = [row["model_rewrite"] for row in rows]
        summary["model_rewrites"] = {
            "sources": dict(Counter(plan["source"] for plan in plans)),
            "unequal_weight_query_count": sum(
                len({feature["importance"] for feature in plan["features"]}) > 1 for plan in plans
            ),
        }
    return summary


def main():
    from huggingface_hub import snapshot_download
    import faiss
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-dir", type=Path, required=True)
    parser.add_argument("--scope", choices=("dev", "pilot", "full"), default="pilot")
    parser.add_argument("--regions", choices=("grid", "grounded"), default="grid")
    parser.add_argument("--shortlist", type=positive_int, default=30)
    parser.add_argument("--region-weight", type=float, default=0.5)
    parser.add_argument("--rewrite", choices=("rules", "model"), default="rules",
                        help="Add model rewrite and feature-weight comparisons to the rule baseline")
    parser.add_argument("--limit", type=positive_int, help="Limit queries for a smoke test")
    parser.add_argument("--phrases", type=Path, help="Optional JSON mapping from query ID to evidence phrases")
    parser.add_argument("--local-jpegs", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not 0 <= args.region_weight <= 1 or args.shortlist < 10:
        parser.error("Use a region weight between 0 and 1 and a shortlist of at least 10")
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime for region encoding.")

    annotations = Path("v2_anno.jsonl")
    local_annotations = args.drive_dir / annotations.name
    if not annotations.is_file():
        if local_annotations.is_file():
            copy_atomic(local_annotations, annotations)
        else:
            with urlopen(ANNOTATION_URL, timeout=60) as source:
                save_image(source, annotations)
    lock = json.loads(Path("remaining-lock.json").read_text(encoding="utf-8"))
    rows, digest = selected_annotations(SimpleNamespace(annotations=annotations, query_id=None), MISSING_ENTRY)
    remaining_ids = set(lock["query_ids"])
    pilot = [row for row in rows if row.id not in remaining_ids]
    if digest != ANNOTATION_SHA256 or digest != lock["annotation_sha256"] or len(rows) != 374 or len(pilot) != 100:
        raise ValueError("Expected the pinned Visual-RAG v2 release and 100-query pilot")
    dev_ids = split_pilot(pilot)
    selected = rows if args.scope == "full" else pilot
    if args.scope == "dev":
        selected = [row for row in selected if row.id in dev_ids]
    selected = selected[:args.limit]
    overrides = json.loads(args.phrases.read_text(encoding="utf-8")) if args.phrases else {}
    if not isinstance(overrides, dict):
        raise ValueError("Phrase overrides must map query IDs to lists of phrases")

    destination = args.drive_dir / "hulirag"
    destination.mkdir(parents=True, exist_ok=True)
    plans = rewrite_queries(selected, destination) if args.rewrite == "model" else {}

    clip_name, revision = CHECKPOINTS["clip"]
    model = Path(snapshot_download(repo_id=clip_name, revision=revision,
                                   allow_patterns=list(lock["checkpoint_files_sha256"])))
    config = encoder_config(SimpleNamespace(model_dir=model, device="cuda", openvino_precision="f32",
                                            batch_size=32, threads=4))
    if config["checkpoint_files_sha256"] != lock["checkpoint_files_sha256"]:
        raise ValueError("CLIP files differ from the checkpoint used for the pilot")
    encoder = ClipEncoder(model, "cuda", 4)
    faiss.omp_set_num_threads(1)
    region_config = {
        "encoder": config, "method": args.regions, "crop_version": 1,
        "detector": [DINO, DINO_REVISION, BOX_THRESHOLD, TEXT_THRESHOLD] if args.regions == "grounded" else None,
    }
    region_key = sha256(json.dumps(region_config, sort_keys=True).encode()).hexdigest()[:12]
    region_file = destination / f"regions-{args.regions}-{region_key}.sqlite3"

    start = perf_counter()
    with TemporaryDirectory(dir=Path.cwd()) as temp, ExitStack() as stack:
        work = Path(temp)
        paths = {
            False: args.drive_dir / PILOT_CACHE,
            True: args.drive_dir / "remaining-274" / CACHE_NAME,
        }
        caches, records = {}, {}
        for use_remaining in sorted({row.id in remaining_ids for row in selected}):
            source = paths[use_remaining]
            if not source.is_file() and not use_remaining:
                session = Path("/content/visual-rag-pilot/data") / PILOT_CACHE
                source = session if session.is_file() else source
            if not source.is_file():
                raise FileNotFoundError(f"Embedding cache missing: {source}")
            local = work / source.name
            print(f"Reading {source.name}", flush=True)
            copy_atomic(source, local)
            cache = stack.enter_context(closing(EmbeddingCache(local, config)))
            caches[use_remaining] = cache
            records[use_remaining] = cache.image_records()
        items, jobs = [], {}
        for row in selected:
            key = row.id in remaining_ids
            phrases = overrides.get(str(row.id), evidence_phrases(row.question))
            if not isinstance(phrases, list) or not 1 <= len(phrases) <= 4 or any(
                not isinstance(text, str) or not text.strip() for text in phrases
            ):
                raise ValueError(f"Expected one to four evidence phrases for query {row.id}")
            phrases = list(dict.fromkeys(text.strip() for text in phrases))
            model_plan = None
            if args.rewrite == "model":
                features = plans.get(str(row.id))
                model_plan = (
                    {"source": "model", "features": features} if features is not None else
                    {"source": "rule_fallback", "features": [{"phrase": phrase, "importance": 1} for phrase in phrases]}
                )
            item = shortlist(row, caches[key], encoder, phrases, args.shortlist, model_plan)
            items.append(item)
            for image_id in item["candidate_ids"]:
                for phrase in (item["phrase_vectors"] if args.regions == "grounded" else [""]):
                    jobs[(image_id, phrase)] = records[key][image_id][1]
        print(f"Shortlisted {len(items)} galleries and {len(jobs):,} unique image/prompt pairs", flush=True)
        connection = stack.enter_context(closing(
            open_region_cache(work / "regions.sqlite3", region_file, region_config)
        ))
        fill_regions(connection, jobs, args.drive_dir, work, region_file, encoder, config["dimension"],
                     args.regions, args.local_jpegs)
        results = [score_shortlist(item, connection, args.regions, args.region_weight) for item in items]

    groups = {
        "all_selected": results,
        "pilot_dev": [row for row in results if row["id"] in dev_ids],
        "pilot_held_out": [row for row in results if row["id"] not in dev_ids | remaining_ids],
        "remaining_274": [row for row in results if row["id"] in remaining_ids],
    }
    summaries = {name: summarize(group) for name, group in groups.items() if group}
    run_config = {
        "scope": args.scope, "region_method": args.regions, "shortlist": args.shortlist,
        "region_weight_within_rewrite_score": args.region_weight, "limit": args.limit,
        "annotation_sha256": digest, "omitted_annotation_entry": list(MISSING_ENTRY),
        "rewrite_version": 1, "phrase_overrides": overrides, "development_query_ids": sorted(dev_ids),
        "encoder": config,
    }
    if args.rewrite == "model":
        run_config["model_rewrite"] = MODEL_REWRITE_SETTINGS
        run_config["model_plans_sha256"] = sha256(json.dumps(plans, sort_keys=True).encode()).hexdigest()
    run_key = sha256(json.dumps(run_config, sort_keys=True).encode()).hexdigest()[:12]
    local = Path(f"hulirag-{args.scope}-{args.regions}-{run_key}.json")
    write_json(local, {
        "settings": run_config, "region_cache": region_file.name,
        "image_encoders": {("remaining" if key else "pilot"): cache.config for key, cache in caches.items()},
        "wall_seconds_after_model_load": perf_counter() - start, "cutoffs": CUTOFFS,
        "summary": summaries, "queries": results,
    })
    copy_atomic(local, destination / local)
    for name, summary in summaries.items():
        print(f"\n{name} ({summary['query_count']} queries) | Recall@10 | Hit@10")
        for method, metrics in summary["metrics"].items():
            print(f"{method:25} {metrics['10']['recall']:8.2%}  {metrics['10']['hit']:8.2%}")
        if "model_rewrites" in summary:
            stats = summary["model_rewrites"]
            print(f"Model rewrite sources {stats['sources']}; unequal weights on {stats['unequal_weight_query_count']} queries")
    print(f"Saved {destination / local}", flush=True)


if __name__ == "__main__":
    main()
