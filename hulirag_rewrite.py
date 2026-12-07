"""Generate and cache question-only visual search features for reranking."""

from hashlib import sha256
import json
import re

from prepare import write_json


MODEL = "Qwen/Qwen2.5-3B-Instruct"
REVISION = "aa8e72537993ba99e69dfaafa59ed015b17504d1"
BATCH_SIZE = 4
MAX_NEW_TOKENS = 200

SYSTEM_PROMPT = """Turn a visual question into short search phrases for a photo archive.
All candidate photos usually depict the same species. Focus on the evidence that
would make a photo useful for answering the question.

Return only a JSON array of one to four objects, each with a "phrase" string and
an "importance" integer. Use 3 for direct evidence, 2 for supporting evidence, and
1 for helpful context. Assign equal importance to equally necessary features.
Use a single feature when one view is enough. For a comparison, give each
required part or viewpoint its own feature. Use short,
concrete phrases with the relevant body part, life stage, or viewpoint. Keep
descriptors given as facts in the question. Never answer the question or assume
a color, pattern, shape, or presence that the question asks you to determine.
For answer options, describe the visible part or view that could distinguish
them. Omit generic photos of the species if the species name alone adds no clue.

Question: Are this butterfly's wing undersides paler than the upper side?
Output: [{"phrase":"underside of butterfly wings","importance":3},{"phrase":"upper side of butterfly wings","importance":3}]

Question: What color is the head of this caterpillar?
Output: [{"phrase":"close-up of caterpillar head","importance":3}]
"""
RETRY = "\nReturn the JSON array only, with phrase and importance keys."
SETTINGS = {
    "model": MODEL, "revision": REVISION, "dtype": "float16", "decoding": "greedy",
    "batch_size": BATCH_SIZE, "max_new_tokens": MAX_NEW_TOKENS,
    "prompt_sha256": sha256((SYSTEM_PROMPT + RETRY).encode()).hexdigest(),
}


def parse_features(output):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", output.strip(), re.DOTALL | re.IGNORECASE)
    if fenced:
        output = fenced[1]
    features = json.loads(output)
    if not isinstance(features, list) or not 1 <= len(features) <= 4:
        raise ValueError("Expected one to four features")
    distinct = {}
    for feature in features:
        if not isinstance(feature, dict) or set(feature) != {"phrase", "importance"}:
            raise ValueError("Expected phrase and importance")
        phrase, importance = feature["phrase"], feature["importance"]
        if not isinstance(phrase, str) or not 1 <= len(phrase.strip()) <= 120:
            raise ValueError("Expected a short visual phrase")
        if type(importance) is not int or not 1 <= importance <= 3:
            raise ValueError("Expected integer importance in [1, 3]")
        phrase = " ".join(phrase.split())
        key = phrase.casefold()
        if key not in distinct or importance > distinct[key]["importance"]:
            distinct[key] = {"phrase": phrase, "importance": importance}
    return list(distinct.values())


def generate_features(questions):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading {MODEL} for question rewriting", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.float16,
                                                  use_safetensors=True).eval().to("cuda")

    @torch.inference_mode()
    def generate(batch, suffix=""):
        prompts = [
            tokenizer.apply_chat_template([
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question + suffix},
            ], tokenize=False, add_generation_prompt=True)
            for question in batch
        ]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
        output = model.generate(
            **inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
            top_k=None, top_p=None, temperature=None, pad_token_id=tokenizer.pad_token_id,
        )
        return tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def parse(text):
        try:
            return parse_features(text)
        except ValueError:
            return None

    for start in range(0, len(questions), BATCH_SIZE):
        batch = questions[start:start + BATCH_SIZE]
        features = [parse(text) for text in generate(batch)]
        invalid = [i for i, plan in enumerate(features) if plan is None]
        if invalid:
            replies = generate([batch[i] for i in invalid], RETRY)
            for index, text in zip(invalid, replies, strict=True):
                features[index] = parse(text)
        yield features


def rewrite_queries(rows, destination):
    """Return successful plans keyed by ID. The caller handles invalid outputs."""
    questions = {str(row.id): row.question for row in rows}
    key = sha256(json.dumps(SETTINGS, sort_keys=True).encode()).hexdigest()[:12]
    path = destination / f"rewrites-qwen-{key}.json"
    cache = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"settings": SETTINGS, "queries": {}}
    if cache["settings"] != SETTINGS:
        raise ValueError(f"Unexpected rewrite settings in {path}")
    entries = cache["queries"]
    plans = {
        query_id: parse_features(json.dumps(entries[query_id]["features"]))
        for query_id, question in questions.items()
        if query_id in entries and entries[query_id]["question"] == question
    }
    missing = [query_id for query_id in questions if query_id not in plans]
    print(f"Model rewrites: {len(plans)}/{len(questions)} cached", flush=True)
    attempted = 0
    if missing:
        for batch in generate_features([questions[query_id] for query_id in missing]):
            for query_id, features in zip(missing[attempted:attempted + len(batch)], batch, strict=True):
                if features is None:
                    print(f"Query {query_id}: invalid model output after retry; using rule features", flush=True)
                    continue
                entries[query_id] = {"question": questions[query_id], "features": features}
                plans[query_id] = features
            attempted += len(batch)
            write_json(path, cache)
            print(f"Model rewrites: {attempted}/{len(missing)} new questions attempted", flush=True)
        import torch
        torch.cuda.empty_cache()
    return plans
