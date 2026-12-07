import ast
import gc
import json
import os
import re
import sqlite3
import sys
from contextlib import closing
from functools import cache
from hashlib import sha256
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from urllib.request import urlopen
ROOT = Path('/content/visual-rag-hulirag')
DRIVE = Path('/content/drive/MyDrive/Visual-RAG-Pilot')
DEST = DRIVE / 'hulirag' / 'caption_style'
DEST.mkdir(parents=True, exist_ok=True)
N = 30
REGION_WEIGHT = 0.5
sys.path.insert(0, str(ROOT))
import faiss
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from colab_benchmark import PILOT_CACHE
from colab_remaining import ANNOTATION_URL, MISSING_ENTRY, copy_atomic
from embeddings import EmbeddingCache, encoder_config
from hulirag import evidence_phrases, percentiles, split_pilot
from hulirag_regions import region_matches
from hulirag_rewrite import MODEL, REVISION
from prepare import save_image, selected_annotations, write_json
from retrieve import CHECKPOINTS, ClipEncoder, macro_average, rank, retrieval_metrics
REFERENCE_SOURCE = "\r\n# Isolate the contribution of the existing five fixed crops on both candidate pools.\r\nimport json\r\nimport sys\r\nfrom contextlib import closing\r\nfrom functools import cache\r\nfrom hashlib import sha256\r\nfrom itertools import chain\r\nfrom pathlib import Path\r\nfrom tempfile import TemporaryDirectory\r\nfrom time import perf_counter\r\nfrom types import SimpleNamespace\r\nfrom urllib.request import urlopen\r\n\r\nROOT = Path('/content/visual-rag-hulirag')\r\nDRIVE = Path('/content/drive/MyDrive/Visual-RAG-Pilot')\r\nN = 30\r\nREGION_WEIGHT = 0.5\r\nsys.path.insert(0, str(ROOT))\r\n\r\nimport faiss\r\nimport numpy as np\r\nimport torch\r\nfrom huggingface_hub import snapshot_download\r\nfrom colab_benchmark import PILOT_CACHE\r\nfrom colab_remaining import ANNOTATION_URL, CACHE_NAME, MISSING_ENTRY, copy_atomic\r\nfrom embeddings import EmbeddingCache, encoder_config\r\nfrom hulirag import evidence_phrases, percentiles, split_pilot\r\nfrom hulirag_regions import fill_regions, open_region_cache, region_matches\r\nfrom prepare import save_image, selected_annotations, write_json\r\nfrom retrieve import CHECKPOINTS, ClipEncoder, macro_average, rank, retrieval_metrics\r\n\r\nif not torch.cuda.is_available():\r\n    raise RuntimeError('Use the existing GPU runtime for crop encoding.')\r\nlock = json.loads((ROOT / 'remaining-lock.json').read_text())\r\nannotations = ROOT / 'v2_anno.jsonl'\r\nif not annotations.is_file():\r\n    if (DRIVE / annotations.name).is_file():\r\n        copy_atomic(DRIVE / annotations.name, annotations)\r\n    else:\r\n        with urlopen(ANNOTATION_URL, timeout=60) as source:\r\n            save_image(source, annotations)\r\nrows, digest = selected_annotations(SimpleNamespace(annotations=annotations, query_id=None), MISSING_ENTRY)\r\nremaining_ids = set(lock['query_ids'])\r\npilot = [row for row in rows if row.id not in remaining_ids]\r\ndev_ids = split_pilot(pilot)\r\nstages = [\r\n    ('development_30', [row for row in pilot if row.id in dev_ids]),\r\n    ('pilot_heldout_70', [row for row in pilot if row.id not in dev_ids]),\r\n    ('remaining_274', [row for row in rows if row.id in remaining_ids]),\r\n]\r\nassert digest == lock['annotation_sha256'] and [len(part) for _, part in stages] == [30, 70, 274]\r\nassert sorted(row.id for _, part in stages for row in part) == list(range(1, 375))\r\n\r\ncheckpoint, revision = CHECKPOINTS['clip']\r\nmodel_dir = Path(snapshot_download(repo_id=checkpoint, revision=revision, allow_patterns=list(lock['checkpoint_files_sha256'])))\r\nconfig = encoder_config(SimpleNamespace(model_dir=model_dir, device='cuda', openvino_precision='f32', batch_size=32, threads=4))\r\nassert config['checkpoint_files_sha256'] == lock['checkpoint_files_sha256']\r\nencoder = ClipEncoder(model_dir, 'cuda', 4, compile_vision=False)\r\nfaiss.omp_set_num_threads(1)\r\n\r\n@cache\r\ndef text_vector(text):\r\n    return encoder.question(text)[0]\r\n\r\ndef prepare_query(row, images):\r\n    ids = sorted(row.labels)\r\n    vectors = images.gallery_vectors([{'image_id': photo} for photo in ids])\r\n    original = rank(text_vector(row.question)[None, :], vectors)\r\n    order = np.asarray([i for i, _ in original])\r\n    q_scores = np.empty(len(ids))\r\n    q_scores[order] = [score for _, score in original]\r\n    phrases = evidence_phrases(row.question)\r\n    phrase_vectors = np.stack([text_vector(phrase) for phrase in phrases])\r\n    whole = (vectors @ phrase_vectors.T).mean(axis=1)\r\n    evidence_order = np.argsort(-whole, kind='stable')\r\n    interleaved = list(dict.fromkeys(chain.from_iterable(zip(order, evidence_order))))[:N]\r\n    pools = {'original': order[:N], 'combined': order[np.isin(order, interleaved)]}\r\n    return row, ids, q_scores, phrases, phrase_vectors, whole, pools\r\n\r\ndef score(prepared, crops):\r\n    row, ids, q_scores, phrases, phrase_vectors, whole, pools = prepared\r\n    labels = np.asarray([row.labels[photo] for photo in ids])\r\n    total = int(labels.sum())\r\n    matches = {\r\n        i: [region_matches(crops, ids[i], '', vector) for vector in phrase_vectors]\r\n        for i in pools['combined']\r\n    }\r\n    methods = {}\r\n    for prefix, pool in pools.items():\r\n        q_rank = percentiles(q_scores[pool])\r\n        whole_rank = percentiles(whole[pool])\r\n        variants = {'whole': 0.5 * q_rank + 0.5 * whole_rank}\r\n        if prefix == 'combined':\r\n            local_rank = percentiles([np.mean([score for score, _, _ in matches[i]]) for i in pool])\r\n            variants['grid'] = 0.5 * q_rank + 0.5 * ((1 - REGION_WEIGHT) * whole_rank + REGION_WEIGHT * local_rank)\r\n        for mode, values in variants.items():\r\n            top = pool[np.argsort(-values, kind='stable')][:10]\r\n            result = {\r\n                'metrics': retrieval_metrics(labels[top].tolist(), total, (10,)),\r\n                'top10': [ids[i] for i in top],\r\n                'candidate_clue_coverage_at_30': float(labels[pool].sum()/total),\r\n            }\r\n            if mode == 'grid':\r\n                result['best_crops_by_photo'] = {\r\n                    ids[i]: [{'phrase': phrase, 'score': match[0], 'bbox_xyxy': match[1]} for phrase, match in zip(phrases, matches[i])]\r\n                    for i in top\r\n                }\r\n            methods[f'{prefix}_{mode}'] = result\r\n    return {'id': row.id, 'question': row.question, 'phrases': phrases, 'methods': methods}\r\n\r\n\r\n\r\ndef summarize(results):\r\n    metrics = {name: macro_average([row['methods'][name] for row in results], (10,))['10'] for name in results[0]['methods']}\r\n    trials = np.random.default_rng(2026).integers(len(results), size=(2000, len(results)))\r\n    effects = {}\r\n    for metric in ('recall', 'hit'):\r\n        d = np.asarray([row['methods']['combined_grid']['metrics']['10'][metric] - row['methods']['combined_whole']['metrics']['10'][metric] for row in results]) * 100\r\n        effects[metric] = {'delta_pp': float(d.mean()), 'paired_ci95_pp': np.quantile(d[trials].mean(axis=1), [.025, .975]).tolist()}\r\n    return {'query_count': len(results), 'metrics_at_10': metrics, 'grid_effect': effects}\r\n\r\ndef show(label, summary):\r\n    print(f'\\n{label} ({summary[\"query_count\"]} queries) | Recall@10 | Hit@10', flush=True)\r\n    for name, m in summary['metrics_at_10'].items():\r\n        print(f'{name:20} {m[\"recall\"]:8.2%} {m[\"hit\"]:9.2%}', flush=True)\r\n    for metric, effect in summary['grid_effect'].items():\r\n        lo, hi = effect['paired_ci95_pp']\r\n        print(f'Grid effect on {metric}@10: {effect[\"delta_pp\"]:+.2f} pp, paired 95% CI [{lo:+.2f}, {hi:+.2f}]', flush=True)\r\n\r\nregion_settings = {'encoder': config, 'method': 'grid', 'crop_version': 1, 'detector': None}\r\nregion_key = sha256(json.dumps(region_settings, sort_keys=True).encode()).hexdigest()[:12]\r\ndest = DRIVE / 'hulirag'\r\ndest.mkdir(parents=True, exist_ok=True)\r\nregion_file = dest / f'regions-grid-{region_key}.sqlite3'\r\nsettings = {\r\n    'experiment': 'grid-on-combined-full-v1', 'annotation_sha256': digest,\r\n    'dev_ids': sorted(dev_ids), 'region_file': region_file.name,\r\n    'region_weight_within_evidence': REGION_WEIGHT, 'shortlist_size': N,\r\n}\r\nrun_key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]\r\nreport = dest / f'grid-on-combined-full-{run_key}.json'\r\ncompleted = {}\r\nif report.is_file():\r\n    saved = json.loads(report.read_text())\r\n    if saved['settings'] != settings:\r\n        raise ValueError('The resume checkpoint settings differ from the current run.')\r\n    completed = saved['per_split_queries']\r\n    for split, sample in stages:\r\n        if split in completed and [row['id'] for row in completed[split]] != [row.id for row in sample]:\r\n            raise ValueError(f'The saved query IDs differ from the {split} benchmark.')\r\n\r\ndef checkpoint_report():\r\n    all_rows = [row for split, _ in stages for row in completed.get(split, [])]\r\n    heldout_rows = [row for split, _ in stages[1:] for row in completed.get(split, [])]\r\n    summaries = {split: summarize(rows) for split, rows in completed.items()}\r\n    if len(heldout_rows) == 344:\r\n        summaries['heldout_344'] = summarize(heldout_rows)\r\n    if len(all_rows) == 374:\r\n        summaries['full_374'] = summarize(all_rows)\r\n        assert abs(summaries['full_374']['metrics_at_10']['combined_whole']['recall'] - 0.22214866) < 0.0002\r\n    write_json(report, {'status': 'complete' if len(all_rows) == 374 else 'running',\r\n                        'settings': settings, 'summary': summaries, 'per_split_queries': completed})\r\n    print(f'Checkpointed {len(all_rows)}/374 scored queries to {report}', flush=True)\r\n    return summaries\r\n\r\npilot_source = DRIVE / PILOT_CACHE\r\nif not pilot_source.is_file():\r\n    pilot_source = Path('/content/visual-rag-pilot/data') / PILOT_CACHE\r\nstart = perf_counter()\r\nprint(f'Using the existing {region_file.name} crop cache', flush=True)\r\nwith TemporaryDirectory(dir='/content') as scratch:\r\n    scratch = Path(scratch)\r\n    with closing(open_region_cache(scratch / 'regions.sqlite3', region_file, region_settings)) as crops:\r\n        for split, sample in stages:\r\n            if split in completed:\r\n                print(f'{split}: already scored and saved', flush=True)\r\n                continue\r\n            source = DRIVE / 'remaining-274' / CACHE_NAME if split == 'remaining_274' else pilot_source\r\n            local_images = scratch / source.name\r\n            if not local_images.is_file():\r\n                copy_atomic(source, local_images)\r\n            with closing(EmbeddingCache(local_images, config)) as images:\r\n                records = images.image_records()\r\n                prepared = [prepare_query(row, images) for row in sample]\r\n                jobs = {(ids[i], ''): records[ids[i]][1] for _, ids, _, _, _, _, pools in prepared for i in pools['combined']}\r\n            cached = set(crops.execute('SELECT DISTINCT crops.image_id, crops.phrase, parents.sha256 FROM crops JOIN parents USING (image_id)'))\r\n            missing = sum((*job, value) not in cached for job, value in jobs.items())\r\n            print(f'{split}: {len(jobs)-missing:,}/{len(jobs):,} photos cached; {missing:,} new photos need crops.', flush=True)\r\n            fill_regions(crops, jobs, DRIVE, scratch, region_file, encoder, config['dimension'], 'grid')\r\n            completed[split] = [score(item, crops) for item in prepared]\r\n            summaries = checkpoint_report()\r\n            if split == 'development_30':\r\n                dev_recall = summaries[split]['metrics_at_10']['combined_grid']['recall']\r\n                assert abs(dev_recall - 0.20936384) < 0.0002, dev_recall\r\n            show(split, summaries[split])\r\n\r\nsummaries = checkpoint_report()\r\nshow('heldout_344', summaries['heldout_344'])\r\nshow('full_374', summaries['full_374'])\r\nprint(f'Completed in {(perf_counter()-start)/60:.1f} minutes after model loading. Saved {report}', flush=True)\r\n"
reference_tree = ast.parse(REFERENCE_SOURCE)
selected = [node for node in reference_tree.body if isinstance(node, ast.FunctionDef) and node.name in ('prepare_query', 'score')]
assert {node.name for node in selected} == {'prepare_query', 'score'}
exec(compile(ast.Module(body=selected, type_ignores=[]), '<existing-colab-pipeline>', 'exec'))
if not torch.cuda.is_available():
    raise RuntimeError('Select the existing T4 GPU runtime for the caption model.')
faiss.omp_set_num_threads(1)
lock = json.loads((ROOT / 'remaining-lock.json').read_text())
annotations = ROOT / 'v2_anno.jsonl'
if not annotations.is_file():
    if (DRIVE / annotations.name).is_file():
        copy_atomic(DRIVE / annotations.name, annotations)
    else:
        with urlopen(ANNOTATION_URL, timeout=60) as response:
            save_image(response, annotations)
rows, digest = selected_annotations(SimpleNamespace(annotations=annotations, query_id=None), MISSING_ENTRY)
pilot = [row for row in rows if row.id not in set(lock['query_ids'])]
dev_ids = split_pilot(pilot)
sample = [row for row in pilot if row.id in dev_ids]
assert digest == lock['annotation_sha256'] and len(sample) == 30
checkpoint, revision = CHECKPOINTS['clip']
model_dir = Path(snapshot_download(repo_id=checkpoint, revision=revision, allow_patterns=list(lock['checkpoint_files_sha256'])))
config = encoder_config(SimpleNamespace(model_dir=model_dir, device='cuda', openvino_precision='f32', batch_size=32, threads=4))
assert config['checkpoint_files_sha256'] == lock['checkpoint_files_sha256']
encoder = ClipEncoder(model_dir, 'cuda', 4, compile_vision=False)
@cache
def text_vector(text):
    if len(encoder.tokenizer(text).input_ids) > 77:
        raise ValueError('CLIP text would be truncated: ' + text)
    return encoder.question(text)[0]
PROMPT = '''Rewrite a visual question into photo captions for evidence retrieval.
Candidate images usually show the same species, so omit scientific and common
species names. Use a short generic organism noun when useful, such as moth,
bird, beetle, turtle or plant. Describe the photographic evidence needed.
Return one JSON object with exactly these keys:
{"caption":"A photo ...", "features":["A photo ...", "A photo ..."]}
The caption is one sentence of at most 45 words combining the required evidence.
Features are 1 to 4 separate caption sentences, at most 25 words each. Each feature
must start with "A photo" or "A close-up photo". Preserve the required anatomical
parts, life stage, pose, relative position and viewpoint from the question.
Keep body-part anchors provided by the user in the feature sentences, verbatim.
Do not answer the question. Do not invent unknown colors, patterns, shapes or
numbers. If presence is being asked about, describe the area to inspect instead
of claiming the queried property exists. Omit camera style and background.
For comparisons, give each required view its own feature caption.
Example question: What color are the hindwings of this moth when its wings are spread?
Example output: {"caption":"A photo of a moth with its wings spread and hindwings visible.","features":["A photo showing the hindwings of a moth with its wings spread."]}
Example question: Are this salamander's pupils round or vertically slit-shaped?
Example output: {"caption":"A photo showing a salamander's eyes and pupils.","features":["A photo showing the eyes and pupils of a salamander."]}
'''
settings = {'experiment':'caption-on-existing-colab-v2', 'annotation_sha256':digest,
 'dev_ids':sorted(dev_ids), 'candidate_count':N, 'region_weight':REGION_WEIGHT,
 'reference_functions_sha256':sha256(ast.unparse(ast.Module(body=selected, type_ignores=[])).encode()).hexdigest(),
 'clip_encoder':config, 'rewrite_model':MODEL, 'rewrite_revision':REVISION,
 'prompt_sha256':sha256(PROMPT.encode()).hexdigest(), 'decoding':'greedy', 'max_new_tokens':320,
 'frozen_pool':'exact existing rule combined shortlist in original-question rank order',
 'rebuilt_pool':'exact existing interleaved combined construction, whole-image scoring only'}
key = sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:12]
report = DEST / f'caption-dev-{key}.json'
rewrite_file = DEST / f'caption-rewrites-{sha256((MODEL + REVISION + PROMPT).encode()).hexdigest()[:12]}.json'
entries = json.loads(rewrite_file.read_text())['queries'] if rewrite_file.is_file() else {}
results = []
def summarize_and_save(status):
    names = list(results[0]['methods'])
    summaries = {name: macro_average([r['methods'][name] for r in results], (10,))['10'] for name in names}
    trials = np.random.default_rng(2026).integers(len(results), size=(10000, len(results)))
    changes = {}
    for name in names:
        control = 'baseline_combined_grid' if name.endswith('fixed_grid') else 'baseline_combined_whole'
        if name.startswith('baseline_'):
            continue
        changes[name] = {}
        for metric in ('recall', 'hit'):
            delta = 100*np.array([r['methods'][name]['metrics']['10'][metric] - r['methods'][control]['metrics']['10'][metric] for r in results])
            changes[name][metric] = {'control':control, 'delta_pp':float(delta.mean()),
                'paired_ci95_pp':np.quantile(delta[trials].mean(axis=1), [.025,.975]).tolist(),
                'improved':int((delta>0).sum()), 'worsened':int((delta<0).sum())}
    write_json(report, {'status':status, 'settings':settings, 'summary_at_10':summaries,
                         'paired_changes':changes, 'queries':results})
    print('\n30 development queries | Recall@10 | Hit@10', flush=True)
    for name, m in summaries.items():
        print(f'{name:42} {m["recall"]:8.2%} {m["hit"]:9.2%}', flush=True)
    print('Saved ' + str(report), flush=True)
def parse_caption(raw, anchors):
    clean = raw.strip()
    fence = chr(96)*3
    clean = re.sub('^'+fence+r'(?:json)?\s*|\s*'+fence+'$', '', clean)
    obj = json.loads(clean)
    assert isinstance(obj, dict) and set(obj)=={'caption','features'}
    assert isinstance(obj['caption'], str) and isinstance(obj['features'], list)
    assert 1 <= len(obj['features']) <= 4 and len(obj['caption'].split()) <= 45
    for text in [obj['caption'], *obj['features']]:
        assert isinstance(text, str) and re.match(r'^A (?:close-up )?photo\b', text)
        assert '?' not in text and len(encoder.tokenizer(text).input_ids) <= 77
    assert all(len(text.split()) <= 25 for text in obj['features'])
    assert all(any(re.search(r'\b'+re.escape(term)+r'\b',text,re.I) for text in obj['features']) for term in anchors)
    return obj
# Appended to the existing caption worker prefix, before its TemporaryDirectory block.
# All original imports, reference functions, prompt, parser and encoder remain intact.
import copy
import platform
from colab_remaining import CACHE_NAME

sample = [row for row in rows if evidence_phrases(row.question)==[row.question]]
assert len(rows)==374 and len(sample)==48
assert sorted(row.id for row in sample if row.id in dev_ids)==[122,176,198,214]
baseline_file=DRIVE/'hulirag/grid-on-combined-full-95fe11dd936b.json'
baseline=json.loads(baseline_file.read_text())
assert baseline['status']=='complete' and baseline['settings']['annotation_sha256']==digest
saved_rows={r['id']:r for part in baseline['per_split_queries'].values() for r in part}
assert set(saved_rows)==set(range(1,375))
caption_dev=json.loads((DEST/'caption-dev-7f54bfdd258c.json').read_text())
dev_reference={r['id']:r for r in caption_dev['queries']}
original_rewrite=json.loads(rewrite_file.read_text())
assert original_rewrite['model']==MODEL and original_rewrite['revision']==REVISION and original_rewrite['prompt']==PROMPT
full_dest=DEST/'full_gate'
full_dest.mkdir(parents=True,exist_ok=True)
settings={'experiment':'caption-gate-full-v1','annotation_sha256':digest,'dev_ids':sorted(dev_ids),
 'eligible_query_ids':[r.id for r in sample],'policy':'exact-whole-question-rule-fallback-only',
 'candidate_count':30,'region_weight':0.5,'clip_encoder':config,'rewrite_model':MODEL,'rewrite_revision':REVISION,
 'prompt_sha256':sha256(PROMPT.encode()).hexdigest(),'decoding':'greedy','max_new_tokens':320,'attempts':2,
 'baseline_sha256':sha256(baseline_file.read_bytes()).hexdigest(),
 'reference_functions_sha256':sha256(ast.unparse(ast.Module(body=selected,type_ignores=[])).encode()).hexdigest(),
 'runtime':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'gpu':torch.cuda.get_device_name(0)}}
run_key=sha256(json.dumps(settings,sort_keys=True).encode()).hexdigest()[:12]
report=full_dest/f'caption-gate-full-{run_key}.json'
new_rewrite_file=full_dest/('rewrites-'+sha256((MODEL+REVISION+PROMPT).encode()).hexdigest()[:12]+'.json')
if new_rewrite_file.is_file():
    rewrite_cache=json.loads(new_rewrite_file.read_text())
    assert rewrite_cache['model']==MODEL and rewrite_cache['revision']==REVISION and rewrite_cache['prompt']==PROMPT
    entries=rewrite_cache['queries']
else:
    entries={}
for row in sample:
    existing=original_rewrite['queries'].get(str(row.id))
    if existing and existing['question']==row.question:
        assert str(row.id) not in entries or entries[str(row.id)]==existing
        entries[str(row.id)]=copy.deepcopy(existing)
pending=[r for r in sample if str(r.id) not in entries]
print(f'Frozen gate: {len(sample)}/374 eligible; {len(pending)} new model rewrites; 344 caption-gate held-out queries.',flush=True)

def save_rewrites():
    write_json(new_rewrite_file,{'model':MODEL,'revision':REVISION,'prompt':PROMPT,'queries':entries})

if pending:
    tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,padding_side='left')
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=REVISION,dtype=torch.float16,use_safetensors=True).eval().to('cuda')
    for index,row in enumerate(pending,1):
        anchors=[]
        payload=json.dumps({'question':row.question,'anchors':anchors})
        entry={'question':row.question,'anchors':anchors,'source':'model','attempts':[]}
        for attempt in range(2):
            user=payload+('\nReturn valid JSON only. Preserve every anchor in your feature captions.' if attempt else '')
            messages=[{'role':'system','content':PROMPT},{'role':'user','content':user}]
            text=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            inputs=tok(text,return_tensors='pt',add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                output=model.generate(**inputs,max_new_tokens=320,do_sample=False,temperature=None,top_p=None,top_k=None,pad_token_id=tok.eos_token_id)
            raw=tok.decode(output[0,inputs.input_ids.shape[1]:],skip_special_tokens=True)
            entry['attempts'].append(raw)
            try:
                entry['rewrite']=parse_caption(raw,anchors)
                break
            except (AssertionError,ValueError,TypeError):
                pass
        if 'rewrite' not in entry:
            entry['source']='rule_fallback'
            entry['rewrite']={'caption':None,'features':None}
        entries[str(row.id)]=entry
        save_rewrites()
        print(f'Gate rewrites {index}/{len(pending)} q{row.id}: {entry["source"]}',flush=True)
    del model,tok,inputs,output
    gc.collect()
    torch.cuda.empty_cache()
save_rewrites()

# Validate every baseline metric and copy every baseline ranking without rescoring
# noneligible rows. No new query-specific policy is chosen using relevance labels.
results={}
for row in rows:
    methods={}
    for suffix in ('whole','grid'):
        previous=saved_rows[row.id]['methods']['combined_'+suffix]
        m=retrieval_metrics([row.labels[p] for p in previous['top10']],sum(row.labels.values()),(10,))
        assert all(abs(v-previous['metrics']['10'][k])<1e-12 for k,v in m['10'].items())
        baseline_method={k:copy.deepcopy(previous[k]) for k in ('top10','metrics','candidate_clue_coverage_at_30')}
        methods['baseline_'+suffix]=baseline_method
        methods['gate_'+suffix]=copy.deepcopy(baseline_method)
    eligible=row in sample
    results[row.id]={'id':row.id,'question':row.question,'eligible':eligible,'source':'not_eligible','methods':methods}

def summarize(part):
    names=('baseline_whole','baseline_grid','gate_whole','gate_grid')
    means={name:macro_average([r['methods'][name] for r in part],(10,))['10'] for name in names}
    draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)))
    effects={}
    for suffix in ('whole','grid'):
        effects[suffix]={}
        for metric in ('recall','hit','hit_count','ndcg'):
            d=np.array([r['methods']['gate_'+suffix]['metrics']['10'][metric]-r['methods']['baseline_'+suffix]['metrics']['10'][metric] for r in part])
            effects[suffix][metric]={'delta':float(d.mean()),'ci95':np.quantile(d[draws].mean(axis=1),[.025,.975]).tolist(),'wins':int((d>0).sum()),'losses':int((d<0).sum())}
    return {'query_count':len(part),'eligible_count':sum(r['eligible'] for r in part),'model_used':sum(r['source']=='model' for r in part),'metrics_at_10':means,'paired_changes':effects}

def checkpoint(status):
    ordered=[results[r.id] for r in rows]
    groups={name:[results[r['id']] for r in part] for name,part in baseline['per_split_queries'].items()}
    groups['heldout_344']=[r for r in ordered if r['id'] not in dev_ids]
    groups['full_374']=ordered
    summaries={name:summarize(part) for name,part in groups.items()}
    write_json(report,{'status':status,'settings':settings,'summary':summaries,'queries':ordered})
    return summaries

eligible_ids={r.id for r in sample}
with TemporaryDirectory(dir='/content') as scratch:
    scratch=Path(scratch)
    region_source=DRIVE/'hulirag'/baseline['settings']['region_file']
    copy_atomic(region_source,scratch/'regions.sqlite3')
    crops=sqlite3.connect((scratch/'regions.sqlite3').as_uri()+'?mode=ro',uri=True)
    crop_settings=json.loads(crops.execute('SELECT config FROM settings WHERE id=1').fetchone()[0])
    assert crop_settings['method']=='grid' and crop_settings['encoder']['checkpoint_files_sha256']==config['checkpoint_files_sha256']
    assert crop_settings['encoder']['dimension']==config['dimension']
    crop_parents=dict(crops.execute('SELECT image_id,sha256 FROM parents'))
    completed=0
    for cache_source,part in [(DRIVE/PILOT_CACHE,[r for r in sample if r.id not in set(lock['query_ids'])]),(DRIVE/'remaining-274'/CACHE_NAME,[r for r in sample if r.id in set(lock['query_ids'])])]:
        if not part:continue
        local=scratch/cache_source.name
        copy_atomic(cache_source,local)
        with closing(EmbeddingCache(local,config)) as images:
            records=images.image_records()
            for row in part:
                item=prepare_query(row,images)
                _,ids,q_scores,_,_,_,pools=item
                pool=pools['combined']
                for i in pool:
                    assert crop_parents.get(ids[i])==records[ids[i]][1]
                actual=score(item,crops)
                for suffix in ('whole','grid'):
                    assert actual['methods']['combined_'+suffix]['top10']==results[row.id]['methods']['baseline_'+suffix]['top10'],f'Baseline mismatch q{row.id} {suffix}'
                target=results[row.id]
                entry=entries[str(row.id)]
                assert entry['question']==row.question
                target['source']=entry['source']
                target['model_rewrite']=entry
                if entry['source']=='model':
                    terms=[entry['rewrite']['caption']]
                    vecs=np.stack([text_vector(t) for t in terms])
                    matrix=images.gallery_vectors([{'image_id':p} for p in ids])
                    whole=(matrix@vecs.T).mean(axis=1)
                    q_rank=percentiles(q_scores[pool]);whole_rank=percentiles(whole[pool])
                    local_scores=[np.mean([region_matches(crops,ids[i],'',v)[0] for v in vecs]) for i in pool]
                    scores={'whole':0.5*q_rank+0.5*whole_rank,'grid':0.5*q_rank+0.5*((1-REGION_WEIGHT)*whole_rank+REGION_WEIGHT*percentiles(local_scores))}
                    for suffix,values in scores.items():
                        top=pool[np.argsort(-values,kind='stable')][:10]
                        topids=[ids[i] for i in top]
                        target['methods']['gate_'+suffix]={'top10':topids,'metrics':retrieval_metrics([row.labels[p] for p in topids],sum(row.labels.values()),(10,)),'candidate_clue_coverage_at_30':target['methods']['baseline_'+suffix]['candidate_clue_coverage_at_30']}
                if row.id in dev_ids:
                    for suffix in ('whole','grid'):
                        assert target['methods']['gate_'+suffix]['top10']==dev_reference[row.id]['methods']['qwen_single_fixed_'+suffix]['top10'],f'Existing dev gate changed q{row.id}'
                completed+=1
                checkpoint('running')
                print(f'Gate scored {completed}/{len(sample)} q{row.id}; exact baseline verified',flush=True)
    crops.close()
for target in results.values():
    if target['source']!='model':
        for suffix in ('whole','grid'):
            assert target['methods']['gate_'+suffix]['top10']==target['methods']['baseline_'+suffix]['top10']
summaries=checkpoint('complete')
assert abs(summaries['development_30']['metrics_at_10']['gate_grid']['recall']-0.2246416173361902)<1e-10
for name,s in summaries.items():
    print('\n'+name,flush=True)
    for method,m in s['metrics_at_10'].items():print(f'{method:20} R@10 {m["recall"]:.4%} Hit@10 {m["hit"]:.4%}',flush=True)
    print(json.dumps(s['paired_changes']),flush=True)
print('FULL_GATE_REPORT '+str(report),flush=True)
