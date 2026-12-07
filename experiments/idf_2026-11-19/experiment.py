"""Frozen IDF/expanded-lexicon ablation on original rule combined candidate pools."""
import argparse
from contextlib import closing
from functools import cache
from hashlib import sha256
from itertools import chain
import json
from math import log
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
CLOUD = Path('/content/drive/MyDrive/Visual-RAG-Pilot').is_dir()
ROOT = Path('/content/visual-rag-hulirag') if CLOUD else HERE.parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from colab_benchmark import PILOT_CACHE
from colab_remaining import CACHE_NAME, MISSING_ENTRY, copy_atomic
from embeddings import EmbeddingCache, encoder_config
from hulirag import PART, VIEW, ANNOTATION_NOTE, evidence_phrases, percentiles
from hulirag_regions import region_matches
from prepare import selected_annotations, write_json
from retrieve import CHECKPOINTS, ClipEncoder, rank, retrieval_metrics

# A general anatomy extension, frozen before this experiment's retrieval results.
# The existing viewpoint attachment, deduplication and four-phrase cap are retained.
EXTENSION = r'\b(?:undertail coverts?|throat plumage|pupils?|irises|iris|throats?|chins?|cheeks?|crowns?|crests?|napes?|foreheads?|necks?|breasts?|chests?|rumps?|toes?|foot|tongues?|nostrils?|snouts?|muzzles?|teeth|tooth|ears?|horns?|antlers?|hooves|hoof|tarsus|tarsi|petioles?|leaflets?|stipules?|bracts?|receptacles?|ovaries|ovary|styles?|tendrils?|rhizomes?|tubers?|cotyledons?)\b'
WIDE = re.compile(EXTENSION + '|' + PART.pattern, re.I)
ALIASES = dict(zip(
    'feet teeth leaves antennae larvae pupae tarsi hooves irises ovaries pupils heads eyes toes tongues throats flowers fruits seeds wings petals scales legs ears horns antlers petioles leaflets stipules bracts styles tendrils rhizomes tubers cotyledons cheeks crowns crests napes'.split(),
    'foot tooth leaf antenna larva pupa tarsus hoof iris ovary pupil head eye toe tongue throat flower fruit seed wing petal scale leg ear horn antler petiole leaflet stipule bract style tendril rhizome tuber cotyledon cheek crown crest nape'.split(), strict=True))


def canonical(text):
    return ' '.join(ALIASES.get(t, t) for t in re.findall(r'[a-z]+', text.lower()))


def expanded_phrases(question):
    clean = ANNOTATION_NOTE.sub('', question).lower()
    parts, views = list(WIDE.finditer(clean)), list(VIEW.finditer(clean))
    attached = [[] for _ in parts]
    for v in views:
        if parts:
            i = min(range(len(parts)), key=lambda i: max(0, v.start()-parts[i].end(), parts[i].start()-v.end()))
            attached[i].append(v.group())
    result = []
    for p, group in zip(parts, attached):
        terms = list(dict.fromkeys(group))
        if all(not re.search(r'\b'+re.escape(p.group())+r'\b', v) for v in terms):
            terms.append(p.group())
        phrase = ' '.join(terms)
        if phrase not in result:
            result.append(phrase)
    return result[:4] or [question]


def make_plans(rows, dev_ids, gate):
    # Training/reference documents are questions only, no relevance labels.
    documents = [' '+canonical(ANNOTATION_NOTE.sub('', r.question))+' ' for r in rows if r.id in dev_ids]
    assert len(documents) == 30
    plans = {}
    for row in rows:
        old, wide = evidence_phrases(row.question), expanded_phrases(row.question)
        generated = gate[row.id].get('model_rewrite', {})
        caption = generated.get('rewrite', {}).get('caption') if gate[row.id]['source'] == 'model' else None
        variants = {'rules': old, 'wide': wide,
                    'gate': [caption] if old == [row.question] and caption else old,
                    'wide_gate': [caption] if wide == [row.question] and caption else wide}
        methods = {}
        for name, phrases in variants.items():
            dfs = [sum(' '+canonical(p)+' ' in d for d in documents) for p in phrases]
            values = np.array([log(31/(df+1))+1 for df in dfs])
            for weighted in (False, True):
                weights = values / values.sum() if weighted else np.full(len(phrases), 1/len(phrases))
                methods[name+('_idf' if weighted else '_equal')] = {'phrases': phrases, 'reference_df': dfs, 'weights': weights.tolist()}
        plans[str(row.id)] = {'question': row.question, 'methods': methods}
    return plans


def summarize(rows, dev_ids):
    out = {}
    for split, part in [('development_30', [r for r in rows if r['id'] in dev_ids]),
                        ('pilot_heldout_70' if len(rows)==100 else 'heldout_344', [r for r in rows if r['id'] not in dev_ids]),
                        ('pilot_100' if len(rows)==100 else 'full_374', rows)]:
        if not part:
            continue
        draws = np.random.default_rng(2026).integers(len(part), size=(10000, len(part)))
        methods = {}
        for name in part[0]['methods']:
            control = 'gate_equal_'+name.rsplit('_', 1)[1] if name.startswith(('gate_', 'wide_gate_')) else 'rules_equal_'+name.rsplit('_', 1)[1]
            detail = {'control': control}
            for metric in ('recall', 'hit', 'hit_count', 'ndcg'):
                values = np.array([r['methods'][name]['metrics']['10'][metric] for r in part])
                base = np.array([r['methods'][control]['metrics']['10'][metric] for r in part])
                d = values-base
                detail[metric] = {'mean': float(values.mean()), 'delta': float(d.mean()),
                                  'ci95': np.quantile(d[draws].mean(axis=1), [.025,.975]).tolist(),
                                  'wins': int((d>1e-12).sum()), 'losses': int((d < -1e-12).sum())}
            methods[name] = detail
        out[split] = {'query_count': len(part), 'methods': methods}
    return out


def main():
    import faiss
    faiss.omp_set_num_threads(1)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--freeze', action='store_true')
    args = ap.parse_args()
    if CLOUD:
        drive = Path('/content/drive/MyDrive/Visual-RAG-Pilot')
        out = drive/'hulirag/idf_2026-11-19'
        annotations = ROOT/'v2_anno.jsonl'
        gatepath = drive/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json'
    else:
        out = HERE
        annotations = ROOT/'data/v2_anno.jsonl'
        gatepath = ROOT/'experiments/caption_style/full_gate_2026-11-18/caption-gate-full-a9191a4ab012.json'
    out.mkdir(parents=True, exist_ok=True)
    gate_report = json.loads(gatepath.read_text(encoding='utf-8'))
    gate = {r['id']: r for r in gate_report['queries']}
    rows, digest = selected_annotations(SimpleNamespace(annotations=annotations, query_id=None), MISSING_ENTRY)
    assert digest == gate_report['settings']['annotation_sha256']
    dev_ids = set(gate_report['settings']['dev_ids'])
    plan = make_plans(rows, dev_ids, gate)
    policy = {'experiment':'idf-lexicon-factorial-v1', 'annotation_sha256':digest,
              'reference_ids':sorted(dev_ids), 'idf':'log((30+1)/(reference_question_df+1))+1; canonical contiguous phrase occurrence; TF=1; weights sum to one',
              'extension_regex':EXTENSION, 'aliases':ALIASES, 'max_phrases':4,
              'candidate_policy':'fixed ORIGINAL RULE combined 30, restored to original-question order, for every method',
              'fusion':'whole: .5*P(q)+.5*P(w); grid: .5*P(q)+.5*((1-.5)*P(w)+.5*P(l))',
              'primary_comparisons':['gate_idf vs gate_equal', 'wide_gate_idf vs gate_equal'],
              'controls':'rules_equal, rules_idf, wide_equal, wide_idf, gate_equal, wide_gate_equal',
              'statistics':'paired query bootstrap,10000 draws,seed2026; development/holdout split; exploratory, no multiple-test correction',
              'provenance':'Vocabulary and IDF reference frozen before new retrieval evaluation; no new Qwen generations or image encoding',
              'worker_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
    frozen = {'protocol':policy,'plans':plan}
    frozen_path = out/'frozen_protocol_and_plans.json'
    if frozen_path.exists():
        assert json.loads(frozen_path.read_text(encoding='utf-8')) == frozen, 'Frozen inputs changed'
    else:
        write_json(frozen_path, frozen)
    if args.freeze:
        print('FROZEN 374 query plans; 30 reference questions; no retrieval scored',flush=True)
        return
    if CLOUD:
        from huggingface_hub import snapshot_download
        model_dir = Path(snapshot_download(repo_id=CHECKPOINTS['clip'][0], revision=CHECKPOINTS['clip'][1], allow_patterns=list(gate_report['settings']['clip_encoder']['checkpoint_files_sha256'])))
    else:
        model_dir = ROOT/'data/clip-vit-large-patch14-336'
    config = encoder_config(SimpleNamespace(model_dir=model_dir,device='cuda' if CLOUD else 'cpu',openvino_precision='f32',batch_size=32 if CLOUD else 1,threads=4))
    assert config['checkpoint_files_sha256'] == gate_report['settings']['clip_encoder']['checkpoint_files_sha256']
    vectors = {}
    if not CLOUD:
        old = np.load(ROOT/'experiments/caption_style/text_vectors.npz',allow_pickle=False)
        texts = old['texts'].tolist()
        assert str(old['key']) == sha256(json.dumps({'texts':texts,'encoder':config},sort_keys=True).encode()).hexdigest()
        vectors.update(zip(texts,old['vectors']))
        questions = np.load(ROOT/'data/clip-pilot-query-embeddings.npz',allow_pickle=False)
        meta = json.loads(str(questions['metadata']))
        assert meta['encoder']['checkpoint_files_sha256'] == config['checkpoint_files_sha256'] and meta['annotation_sha256'] == digest
        vectors.update(zip(questions['questions'].tolist(),questions['embeddings']))
        pilot_ids = set(json.loads((ROOT/'runs/colab-pilot-lock.json').read_text())['query_ids'])
        samples = [(ROOT/'data/clip-pilot-colab.sqlite3', [r for r in rows if r.id in pilot_ids])]
    else:
        pilot_ids = set(range(1,375))-set(json.loads((ROOT/'remaining-lock.json').read_text())['query_ids'])
        samples = [(drive/PILOT_CACHE,[r for r in rows if r.id in pilot_ids]),(drive/'remaining-274'/CACHE_NAME,[r for r in rows if r.id not in pilot_ids])]
    selected = [r for _, part in samples for r in part]
    needed = list(dict.fromkeys([r.question for r in selected]+[t for r in selected for m in plan[str(r.id)]['methods'].values() for t in m['phrases']]))
    vecpath = out/'text_vectors.npz'
    if vecpath.exists():
        z = np.load(vecpath,allow_pickle=False)
        assert str(z['checkpoint_sha256']) == sha256(json.dumps(config['checkpoint_files_sha256'],sort_keys=True).encode()).hexdigest()
        vectors.update(zip(z['texts'].tolist(),z['vectors']))
    pending = [t for t in needed if t not in vectors]
    print(f'Encoding {len(pending)} texts; no images or generations',flush=True)
    if pending:
        encoder = ClipEncoder(model_dir,config['device'],4,compile_vision=False)
        for i,t in enumerate(pending,1):
            assert len(encoder.tokenizer(t).input_ids)<=77, t
            vectors[t] = encoder.question(t)[0]
            if i%20==0: print('Text encoded',i,'/',len(pending),flush=True)
        del encoder
    np.savez_compressed(vecpath,texts=np.asarray(needed),vectors=np.stack([vectors[t] for t in needed]),checkpoint_sha256=sha256(json.dumps(config['checkpoint_files_sha256'],sort_keys=True).encode()).hexdigest())
    results=[]
    with TemporaryDirectory(dir='/content' if CLOUD else None) as temp:
        temp=Path(temp)
        crops=None
        if CLOUD:
            copy_atomic(drive/'hulirag/regions-grid-c8c23439481d.sqlite3',temp/'regions.sqlite3')
            crops=sqlite3.connect((temp/'regions.sqlite3').as_uri()+'?mode=ro',uri=True)
            crop_settings=json.loads(crops.execute('SELECT config FROM settings WHERE id=1').fetchone()[0])
            assert crop_settings['encoder']['checkpoint_files_sha256']==config['checkpoint_files_sha256']
        for source,part in samples:
            local=source
            if CLOUD:
                local=temp/source.name;copy_atomic(source,local)
            with closing(EmbeddingCache(local,config)) as images:
                for row in part:
                    ids=sorted(row.labels)
                    matrix=images.gallery_vectors([{'image_id':x} for x in ids])
                    original=rank(vectors[row.question][None,:],matrix)
                    order=np.asarray([i for i,_ in original])
                    qs=np.empty(len(ids));qs[order]=[s for _,s in original]
                    rules=evidence_phrases(row.question)
                    whole=(matrix@np.stack([vectors[t] for t in rules]).T).mean(axis=1)
                    alternate=list(dict.fromkeys(chain.from_iterable(zip(order,np.argsort(-whole,kind='stable')))))[:30]
                    pool=order[np.isin(order,alternate)]
                    qr=percentiles(qs[pool])
                    methods={}
                    local_scores={}
                    if crops:
                        for t in dict.fromkeys(t for m in plan[str(row.id)]['methods'].values() for t in m['phrases']):
                            local_scores[t]=[region_matches(crops,ids[i],'',vectors[t])[0] for i in pool]
                    for name,m in plan[str(row.id)]['methods'].items():
                        phrases=m['phrases'];ws=np.asarray(m['weights'])
                        sims=matrix@np.stack([vectors[t] for t in phrases]).T
                        uniform=bool(np.all(ws==ws[0]))
                        whole=sims.mean(axis=1) if uniform else np.average(sims,axis=1,weights=ws)
                        wr=percentiles(whole[pool])
                        variants={'whole':.5*qr+.5*wr}
                        if crops:
                            ls=np.asarray([local_scores[t] for t in phrases]).T
                            # Preserve original reduction ordering for equal-weight controls.
                            ls=np.array([np.mean(x) for x in ls]) if uniform else np.average(ls,axis=1,weights=ws)
                            variants['grid']=.5*qr+.5*((1-.5)*wr+.5*percentiles(ls))
                        for suffix,values in variants.items():
                            head=[ids[i] for i in pool[np.argsort(-values,kind='stable')]]
                            methods[name+'_'+suffix]={'top10':head[:10],'pool_order':head,
                                'metrics':retrieval_metrics([row.labels[x] for x in head],sum(row.labels.values()),(10,))}
                    checks={}
                    for ours,saved in [('rules_equal','baseline'),('gate_equal','gate')]:
                        for suffix in ('whole','grid') if crops else ('whole',):
                            name=ours+'_'+suffix
                            checks[name]=methods[name]['top10']==gate[row.id]['methods'][saved+'_'+suffix]['top10']
                    results.append({'id':row.id,'methods':methods,'reference_checks':checks})
                    if len(results)%20==0: print('Scored',len(results),'/',len(selected),flush=True)
        if crops:crops.close()
    results.sort(key=lambda r:r['id'])
    report={'status':'complete','scope':'full_374_whole_and_grid' if CLOUD else 'pilot_100_whole_only',
            'protocol':policy,'reference_mismatches':[{'id':r['id'],'checks':r['reference_checks']} for r in results if not all(r['reference_checks'].values())],
            'summary':summarize(results,dev_ids),'queries':results}
    filename='colab_results.json' if CLOUD else 'local_whole_results.json'
    write_json(out/filename,report)
    for split,s in report['summary'].items():
        print(split,flush=True)
        for name,m in s['methods'].items():print(name, f'R@10={m["recall"]["mean"]:.4%} Hit@10={m["hit"]["mean"]:.4%}',flush=True)
    print('REFERENCE_MISMATCHES',len(report['reference_mismatches']),flush=True)
    print('SAVED',out/filename,flush=True)


if __name__=='__main__':main()
