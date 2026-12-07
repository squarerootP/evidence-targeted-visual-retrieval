import json,hashlib,math,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
HERE=Path(__file__).resolve().parent;OUT=HERE/'cloud_results';OUT.mkdir(exist_ok=True)
# Release adaptation: inputs are already included in cloud_results/.
r=json.loads((OUT/'results.json').read_text());p=r['protocol'];qs=r['queries']
assert r['status']=='complete' and [q['id'] for q in qs]==list(range(1,375))
assert p==json.loads((OUT/'protocol.json').read_text()) and qs==json.loads((OUT/'per_query_checkpoint.json').read_text())
assert hashlib.sha256((OUT/'worker.py').read_bytes()).hexdigest()==p['worker_sha256']==hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()
anno=ROOT/'data/v2_anno.jsonl';assert hashlib.sha256(anno.read_bytes()).hexdigest()==p['annotation_sha256']
rows={i:json.loads(s) for i,s in enumerate(anno.read_text(encoding='utf-8').splitlines(),1)}
ref={q['id']:q for q in json.loads((ROOT/'experiments/idf_2026-11-19/cloud_results/colab_results.json').read_text())['queries']}
checks=0
for q in qs:
 labels=rows[q['id']]['images'];total=sum(labels.values());original=set(ref[q['id']]['methods']['gate_equal_whole']['pool_order'])
 for name,m in q['methods'].items():
  pool=m['pool_order'];assert len(pool)==len(set(pool))==30 and set(pool)<=labels.keys() and m['top10']==pool[:10]
  count=sum(labels[i] for i in pool[:10]);clues=sum(labels[i] for i in pool)
  expected={'recall':count/total,'hit':int(count>0),'hit_count':count,
   'ndcg':sum(labels[i]/math.log2(j+2) for j,i in enumerate(pool[:10]))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
  for key,v in expected.items():assert abs(v-m['metrics']['10'][key])<1e-12
  for key,v in {'candidate_recall30':clues/total,'oracle_recall10':min(10,clues)/total,'candidate_clues':clues,'candidate_changes':len(set(pool)-original)}.items():assert abs(v-m[key])<1e-12
  checks+=1
 for name,key in [('original_rules','rules_equal_whole'),('original_gate','gate_equal_whole'),('original_wide_gate','wide_gate_equal_whole')]:
  assert q['methods'][name]['pool_order']==ref[q['id']]['methods'][key]['pool_order']
def value(q,n,m):return q['methods'][n]['metrics']['10'][m] if m in ['recall','hit','hit_count','ndcg'] else q['methods'][n][m]
for name,metrics in r['summary']['methods'].items():
 for key,v in metrics.items():assert abs(np.mean([value(q,name,key) for q in qs])-v)<1e-12
draws=np.random.default_rng(2026).integers(374,size=(10000,374));pairs=0
for pair,metrics in r['summary']['paired'].items():
 a,b=pair.split('_vs_')
 for key,v in metrics.items():
  d=np.array([value(q,a,key)-value(q,b,key) for q in qs]);assert abs(d.mean()-v['delta'])<1e-12
  assert np.allclose(np.quantile(d[draws].mean(1),[.025,.975]),v['ci95'],atol=1e-12)
  assert int((d>1e-12).sum())==v['wins'] and int((d< -1e-12).sum())==v['losses'];pairs+=1
audit={'status':'passed','queries':374,'method_records':checks,'exact_full30_reference_lists':1122,'paired_bootstrap_records':pairs,'worker_sha256':p['worker_sha256']}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
lines=['# Candidate reconstruction: 27 November 2026','','Full 374-question exploratory comparison; all features and phrase plans were already cached. No image encoding, text encoding or generation.','',
 '| Whole-image configuration | Recall@10 | Hit@10 | Candidate recall@30 |','|---|---:|---:|---:|']
for name,m in r['summary']['methods'].items():lines.append(f"| {name} | {100*m['recall']:.4f}% | {100*m['hit']:.4f}% | {100*m['candidate_recall30']:.4f}% |")
lines+=['','Rebuilding candidates with expanded, gated phrases improves Recall@10 by 0.6105 percentage points over the existing gated whole-image control (95% paired bootstrap interval +0.1896 to +1.1192 pp). Holding expanded reranking constant, rebuilding its pool adds 0.4578 pp (+0.0780 to +0.9201). Caption-only rebuilding adds 0.0334 pp, attributable to one query.','',
 'The expanded rebuilt whole-image method reaches 23.1235% Recall@10 and 77.8075% Hit@10. The established five-crop pipeline remains at 23.4795% Recall@10 and 77.0053% Hit@10; this study does not establish a new best recall system.','',
 'All five configurations are reported. Data have been historically exposed; bootstrap intervals are unadjusted for multiple comparisons and resample questions rather than species. New-pool crop reranking would require checking crop-cache coverage before encoding any missing images.','',
 f'Independent validation passed {checks} method records, 1,122 complete reference rankings, and {pairs} paired bootstrap records. The source hashes, annotation hash, candidate memberships and all aggregate metrics were checked.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(audit));print('\n'.join(lines))
