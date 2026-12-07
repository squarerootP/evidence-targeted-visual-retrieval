"""Reconstruct combined-pipeline rankings, metrics, controls and paired intervals."""
import json,hashlib,math,shutil,sys,zipfile,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
OUT=HERE/'cloud_results';OUT.mkdir(exist_ok=True)
# Release adaptation: inputs are already included in cloud_results/.
r=json.loads((OUT/'results.json').read_text());p=r['protocol'];qs=r['queries'];configs=p['configurations']
assert r['status']=='complete' and p==json.loads((OUT/'protocol.json').read_text()) and qs==json.loads((OUT/'per_query_checkpoint.json').read_text())
assert [q['id'] for q in qs]==list(range(1,375))
assert hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()==p['worker_sha256']==hashlib.sha256((OUT/'worker.py').read_bytes()).hexdigest()
anno=ROOT/'data/v2_anno.jsonl';assert hashlib.sha256(anno.read_bytes()).hexdigest()==p['annotation_sha256']
raw={i:json.loads(s) for i,s in enumerate(anno.read_text(encoding='utf-8').splitlines(),1)}
previous=json.loads((ROOT/'experiments/cached_crop_pooling_2026-11-27/cloud_results/results.json').read_text());old={q['id']:q for q in previous['queries']}
candidate=json.loads((ROOT/'experiments/candidate_rebuild_2026-11-27/cloud_results/results.json').read_text());rebuilt={q['id']:q for q in candidate['queries']}
z=np.load(OUT/'combination_cosines.npz',allow_pickle=False)
def pc(v):
 v=np.asarray(v);s=np.sort(v)
 if len(s)==1 or s[0]==s[-1]:return np.full(len(s),.5)
 return (np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right')-1)/2/(len(s)-1)
checks=0
for q in qs:
 for c in configs:
  pre=f"q{q['id']}_{c['pool']}_";ids=z[pre+'ids'].tolist();y=z[pre+'labels'];total=int(z[pre+'total'])
  assert len(ids)==len(set(ids))==30 and y.tolist()==[raw[q['id']]['images'][i] for i in ids] and total==sum(raw[q['id']]['images'].values())
  w=z[pre+c['plan']+'_whole'];qr=pc(z[pre+'question_scores']);wr=pc(w)
  if c['aggregation']=='whole':scores=.5*qr+.5*wr
  else:
   offsets=z[pre+c['plan']+'_offsets'];cosines=z[pre+c['plan']+'_cosines'];local=[]
   for a,b in zip(offsets[:-1],offsets[1:]):
    v=np.sort(cosines[a:b],axis=0)
    v=v[-1] if c['aggregation']=='max' else v[-min(2,len(v)):].sum(axis=0)/min(2,len(v))
    local.append(sum(float(x) for x in v)/len(v))
   scores=.5*qr+.5*((1-.5)*wr+.5*pc(local))
  top=np.argsort(-scores,kind='stable')[:10];m=q['methods'][c['name']]
  assert top.tolist()==m['top10_indices'],(q['id'],c['name'])
  count=int(y[top].sum());expected={'recall':count/total,'hit':int(count>0),'hit_count':count,
   'ndcg':sum(int(y[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
  for key,v in expected.items():assert abs(v-m['metrics'][key])<1e-12
  if c['pool']=='original':assert top.tolist()==old[q['id']]['methods'][c['plan']+'_'+c['aggregation']+'_b50']['top10_indices']
  if c['name']=='expanded_wide_gate_equal_whole':assert [ids[i] for i in top]==rebuilt[q['id']]['methods']['rebuilt_wide_gate']['top10']
  checks+=1
gate=json.loads((ROOT/'experiments/caption_style/full_gate_2026-11-18/caption-gate-full-a9191a4ab012.json').read_text(encoding='utf-8'));dev=set(gate['settings']['dev_ids'])
parts={'full374':qs,'development30':[q for q in qs if q['id'] in dev],'remaining344':[q for q in qs if q['id'] not in dev]}
def values(part,name,key):return np.array([q['methods'][name]['metrics'][key] for q in part])
bootstrap=0
for split,part in parts.items():
 for name,metrics in r['summary'][split]['methods'].items():
  for key,v in metrics.items():assert abs(values(part,name,key).mean()-v)<1e-12
 draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)))
 for pair,metrics in r['comparisons'][split].items():
  a,b=pair.split('_vs_')
  for key,m in metrics.items():
   d=values(part,a,key)-values(part,b,key);samples=d[draws].mean(axis=1)
   assert abs(d.mean()-m['delta'])<1e-12 and np.allclose(np.quantile(samples,[.025,.975]),m['ci95'],atol=1e-12)
   if 'ci_primary_bonferroni' in m:assert np.allclose(np.quantile(samples,[.0125,.9875]),m['ci_primary_bonferroni'],atol=1e-12)
   bootstrap+=1
audit={'status':'passed','queries':374,'configurations':len(configs),'ranking_and_metric_records':checks,'reference_top10_lists':1870,'paired_bootstrap_records':bootstrap,'worker_sha256':p['worker_sha256']}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
full=r['summary']['full374']['methods'];CONTROL='original_gate_equal_max'
lines=['# Expanded candidates with five-crop reranking — 27 November 2026','',
 f'Bounded encoding: {r["coverage_audit"]["missing_images"]} new images, at most {r["coverage_audit"]["maximum_new_crop_embeddings"]} five-crop embeddings. All other features reused. Ten configurations evaluated on all 374 questions.','',
 '| Configuration | Recall@10 | Hit@10 | Change from frozen main crop pipeline (pp) |','|---|---:|---:|---:|']
for c in configs:
 name=c['name'];m=full[name];lines.append(f"| {name} | {100*m['recall']:.4f}% | {100*m['hit']:.4f}% | {100*(m['recall']-full[CONTROL]['recall']):+.3f} |")
lines+=['','## Primary combined comparisons','']
for name in ['expanded_wide_gate_equal_max','expanded_wide_gate_equal_top2_mean']:
 effect=r['comparisons']['full374'][name+'_vs_'+CONTROL]['recall'];ci=effect['ci_primary_bonferroni']
 lines.append(f"- {name}: {100*effect['delta']:+.4f} pp; adjusted paired interval [{100*ci[0]:+.4f}, {100*ci[1]:+.4f}] pp.")
lines+=['','The combination was motivated by previous full-set experiments, so even prespecified comparisons within this run remain exploratory. All settings, cosine arrays, rankings and scores are archived. Primary intervals adjust for two comparisons within this run; they do not account for the entire historical sequence of experiments.','',
 f'Validation passed {checks:,} ranking/metric records, 1,870 historical reference lists, and {bootstrap} bootstrap metric records. The original crop database was opened read-only; additional embeddings are saved separately to Drive.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(audit));print('\n'.join(lines))
