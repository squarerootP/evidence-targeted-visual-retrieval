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
ref={q['id']:q for q in json.loads((ROOT/'experiments/idf_2026-11-19/cloud_results/colab_results.json').read_text())['queries']}
z=np.load(OUT/'crop_cosines.npz',allow_pickle=False)
def pc(v):
 v=np.asarray(v);s=np.sort(v)
 if len(s)==1 or s[0]==s[-1]:return np.full(len(s),.5)
 return (np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right')-1)/2/(len(s)-1)
checks=0
for q in qs:
 prefix=f"q{q['id']}_";ids=z[prefix+'ids'].tolist();labels=z[prefix+'labels'];total=int(z[prefix+'total']);original=z[prefix+'question_scores']
 assert len(set(ids))==len(ids)==30 and set(ids)==set(ref[q['id']]['methods']['gate_equal_grid']['pool_order'])
 assert labels.tolist()==[raw[q['id']]['images'][i] for i in ids] and total==sum(raw[q['id']]['images'].values())
 for c in configs:
  offsets=z[prefix+c['plan']+'_offsets'];sims=z[prefix+c['plan']+'_cosines'];local=[]
  for a,b in zip(offsets[:-1],offsets[1:]):
   crop=sims[a:b]
   if c['pooling']=='max':v=np.sort(crop,axis=0)[-1]
   elif c['pooling']=='mean':v=crop.sum(axis=0)/len(crop)
   elif c['pooling']=='top2_mean':v=np.sort(crop,axis=0)[-min(2,len(crop)):].sum(axis=0)/min(2,len(crop))
   else:v=np.median(crop,axis=0)
   local.append(sum(float(s) for s in v)/len(v))
  beta=c['beta'];fused=.5*pc(original)+.5*((1-beta)*pc(z[prefix+c['plan']+'_whole'])+beta*pc(local))
  top=np.argsort(-fused,kind='stable')[:10];m=q['methods'][c['name']]
  assert top.tolist()==m['top10_indices'],(q['id'],c['name'])
  count=int(labels[top].sum());expected={'recall':count/total,'hit':int(count>0),'hit_count':count,
   'ndcg':sum(int(labels[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
  for key,v in expected.items():assert abs(v-m['metrics'][key])<1e-12
  checks+=1
 for name,key in [('gate_equal_max_b50','gate_equal_grid'),('wide_gate_equal_max_b50','wide_gate_equal_grid'),('gate_equal_whole','gate_equal_whole'),('wide_gate_equal_whole','wide_gate_equal_whole')]:
  assert [ids[i] for i in q['methods'][name]['top10_indices']]==ref[q['id']]['methods'][key]['top10']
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
audit={'status':'passed','queries':374,'configurations':len(configs),'ranking_and_metric_records':checks,'exact_reference_top10_lists':1496,'paired_bootstrap_records':bootstrap,'worker_sha256':p['worker_sha256']}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
with (HERE/'configuration_summary.csv').open('w',newline='',encoding='utf-8') as f:
 w=csv.DictWriter(f,fieldnames=['split','name','plan','pooling','beta','recall','hit','ndcg']);w.writeheader()
 for split,s in r['summary'].items():
  for c in configs:w.writerow({'split':split,**c,**{k:s['methods'][c['name']][k] for k in ['recall','hit','ndcg']}})
full=r['summary']['full374']['methods'];best=max(full,key=lambda n:(full[n]['recall'],full[n]['ndcg']));selected=r['development_selected']
lines=['# Robust pooling of existing crops — 27 November 2026','',f'{len(configs)} configurations; all 374 questions; original-rule 30-image candidate pools, existing five-crop embeddings. No model encoding or generation.','',
 '| Gate phrase plan, beta=0.5 | Recall@10 | Hit@10 | Recall delta vs maximum (pp) | Adjusted primary interval (pp) |','|---|---:|---:|---:|---|']
for pooling in ['max','top2_mean','mean','median']:
 name=f'gate_equal_{pooling}_b50';m=full[name];effect=r['comparisons']['full374'][name+'_vs_gate_equal_max_b50']['recall']
 ci=effect.get('ci_primary_bonferroni');citext=', '.join(f'{100*v:+.3f}' for v in ci) if ci else 'not a primary comparison'
 lines.append(f"| {pooling} | {100*m['recall']:.4f}% | {100*m['hit']:.4f}% | {100*effect['delta']:+.3f} | {citext} |")
lines+=['',f'Full-set search maximum: `{best}`, Recall@10 {100*full[best]["recall"]:.4f}%. This is an exploratory maximum over 26 configurations.',
 '',f'Original-development selection chooses `{selected}`. On the remaining344 it gives {100*r["summary"]["remaining344"]["methods"][selected]["recall"]:.4f}% Recall@10, versus {100*r["summary"]["remaining344"]["methods"]["gate_equal_max_b50"]["recall"]:.4f}% for the frozen main crop control.',
 '',f'Independent checks passed {checks:,} reconstructed rankings and metrics, 1,496 exact historical top-ten lists, and {bootstrap} paired bootstrap records. All configurations are in configuration_summary.csv. The data have historical exposure; species dependence and the exploratory search limit generalization claims.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(audit));print('\n'.join(lines))
