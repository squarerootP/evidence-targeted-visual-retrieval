"""Independently reconstruct every ranking from exported score arrays and raw labels."""
import hashlib,json,math,shutil,sys,zipfile,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
OUT=HERE/'cloud_results';OUT.mkdir(exist_ok=True)
# Release adaptation: inputs are already included in cloud_results/.
r=json.loads((OUT/'results.json').read_text());p=r['protocol'];qs=r['queries'];configs=p['configurations']
assert r['status']=='complete' and p==json.loads((OUT/'protocol.json').read_text())
assert qs==json.loads((OUT/'per_query_checkpoint.json').read_text()) and [q['id'] for q in qs]==list(range(1,375))
assert hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()==p['worker_sha256']==hashlib.sha256((OUT/'worker.py').read_bytes()).hexdigest()
anno=ROOT/'data/v2_anno.jsonl';assert hashlib.sha256(anno.read_bytes()).hexdigest()==p['annotation_sha256']
raw={i:json.loads(s) for i,s in enumerate(anno.read_text(encoding='utf-8').splitlines(),1)}
prior={q['id']:q for q in json.loads((ROOT/'experiments/candidate_rebuild_2026-11-27/cloud_results/results.json').read_text())['queries']}
z=np.load(OUT/'gallery_scores.npz',allow_pickle=False)
def percentile(v):
 v=np.asarray(v);s=np.sort(v)
 if len(v)==1 or s[0]==s[-1]:return np.full(len(v),.5)
 return (np.searchsorted(s,v,side='left')+np.searchsorted(s,v,side='right')-1)/2/(len(v)-1)
def rr(v):return 1/(61+(len(v)-1)*(1-percentile(v)))
checks=0
for q in qs:
 prefix=f"q{q['id']}_";ids=z[prefix+'ids'].tolist();y=z[prefix+'labels'];original=z[prefix+'question_order'];a=z[prefix+'question_scores']
 assert y.tolist()==[raw[q['id']]['images'][i] for i in ids]
 assert len(original)==len(set(original.tolist()))==len(ids) and np.all(np.diff(a[original])<=0)
 total=int(y.sum())
 for c in configs:
  sims=z[prefix+c['plan']]
  if c['aggregation']=='mean':b=sims.sum(axis=1)/sims.shape[1]
  elif c['aggregation']=='max':b=np.max(sims,axis=1)
  else:b=np.min(sims,axis=1)
  if c['budget']=='all':pool=original.copy()
  else:
   ev=np.argsort(-b,kind='stable');chosen=[];seen=set()
   for x,w in zip(original,ev):
    for j in [x,w]:
     if int(j) not in seen:chosen.append(int(j));seen.add(int(j))
   seen=set(chosen[:c['budget']]);pool=np.array([j for j in original if int(j) in seen])
  if c['fusion']=='percentile':scores=c['alpha']*percentile(a[pool])+(1-c['alpha'])*percentile(b[pool])
  elif c['fusion']=='rrf_mean':scores=.5*rr(a[pool])+.5*rr(b[pool])
  else:scores=.5*rr(a[pool])+.5*np.mean(np.stack([rr(sims[pool,j]) for j in range(sims.shape[1])]),axis=0)
  top=pool[np.argsort(-scores,kind='stable')][:10];m=q['methods'][c['name']]
  assert top.tolist()==m['top10_indices'],(q['id'],c['name'])
  count=int(y[top].sum());clues=int(y[pool].sum())
  expected={'recall':count/total,'hit':int(count>0),'hit_count':count,
   'ndcg':sum(int(y[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total))),
   'candidate_recall':clues/total,'oracle_recall10':min(10,clues)/total,'pool_size':len(pool)}
  for k,v in expected.items():assert abs(v-m['metrics'][k])<1e-12
  checks+=1
 for name,key in [('gate_equal_mean_n30_q50','rebuilt_gate'),('wide_gate_equal_mean_n30_q50','rebuilt_wide_gate')]:
  assert [ids[i] for i in q['methods'][name]['top10_indices']]==prior[q['id']]['methods'][key]['top10']
dev=set(p['dev_ids']);parts={'full374':qs,'development30':[q for q in qs if q['id'] in dev],'remaining344':[q for q in qs if q['id'] not in dev]}
def values(part,name,metric):return np.array([q['methods'][name]['metrics'][metric] for q in part])
bootstrap_checks=0
for split,part in parts.items():
 s=r['summary'][split];assert len(part)==s['n']
 for name,metrics in s['methods'].items():
  for metric,v in metrics.items():assert abs(values(part,name,metric).mean()-v)<1e-12
 draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)))
 for pair,metrics in r['comparisons'][split].items():
  a,b=pair.split('_vs_')
  for metric,m in metrics.items():
   d=values(part,a,metric)-values(part,b,metric);samples=d[draws].mean(axis=1)
   assert abs(d.mean()-m['delta'])<1e-12 and np.allclose(np.quantile(samples,[.025,.975]),m['ci95'],atol=1e-12)
   if 'ci_primary_bonferroni' in m:assert np.allclose(np.quantile(samples,[.05/6,1-.05/6]),m['ci_primary_bonferroni'],atol=1e-12)
   bootstrap_checks+=1
chosen=max(configs,key=lambda c:(r['summary']['development30']['methods'][c['name']]['recall'],r['summary']['development30']['methods'][c['name']]['ndcg']))['name']
assert chosen==r['development_selected']
audit={'status':'passed','queries':374,'configurations':len(configs),'rankings_and_metric_records':checks,'paired_bootstrap_records':bootstrap_checks,'source_hash':p['worker_sha256']}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
with (HERE/'configuration_summary.csv').open('w',newline='',encoding='utf-8') as f:
 fields=['split','name','plan','budget','aggregation','alpha','fusion','recall','hit','ndcg','candidate_recall','pool_size'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for split,s in r['summary'].items():
  for c in configs:w.writerow({'split':split,**c,**{k:s['methods'][c['name']][k] for k in ['recall','hit','ndcg','candidate_recall','pool_size']}})
CONTROL='gate_equal_mean_n30_q50';BASE='wide_gate_equal_mean_n30_q50'
full=r['summary']['full374']['methods'];rest=r['summary']['remaining344']['methods'];development=r['summary']['development30']['methods']
best=max(full,key=lambda n:(full[n]['recall'],full[n]['ndcg']))
lines=['# Cached-feature retrieval study — 27 November 2026','',f'{len(configs)} configurations on all 374 questions; CPU, no new encodings or generation. All rankings and metrics independently reconstructed from exported cosine score arrays.','',
 '## Prespecified candidate-budget comparisons','','Expanded gated phrases, mean aggregation, equal question/evidence fusion. Candidate pool is rebuilt from those phrases.','',
 '| Candidate budget | Full Recall@10 | Full Hit@10 | Candidate recall | Recall delta vs 30 (pp) | Adjusted primary interval (pp) |','|---|---:|---:|---:|---:|---|']
for budget in [30,60,100,'all']:
 name=f'wide_gate_equal_mean_n{budget}_q50';m=full[name]
 if budget==30:delta=0;ci='reference'
 else:
  effect=r['comparisons']['full374'][name+'_vs_'+BASE]['recall'];delta=100*effect['delta'];ci=', '.join(f'{100*v:+.3f}' for v in effect['ci_primary_bonferroni'])
 lines.append(f"| {budget} | {100*m['recall']:.4f}% | {100*m['hit']:.4f}% | {100*m['candidate_recall']:.3f}% | {delta:+.3f} | {ci} |")
lines+=['','## Development-selected configuration','',f'Configuration selected using the original 30 development questions: `{chosen}`. Selection uses recall, then nDCG, then the predeclared configuration order. The remaining 344 questions have historical exposure.','',
 '| Scope | Selected Recall@10 | Existing gated rebuilt-30 control |','|---|---:|---:|']
for split in parts:
 s=r['summary'][split]['methods'];lines.append(f"| {split} | {100*s[chosen]['recall']:.4f}% | {100*s[CONTROL]['recall']:.4f}% |")
lines+=['','## Full-set search maximum','',f'The full-set maximum is `{best}` at {100*full[best]["recall"]:.4f}% Recall@10 and {100*full[best]["hit"]:.4f}% Hit@10. This is an in-sample maximum over the search and must not be presented as independent confirmation. The established five-crop pipeline remains the frozen 23.4795% recall reference.','',
 '## Coverage and interpretation','','The configurations cross two frozen phrase plans, six pool budgets, three phrase aggregators and three question weights (108), plus eight reciprocal-rank variants and the original-question control. The primary comparisons were fixed before scoring; all 117 configurations appear in configuration_summary.csv. Other effects and the full-set maximum are exploratory.','',
 f'Validation: {checks:,} rankings and metric records, 748 historical rebuilt baseline top tens, and {bootstrap_checks} bootstrap metric records passed. Labels were not used to construct pools or fuse scores. Query-level intervals are unadjusted except the three primary candidate-budget recall comparisons, which also report Bonferroni-adjusted percentile intervals. Species clustering and historical development remain limitations.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(audit));print('\n'.join(lines))
