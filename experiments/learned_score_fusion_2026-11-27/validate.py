"""Validate held-out ranking, species separation, optimizer convergence and uncertainty."""
import json,hashlib,math,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
OUT=HERE/'cloud_results';OUT.mkdir(exist_ok=True)
# Release adaptation: inputs are already included in cloud_results/.
r=json.loads((OUT/'results.json').read_text());p=r['protocol'];qs=r['queries'];configs=p['configurations'];models=r['models']
assert r['status']=='complete' and [q['id'] for q in qs]==list(range(1,375)) and qs==json.loads((OUT/'per_query_checkpoint.json').read_text())
assert p==json.loads((OUT/'protocol.json').read_text()) and models==json.loads((OUT/'models.json').read_text())
assert hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()==p['worker_sha256']==hashlib.sha256((OUT/'worker.py').read_bytes()).hexdigest()
scorepath=ROOT/'experiments/cached_retrieval_sweep_2026-11-27/cloud_results/gallery_scores.npz';assert hashlib.sha256(scorepath.read_bytes()).hexdigest()==p['score_file_sha256']
anno=ROOT/'data/v2_anno.jsonl';assert hashlib.sha256(anno.read_bytes()).hexdigest()==p['annotation_sha256']
raw={i:json.loads(s) for i,s in enumerate(anno.read_text(encoding='utf-8').splitlines(),1)};features=np.load(scorepath,allow_pickle=False);stored=np.load(OUT/'prediction_scores.npz',allow_pickle=False)
def pc(v):
 s=np.sort(v)
 if len(s)==1 or s[0]==s[-1]:return np.full(len(s),.5)
 return (np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right')-1)/2/(len(s)-1)
def design(i,c):
 prefix=f'q{i}_';s=features[prefix+c['plan']];q=features[prefix+'question_scores']
 columns=[2*pc(v)-1 for v in [q,s.sum(axis=1)/s.shape[1],np.min(s,axis=1),np.max(s,axis=1)]]
 if c['interaction']:columns.extend([columns[0]*columns[1],columns[2]*columns[3],columns[0]**2,columns[1]**2])
 return np.column_stack(columns+[np.ones(len(q))])
byid={q['id']:q for q in qs};allids=set(byid);checks=0
for c in configs:
 x={i:design(i,c) for i in byid};seen=set()
 for model in [m for m in models if m['configuration']==c['name']]:
  train=model['train_ids'];test=model['test_ids'];assert set(train).isdisjoint(test) and set(train)|set(test)==allids
  assert not {raw[i]['sn'].strip().lower() for i in train}&{raw[i]['sn'].strip().lower() for i in test}
  assert not seen&set(test);seen.update(test)
  assert test==p['folds'][model['fold']]
  beta=np.array(model['weights']);tx=np.concatenate([x[i] for i in train]);labels=[];weights=[]
  for i in train:
   y=features[f'q{i}_labels'];labels.append(y);weights.append(np.where(y>0,1/(2*y.sum()*len(train)),1/(2*(len(y)-y.sum())*len(train))))
  y=np.concatenate(labels);w=np.concatenate(weights);pred=1/(1+np.exp(-np.clip(tx@beta,-40,40)));penalty=np.full(len(beta),.01);penalty[-1]=0
  assert np.max(np.abs(tx.T@(w*(pred-y))+penalty*beta))<1e-6
  h=model['optimizer_history'];assert all(a['loss']>=b['loss']-1e-12 for a,b in zip(h,h[1:]))
  for i in test:
   ids=features[f'q{i}_ids'].tolist();y=features[f'q{i}_labels'];assert y.tolist()==[raw[i]['images'][j] for j in ids]
   scores=x[i]@beta;assert np.allclose(scores,stored[f'q{i}_'+c['name']],rtol=0,atol=1e-12)
   order=features[f'q{i}_question_order'];top=order[np.argsort(-scores[order],kind='stable')][:10];m=byid[i]['methods'][c['name']]
   assert top.tolist()==m['top10_indices'] and m['fold']==model['fold']
   total=int(y.sum());count=int(y[top].sum());metrics={'recall':count/total,'hit':int(count>0),'hit_count':count,
    'ndcg':sum(int(y[j])/math.log2(k+2) for k,j in enumerate(top))/sum(1/math.log2(k+2) for k in range(min(10,total)))}
   for key,v in metrics.items():assert abs(v-m['metrics'][key])<1e-12
   checks+=1
 assert seen==allids
for name,metrics in r['summary'].items():
 for key,v in metrics.items():assert abs(np.mean([q['methods'][name]['metrics'][key] for q in qs])-v)<1e-12
crop=json.loads((ROOT/'experiments/cached_crop_pooling_2026-11-27/cloud_results/results.json').read_text());base={q['id']:q['methods']['gate_equal_max_b50']['metrics'] for q in crop['queries']}
draws=np.random.default_rng(2026).integers(374,size=(10000,374));species=sorted({raw[i]['sn'].strip().lower() for i in byid});groups={s:[j for j,q in enumerate(qs) if q['species'].strip().lower()==s] for s in species};gd=np.random.default_rng(2026).integers(len(species),size=(10000,len(species)));bs=0
for name,metrics in r['comparisons_vs_frozen_main'].items():
 for key,m in metrics.items():
  d=np.array([q['methods'][name]['metrics'][key]-base[q['id']][key] for q in qs]);rep=d[draws].mean(axis=1)
  sums=np.array([d[groups[s]].sum() for s in species]);counts=np.array([len(groups[s]) for s in species]);gr=sums[gd].sum(axis=1)/counts[gd].sum(axis=1)
  assert abs(d.mean()-m['delta'])<1e-12 and np.allclose(np.quantile(rep,[.025,.975]),m['query_ci95'],atol=1e-12)
  assert np.allclose(np.quantile(gr,[.025,.975]),m['species_ci95'],atol=1e-12) and np.allclose(np.quantile(rep,[.05/8,1-.05/8]),m['ci_bonferroni4'],atol=1e-12);bs+=1
audit={'status':'passed','queries':374,'species':len(species),'models':len(models),'ranking_and_metric_records':checks,'paired_bootstrap_records':bs,'checks':['input hashes','species separation','complete disjoint held-out folds','training-gradient convergence','held-out scores and rankings','all metrics and uncertainty']}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
lines=['# Learned score fusion — 27 November 2026','',
 'Four fixed logistic-ranker designs evaluated with five species-disjoint folds. Each of the 374 questions is ranked once per design by a model trained on other species. Inputs are frozen whole-image query/phrase similarities; the crop encoder and vision-language encoder are not trained.','',
 '| Cross-fitted configuration | Recall@10 | Hit@10 | Change vs frozen main (pp) | Species-bootstrap interval (pp) |','|---|---:|---:|---:|---|']
for name,m in r['summary'].items():
 effect=r['comparisons_vs_frozen_main'][name]['recall'];lo,hi=effect['species_ci95'];lines.append(f"| {name} | {100*m['recall']:.4f}% | {100*m['hit']:.4f}% | {100*effect['delta']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] |")
lines+=['','The primary design was expanded gated phrases with linear rank features. Interaction features and the original phrase plan are exploratory controls. L2 regularization was fixed at 0.01 with no hyperparameter selection. Training weights balance positive/negative images within each question and give each question equal total weight.','',
 'Historical benchmark exposure informed this research, so species-disjoint cross-validation provides an exploratory estimate rather than an independent test. These cross-fitted results describe the training procedure; deploying one model would require fitting it on the full training benchmark and evaluating on new data. No deployment model or paper headline was changed.','',
 f'Independent validation passed {checks:,} rankings and metric records, optimizer-gradient checks for all {len(models)} fitted models, and {bs} bootstrap comparisons. Saved model weights, fold memberships and predicted scores allow reproduction.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(audit));print('\n'.join(lines))
