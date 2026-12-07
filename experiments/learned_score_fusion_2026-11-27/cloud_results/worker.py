"""Species-grouped cross-fitted logistic ranking using frozen cached similarities."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,hashlib,math
from pathlib import Path
from types import SimpleNamespace
HERE=Path(__file__).resolve().parent;CLOUD=Path('/content/drive/MyDrive/Visual-RAG-Pilot').is_dir()
ROOT=Path('/content/visual-rag-hulirag') if CLOUD else HERE.parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot') if CLOUD else ROOT/'experiments'
OUT=D/'hulirag/learned_score_fusion_2026-11-27_v1' if CLOUD else HERE/'local_results';OUT.mkdir(parents=True,exist_ok=True)
def source(folder,name):return D/'hulirag'/folder/name if CLOUD else ROOT/'experiments'/folder/'cloud_results'/name
def save(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2),encoding='utf-8');t.replace(p)
def log(*s):print(*s,flush=True)
def percentile(v):
 s=np.sort(v)
 if len(s)==1 or s[0]==s[-1]:return np.full(len(s),.5)
 return (np.searchsorted(s,v,'left')+np.searchsorted(s,v,'right')-1)/2/(len(s)-1)
def design(q,sims,interaction):
 columns=[percentile(v)*2-1 for v in [q,sims.mean(axis=1),sims.min(axis=1),sims.max(axis=1)]]
 if interaction:columns += [columns[0]*columns[1],columns[2]*columns[3],columns[0]**2,columns[1]**2]
 return np.stack(columns+[np.ones(len(q))],axis=1)
def objective(x,y,w,b,penalty):return float(w@np.logaddexp(0,x@b)-w@(y*(x@b))+.5*np.sum(penalty*b*b))
def fit(x,y,w):
 penalty=np.full(x.shape[1],.01);penalty[-1]=0;beta=np.zeros(x.shape[1]);history=[]
 for iteration in range(30):
  eta=x@beta;pred=1/(1+np.exp(-np.clip(eta,-40,40)));gradient=x.T@(w*(pred-y))+penalty*beta
  norm=float(np.max(np.abs(gradient)));loss=objective(x,y,w,beta,penalty);history.append({'iteration':iteration,'loss':loss,'gradient_max':norm})
  if norm<1e-8:break
  h=x.T@((w*pred*(1-pred))[:,None]*x)+np.diag(penalty);step=np.linalg.solve(h,gradient);rate=1.
  while objective(x,y,w,beta-rate*step,penalty)>loss+1e-12:
   rate*=.5
   assert rate>=2**-20,'Newton line search failed'
  beta-=rate*step
 assert norm<1e-6,('optimizer did not converge',norm)
 return beta,history
def metrics(y,top):
 total=int(y.sum());count=int(y[top].sum())
 return {'recall':count/total,'hit':int(count>0),'hit_count':count,'ndcg':sum(int(y[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl' if CLOUD else ROOT/'data/v2_anno.jsonl',query_id=None),MISSING_ENTRY)
rows=sorted(rows,key=lambda r:r.id);assert len(rows)==374
sweep=json.loads(source('cached_retrieval_sweep_2026-11-27_v1' if CLOUD else 'cached_retrieval_sweep_2026-11-27','results.json').read_text())
crop=json.loads(source('cached_crop_pooling_2026-11-27_v1' if CLOUD else 'cached_crop_pooling_2026-11-27','results.json').read_text())
assert digest==sweep['protocol']['annotation_sha256']==crop['protocol']['annotation_sha256']
scorepath=source('cached_retrieval_sweep_2026-11-27_v1' if CLOUD else 'cached_retrieval_sweep_2026-11-27','gallery_scores.npz');features=np.load(scorepath,allow_pickle=False)
configs=[{'name':plan+('_interactions' if interaction else '_linear'),'plan':plan,'interaction':interaction} for plan in ['gate_equal','wide_gate_equal'] for interaction in [False,True]]
groups={}
for row in rows:groups.setdefault(row.species.strip().lower(),[]).append(row.id)
folds=[[] for _ in range(5)];sizes=[0]*5
for species in sorted(groups,key=lambda s:hashlib.sha256(f'learned-fusion-v1/2026/{s}'.encode()).digest()):
 target=min(range(5),key=lambda f:(sizes[f],f));folds[target]+=groups[species];sizes[target]+=len(groups[species])
folds=[sorted(f) for f in folds]
protocol={'version':'learned-score-fusion-v1','annotation_sha256':digest,'evaluation_ids':[r.id for r in rows],'configurations':configs,'folds':folds,
 'features':'Within-gallery midrank percentiles scaled to[-1,1] for question, phrase mean/min/max; optional q*mean,min*max,q^2,mean^2; intercept',
 'training':'L2 logistic regression,lambda=.01, intercept unpenalized; Newton solver max30 iterations; gradient max<1e-6; no hyperparameter selection',
 'sample_weights':'Each training question has equal weight; its positive and negative classes each sum to half its weight',
 'evaluation':'5-fold species-disjoint out-of-fold ranking of the complete gallery; all374 scored once per method; original-question order breaks ties',
 'primary':'wide_gate_equal_linear versus frozen main five-crop pipeline; remaining3 models exploratory',
 'statistics':'paired question and species bootstrap10000 seed2026; comparisons also report descriptive Bonferroni intervals for4 configurations',
 'scope':'Frozen encoders with a learned score fuser; benchmark has historical exposure and informed feature design; exploratory cross-validation, not an independent test',
 'score_file_sha256':hashlib.sha256(scorepath.read_bytes()).hexdigest(),'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
protocol=json.loads(json.dumps(protocol))
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
log('LEARNED_PROTOCOL',len(configs),'models;',len(groups),'species; fixed regularization; species-grouped out-of-fold evaluation')
labels={r.id:features[f'q{r.id}_labels'].astype(np.float64) for r in rows};byid={r.id:r for r in rows}
predictions={r.id:{} for r in rows};models=[];export={}
for c in configs:
 x={r.id:design(features[f'q{r.id}_question_scores'],features[f'q{r.id}_'+c['plan']],c['interaction']) for r in rows}
 for fold,test in enumerate(folds):
  train=[r.id for r in rows if r.id not in set(test)]
  assert not {byid[i].species.strip().lower() for i in train}&{byid[i].species.strip().lower() for i in test}
  tx=np.concatenate([x[i] for i in train]);ty=np.concatenate([labels[i] for i in train]);tw=[]
  for i in train:
   y=labels[i];pos=y.sum();neg=len(y)-pos;assert pos>0 and neg>0
   tw.append(np.where(y>0,1/(2*pos*len(train)),1/(2*neg*len(train))))
  weights,history=fit(tx,ty,np.concatenate(tw));models.append({'configuration':c['name'],'fold':fold,'train_ids':train,'test_ids':test,'weights':weights.tolist(),'optimizer_history':history})
  for i in test:
   scores=x[i]@weights;order=features[f'q{i}_question_order'];top=order[np.argsort(-scores[order],kind='stable')][:10]
   predictions[i][c['name']]={'top10_indices':top.tolist(),'metrics':metrics(labels[i],top),'fold':fold};export[f'q{i}_'+c['name']]=scores
  log('FIT_COMPLETE',c['name'],'fold',fold+1,'/5','iterations',len(history),'gradient',history[-1]['gradient_max'])
results=[{'id':r.id,'species':r.species,'methods':predictions[r.id]} for r in rows]
assert all(len(q['methods'])==4 for q in results)
summary={c['name']:{k:float(np.mean([q['methods'][c['name']]['metrics'][k] for q in results])) for k in ['recall','hit','hit_count','ndcg']} for c in configs}
base={q['id']:q['methods']['gate_equal_max_b50']['metrics'] for q in crop['queries']};draws=np.random.default_rng(2026).integers(374,size=(10000,374))
species=sorted(groups);group_index={s:np.array([j for j,r in enumerate(rows) if r.species.strip().lower()==s]) for s in species};gd=np.random.default_rng(2026).integers(len(groups),size=(10000,len(groups)))
comparisons={}
for c in configs:
 entry={}
 for k in ['recall','hit','ndcg']:
  d=np.array([q['methods'][c['name']]['metrics'][k]-base[q['id']][k] for q in results]);rep=d[draws].mean(axis=1)
  sums=np.array([d[group_index[s]].sum() for s in species]);counts=np.array([len(group_index[s]) for s in species]);gr=sums[gd].sum(axis=1)/counts[gd].sum(axis=1)
  entry[k]={'delta':float(d.mean()),'query_ci95':np.quantile(rep,[.025,.975]).tolist(),'species_ci95':np.quantile(gr,[.025,.975]).tolist(),
   'ci_bonferroni4':np.quantile(rep,[.05/8,1-.05/8]).tolist(),'wins':int((d>1e-12).sum()),'losses':int((d< -1e-12).sum())}
 comparisons[c['name']]=entry
tmp=OUT/'prediction_scores.tmp'
with tmp.open('wb') as f:np.savez_compressed(f,**export)
tmp.replace(OUT/'prediction_scores.npz');save('per_query_checkpoint.json',results);save('models.json',models)
save('results.json',{'status':'complete','protocol':protocol,'summary':summary,'comparisons_vs_frozen_main':comparisons,'queries':results,'models':models})
for name,m in summary.items():log(name,json.dumps(m))
log('LEARNED_FUSION_COMPLETE',OUT)
