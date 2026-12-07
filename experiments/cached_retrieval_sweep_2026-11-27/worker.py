"""Predeclared cached-feature retrieval study; no new model calls or image encoding."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,hashlib,sqlite3,shutil,math,time
from pathlib import Path
from types import SimpleNamespace
from itertools import chain
import numpy as np
ROOT=Path('/content/visual-rag-hulirag');sys.path.insert(0,str(ROOT))
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
from hulirag import percentiles
from retrieve import rank
import faiss
faiss.omp_set_num_threads(1)
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot');OUT=D/'hulirag/cached_retrieval_sweep_2026-11-27_v1';OUT.mkdir(parents=True,exist_ok=True)
def log(*s):print(*s,flush=True)
def save(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2),encoding='utf-8');t.replace(p)
def atomic_npz(name,arrays):
 p=OUT/name;t=p.with_suffix('.tmp')
 with t.open('wb') as f:np.savez_compressed(f,**arrays)
 t.replace(p)
budgets=[10,20,30,60,100,'all'];aggregators=['mean','max','min'];alphas=[.25,.5,.75]
configs=[]
for plan in ['gate_equal','wide_gate_equal']:
 for budget in budgets:
  for agg in aggregators:
   for alpha in alphas:
    configs.append({'name':f'{plan}_{agg}_n{budget}_q{int(alpha*100)}','plan':plan,'budget':budget,'aggregation':agg,'alpha':alpha,'fusion':'percentile'})
 for budget in [30,'all']:
  for fusion in ['rrf_mean','rrf_phrases']:
   configs.append({'name':f'{plan}_{fusion}_n{budget}','plan':plan,'budget':budget,'aggregation':'mean','alpha':.5,'fusion':fusion})
configs.append({'name':'clip_question','plan':'gate_equal','budget':'all','aggregation':'mean','alpha':1.,'fusion':'percentile'})
CONTROL='gate_equal_mean_n30_q50';BASE='wide_gate_equal_mean_n30_q50'
PRIMARY=[f'wide_gate_equal_mean_n{n}_q50' for n in [60,100,'all']]
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl',query_id=None),MISSING_ENTRY)
rows=sorted(rows,key=lambda r:r.id);assert len(rows)==374
gate=json.loads((D/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json').read_text())
frozen=json.loads((D/'hulirag/idf_2026-11-19/frozen_protocol_and_plans.json').read_text())
reference=json.loads((D/'hulirag/idf_2026-11-19/colab_results.json').read_text())
prior=json.loads((D/'hulirag/candidate_rebuild_2026-11-27_v1/results.json').read_text())
assert digest==frozen['protocol']['annotation_sha256']==prior['protocol']['annotation_sha256']
ref={q['id']:q for q in reference['queries']};old={q['id']:q for q in prior['queries']}
protocol={'version':'cached-sweep-v1','annotation_sha256':digest,'evaluation_ids':[r.id for r in rows],'configurations':configs,
 'dev_ids':gate['settings']['dev_ids'],'selection':'diagnostic selection on original development30 by recall, then nDCG, then configuration order; remaining344 historically exposed',
 'candidate_policy':'interleave question and selected aggregate evidence rankings, deduplicate, truncate budget, restore question order; all bypasses truncation',
 'phrase_aggregation':'mean,max,min of cached whole-image phrase cosine scores; same aggregation builds candidates and reranks',
 'rrf':'mean reciprocal ranks, k=60, ties share midrank; q weight .5; evidence mean ranking or average of per-phrase ranks; mean-based candidate pool',
 'primary_comparisons':[(n,BASE) for n in PRIMARY],
 'statistics':'10000 paired query bootstrap seed2026; primary CI also uses Bonferroni alpha=.05/3; all other comparisons exploratory; all configurations reported',
 'scope':'historically exposed full374; no training, image encoding, text encoding, or generation; labels only used for metrics and declared diagnostic dev selection',
 'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
log('SWEEP_PROTOCOL',len(configs),'configurations; frozen before scoring; CPU cached features')
z=np.load(D/'hulirag/idf_2026-11-19/text_vectors.npz',allow_pickle=False);texts=dict(zip(z['texts'].tolist(),z['vectors']))
caches=[]
for rel in ['clip-pilot-colab.sqlite3','remaining-274/clip-remaining-colab.sqlite3']:
 local=ROOT/Path(rel).name
 if not local.exists():shutil.copyfile(D/rel,local)
 caches.append(sqlite3.connect(local.as_uri()+'?mode=ro',uri=True))
def vector(i):
 for c in caches:
  r=c.execute('SELECT embedding FROM images WHERE image_id=?',(i,)).fetchone()
  if r:return np.frombuffer(r[0],dtype='<f4')
 raise KeyError(i)
def aggregate(sims,agg):return getattr(sims,agg)(axis=1)
def pool_from(order,evidence,budget):
 if budget=='all':return order.copy()
 alternate=list(dict.fromkeys(chain.from_iterable(zip(order,np.argsort(-evidence,kind='stable')))))[:budget]
 return order[np.isin(order,alternate)]
def reciprocal(scores):
 # percentiles encode average tied ranks from 0 (worst) to 1 (best).
 return 1/(60+1+(len(scores)-1)*(1-percentiles(scores)))
def score(qscores,sims,order,c):
 evidence=aggregate(sims,c['aggregation']);pool=pool_from(order,evidence,c['budget'])
 if c['fusion']=='percentile':fused=c['alpha']*percentiles(qscores[pool])+(1-c['alpha'])*percentiles(evidence[pool])
 elif c['fusion']=='rrf_mean':fused=.5*reciprocal(qscores[pool])+.5*reciprocal(evidence[pool])
 else:fused=.5*reciprocal(qscores[pool])+.5*np.mean(np.stack([reciprocal(sims[pool,j]) for j in range(sims.shape[1])]),axis=0)
 return pool[np.argsort(-fused,kind='stable')][:10],pool
def metric(labels,top,pool):
 total=int(labels.sum());count=int(labels[top].sum());clues=int(labels[pool].sum())
 return {'recall':count/total,'hit':int(count>0),'hit_count':count,
 'ndcg':float(sum(int(labels[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))),
 'candidate_recall':clues/total,'oracle_recall10':min(10,clues)/total,'pool_size':len(pool)}
features={};results=[]
for row in rows:
 ids=sorted(row.labels);matrix=np.stack([vector(i) for i in ids]);labels=np.array([row.labels[i] for i in ids],dtype=np.int8)
 ranked=rank(texts[row.question][None],matrix);order=np.array([i for i,_ in ranked]);qs=np.empty(len(ids));qs[order]=[s for _,s in ranked]
 plans=frozen['plans'][str(row.id)]['methods'];sims={key:matrix@np.stack([texts[t] for t in plans[key]['phrases']]).T for key in ['gate_equal','wide_gate_equal']}
 prefix=f'q{row.id}_';features.update({prefix+'ids':np.array(ids),prefix+'labels':labels,prefix+'question_scores':qs,prefix+'question_order':order})
 features.update({prefix+k:v for k,v in sims.items()})
 methods={}
 for c in configs:
  top,pool=score(qs,sims[c['plan']],order,c)
  methods[c['name']]={'top10_indices':top.tolist(),'metrics':metric(labels,top,pool)}
 for name,key in [(CONTROL,'rebuilt_gate'),(BASE,'rebuilt_wide_gate')]:
  assert [ids[j] for j in methods[name]['top10_indices']]==old[row.id]['methods'][key]['top10'],('rebuilt baseline mismatch',row.id,name)
 assert methods['clip_question']['top10_indices']==order[:10].tolist()
 results.append({'id':row.id,'species':row.species,'methods':methods})
 if len(results)%25==0:log('SWEEP_EVAL',len(results),'/',len(rows))
for c in caches:c.close()
atomic_npz('gallery_scores.npz',features)
save('per_query_checkpoint.json',results)
def getvalues(name,key,part):return np.array([q['methods'][name]['metrics'][key] for q in part])
dev=set(protocol['dev_ids']);parts={'full374':results,'development30':[q for q in results if q['id'] in dev],'remaining344':[q for q in results if q['id'] not in dev]}
summary={split:{'n':len(part),'methods':{c['name']:{key:float(getvalues(c['name'],key,part).mean()) for key in ['recall','hit','hit_count','ndcg','candidate_recall','oracle_recall10','pool_size']} for c in configs}} for split,part in parts.items()}
selected=max(range(len(configs)),key=lambda i:(summary['development30']['methods'][configs[i]['name']]['recall'],summary['development30']['methods'][configs[i]['name']]['ndcg']));chosen=configs[selected]['name']
comparisons={}
for split,part in parts.items():
 draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)))
 pairs=list(dict.fromkeys([(n,BASE) for n in PRIMARY]+[(chosen,CONTROL),(chosen,BASE)]+[(n,CONTROL) for n in [BASE]]))
 comparisons[split]={}
 for a,b in pairs:
  comparison={}
  for key in ['recall','hit','ndcg']:
   d=getvalues(a,key,part)-getvalues(b,key,part);rep=d[draws].mean(axis=1)
   comparison[key]={'delta':float(d.mean()),'ci95':np.quantile(rep,[.025,.975]).tolist(),'wins':int((d>1e-12).sum()),'losses':int((d< -1e-12).sum())}
   if a in PRIMARY and b==BASE:comparison[key]['ci_primary_bonferroni']=np.quantile(rep,[.05/6,1-.05/6]).tolist()
  comparisons[split][a+'_vs_'+b]=comparison
report={'status':'complete','protocol':protocol,'summary':summary,'comparisons':comparisons,'development_selected':chosen,'queries':results,'reference_checks':{'rebuilt_top10':748,'clip_question_top10':374}}
save('results.json',report)
log('DEVELOPMENT_SELECTED',chosen)
for split,s in summary.items():
 log('SUMMARY',split)
 for name in [CONTROL,BASE]+PRIMARY+[chosen]:log(name,json.dumps(s['methods'][name]))
log('SWEEP_COMPLETE',OUT)
