"""Cached-feature candidate construction: frozen plans, full 374, no new encoding."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,hashlib,sqlite3,shutil
from pathlib import Path
from types import SimpleNamespace
from itertools import chain
import numpy as np
ROOT=Path('/content/visual-rag-hulirag');sys.path.insert(0,str(ROOT))
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
from hulirag import percentiles
from retrieve import rank,retrieval_metrics
import faiss
faiss.omp_set_num_threads(1)
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot')
OUT=D/'hulirag/candidate_rebuild_2026-11-27_v1';OUT.mkdir(parents=True,exist_ok=True)
def save(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2),encoding='utf-8');t.replace(p)
def log(*s):print(*s,flush=True)
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl',query_id=None),MISSING_ENTRY)
rows=sorted(rows,key=lambda r:r.id);assert len(rows)==374
frozen=json.loads((D/'hulirag/idf_2026-11-19/frozen_protocol_and_plans.json').read_text())
reference=json.loads((D/'hulirag/idf_2026-11-19/colab_results.json').read_text())
assert digest==frozen['protocol']['annotation_sha256']
ref={r['id']:r for r in reference['queries']}
protocol={'version':'candidate-rebuild-v1','annotation_sha256':digest,'evaluation_ids':[r.id for r in rows],
 'plans':'existing frozen rules_equal,gate_equal,wide_gate_equal; no new text generation or encoding',
 'candidate_size':30,'candidate_policy':'alternate original-question and mean-phrase whole-image rankings, deduplicate, truncate 30, restore question order',
 'reranker':'0.5*question percentile+0.5*mean-phrase whole-image percentile; stable sorting',
 'comparisons':'original vs rebuilt pools crossed with gate vs wide_gate reranking; rules baseline for exact reference checks',
 'statistics':'full historically exposed benchmark; exploratory; report all five methods; paired bootstrap 10000 seed2026; no selection or multiple-test correction',
 'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
z=np.load(D/'hulirag/idf_2026-11-19/text_vectors.npz',allow_pickle=False)
texts=dict(zip(z['texts'].tolist(),z['vectors']))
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
def pool_from(order,evidence):
 alternate=list(dict.fromkeys(chain.from_iterable(zip(order,np.argsort(-evidence,kind='stable')))))[:30]
 return order[np.isin(order,alternate)]
results=[]
for row in rows:
 ids=sorted(row.labels);matrix=np.stack([vector(i) for i in ids])
 original=rank(texts[row.question][None],matrix);order=np.asarray([j for j,_ in original])
 qs=np.empty(len(ids));qs[order]=[s for _,s in original]
 plans=frozen['plans'][str(row.id)]['methods']
 evidence={key:(matrix@np.stack([texts[t] for t in plans[key]['phrases']]).T).mean(axis=1) for key in ['rules_equal','gate_equal','wide_gate_equal']}
 pools={k:pool_from(order,v) for k,v in evidence.items()}
 expected=set(ref[row.id]['methods']['gate_equal_whole']['pool_order'])
 assert {ids[j] for j in pools['rules_equal']}==expected,('candidate reproduction mismatch',row.id)
 definitions={'original_rules':('rules_equal','rules_equal'),'original_gate':('rules_equal','gate_equal'),
  'original_wide_gate':('rules_equal','wide_gate_equal'),'rebuilt_gate':('gate_equal','gate_equal'),'rebuilt_wide_gate':('wide_gate_equal','wide_gate_equal')}
 methods={};total=sum(row.labels.values())
 for name,(pool_key,text_key) in definitions.items():
  pool=pools[pool_key];fused=.5*percentiles(qs[pool])+.5*percentiles(evidence[text_key][pool])
  head=[ids[j] for j in pool[np.argsort(-fused,kind='stable')]]
  clues=sum(row.labels[ids[j]] for j in pool)
  methods[name]={'top10':head[:10],'pool_order':head,'metrics':retrieval_metrics([row.labels[i] for i in head],total,(10,)),
   'candidate_recall30':clues/total,'oracle_recall10':min(10,clues)/total,'candidate_clues':clues,
   'candidate_changes':len({ids[j] for j in pool}-expected)}
 for name,key in [('original_rules','rules_equal_whole'),('original_gate','gate_equal_whole'),('original_wide_gate','wide_gate_equal_whole')]:
  assert methods[name]['top10']==ref[row.id]['methods'][key]['top10'],('ranking reproduction mismatch',row.id,name)
 results.append({'id':row.id,'methods':methods});save('per_query_checkpoint.json',results)
 if len(results)%25==0:log('CANDIDATE_EVAL',len(results),'/',len(rows))
for c in caches:c.close()
summary={'n':len(results),'methods':{},'paired':{}}
for name in definitions:
 summary['methods'][name]={k:float(np.mean([q['methods'][name]['metrics']['10'][k] for q in results])) for k in ['recall','hit','hit_count','ndcg']}
 summary['methods'][name].update({k:float(np.mean([q['methods'][name][k] for q in results])) for k in ['candidate_recall30','oracle_recall10','candidate_clues','candidate_changes']})
draws=np.random.default_rng(2026).integers(374,size=(10000,374))
pairs=[('rebuilt_gate','original_gate'),('rebuilt_wide_gate','original_wide_gate'),('original_wide_gate','original_gate'),('rebuilt_wide_gate','original_gate')]
for a,b in pairs:
 summary['paired'][a+'_vs_'+b]={}
 for metric in ['recall','hit','ndcg','candidate_recall30','oracle_recall10']:
  def val(q,n):return q['methods'][n]['metrics']['10'][metric] if metric in ['recall','hit','ndcg'] else q['methods'][n][metric]
  diff=np.array([val(q,a)-val(q,b) for q in results])
  summary['paired'][a+'_vs_'+b][metric]={'delta':float(diff.mean()),'ci95':np.quantile(diff[draws].mean(1),[.025,.975]).tolist(),'wins':int((diff>1e-12).sum()),'losses':int((diff< -1e-12).sum())}
save('results.json',{'status':'complete','protocol':protocol,'summary':summary,'queries':results,'reference_checks':{'queries':374,'exact_top10_lists':1122,'candidate_pools':374}})
log('CANDIDATE_COMPLETE',json.dumps(summary))
