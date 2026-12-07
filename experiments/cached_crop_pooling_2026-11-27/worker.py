"""Robust aggregation of the existing five cached crops; fixed original 30-image pools."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import sys,json,hashlib,sqlite3,shutil,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path('/content/visual-rag-hulirag');sys.path.insert(0,str(ROOT))
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
from hulirag import percentiles
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot');OUT=D/'hulirag/cached_crop_pooling_2026-11-27_v1';OUT.mkdir(parents=True,exist_ok=True)
def save(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2),encoding='utf-8');t.replace(p)
def log(*s):print(*s,flush=True)
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl',query_id=None),MISSING_ENTRY)
rows=sorted(rows,key=lambda r:r.id);assert len(rows)==374
reference=json.loads((D/'hulirag/idf_2026-11-19/colab_results.json').read_text());ref={q['id']:q for q in reference['queries']}
frozen=json.loads((D/'hulirag/idf_2026-11-19/frozen_protocol_and_plans.json').read_text())
sweep=json.loads((D/'hulirag/cached_retrieval_sweep_2026-11-27_v1/protocol.json').read_text())
gate=json.loads((D/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json').read_text())
assert digest==frozen['protocol']['annotation_sha256']==sweep['annotation_sha256']
configs=[]
for plan in ['gate_equal','wide_gate_equal']:
 for pooling in ['max','top2_mean','mean','median']:
  for beta in [.25,.5,.75]:configs.append({'name':f'{plan}_{pooling}_b{int(beta*100)}','plan':plan,'pooling':pooling,'beta':beta})
 configs.append({'name':plan+'_whole','plan':plan,'pooling':'mean','beta':0.})
CONTROL='gate_equal_max_b50';PRIMARY=['gate_equal_top2_mean_b50','gate_equal_mean_b50']
protocol={'version':'cached-crop-pooling-v1','annotation_sha256':digest,'evaluation_ids':[r.id for r in rows],
 'configurations':configs,'candidate_policy':'same original-rule combined30 for every configuration',
 'aggregation':'pool over the existing fixed crops per phrase, then equal mean over phrases; max, mean top two, mean all, median',
 'fusion':'0.5*qrank+0.5*((1-beta)*wrank+beta*percentiles(local))',
 'primary_comparisons':[(n,CONTROL) for n in PRIMARY],
 'statistics':'10000 paired query bootstrap seed2026; primary recall intervals also adjusted for two comparisons; all others exploratory',
 'scope':'full historically exposed374; no encoding, generation or training; all configurations reported',
 'checkpoint_files_sha256':gate['settings']['clip_encoder']['checkpoint_files_sha256'],
 'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
log('CROP_POOLING_PROTOCOL',len(configs),'configurations; existing cached five crops only')
z=np.load(D/'hulirag/idf_2026-11-19/text_vectors.npz',allow_pickle=False);texts=dict(zip(z['texts'].tolist(),z['vectors']))
features=np.load(D/'hulirag/cached_retrieval_sweep_2026-11-27_v1/gallery_scores.npz',allow_pickle=False)
local=ROOT/'regions-grid-c8c23439481d.sqlite3'
if not local.exists():shutil.copyfile(D/'hulirag/regions-grid-c8c23439481d.sqlite3',local)
crops=sqlite3.connect(local.as_uri()+'?mode=ro',uri=True)
gate=json.loads((D/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json').read_text())
assert json.loads(crops.execute('SELECT config FROM settings WHERE id=1').fetchone()[0])['encoder']['checkpoint_files_sha256']==gate['settings']['clip_encoder']['checkpoint_files_sha256']
def pooled(a,key):
 if key=='max':return a.max(axis=0)
 if key=='mean':return a.mean(axis=0)
 if key=='median':return np.median(a,axis=0)
 return np.sort(a,axis=0)[-min(2,len(a)):].mean(axis=0)
def metrics(labels,top,total):
 count=int(labels[top].sum())
 return {'recall':count/total,'hit':int(count>0),'hit_count':count,'ndcg':sum(int(labels[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
export={};results=[]
for row in rows:
 prefix=f'q{row.id}_';ids=features[prefix+'ids'].tolist();order=features[prefix+'question_order'];qs=features[prefix+'question_scores']
 expected=set(ref[row.id]['methods']['gate_equal_grid']['pool_order']);pool=np.array([i for i in order if ids[i] in expected]);pids=[ids[i] for i in pool]
 labels=np.array([row.labels[i] for i in pids]);total=sum(row.labels.values());qr=percentiles(qs[pool]);plans=frozen['plans'][str(row.id)]['methods']
 crop_features=[]
 for image_id in pids:
  records=crops.execute("SELECT vector FROM crops WHERE image_id=? AND phrase='' ORDER BY xyxy",(image_id,)).fetchall();assert records
  crop_features.append(np.stack([np.frombuffer(v[0],dtype='<f4') for v in records]))
 export.update({prefix+'ids':np.array(pids),prefix+'labels':labels,prefix+'total':np.array(total),prefix+'question_scores':qs[pool]})
 matrices={};whole={}
 for plan in ['gate_equal','wide_gate_equal']:
  tv=[texts[t] for t in plans[plan]['phrases']]
  # Preserve the reference's per-phrase matrix-vector products.
  matrices[plan]=[np.stack([matrix@v for v in tv],axis=1) for matrix in crop_features]
  whole[plan]=features[prefix+plan][pool].mean(axis=1)
  offsets=np.cumsum([0]+[len(a) for a in matrices[plan]])
  export[prefix+plan+'_cosines']=np.concatenate(matrices[plan]);export[prefix+plan+'_offsets']=offsets;export[prefix+plan+'_whole']=whole[plan]
 methods={}
 for c in configs:
  values=[float(np.mean([float(v) for v in pooled(a,c['pooling'])])) for a in matrices[c['plan']]]
  beta=c['beta'];wr=percentiles(whole[c['plan']])
  fused=.5*qr+.5*((1-beta)*wr+beta*percentiles(values))
  top=np.argsort(-fused,kind='stable')[:10]
  methods[c['name']]={'top10_indices':top.tolist(),'metrics':metrics(labels,top,total)}
 for name,key in [(CONTROL,'gate_equal_grid'),('wide_gate_equal_max_b50','wide_gate_equal_grid'),('gate_equal_whole','gate_equal_whole'),('wide_gate_equal_whole','wide_gate_equal_whole')]:
  assert [pids[i] for i in methods[name]['top10_indices']]==ref[row.id]['methods'][key]['top10'],('crop baseline mismatch',row.id,name)
 results.append({'id':row.id,'species':row.species,'methods':methods})
 if len(results)%25==0:log('CROP_POOLING_EVAL',len(results),'/',len(rows))
crops.close()
tmp=OUT/'crop_cosines.tmp'
with tmp.open('wb') as f:np.savez_compressed(f,**export)
tmp.replace(OUT/'crop_cosines.npz');save('per_query_checkpoint.json',results)
dev=set(gate['settings']['dev_ids']);parts={'full374':results,'development30':[q for q in results if q['id'] in dev],'remaining344':[q for q in results if q['id'] not in dev]}
def values(part,name,key):return np.array([q['methods'][name]['metrics'][key] for q in part])
summary={s:{'n':len(part),'methods':{c['name']:{key:float(values(part,c['name'],key).mean()) for key in ['recall','hit','hit_count','ndcg']} for c in configs}} for s,part in parts.items()}
selected=max(configs,key=lambda c:(summary['development30']['methods'][c['name']]['recall'],summary['development30']['methods'][c['name']]['ndcg']))['name']
comparisons={}
for split,part in parts.items():
 draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)));comparisons[split]={}
 for c in configs:
  name=c['name'];comparison={}
  for key in ['recall','hit','ndcg']:
   diff=values(part,name,key)-values(part,CONTROL,key);rep=diff[draws].mean(axis=1)
   comparison[key]={'delta':float(diff.mean()),'ci95':np.quantile(rep,[.025,.975]).tolist(),'wins':int((diff>1e-12).sum()),'losses':int((diff< -1e-12).sum())}
   if name in PRIMARY and key=='recall':comparison[key]['ci_primary_bonferroni']=np.quantile(rep,[.0125,.9875]).tolist()
  comparisons[split][name+'_vs_'+CONTROL]=comparison
save('results.json',{'status':'complete','protocol':protocol,'summary':summary,'comparisons':comparisons,'development_selected':selected,'queries':results,'reference_checks':{'exact_top10_lists':1496}})
log('CROP_POOLING_SELECTED',selected)
for name,m in summary['full374']['methods'].items():log(name,json.dumps(m))
log('CROP_POOLING_COMPLETE',OUT)
