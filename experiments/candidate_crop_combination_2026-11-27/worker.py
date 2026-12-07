"""Combine expanded candidate construction and five-crop reranking; bounded new-image encoding."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
import sys,json,hashlib,sqlite3,shutil,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path('/content/visual-rag-hulirag');sys.path.insert(0,str(ROOT))
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
from hulirag import percentiles
from hulirag_regions import open_region_cache,fill_regions
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot');OUT=D/'hulirag/candidate_crop_combination_2026-11-27_v2';OUT.mkdir(parents=True,exist_ok=True)
def log(*s):print(*s,flush=True)
def save(name,obj):
 p=OUT/name;t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2),encoding='utf-8');t.replace(p)
def local_db(rel):
 local=ROOT/Path(rel).name
 if not local.exists():shutil.copyfile(D/rel,local)
 return sqlite3.connect(local.as_uri()+'?mode=ro',uri=True)
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl',query_id=None),MISSING_ENTRY)
rows=sorted(rows,key=lambda r:r.id);assert len(rows)==374
gate=json.loads((D/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json').read_text())
frozen=json.loads((D/'hulirag/idf_2026-11-19/frozen_protocol_and_plans.json').read_text())
reference=json.loads((D/'hulirag/idf_2026-11-19/colab_results.json').read_text());ref={q['id']:q for q in reference['queries']}
prior=json.loads((D/'hulirag/candidate_rebuild_2026-11-27_v1/results.json').read_text());rebuilt={q['id']:q for q in prior['queries']}
pooling=json.loads((D/'hulirag/cached_crop_pooling_2026-11-27_v1/results.json').read_text());pooled_ref={q['id']:q for q in pooling['queries']}
assert digest==frozen['protocol']['annotation_sha256']==prior['protocol']['annotation_sha256']==pooling['protocol']['annotation_sha256']
configs=[]
for bank in ['original','expanded']:
 for plan in ['gate_equal','wide_gate_equal']:
  for aggregation in ['max','top2_mean']:configs.append({'name':f'{bank}_{plan}_{aggregation}','pool':bank,'plan':plan,'aggregation':aggregation})
configs+=[{'name':'expanded_gate_equal_whole','pool':'expanded','plan':'gate_equal','aggregation':'whole'},{'name':'expanded_wide_gate_equal_whole','pool':'expanded','plan':'wide_gate_equal','aggregation':'whole'}]
CONTROL='original_gate_equal_max'
PRIMARY=['expanded_wide_gate_equal_max','expanded_wide_gate_equal_top2_mean']
protocol={'version':'candidate-crop-combination-v1','annotation_sha256':digest,'evaluation_ids':[r.id for r in rows],
 'configurations':configs,'candidates':'original-rule pool30 or frozen expanded-gate rebuilt pool30, restored to original-question order',
 'preprocessing':'Original JPEG RGB dimensions; main grid_boxes/Pillow image.crop and main ClipEncoder float32 CLIPImageProcessor; reuse all original features',
 'fusion':'0.5*qrank+0.5*((1-0.5)*wrank+0.5*percentiles(mean_phrase(local)))',
 'primary_comparisons':[(n,CONTROL) for n in PRIMARY],'scope':'exploratory combination informed by previous full-benchmark experiments; no pristine test claims',
 'encoding_limit_images':600,'checkpoint_files_sha256':gate['settings']['clip_encoder']['checkpoint_files_sha256'],
 'statistics':'paired query bootstrap10000 seed2026; primary recall intervals additionally adjusted for two comparisons',
 'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
protocol=json.loads(json.dumps(protocol))
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
features=np.load(D/'hulirag/cached_retrieval_sweep_2026-11-27_v1/gallery_scores.npz',allow_pickle=False)
z=np.load(D/'hulirag/idf_2026-11-19/text_vectors.npz',allow_pickle=False);texts=dict(zip(z['texts'].tolist(),z['vectors']))
original=local_db('hulirag/regions-grid-c8c23439481d.sqlite3')
settings=json.loads(original.execute('SELECT config FROM settings WHERE id=1').fetchone()[0]);assert settings['encoder']['checkpoint_files_sha256']==protocol['checkpoint_files_sha256']
new_path=OUT/'additional-crops.sqlite3'
new=open_region_cache(ROOT/'additional-crops.sqlite3',new_path,settings)
old_ids={x[0] for x in original.execute("SELECT DISTINCT image_id FROM crops WHERE phrase=''")}
new_ids={x[0] for x in new.execute("SELECT DISTINCT image_id FROM crops WHERE phrase=''")}
required={i for q in rebuilt.values() for i in q['methods']['rebuilt_wide_gate']['pool_order']}
missing=required-old_ids-new_ids
audit={'required_unique_images':len(required),'reused_original_images':len(required&old_ids),'reused_additional_images':len(required&new_ids),'missing_images':len(missing),'maximum_new_crop_embeddings':len(missing)*5,'encoding_limit_images':600}
save('coverage_audit.json',audit);log('CROP_COVERAGE',json.dumps(audit))
assert len(missing)<=600,'Encoding budget exceeded: audit saved; do not encode this run'
if '--audit' in sys.argv:
 log('AUDIT_COMPLETE',OUT);sys.exit(0)
if missing:
 import torch
 from huggingface_hub import snapshot_download
 from retrieve import CHECKPOINTS,ClipEncoder
 assert torch.cuda.is_available(),'Use GPU for the bounded missing-image phase'
 log('GPU',torch.cuda.get_device_name(0))
 modeldir=Path(snapshot_download(CHECKPOINTS['clip'][0],revision=CHECKPOINTS['clip'][1],allow_patterns=list(protocol['checkpoint_files_sha256'])))
 for name,h in protocol['checkpoint_files_sha256'].items():assert hashlib.sha256((modeldir/name).read_bytes()).hexdigest()==h
 encoder=ClipEncoder(modeldir,'cuda',4)
 for parameter in encoder.model.parameters():parameter.requires_grad_(False)
 class ProgressEncoder:
  device='cuda'
  def __init__(self):self.count=0
  def image_batch(self,images):
   out=encoder.image_batch(images);self.count+=len(images)
   if self.count%256<32:log('NEW_CROP_EMBEDDINGS',self.count,'/',audit['maximum_new_crop_embeddings'])
   return out
 caches=[local_db(p) for p in ['clip-pilot-colab.sqlite3','remaining-274/clip-remaining-colab.sqlite3']]
 hashes={}
 for image_id in missing:
  found=None
  for cache in caches:
   found=cache.execute('SELECT sha256 FROM images WHERE image_id=?',(image_id,)).fetchone()
   if found:break
  assert found;hashes[(image_id,'')]=found[0]
 for cache in caches:cache.close()
 # Reuse the exact main pipeline encoder/crop batching and atomic database snapshots.
 fill_regions(new,hashes,D,ROOT,new_path,ProgressEncoder(),768,'grid')
 new_ids={x[0] for x in new.execute("SELECT DISTINCT image_id FROM crops WHERE phrase=''")}
 assert required<=old_ids|new_ids
 del encoder
 torch.cuda.empty_cache()
log('CROP_CACHE_READY',len(required),'unique images')
def crop_features(image_id):
 conn=original if image_id in old_ids else new
 records=conn.execute("SELECT vector FROM crops WHERE image_id=? AND phrase='' ORDER BY xyxy",(image_id,)).fetchall();assert records
 return np.stack([np.frombuffer(v[0],dtype='<f4') for v in records])
def metric(labels,top,total):
 count=int(labels[top].sum())
 return {'recall':count/total,'hit':int(count>0),'hit_count':count,'ndcg':sum(int(labels[i])/math.log2(j+2) for j,i in enumerate(top))/sum(1/math.log2(j+2) for j in range(min(10,total)))}
export={};results=[]
for row in rows:
 prefix=f'q{row.id}_';ids=features[prefix+'ids'].tolist();order=features[prefix+'question_order'];qs=features[prefix+'question_scores'];plans=frozen['plans'][str(row.id)]['methods']
 original_set=set(ref[row.id]['methods']['gate_equal_grid']['pool_order']);expanded_set=set(rebuilt[row.id]['methods']['rebuilt_wide_gate']['pool_order'])
 banks={'original':np.array([i for i in order if ids[i] in original_set]),'expanded':np.array([i for i in order if ids[i] in expanded_set])}
 methods={}
 for bank,pool in banks.items():
  pids=[ids[i] for i in pool];y=np.array([row.labels[i] for i in pids]);total=sum(row.labels.values());qr=percentiles(qs[pool]);matrices=[crop_features(i) for i in pids]
  pre=prefix+bank+'_';export.update({pre+'ids':np.array(pids),pre+'labels':y,pre+'total':np.array(total),pre+'question_scores':qs[pool]})
  for plan in ['gate_equal','wide_gate_equal']:
   tv=[texts[t] for t in plans[plan]['phrases']];cosines=[np.stack([matrix@v for v in tv],axis=1) for matrix in matrices]
   whole=features[prefix+plan][pool].mean(axis=1);wr=percentiles(whole)
   export[pre+plan+'_cosines']=np.concatenate(cosines);export[pre+plan+'_offsets']=np.cumsum([0]+[len(a) for a in cosines]);export[pre+plan+'_whole']=whole
   for aggregation in ['max','top2_mean','whole']:
    name=f'{bank}_{plan}_{aggregation}'
    if name not in {c['name'] for c in configs}:continue
    if aggregation=='whole':fused=.5*qr+.5*wr
    else:
     local=[]
     for a in cosines:
      v=a.max(axis=0) if aggregation=='max' else np.sort(a,axis=0)[-min(2,len(a)):].mean(axis=0)
      local.append(float(np.mean([float(x) for x in v])))
     fused=.5*qr+.5*((1-.5)*wr+.5*percentiles(local))
    top=np.argsort(-fused,kind='stable')[:10];methods[name]={'top10_indices':top.tolist(),'metrics':metric(y,top,total)}
    if bank=='original':
     key=plan+'_'+('max' if aggregation=='max' else 'top2_mean')+'_b50'
     expected=pooled_ref[row.id]['methods'][key]['top10_indices']
     assert top.tolist()==expected,('original crop baseline mismatch',row.id,name)
    if name=='expanded_wide_gate_equal_whole':assert [pids[i] for i in top]==rebuilt[row.id]['methods']['rebuilt_wide_gate']['top10']
 results.append({'id':row.id,'species':row.species,'methods':methods})
 if len(results)%25==0:log('COMBINATION_EVAL',len(results),'/',len(rows))
original.close();new.close()
tmp=OUT/'combination_cosines.tmp'
with tmp.open('wb') as f:np.savez_compressed(f,**export)
tmp.replace(OUT/'combination_cosines.npz');save('per_query_checkpoint.json',results)
dev=set(gate['settings']['dev_ids']);parts={'full374':results,'development30':[q for q in results if q['id'] in dev],'remaining344':[q for q in results if q['id'] not in dev]}
def values(part,n,k):return np.array([q['methods'][n]['metrics'][k] for q in part])
summary={s:{'n':len(part),'methods':{c['name']:{k:float(values(part,c['name'],k).mean()) for k in ['recall','hit','hit_count','ndcg']} for c in configs}} for s,part in parts.items()}
comparisons={}
for split,part in parts.items():
 draws=np.random.default_rng(2026).integers(len(part),size=(10000,len(part)));comparisons[split]={}
 pairs=list(dict.fromkeys([(c['name'],CONTROL) for c in configs]+[('expanded_wide_gate_equal_'+a,'original_wide_gate_equal_'+a) for a in ['max','top2_mean']]))
 for a,b in pairs:
  entry={}
  for k in ['recall','hit','ndcg']:
   diff=values(part,a,k)-values(part,b,k);rep=diff[draws].mean(axis=1)
   entry[k]={'delta':float(diff.mean()),'ci95':np.quantile(rep,[.025,.975]).tolist(),'wins':int((diff>1e-12).sum()),'losses':int((diff< -1e-12).sum())}
   if a in PRIMARY and b==CONTROL and k=='recall':entry[k]['ci_primary_bonferroni']=np.quantile(rep,[.0125,.9875]).tolist()
  comparisons[split][a+'_vs_'+b]=entry
save('results.json',{'status':'complete','protocol':protocol,'coverage_audit':audit,'summary':summary,'comparisons':comparisons,'queries':results,'reference_checks':{'old_crop_lists':1496,'expanded_whole_lists':374}})
for name,m in summary['full374']['methods'].items():log(name,json.dumps(m))
log('COMBINATION_COMPLETE',OUT)
