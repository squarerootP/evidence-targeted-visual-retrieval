"""Matched gallery-preparation and query-latency benchmark; no caption generation."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
import sys,json,hashlib,sqlite3,shutil,time,platform,re,math
from pathlib import Path
from types import SimpleNamespace
from itertools import chain
import numpy as np
import torch,faiss
from huggingface_hub import snapshot_download
ROOT=Path('/content/visual-rag-hulirag');sys.path.insert(0,str(ROOT))
from prepare import selected_annotations
from colab_remaining import MISSING_ENTRY
from hulirag import percentiles,evidence_phrases,PART,VIEW,ANNOTATION_NOTE
from hulirag_regions import grid_boxes,JpegSource
from retrieve import rank,ClipEncoder,CHECKPOINTS
torch.set_num_threads(4);faiss.omp_set_num_threads(1)
D=Path('/content/drive/MyDrive/Visual-RAG-Pilot');OUT=D/'hulirag/retrieval_cost_2026-11-27_v1';OUT.mkdir(parents=True,exist_ok=True)
def log(*s):print(*s,flush=True)
def save(name,x):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2),encoding='utf-8');t.replace(p)
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def copy_db(rel):
 p=ROOT/Path(rel).name
 if not p.exists():shutil.copyfile(D/rel,p)
 return sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
rows,digest=selected_annotations(SimpleNamespace(annotations=ROOT/'v2_anno.jsonl',query_id=None),MISSING_ENTRY);rows=sorted(rows,key=lambda r:r.id)
gate=json.loads((D/'hulirag/caption_style/full_gate/caption-gate-full-a9191a4ab012.json').read_text());frozen=json.loads((D/'hulirag/idf_2026-11-19/frozen_protocol_and_plans.json').read_text())
reference=json.loads((D/'hulirag/idf_2026-11-19/colab_results.json').read_text());ref={q['id']:q for q in reference['queries']}
sweep=json.loads((D/'hulirag/cached_retrieval_sweep_2026-11-27_v1/results.json').read_text());sw={q['id']:q for q in sweep['queries']}
combo=json.loads((D/'hulirag/candidate_crop_combination_2026-11-27_v2/results.json').read_text());co={q['id']:q for q in combo['queries']}
assert digest==frozen['protocol']['annotation_sha256']==sweep['protocol']['annotation_sha256']==combo['protocol']['annotation_sha256']
configs=[{'name':'reference_crops','plan':'gate_equal','candidate_plan':'rules_equal','N':30,'alpha':.5,'crop':'max'},
 {'name':'crop_free','plan':'wide_gate_equal','candidate_plan':'wide_gate_equal','N':60,'alpha':.25,'crop':None},
 {'name':'combined_crops','plan':'wide_gate_equal','candidate_plan':'wide_gate_equal','N':30,'alpha':.5,'crop':'top2'}]
sample_queries=sorted(rows,key=lambda r:sha(f'cost-prep-v1/{r.id}'))[:8]
prep_ids=[]
for row in sample_queries:prep_ids+=sorted(row.labels,key=lambda i:sha(f'cost-prep-v1/{i}'))[:4]
prep_ids=list(dict.fromkeys(prep_ids));assert len(prep_ids)==32
miss=[r.id for r in rows if evidence_phrases(r.question)==[r.question]]
latency_ids=sorted(miss,key=lambda i:sha(f'cost-latency-v1/{i}'))[:4]
latency_ids+= [r.id for r in sorted(rows,key=lambda r:sha(f'cost-latency-v1/{r.id}')) if r.id not in latency_ids][:20]
protocol={'version':'cost-v1','annotation_sha256':digest,'configurations':configs,'preparation_image_ids':prep_ids,'preparation_query_ids':[r.id for r in sample_queries],
 'preparation_repeats':3,'scoring_repeats':5,'text_and_retrieval_repeats':3,'text_and_retrieval_query_ids':latency_ids,
 'timing':'perf_counter with CUDA synchronization; model loading, initial cache loading and warm-up excluded; randomized method order',
 'gallery_preparation':'32 original JPEG RGB images from8 hash-selected queries,4 hash-selected gallery images each; batch32 float32; whole-image encoding plus optional main five-crop encoding; repeat3; 250-image extrapolation explicitly estimated',
 'source_loading':'one observed Drive ZIP read, SHA validation and RGB decode per sampled image; cache state uncontrolled; reported separately',
 'resident_scoring':'all374 queries; extraction, exact gallery question/evidence similarities, candidate construction, regional similarities if enabled, percentile fusion and stable sort; image/crop and text vectors resident in RAM; no GPU call',
 'fresh_text_retrieval':'24 fixed queries,3 repeats/configuration; extraction plus fresh CLIP text encoding of each unique required text, then full retrieval with resident image/crop vectors; cached captions reused; no Qwen generation',
 'caption_limit':'Timings exclude uncached caption generation, model download/loading, persistent-cache loading, remote transfer beyond separately measured source opens, and answer generation',
 'storage':'float32 projection vectors only,768 dimensions; excludes SQLite/container overhead and JPEG bytes',
 'checkpoint_files_sha256':gate['settings']['clip_encoder']['checkpoint_files_sha256'],'worker_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
else:save('protocol.json',protocol)
assert torch.cuda.is_available();log('GPU',torch.cuda.get_device_name(0));log('COST_PROTOCOL',len(prep_ids),'sample photos;',len(latency_ids),'fresh-text queries')
z=np.load(D/'hulirag/idf_2026-11-19/text_vectors.npz',allow_pickle=False);textvec=dict(zip(z['texts'].tolist(),z['vectors']))
WIDE=re.compile(frozen['protocol']['extension_regex']+'|'+PART.pattern,re.I)
def expanded(q):
 clean=ANNOTATION_NOTE.sub('',q).lower();parts=list(WIDE.finditer(clean));attached=[[] for _ in parts]
 for v in VIEW.finditer(clean):
  if parts:attached[min(range(len(parts)),key=lambda i:max(0,v.start()-parts[i].end(),parts[i].start()-v.end()))].append(v.group())
 result=[]
 for p,group in zip(parts,attached):
  terms=list(dict.fromkeys(group))
  if all(not re.search(r'\b'+re.escape(p.group())+r'\b',v) for v in terms):terms.append(p.group())
  phrase=' '.join(terms)
  if phrase not in result:result.append(phrase)
 return result[:4] or [q]
def plans(row,c):
 extracted=evidence_phrases(row.question) if c['plan']=='gate_equal' else expanded(row.question)
 target=frozen['plans'][str(row.id)]['methods'][c['plan']]['phrases'] if extracted==[row.question] else extracted
 candidate=evidence_phrases(row.question) if c['candidate_plan']=='rules_equal' else target
 assert target==frozen['plans'][str(row.id)]['methods'][c['plan']]['phrases']
 return candidate,target
caches=[copy_db(p) for p in ['clip-pilot-colab.sqlite3','remaining-274/clip-remaining-colab.sqlite3']]
def image_record(i):
 for cache in caches:
  r=cache.execute('SELECT embedding,sha256 FROM images WHERE image_id=?',(i,)).fetchone()
  if r:return np.frombuffer(r[0],dtype='<f4'),r[1]
 raise KeyError(i)
old=copy_db('hulirag/regions-grid-c8c23439481d.sqlite3');new=copy_db('hulirag/candidate_crop_combination_2026-11-27_v2/additional-crops.sqlite3')
bank={};data={};hashes={}
for row in rows:
 ids=sorted(row.labels);matrix=[]
 for i in ids:
  v,h=image_record(i);matrix.append(v)
  if i in prep_ids:hashes[i]=h
 data[row.id]={'row':row,'ids':ids,'matrix':np.stack(matrix)}
 needed=set(ref[row.id]['methods']['gate_equal_grid']['pool_order'])
 # Expanded candidates are rebuilt from the frozen gallery vectors below.
 d=data[row.id];candidate,target=plans(row,configs[2]);order=np.array([j for j,_ in rank(textvec[row.question][None],d['matrix'])]);w=(d['matrix']@np.stack([textvec[t] for t in candidate]).T).mean(axis=1)
 selected=list(dict.fromkeys(chain.from_iterable(zip(order,np.argsort(-w,kind='stable')))))[:30];needed|={ids[j] for j in selected}
 for i in needed:
  if i in bank:continue
  records=old.execute("SELECT vector FROM crops WHERE image_id=? AND phrase='' ORDER BY xyxy",(i,)).fetchall()
  if not records:records=new.execute("SELECT vector FROM crops WHERE image_id=? AND phrase='' ORDER BY xyxy",(i,)).fetchall()
  assert records;bank[i]=np.stack([np.frombuffer(x[0],dtype='<f4') for x in records])
for cache in caches:cache.close()
old.close();new.close()
def retrieve(d,c,vectors=textvec,target_plans=None):
 row=d['row'];candidate,target=target_plans if target_plans is not None else plans(row,c);matrix=d['matrix'];ids=d['ids']
 original=rank(vectors[row.question][None],matrix);order=np.array([j for j,_ in original]);q=np.empty(len(ids));q[order]=[v for _,v in original]
 cw=(matrix@np.stack([vectors[t] for t in candidate]).T).mean(axis=1)
 alternate=list(dict.fromkeys(chain.from_iterable(zip(order,np.argsort(-cw,kind='stable')))))[:c['N']];pool=order[np.isin(order,alternate)]
 whole=cw if candidate==target else (matrix@np.stack([vectors[t] for t in target]).T).mean(axis=1)
 qr=percentiles(q[pool]);wr=percentiles(whole[pool])
 if c['crop'] is None:score=c['alpha']*qr+(1-c['alpha'])*wr
 else:
  local=[]
  for j in pool:
   values=[]
   for t in target:
    sims=bank[ids[j]]@vectors[t]
    values.append(float(sims.max()) if c['crop']=='max' else float(np.sort(sims)[-min(2,len(sims)):].mean()))
   local.append(float(np.mean(values)))
  score=.5*qr+.5*((1-.5)*wr+.5*percentiles(local))
 return [ids[j] for j in pool[np.argsort(-score,kind='stable')][:10]]
for row in rows:
 d=data[row.id];expected=[ref[row.id]['methods']['gate_equal_grid']['top10'],[d['ids'][j] for j in sw[row.id]['methods']['wide_gate_equal_mean_n60_q25']['top10_indices']],None]
 # Combined indices refer to its 30-image expanded pool, so map via saved cosine metadata.
 if row.id==rows[0].id:cz=np.load(D/'hulirag/candidate_crop_combination_2026-11-27_v2/combination_cosines.npz',allow_pickle=False)
 cids=cz[f'q{row.id}_expanded_ids'].tolist();expected[2]=[cids[j] for j in co[row.id]['methods']['expanded_wide_gate_equal_top2_mean']['top10_indices']]
 for c,e in zip(configs,expected):assert retrieve(d,c)==e,('timing implementation mismatch',row.id,c['name'])
log('TIMING_REFERENCE_CHECKS',374*3)
rng=np.random.default_rng(2026);scoring=[]
tasks=[(row.id,c) for row in rows for c in configs]
for repeat in range(5):
 for index in rng.permutation(len(tasks)):
  i,c=tasks[index];start=time.perf_counter();retrieve(data[i],c);elapsed=time.perf_counter()-start
  scoring.append({'query_id':i,'method':c['name'],'repeat':repeat,'seconds':elapsed})
 log('SCORING_REPEAT',repeat+1,'/5')
save('scoring_timings.json',scoring)
modeldir=Path(snapshot_download(CHECKPOINTS['clip'][0],revision=CHECKPOINTS['clip'][1],allow_patterns=list(protocol['checkpoint_files_sha256'])))
for name,h in protocol['checkpoint_files_sha256'].items():assert hashlib.sha256((modeldir/name).read_bytes()).hexdigest()==h
encoder=ClipEncoder(modeldir,'cuda',4)
for p in encoder.model.parameters():p.requires_grad_(False)
for t in ['a photograph of a bird','ventral abdomen','flower']:encoder.question(t)
fresh=[]
for repeat in range(3):
 tasks=[(i,c) for i in latency_ids for c in configs]
 for index in rng.permutation(len(tasks)):
  i,c=tasks[index];d=data[i];torch.cuda.synchronize();start=time.perf_counter();targets=plans(d['row'],c)
  strings=list(dict.fromkeys([d['row'].question]+targets[0]+targets[1]));ts=time.perf_counter();vectors={t:encoder.question(t)[0] for t in strings};torch.cuda.synchronize();text_seconds=time.perf_counter()-ts
  head=retrieve(d,c,vectors,targets);torch.cuda.synchronize();elapsed=time.perf_counter()-start
  fresh.append({'query_id':i,'method':c['name'],'repeat':repeat,'seconds':elapsed,'text_seconds':text_seconds,'encoded_texts':len(strings),'top10':head,'cached_caption_policy':True})
 log('FRESH_TEXT_REPEAT',repeat+1,'/3')
save('fresh_text_timings.json',fresh)
photos=JpegSource(D,hashes);images={};loads=[]
for i in sorted(prep_ids,key=lambda i:(str(photos.archives.get(i,'')),i)):
 start=time.perf_counter();images[i]=photos.open(i);loads.append({'image_id':i,'seconds':time.perf_counter()-start,'size':list(images[i].size),'sha256':hashes[i]})
photos.close();ordered=[images[i] for i in prep_ids]
encoder.image_batch(ordered[:4]);encoder.image_batch([ordered[0].crop(b) for b in grid_boxes(ordered[0].size)])
preparation=[]
for repeat in range(3):
 for component in (['whole','five_crops'] if repeat%2==0 else ['five_crops','whole']):
  torch.cuda.synchronize();start=time.perf_counter()
  chunks=ordered if component=='whole' else [im.crop(b) for im in ordered for b in grid_boxes(im.size)]
  count=len(chunks)
  for j in range(0,count,32):encoder.image_batch(chunks[j:j+32])
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  preparation.append({'repeat':repeat,'component':component,'images':len(ordered),'embeddings':count,'seconds':elapsed})
  log('PREPARATION_REPEAT',repeat+1,component,round(elapsed,3),'seconds')
save('preparation_timings.json',preparation);save('source_loading_timings.json',loads)
def describe(values):
 v=np.asarray(values);return {'n':len(v),'mean_s':float(v.mean()),'median_s':float(np.median(v)),'p95_s':float(np.quantile(v,.95)),'min_s':float(v.min()),'max_s':float(v.max())}
summary={'resident_scoring':{c['name']:describe([r['seconds'] for r in scoring if r['method']==c['name']]) for c in configs},
 'fresh_text_retrieval':{c['name']:describe([r['seconds'] for r in fresh if r['method']==c['name']]) for c in configs},
 'fresh_text_encoding':{c['name']:describe([r['text_seconds'] for r in fresh if r['method']==c['name']]) for c in configs},
 'preparation':{k:describe([r['seconds'] for r in preparation if r['component']==k]) for k in ['whole','five_crops']},'observed_source_loading':describe([r['seconds'] for r in loads])}
whole=summary['preparation']['whole']['mean_s']/32;crop=summary['preparation']['five_crops']['mean_s']/32
summary['preparation_250_image_estimate']={'whole_encode_s':250*whole,'additional_five_crop_s':250*crop,'whole_plus_five_crop_s':250*(whole+crop),'observed_source_load_and_decode_s':250*summary['observed_source_loading']['mean_s'],'linear_extrapolation':True}
summary['vector_storage_250_images']={'whole_bytes':250*768*4,'additional_five_crops_bytes':250*5*768*4,'whole_plus_five_crops_bytes':250*6*768*4}
environment={'gpu':torch.cuda.get_device_name(0),'cpu':platform.processor(),'platform':platform.platform(),'python':sys.version,'torch':torch.__version__,'numpy':np.__version__,'cpu_threads_torch':4,'blas_threads':1,'image_batch_size':32}
save('results.json',{'status':'complete','protocol':protocol,'environment':environment,'summary':summary,'reference_checks':1122,'scoring_records':scoring,'fresh_text_records':fresh,'preparation_records':preparation,'source_loading_records':loads})
log('COST_SUMMARY',json.dumps(summary));log('COST_COMPLETE',OUT)
