import json,hashlib,math,shutil,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'.packages'))
import numpy as np
OUT=HERE/'cloud_results';OUT.mkdir(exist_ok=True)
# Release adaptation: inputs are already included in cloud_results/.
r=json.loads((OUT/'results.json').read_text());p=r['protocol'];assert r['status']=='complete' and p==json.loads((OUT/'protocol.json').read_text())
assert hashlib.sha256((HERE/'worker.py').read_bytes()).hexdigest()==p['worker_sha256']==hashlib.sha256((OUT/'worker.py').read_bytes()).hexdigest()
assert hashlib.sha256((ROOT/'data/v2_anno.jsonl').read_bytes()).hexdigest()==p['annotation_sha256']
sc=r['scoring_records'];fr=r['fresh_text_records'];pr=r['preparation_records'];sr=r['source_loading_records'];names=[c['name'] for c in p['configurations']]
for name,key,records in [('scoring_timings.json','scoring_records',sc),('fresh_text_timings.json','fresh_text_records',fr),('preparation_timings.json','preparation_records',pr),('source_loading_timings.json','source_loading_records',sr)]:assert records==json.loads((OUT/name).read_text())
assert len(sc)==5610 and len(fr)==216 and len(pr)==6 and len(sr)==32 and r['reference_checks']==1122
assert len({(x['query_id'],x['method'],x['repeat']) for x in sc})==5610
assert len({(x['query_id'],x['method'],x['repeat']) for x in fr})==216
assert {x['image_id'] for x in sr}==set(p['preparation_image_ids'])
for records in [sc,fr,pr,sr]:assert all(math.isfinite(x['seconds']) and x['seconds']>0 for x in records)
for method in names:
 assert {x['query_id'] for x in sc if x['method']==method}==set(range(1,375))
 assert {x['query_id'] for x in fr if x['method']==method}==set(p['text_and_retrieval_query_ids'])
for x in fr:assert 0<x['text_seconds']<=x['seconds'] and x['encoded_texts']>=1
def check_stats(v,stats):
 v=np.array(v);actual={'n':len(v),'mean_s':float(v.mean()),'median_s':float(np.median(v)),'p95_s':float(np.quantile(v,.95)),'min_s':float(v.min()),'max_s':float(v.max())}
 for k,value in actual.items():assert abs(stats[k]-value)<1e-12,(k,stats[k],value)
for method in names:
 check_stats([x['seconds'] for x in sc if x['method']==method],r['summary']['resident_scoring'][method])
 check_stats([x['seconds'] for x in fr if x['method']==method],r['summary']['fresh_text_retrieval'][method])
 check_stats([x['text_seconds'] for x in fr if x['method']==method],r['summary']['fresh_text_encoding'][method])
for component in ['whole','five_crops']:check_stats([x['seconds'] for x in pr if x['component']==component],r['summary']['preparation'][component])
check_stats([x['seconds'] for x in sr],r['summary']['observed_source_loading'])
whole=r['summary']['preparation']['whole']['mean_s']/32;extra=r['summary']['preparation']['five_crops']['mean_s']/32;estimate=r['summary']['preparation_250_image_estimate']
assert abs(250*whole-estimate['whole_encode_s'])<1e-12 and abs(250*(whole+extra)-estimate['whole_plus_five_crop_s'])<1e-12
assert r['summary']['vector_storage_250_images']=={'whole_bytes':250*768*4,'additional_five_crops_bytes':250*5*768*4,'whole_plus_five_crops_bytes':250*6*768*4}
audit={'status':'passed','scoring_samples':len(sc),'fresh_text_samples':len(fr),'preparation_trials':len(pr),'sampled_images':len(sr),'reference_top10_checks':1122,'worker_sha256':p['worker_sha256'],'scope':'Record coverage and every numerical timing aggregate verified; hardware measurements remain specific to this runtime/sample/cache state.'}
(OUT/'independent_validation.json').write_text(json.dumps(audit,indent=2))
metrics={'reference_crops':(23.4795,77.0053),'crop_free':(24.1496,77.2727),'combined_crops':(24.2025,78.3422)}
lines=['# Gallery preparation and retrieval cost — 27 November 2026','',
 'Matched Tesla T4 runtime, float32 CLIP ViT-L/14-336, image batch32, four PyTorch CPU threads and one BLAS/FAISS thread. All timing paths reproduce the historical top-ten rankings with cached text vectors (1,122 checks).','',
 '| Configuration | Recall@10 | Preparation ms/photo | Resident scoring median/p95 ms | Fresh-text retrieval median/p95 ms | Vectors/photo |',
 '|---|---:|---:|---:|---:|---:|']
for method in names:
 prep=whole+(extra if method!='crop_free' else 0);s=r['summary']['resident_scoring'][method];f=r['summary']['fresh_text_retrieval'][method]
 lines.append(f"| {method} | {metrics[method][0]:.4f}% | {1000*prep:.3f} | {1000*s['median_s']:.3f}/{1000*s['p95_s']:.3f} | {1000*f['median_s']:.3f}/{1000*f['p95_s']:.3f} | {1 if method=='crop_free' else 6} |")
lines+=['','Preparation: three trials over32 images sampled without relevance labels from8 galleries. Includes the CLIP image processor and encoder; the crop condition also includes crop construction. Model loading and JPEG source loading are excluded. Per-photo times divide the measured32-photo total by32.','',
 f"Illustrative linear extrapolation to250 images: whole-image encoding {estimate['whole_encode_s']:.3f}s; whole plus five crops {estimate['whole_plus_five_crop_s']:.3f}s. These are estimates, not complete-gallery measurements.",
 '',f"Observed Drive ZIP access, SHA verification and RGB decode averaged {r['summary']['observed_source_loading']['mean_s']:.4f}s/photo in one pass. Cache state was uncontrolled, so source loading is reported separately and should not be treated as a stable cold-download benchmark.",
 '', 'Resident scoring includes rule extraction, similarities, candidate construction, optional crop scoring, percentile fusion and sorting, with image/crop/text vectors already in RAM. Five randomized repeats cover all374 queries per method.','',
 'Fresh-text retrieval includes extraction and serial CLIP encoding of each unique required question/evidence string before retrieval, with image/crop vectors resident. Three randomized repeats cover24 fixed questions per method, including four original-rule misses. Captions are reused from the cache. Uncached Qwen generation, cache/model loading, network transfer and answer generation are excluded; these figures describe warm retrieval rather than complete application latency.','',
 'Vector-only storage for250 photographs is0.732MiB for whole images or4.395MiB for whole images plus five crops, excluding JPEG data and database overhead. Actual crop-bank size is deduplicated; six vectors/photo is the usual maximum.','',
 f'Validation: {len(sc):,} resident-scoring samples, {len(fr)} fresh-text samples, six preparation trials and32 source-loading observations; all stored aggregates recomputed.']
(HERE/'analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(audit));print('\n'.join(lines))
