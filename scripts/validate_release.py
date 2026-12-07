"""Run the archived independent validators with only Python and NumPy.

No image encoders, model downloads, Drive access or GPU are used. Annotations
must first be obtained from the pinned upstream release.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ['candidate_rebuild_2026-11-27', 'cached_retrieval_sweep_2026-11-27',
           'cached_crop_pooling_2026-11-27', 'candidate_crop_combination_2026-11-27',
           'learned_score_fusion_2026-11-27', 'retrieval_cost_2026-11-27']

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', choices=STUDIES + ['all'], default='all')
    args = parser.parse_args()
    annotation = ROOT / 'data/v2_anno.jsonl'
    if not annotation.exists():
        parser.error('Run python scripts/fetch_annotations.py first.')
    if hashlib.sha256(annotation.read_bytes()).hexdigest() != '83e0f5572219c3cb648b7919c6c1cce56ae53ef221acc649da9b1b0bf26fcfe8':
        raise ValueError('Unexpected annotation checksum')
    out = ROOT / 'validation-output'; out.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    reports = {}
    for name in STUDIES if args.study == 'all' else [args.study]:
        print('Validating ' + name, flush=True)
        with (out / (name + '.log')).open('w', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-B', str(ROOT/'experiments'/name/'validate.py')],
                           cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        reports[name] = json.loads((ROOT/'experiments'/name/'cloud_results/independent_validation.json').read_text())
        print('  passed', flush=True)
    (out/'validation.json').write_text(json.dumps(reports, indent=2)+'\n', encoding='utf-8')
    print('All requested validations passed. Logs: validation-output/')

if __name__ == '__main__':
    main()
