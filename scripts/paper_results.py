"""Print the four paper configurations from the archived full-benchmark records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def load(study):
    return json.loads((ROOT/'experiments'/study/'cloud_results/results.json').read_text())
combined = load('candidate_crop_combination_2026-11-27')['summary']['full374']['methods']
sweep = load('cached_retrieval_sweep_2026-11-27')['summary']['full374']['methods']
rows = [('A: original reference', combined['original_gate_equal_max']),
        ('B: expanded + five crops', combined['expanded_wide_gate_equal_max']),
        ('C: expanded crop-free', sweep['wide_gate_equal_mean_n60_q25']),
        ('D: expanded + top-two crops', combined['expanded_wide_gate_equal_top2_mean'])]
print('Exploratory full-374 results; configurations selected on historically exposed data.')
print(f'{"Configuration":32s} {"Recall@10":>10s} {"Hit@10":>10s}')
for name, m in rows:
    print(f'{name:32s} {100*m["recall"]:10.4f} {100*m["hit"]:10.4f}')
