"""Aggregate measured H200 point verdicts without modifying reference-kit files."""

import json
import math
from pathlib import Path

here = Path(__file__).resolve().parent
root = here if (here / 'h200-judged-records.log').exists() else here.parent / 'trainer_output' / 'official-inkling-loop'
verdicts = []
for line in (root / 'h200-judged-records.log').read_text(encoding='utf-8').splitlines():
    if line.startswith('JUDGED '):
        verdicts.append(json.loads(line.removeprefix('JUDGED ')))
for line in (root / 'h200-4k5-combined-verdict.log').read_text(encoding='utf-8').splitlines():
    if line.startswith('COMBINED_4K_VERDICT '):
        verdicts.append(json.loads(line.removeprefix('COMBINED_4K_VERDICT ')))
verdicts.extend(json.loads((root / 'h200-8k-16k-result.json').read_text(encoding='utf-8'))['points'])
order = ['1024x1', '1024x16', '2048x1', '2048x8', '4096x1', '4096x5', '8192x1', '8192x2', '16384x1']
by_key = {v['key']: v for v in verdicts}
assert set(by_key) == set(order), (set(by_key), set(order))
for v in verdicts:
    assert v['base_fits'] and v['head_fits'] and not v['fit_problems']
    assert all(check.get('pass', False) for check in v['checks'].values()), v['key']
    assert len(v['base_repeats']) == len(v['head_repeats']) == 3
points = [{'label': by_key[key]['point'], 'baseline': by_key[key]['base_rate'], 'value': by_key[key]['head_rate']} for key in order]
summary = {
    'metric': 'tokens per second per GPU; geometric mean of nine measured points',
    'unit': 'tokens/s/GPU',
    'baseline': math.exp(sum(math.log(p['baseline']) for p in points) / len(points)),
    'value': math.exp(sum(math.log(p['value']) for p in points) / len(points)),
    'repeats': 3, 'seed': 42, 'points': points,
    'unmeasured': '32k batch 1: baseline OOM in one capacity probe; candidate untested. The 32k largest-batch point was not measured.',
    'provenance': 'Point verdicts from the reference kit; partial jobs combined as participant reports organizer support advised.',
}
output = root / 'h200-aggregated-summary.json'
output.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
print(json.dumps(summary, indent=2))  # noqa: T201
