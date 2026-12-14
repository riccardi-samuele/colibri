"""Match sampled logits to the last prefill projection and all decode projections."""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
counts = re.findall(r'request (prefill|decode): (\d+) forwards', (root / 'ref.err').read_text())
raw = (root / 'raw').read_bytes()
row = 2048 * 4
offset = 0
inputs = bytearray()
if len(counts) != 10 or (root / 'logits').stat().st_size != 400 * 248320 * 4:
    raise ValueError('Expected five complete 80-token requests')
for i in range(0, 10, 2):
    phase, prefill = counts[i]
    if phase != 'prefill' or int(prefill) < 1 or counts[i+1] != ('decode', '79'):
        raise ValueError(counts)
    offset += (int(prefill) - 1) * row
    inputs.extend(raw[offset:offset + 80*row])
    offset += 80*row
if offset != len(raw):
    raise ValueError('Unexpected projection count')
with (root / 'input').open('xb') as f:
    f.write(inputs)
