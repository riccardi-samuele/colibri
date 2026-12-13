"""Check the four runs and report paired IQ3_S probe measurements."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import harmonic_mean, median
import sys

root = Path(sys.argv[1])
reference = None
tps = {}
for run in ("base1", "fused1", "fused2", "base2"):
    rows = [json.loads(line) for line in (root / f"{run}.jsonl").read_text().splitlines()]
    signature = [(r["task"], r["prompt_tokens"], r["sha"]) for r in rows]
    if reference is None:
        reference = signature
    if len(rows) != 5 or any(r["completion_tokens"] != 80 for r in rows) or signature != reference:
        raise ValueError(f"Unexpected completion or text mismatch in {run}")
    tps[run] = [r["tokens_per_second"] for r in rows[1:]]
    log = (root / f"{run}.err").read_text()
    sections = log.split("request decode: 79 forwards")[1:]
    if len(sections) != 5:
        raise ValueError(f"Missing decode timers in {run}")
    print(run, tps[run], "pooled TPS", round(harmonic_mean(tps[run]), 3))
    for phase in ("routed-expert", "resident-mm", "lm-head"):
        values = [float(re.search(rf"{phase}\s+[\d.]+ s\s+([\d.]+) ms/forward",
                                  part.split("architecture phases")[0])[1]) for part in sections[1:]]
        print(phase, round(median(values), 3))

base, fused = (tps[k + "1"] + tps[k + "2"] for k in ("base", "fused"))
print("Pooled TPS", harmonic_mean(base), harmonic_mean(fused))
print("Median paired TPS change (%)", 100 * median(y / x - 1 for x, y in zip(base, fused)))
print("Wins", sum(y > x for x, y in zip(base, fused)), "of", len(base))

for file in ("balanced.csv", "repeat.csv"):
    with (root / file).open() as stream:
        samples = list(csv.DictReader(stream))
    if len(samples) != 288:
        raise ValueError(f"Incomplete sweep in {file}")
    for width in ("2048", "512"):
        times = {(r["arm"], int(r["round"])): float(r["ms_per_eight"])
                 for r in samples if r["width"] == width}
        for arm in ("base", "fused", "scalar", "avx2", "static", "tiles4"):
            values = [times[arm, i] for i in range(24)]
            gain = [100 * (1 - v / times["base", i]) for i, v in enumerate(values)]
            print(file, width, arm, round(median(values), 5), round(median(gain), 2),
                  sum(g > 0 for g in gain))

def digest(arm):
    path = root / f"{arm}.bin"
    if path.stat().st_size != 80 * 248320 * 4:
        raise ValueError(f"Unexpected logits size in {path}")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


hash_a, hash_b = digest("base"), digest("fused")
if hash_a != hash_b:
    raise ValueError("Logits mismatch")
print("Logits SHA-256", hash_a)
