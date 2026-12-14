"""Validate the crossover design and analyze paired complete-request decode rates."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import median, harmonic_mean
import sys

from iq3_cross import ARMS, ORDER, REV


def verify(root, k):
    rows = [json.loads(line) for line in (root / f"{k}.jsonl").read_text().splitlines()]
    log = (root / f"{k}.log").read_text()
    events = log.split("[cross] ")[1:]
    if len(rows) != len(ORDER) or len(events) != len(ORDER):
        raise ValueError(f"Incomplete run for {k}K")
    for i, (row, event) in enumerate(zip(rows, events)):
        count = row["prompt_tokens"]
        if (row["turn"] != i or row["arm"] != ARMS[ORDER[i]] or row["block"] != (i-4)//3
                or row["size"] != k or row["rev"] != REV or row["completion_tokens"] != 64
                or count != rows[0]["prompt_tokens"] or abs(count - 1024*k) > 10
                or row["sha"] != rows[0]["sha"] or row["tokens_per_second"] <= 0
                or not event.startswith(f"turn={i} arm={ORDER[i]} np={count}\n")):
            raise ValueError(f"Unexpected result at {k}K turn {i}")
        decode = event.split("request decode: 63 forwards\n")[1]
        if i and "decode RAM 20160 hits, 0 disk" not in decode:
            raise ValueError(f"Cold expert at {k}K turn {i}")
        for phase in ("routed-expert", "resident-mm", "lm-head"):
            row[phase] = float(re.search(rf"{phase}\s+[\d.]+ s\s+([\d.]+) ms/forward", decode)[1])
        if 1 <= i <= 3:
            path = root / str(k) / f"warm-{i}.bin"
            with path.open("rb") as stream:
                sha = hashlib.file_digest(stream, "sha256").hexdigest()
            if (path.stat().st_size != 64 * 248320 * 4 or
                    sha != rows[1]["logits"] or row["logits"] != sha):
                raise ValueError("Invalid logits")
        elif row["logits"] is not None:
            raise ValueError("Unexpected capture")
    print(k, rows[0]["prompt_tokens"], rows[0]["sha"], rows[1]["logits"])
    return rows[4:]


def summarize(rows):
    for arm in ARMS:
        sample = [r for r in rows if r["arm"] == arm]
        tp = [r["tokens_per_second"] for r in sample]
        base = [r["tokens_per_second"] for r in rows if r["arm"] == "base"]
        changes = [100 * (y/x-1) for x, y in zip(base, tp)]
        timers = [round(median(r[key] for r in sample), 3)
                  for key in ("routed-expert", "resident-mm", "lm-head")]
        print(arm, "pooled", round(harmonic_mean(tp), 3),
              "pooled %", round(100*(harmonic_mean(tp)/harmonic_mean(base)-1), 2),
              "median %", round(median(changes), 2), "wins", sum(x > 0 for x in changes),
              "timers", timers, "pairs %", [round(x, 2) for x in changes])


if __name__ == "__main__":
    root = Path(sys.argv[1])
    if (root / "c" / "qwen38_core.h").is_file() and "index_by_weight" in (root / "c" / "qwen38_core.h").read_text():
        from iq3_packed import ARMS
    all_rows = []
    for k in map(int, sys.argv[2:] or (4, 8, 32)):
        rows = verify(root, k)
        summarize(rows)
        all_rows.extend(rows)
    if len(all_rows) > 18:
        print("All trials")
        summarize(all_rows)
    if len(all_rows) == 54:
        with (root / "timings.csv").open("w") as stream:
            fields = ("size", "block", "arm", "tokens_per_second", "routed-expert", "resident-mm", "lm-head")
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_rows)
