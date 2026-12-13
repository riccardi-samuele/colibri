"""Join per-turn qwen38 timers and text hashes. Never add nested clocks."""
import argparse
import json
from pathlib import Path
import re
from statistics import median

from decode_probe import TASKS


def read(stem):
    rows = [json.loads(line) for line in Path(str(stem)+".jsonl").read_text().splitlines()]
    log = Path(str(stem)+".log").read_text()
    banks = re.findall(r"request decode: (\d+) forwards?\s*\n((?:\[qwen38 timers\]   [^\n]+\n)+)", log)
    misses = re.findall(r"decode RAM (\d+) hits, (\d+) disk", log)
    if len(rows) != len(TASKS) or len(banks) != len(rows) or len(misses) != len(rows):
        raise ValueError(f"{stem}: incomplete JSONL, decode timers or expert counters")
    for i, (row, (passes, bank), (hit, miss)) in enumerate(zip(rows, banks, misses)):
        if row["task"] != TASKS[i] or row["i"] != i or row["tokens_per_second"] <= 0:
            raise ValueError(f"{stem}: workload mismatch at turn {i}")
        row["forwards"] = int(passes)
        row["miss"] = int(miss)
        row["hit"] = int(hit)
        # Amortize total phase seconds over generated tokens after the first.
        # A speculative verification may produce several of those tokens.
        for phase, seconds in re.findall(r"timers\]\s+([\w-]+)\s+([\d.]+) s", bank):
            row[phase] = float(seconds)*1000/(row["completion_tokens"]-1)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("other", nargs="*", type=Path)
    args = parser.parse_args()
    base = read(args.reference)
    phases = ["routed-expert", "resident-mm", "lm-head", "dn-recur", "ple", "expert-read"]
    print("arm matches median_tps min max forwards misses peak_reported_rss_gb", *phases)
    for path in [args.reference, *args.other]:
        rows = read(path)
        keys = ["sha", "completion_tokens", "prompt_tokens", "length_limited"]
        match = "".join("+" if all(x[k] == y[k] for k in keys) else "-" for x, y in zip(base, rows))
        warm = rows[1:]
        rates = [x["tokens_per_second"] for x in warm]
        print(path.name, match, round(median(rates), 3), min(rates), max(rates),
              sum(x["forwards"] for x in warm), sum(x["miss"] for x in warm),
              max(x["rss_gb"] for x in rows),
              *(round(median(x[k] for x in warm), 2) for k in phases))


if __name__ == "__main__":
    main()
