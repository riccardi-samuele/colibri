"""Validate paired reference and tile JSONL files and report latency changes."""
import json
from pathlib import Path
import re
from statistics import median
import sys


def load(directory):
    rows = [json.loads(line) for line in (directory / "turns.jsonl").read_text().splitlines()]
    header, turns = rows[0], rows[1:]
    log = (directory / "engine.log").read_text()
    phases = log.split("[qwen38 timers] request prefill:")[1:]
    if not turns or len(phases) != len(turns):
        raise ValueError(f"{directory} has missing prefill data")
    for record, phase in zip(turns, phases):
        prefill = phase.split("[qwen38 timers] request decode:")[0]
        record["matrix_s"] = float(re.search(r"resident-mm\s+([0-9.]+) s", prefill)[1])
    return (header["ctx"], header["cap"], header["requested"]), turns


def compare(reference, candidate):
    old, baseline = load(reference)
    new, trial = load(candidate)
    if old != new or len(baseline) != len(trial):
        raise ValueError("Inconsistent settings or missing turn")
    for left, right in zip(baseline, trial):
        for key in ("prompt_sha256", "output_sha256", "prompt_tokens", "completion_tokens"):
            if left[key] != right[key]:
                raise ValueError(f"Mismatched {key} in {reference}, {candidate}")
        if not (left["retrieved"] and right["retrieved"]):
            raise ValueError("Retrieval failed")
        yield left, right


def report(directories):
    if not directories or len(directories) % 2:
        raise ValueError("Supply pairs of reference and candidate directories")
    pairs = []
    for ref, tile in zip(directories[::2], directories[1::2]):
        pairs.extend(compare(ref, tile))
    for metric in ("first_text_s", "elapsed_s", "matrix_s"):
        cuts = []
        print(metric)
        for a, b in pairs:
            cuts.append(100*(1-b[metric]/a[metric]))
            print(f"{a['prompt_tokens']:5d} {a[metric]:8.3f} {b[metric]:8.3f} {cuts[-1]:+6.2f}%")
        print(f"Median reduction {median(cuts):+.2f}% across {len(cuts)} matched turns")


if __name__ == "__main__":
    report([Path(arg) for arg in sys.argv[1:]])
