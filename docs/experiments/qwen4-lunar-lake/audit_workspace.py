"""Compare the CPU attention allocation floor to the pinned Qwen4 planner."""
import csv
import os
from pathlib import Path
import sys


def attention_bytes(c, rows, end):
    """Count simultaneous heap payloads near the end of one full text segment."""
    if not 0 < rows <= end:
        raise ValueError("Invalid segment")
    h = c["hidden_size"]
    q, kv, d = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    iq, ik, width = c["indexer_n_heads"], c["indexer_kv_heads"], c["indexer_head_dim"]
    ratio = c["indexer_compress_ratio"]
    outer = h * (c["hc_count"] + 2) + c["hc_count"]
    projections = (3*q + 2*kv)*d + (iq+ik)*width
    # qidx, selected, nblk and nsel. Each float or int occupies four bytes.
    selection = iq*width + c["indexer_budget"] + ratio - 1 + 2
    rank = 8*rows*(end//ratio)
    return rank, rank + 4*rows*(outer + projections + selection)


def report(source, model):
    sys.path.insert(0, str(source.resolve()))
    import family_registry as fr
    from resource_plan import _engine_state_bytes

    resolved = fr.resolve_model(model.resolve())
    if resolved.descriptor.id != "qwen38":
        raise ValueError("Expected the qwen38 engine")
    writer = csv.writer(sys.stdout)
    writer.writerow(["segment", "end", "kv_and_ids", "rank", "attention_floor", "workspace"])
    for segment in (512, 1024, 2048, 8192):
        os.environ["COLI_PROMPT_SEGMENT"] = str(segment)
        for end in (32768, 65536, 131072, 262144, 1048576):
            geometry = fr.planner_geometry(resolved, end)
            state = _engine_state_bytes("qwen38", geometry.context_state_bytes, {"Q38_KV": "f16"},
                                        geometry.halved_state_bytes)
            rank, floor = attention_bytes(resolved.family_config, segment, end)
            writer.writerow([segment, end, state, rank, floor, geometry.workspace_bytes])


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
