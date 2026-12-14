# DeltaNet Q5_Kr16 CPU candidate

## Scope

The [prototype](dn-q5.md) identified a repeatable reduction in time spent on the QKV and Z pair. The production candidate shares activation quantization and one static OpenMP loop across the two projections. It reuses the existing R16 weights, unpacks two groups together and prefetches with T1. The activation buffers occupy 3,072 bytes on the stack. The engine includes no laboratory schedule or alternate weight format.

Set `Q38_DN_Q5_T1=1` for eligible non-speculative CPU serve turns. The default is off. With `COLI_TIMERS=1` the server reports the number of dispatched pairs at the end of a turn. The shape guard requires a single row, width 2,048, QKV output 8,192 and Z output 4,096. Both matrices must be resident GGML Q5_Kr16 without alternate buffers or activation statistics. The kernel requires the existing AVX2 R16 path. CUDA, Vulkan and Metal builds are excluded. Multi-session performance, other models and GPU execution remain unmeasured.

## Correctness

- The isolated patch applies to `JustVugg/colibri` dev at `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7`. It includes the environment registry entry, documentation and a checkpoint-free C test. The separate OpenMP registry change belongs to the fork only.
- The C test compares both projections byte for byte with two generic calls on unaligned data. It covers zero, alternating and varying activations and rejects incompatible shapes, types and statistics. Native runs passed at one and four threads, x86-64-v3 at two, and ASan/UBSan at four. The generic x86-64 build reported the expected skip.
- With five short prompts and 80 generated tokens each, both arms reproduced the original 99,328,000 FP32 logits by SHA-256 (`123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`). Each enabled request reported 1,106 calls, equal to 79 decode positions across 14 eligible layers.
- A separate fork build with the AVX2 router and QSA cache enabled retrieved all three codes in order on three 4,099-token requests per arm. Both arms matched across 59,596,800 FP32 logits (`290f9c30c929dabef54ca9cd86024d1671fc10481236941290a6d9b3e45f2ab3`). This run preceded the separate OpenMP registry fix and disabled automatic tuning. The 8K and 32K results in the earlier report apply only to the prototype.

## Reproduction

Use the fork at `469ebd74` with the upstream base available locally. Set MODEL to the absolute imported model directory and PATCH to the isolated patch outside the checkout. Use a fresh private directory on a volume with enough space for the builds and a temporary 400 MB logit file. The probes pin CPUs 0–3 and isolate usage accounting. Run on a quiet machine. Keep timed runs separate from builds and parity checks.

```bash
set -eu
umask 077
d=docs/experiments/qwen4-lunar-lake
r=$(mktemp -d)
python3 -B "$d/dn_local.py" "$r/up" --patch "${PATCH:?}"
python3 -B "$d/dn_local.py" "$r/fork"
for flag in 0 1; do
    python3 -B "$d/dn_verify.py" "$r/up/c" "${MODEL:?}" "$flag" --verify >"$r/parity$flag.jsonl"
    python3 -B "$d/dn_verify.py" "$r/fork/c" "$MODEL" "$flag" --combined --verify --depth 4 >"$r/fork$flag.jsonl"
done
for name in parity fork; do
    diff <(tail -1 "$r/${name}0.jsonl") <(tail -1 "$r/${name}1.jsonl")
done
python3 -B "$d/dn_series.py" "$r/times" --run "$r/up/c" "$MODEL"
python3 -B "$d/dn_engine.py" "$r/engine" --t1 --patch "$PATCH"
python3 -B "$d/dn_steps.py" build "$r"
python3 -B "$d/dn_control.py" "$r" "$MODEL"
```

The timing harness disables automatic OpenMP tuning so the pinned parent can run in strict environment mode. The fork additionally recognizes OMP_PROC_BIND and OMP_PLACES during re-execution. The original parent can reject these runtime settings in strict mode. The diagnostic build uses complementary schedules and checks the complete step sequence and output hashes. Keep logs and model-derived data outside the repository.
