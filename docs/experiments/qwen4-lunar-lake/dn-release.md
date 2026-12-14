# DeltaNet Q5_Kr16 CPU candidate

## Scope

The [prototype](dn-q5.md) identified a repeatable reduction in time spent on the QKV and Z pair. The production candidate shares activation quantization and one static OpenMP loop across the two projections. It reuses the existing R16 weights, unpacks two groups together and prefetches with T1. The activation buffers occupy 3,072 bytes on the stack. The engine includes no laboratory schedule or alternate weight format.

Set `Q38_DN_Q5_T1=1` for eligible non-speculative CPU serve turns. The default is off. With `COLI_TIMERS=1` the server reports the number of dispatched pairs at the end of a turn. The shape guard requires a single row, width 2,048, QKV output 8,192 and Z output 4,096. Both matrices must be resident GGML Q5_Kr16 without alternate buffers or activation statistics. The kernel requires the existing AVX2 R16 path. CUDA, Vulkan and Metal builds are excluded. Multi-session performance, other models and GPU execution remain unmeasured.

## Correctness

- The isolated patch applies to `JustVugg/colibri` dev at `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7`. It includes the environment registry entry, documentation and a checkpoint-free C test. The separate OpenMP registry change belongs to the fork only.
- The C test compares both projections byte for byte with two generic calls on unaligned data. It covers zero, alternating and varying activations and rejects incompatible shapes, types and statistics. Native runs passed at one and four threads, x86-64-v3 at two, and ASan/UBSan at four. The generic x86-64 build reported the expected skip.
- With five short prompts and 80 generated tokens each, both arms reproduced the original 99,328,000 FP32 logits by SHA-256 (`123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`). Each enabled request reported 1,106 calls, equal to 79 decode positions across 14 eligible layers.
- A separate fork build with the AVX2 router and QSA cache enabled retrieved all three codes in order on three 4,099-token requests per arm. Both arms matched across 59,596,800 FP32 logits (`290f9c30c929dabef54ca9cd86024d1671fc10481236941290a6d9b3e45f2ab3`). This run preceded the separate OpenMP registry fix and disabled automatic tuning. The 8K and 32K results in the earlier report apply only to the prototype.
- `PYTHONNOUSERSITE=1 make -j6 -C c check` passed on the patched upstream export, including the portable build, C tests and Python suite (4,009 tests, 579 skipped). The initial run caught a manually listed test header, fixed by using generated dependencies. It also exposed a user-installed hf_xet tracing initialization error reproduced on the unmodified parent. The successful run excluded user-site packages. No installed dependency or upstream test was changed to suppress that error.

## Performance

See the [battery replication and worker placement study](dn-regression.md) for the reverse process order, per-request telemetry and the submission decision.

### Server throughput

Intel Core Ultra 7 258V, CPUs 0–3, four threads, 32 GB LPDDR5X, Kingston OM8PGP41024Q-AA NVMe, Ubuntu 24.04.5, GCC 13.3 native. Qwen4-35B-A3B-GSQ-RCO IQ3_XXS with Q8_0 n-grams, FP16 KV, speculative decoding disabled. The performance profile was selected at each process start.

Each series used eight fresh uninstrumented server processes. Each process ran one warmup and three measured 80-token completions. A is off and B is on. The 35-token prompt and completion hashes matched across all 64 requests. Medians use 12 timed completions per arm per series. Each block compares equal token counts using summed reciprocal rates. Power source was sampled at process launch.

| Series | A median tok/s | B median tok/s | ABBA change | BAAB change |
| --- | ---: | ---: | ---: | ---: |
| AC | 8.3235 | 9.0115 | −0.95% | +14.12% |
| Battery | 7.3340 | 5.9975 | −24.83% | −4.54% |

The AC result is inconclusive. The battery result is an observed regression in both blocks. Timed rates on battery ranged from 2.414 to 8.965 tokens/s. The two series ran at different times with uncontrolled host load and thermal state. They cannot establish a causal power-source effect. Keep T1 opt-in. Before proposing a default change, repeat whole requests under stable load with randomized process order, concurrent A/A controls, frequency, temperature and power telemetry.

### Matched decode positions

A diagnostic build measured four additional coding prompts. Each session had 36 completions of 80 tokens, including one warmup per prompt. For each of eight A/B pairs the two completions used complementary schedules across the same 79 forward positions. Eight A/A pairs kept the original path throughout, with the same grouping procedure. This gives 632 positions per arm for each comparison. Values below are medians of the eight paired time changes. Negative values mean less time.

| Session | A/A forward | A/A QKV + Z | A/B forward | A/B QKV + Z |
| --- | ---: | ---: | ---: | ---: |
| Concurrent build on efficiency cores | −0.212% | −2.197% | −1.668% | −35.375% |
| Repeat without concurrent build | +0.165% | −0.053% | −2.358% | −30.717% |

In the repeat all eight A/B forward comparisons improved, ranging from −3.585% to −1.988%. A/A forward changes ranged from −0.260% to +0.633%. All eight projection comparisons improved in both sessions. Only five of eight forward comparisons improved under competing load. Output hashes matched across all repetitions of each task. The diagnostic build uses automatic OpenMP tuning and non-strict mode. Its upstream registry warns about OpenMP placement and an unavailable fork router setting. Both arms share the same process. These timings exclude prompt processing and server overhead.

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
