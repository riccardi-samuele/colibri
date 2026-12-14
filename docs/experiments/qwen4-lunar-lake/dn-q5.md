# DeltaNet QKV and Z on Lunar Lake

## Scope and correctness

This experiment targets the Qwen4-35B-A3B GSQ-RCO IQ3_XXS CPU path on an Intel Core Ultra 7 258V. It uses disposable exports of upstream dev ee60884ecadbae477f9b3fc0a7b9e61bd78441f7. The fork's production dispatcher is unchanged.

Of 30 DeltaNet QKV projections per decode step, 14 use Q5_Kr16 at layers 8, 10, 12, 13, 14, 16, 17, 18, 20, 21, 22, 24, 25 and 28. Each takes the same 2,048-element FP32 input as a Q5_Kr16 Z projection. QKV has 8,192 outputs and Z has 4,096. Together those 14 pairs read 247,726,080 weight bytes per step. The remaining 10 IQ4_XSr16 and 6 Q4_Kr16 layers, prefill, recurrence, attention, expert routing and vocabulary projection are outside the change.

The [capture](dn_build.py) checks layer order by weight address. Five short prompts yielded 395 decode steps and 5,530 pairs. The [replay](dn_replay.c) checked every output of every variant against the engine, **67,952,640 FP32 values per variant**. All matched bit for bit. Capture and mode 4 in the [engine](dn_engine.py) each reproduced all 400 sampled logit vectors from the unmodified parent (99,328,000 FP32 values, SHA-256 `123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`). Each mode 4 request ran the candidate 1,106 times.

The [unit test](dn_test.c) covers 524,288 combinations of low byte, high byte and bit position, plus 512 groups with 64 starting offsets, exact allocation ends, finite scales, random data, zero and alternating activations and extreme code patterns. GCC 13.3 and Clang 18.1.3 passed with native AVX-VNNI and Haswell AVX2 targets on this CPU. GCC AddressSanitizer and UndefinedBehaviorSanitizer passed on the group test. GCC warned about an aggressive loop optimization in the upstream gq_lane_sums scalar remainder when building replay. This 2,048-wide input has zero remainder. The checks do not cover every compiler, matrix shape or CPU.

## Kernel comparison

The [kernel](dn_kernel.h) shares one activation quantization and one static OpenMP loop between two unequal matrices. Adjacent groups use different nibbles of the same low plane and neighboring bits of the same high plane. Two independent integer dot products reuse those loads. The activation correction is computed once per group of 32 input elements. FP32 scales and minimum terms retain the original FMA order. Mode 4 prefetches all 45 cache lines of the following 2,880-byte block into L1, staying inside the current 16-row group. Mode 5 instead stores one byte per code, adding 126 MiB if replacing both original matrices.

Four threads pinned to CPUs 0–3, performance profile, AC power. Each step runs all six arms over the same 14 pairs. A balanced rotation changes the order. The first six warmup steps are excluded. Absolute medians use all 395 steps. Time changes use 65 complete six-step blocks, excluding the last five steps only from paired analysis. The replay streams weights consecutively. In the full model other work intervenes between layers.

| Mode | Work | Median ms per step | Paired time change | Faster blocks |
|---|---|---:|---:|---:|
| 0 | Separate upstream calls | 7.078 | reference | — |
| 1 | Fused, generic rows | 6.935 | −3.65% | 43/65 |
| 2 | Fused, fixed dimensions | 6.920 | −3.92% | 44/65 |
| 3 | Paired integer dots | 6.707 | −9.00% | 58/65 |
| 4 | Paired dots and L1 prefetch | 5.300 | −25.39% | 65/65 |
| 5 | Expanded codes | 7.644 | +2.32% | 25/65 |

Stock QKV alone took 4.639 ms and Z alone took 2.397 ms by separate medians. Mode 4 measures the fused pair. The combined improvement cannot be assigned to QKV alone. Stock replay includes three clock reads per layer for attribution. All full-model comparisons time the two paths at identical boundaries.
