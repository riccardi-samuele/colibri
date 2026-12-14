# OpenMP scheduling in Qwen4 single-stream decode

**Keep the existing worker schedule and runtime defaults.** The next isolated target is the Q6_Kr16 vocabulary projection. Its measured 10.99 ms/token is about 9.5% of the decode interval in the shape trace.

## Test boundary

This follow-up to the [battery investigation](dn-regression.md) uses the same Core Ultra 7 258V, four P cores (CPUs 0–3), Qwen4-35B-A3B-GSQ-RCO IQ3_XXS with Q8_0 n-grams, FP16 KV, 256 expert slots per layer, GCC 13.3 native CPU build and [isolated patch](dn-release.md). The T1 switch is off throughout. The timed workload is one repeated 35-token coding prompt with 80 generated tokens. Hash checks reject any change in generated text. Pooled throughput divides total measured intervals by summed decode time. Each request contributes 79 intervals. All rates are local observations.

The test harness disables automatic tuning. In this environment the GNU runtime reported spin count 1 with no override. The normal CPU hot-team path in [omp_tune.h](../../../c/omp_tune.h) sets 200,000, active waiting, close binding and core places when unset. These experiments isolate the count with binding disabled and check the runtime display in each process. They do not measure the full automatic profile. Spinning can consume CPU time without advancing inference.

## Exploratory sweep

Eight fresh processes ran in mirrored order. Each generated one warmup and three timed responses. The table shows pooled tokens/s for the three timed responses per process.

| Spin count | First pass | Reverse pass | Pooled | Mean sampled MHz |
| --- | ---: | ---: | ---: | ---: |
| Unset (reported 1) | 11.151 | 8.541 | 9.673 | 2,979 |
| 0 | 7.794 | 8.323 | 8.050 | 2,302 |
| 20,000 | 7.583 | 8.989 | 8.226 | 2,328 |
| 200,000 | 9.183 | 9.367 | 9.274 | 2,267 |

The very first process averaged 3,643 MHz and 92.5 °C on timed requests. The final process at the same setting averaged 2,315 MHz and 72.5 °C. Both observations are retained. The starting frequency makes this sweep unsuitable for selecting a winner.

## Decode profile

A separate instrumented build linked GNU wrappers around GOMP_parallel, GOMP_barrier and GOMP_loop_end. It recorded 726 four-worker regions, 334 serialized regions and 140 internal synchronization points per decode step. Of the 140, grouped experts accounted for 80, DeltaNet for 30 and attention for 30. Each setting below covers 237 post-warmup steps in one process. Timings are mean milliseconds per step.

| Measurement | Unset | 0 | 200,000 |
| --- | ---: | ---: | ---: |
| Decode | 107.689 | 114.397 | 91.979 |
| Four-worker regions, inclusive | 95.721 | 101.792 | 80.788 |
| Launch to first worker entry | 2.003 | 2.261 | 0.391 |
| Last arrival to first barrier exit | 0.254 | 0.273 | 0.037 |
| Last worker return to join completion | 2.981 | 3.205 | 0.339 |
| Mean arrival lag summed across stages | 7.688 | 9.347 | 2.663 |
| Largest quantized matmul region (391 calls) | 45.594 | 48.392 | 39.025 |
| Grouped expert region (40 calls) | 34.076 | 36.446 | 30.182 |
| Engine resident matmul timer | 42.651 | 45.560 | 34.632 |
| Engine routed expert timer | 37.806 | 40.327 | 33.439 |
| Engine output head timer | 10.542 | 10.992 | 10.000 |
| Engine expert read timer | 0.000 | 0.000 | 0.000 |

The rows overlap. The lag metric sums the mean gap to the last worker at each barrier and region end. It overlaps useful work and can include descheduling. The release metric excludes waiting for slower workers. The wrappers add clock reads and bookkeeping. Frequencies across the three profiles averaged 2,628, 2,477 and 2,777 MHz. The profiles identify where time goes. They cannot establish a causal speedup. At the high spin count the measured launch, barrier-release and join intervals together account for about 0.77 ms of 91.98 ms. Even eliminating those intervals entirely would leave most work in matrix products.

## Whole-expert scheduling

The [experimental export](omp_owner.py) runs gate, up, activation quantization and down for a single expert on one worker. This removes two internal synchronization points per layer and changes work granularity. It reuses the original row kernels and reduction order. It only targets loaded single-row GGML expert waves with width 2,048 and intermediate width 512. The scheduled build never enters the upstream patch.

The five-prompt comparison reproduced the parent SHA-256 over 99,328,000 FP32 logits. All 50 diagnostic completions matched the reference text and executed 3,160 eligible waves each. The two warmups preceded the same eight A/B and four A/A blocks as the battery investigation. Spin was unset. In these logs mode 4 selects whole experts and mode 0 selects the original row schedule. No DeltaNet override was enabled.

The trial reduced routed phase time in seven of eight blocks. Pooled phase time fell from 41.442 to 40.735 ms/token (−1.71%). Pooled decode throughput fell from 8.691 to 8.633 tokens/s (−0.67%). Only three blocks improved throughput. Placebo throughput changed by −5.26% to +10.07%. The laptop switched from battery to AC in the first A/B block. Across the seven entirely AC blocks, routed time fell 1.29% and pooled throughput fell 0.97%. Keep the existing row schedule. The smaller number of barriers did not deliver a reliable end-to-end gain.

## Spin count confirmation

The production binary ran eight more fresh processes on AC in ABBA BAAB order. A set the count to 1 and B set it to 200,000. Each arm includes 12 timed responses. The spin count was the only requested configuration change. No timed process incurred a major server page fault.

| Spin count | Median tok/s | Pooled tok/s | Mean MHz | Mean CPU seconds per wall second | Mean scheduler wait per wall second |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.999 | 7.954 | 2,357 | 2.82 | 0.348 |
| 200,000 | 9.377 | 7.905 | 2,266 | 3.80 | 0.196 |

Throughput changed by +21.69% and −17.58% in the two blocks, giving −0.62% pooled. Two trial requests ran at 5.08 and 4.75 tokens/s with summed thread queue waits of 0.79 and 0.76 seconds per wall second. The highest-throughput trial requests had ratios near 0.02. These associations do not isolate background load from scheduling effects. Leave the existing OpenMP defaults in place. The battery current sensor during charging does not measure system input power, so ignore the AC watt field in the diagnostics.

## Static R16 products

Disassembly of the dominant GCC region in the timing build shows a call to `gq_r16_rows`. A separate [shape trace](omp_r16.py) timed that static loop in [ggml_quants.h](../../../c/ggml_quants.h) with 200,000 spins on AC. The three timed completions averaged 8.606 tokens/s pooled, about 116.2 ms per decode interval. Exactly 391 calls per token covered 15 shapes and consumed 48.598 ms/token in total. This is a separate instrumented process. The percentages below use only those 48.598 ms as denominator.

| Format | Input | Output | Calls/token | ms/token | R16 share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q6_Kr16 | 2,048 | 248,320 | 1 | 10.988 | 22.61% |
| Q5_Kr16 | 2,048 | 8,192 | 17 | 6.0356 | 12.42% |
| IQ4_XSr16 | 2,048 | 8,192 | 16 | 4.4841 | 9.23% |
| Q8_0r16 | 8,192 | 256 | 80 | 4.3072 | 8.86% |
| Q8_0r16 | 256 | 8,192 | 80 | 4.1448 | 8.53% |
| Q5_Kr16 | 4,096 | 2,048 | 20 | 3.8229 | 7.87% |
| Q5_Kr16 | 2,048 | 4,096 | 14 | 2.5098 | 5.16% |
| Q8_0r16 | 2,048 | 512 | 80 | 2.4822 | 5.11% |
| Q4_Kr16 | 2,048 | 8,192 | 7 | 2.2549 | 4.64% |
| Q6_Kr16 | 4,096 | 2,048 | 9 | 1.8865 | 3.88% |
| IQ4_XSr16 | 2,048 | 4,096 | 10 | 1.6154 | 3.32% |
| Q8_0r16 | 512 | 2,048 | 40 | 1.2765 | 2.63% |
| Q4_Kr16 | 2,048 | 4,096 | 6 | 1.1272 | 2.32% |
| Q4_Kr16 | 4,096 | 2,048 | 7 | 1.0923 | 2.25% |
| IQ4_XSr16 | 4,096 | 2,048 | 4 | 0.5702 | 1.17% |

The Q6_Kr16 output projection is the largest individual call. Halving its time with everything else fixed would take this trace from 8.61 to approximately 9.03 tokens/s. That is a sensitivity estimate. Before changing the kernel, compare its weight traffic with measured sustained memory bandwidth and check full-logit equality. The Q8_0r16 8,192→256 and 256→8,192 shapes together cost 8.452 ms/token. They match the gated residual projections in `q38_gr_read`. Shape aggregation alone cannot identify individual weight addresses. The grouped expert row kernels run outside this static loop and remain a separate large target.

## Reproduction

Use the fork revision containing this study on the tested Linux host. The scripts use the four-core affinity, telemetry paths and prompt in [dn_session.py](dn_session.py). They require GCC, libgomp, GNU binutils, Python 3 and the pinned upstream base `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7` available locally. Set MODEL to the absolute imported model directory and PATCH to the isolated seven-file DeltaNet patch. Choose an external volume with room for four CPU exports and temporary logit capture. Run sequentially. The environment checker expects the tested host's displayed count of 1 for the unset runtime. The shape and wave checks are model-specific.

```bash
set -eu
umask 077
d=docs/experiments/qwen4-lunar-lake
r=$(mktemp -d)
unset OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT GOMP_SPINCOUNT
python3 -B "$d/dn_local.py" "$r/up" --patch "${PATCH:?}"
bash "$d/omp_sweep.sh" "$r/up/c" "${MODEL:?}" "$r/spin"
python3 -B "$d/omp_stats.py" "$r/spin"
bash "$d/omp_profile.sh" "$PATCH" "$MODEL" "$r/omp"
python3 -B "$d/omp_stats.py" "$r/omp" --profile
bash "$d/omp_owner.sh" "$PATCH" "$MODEL" "$r/owner"
python3 -B "$d/omp_owner_stats.py" "$r/owner"
bash "$d/omp_sweep.sh" "$r/up/c" "$MODEL" "$r/confirm" confirm
python3 -B "$d/omp_stats.py" "$r/confirm" --confirm
mkdir "$r/r16"
python3 -B "$d/omp_r16.py" "$r/r16/engine" "$PATCH"
GOMP_SPINCOUNT=200000 OMP_DISPLAY_ENV=VERBOSE python3 -B "$d/dn_session.py" "$r/r16/engine/c" "$MODEL" --production 0 >"$r/r16/run.jsonl" 2>"$r/r16/run.err"
python3 -B "$d/omp_r16_stats.py" "$r/r16"
(cd "$d" && python3 -B -m unittest test_dn_session test_omp_stats test_dn_control test_dn_stats)
```
