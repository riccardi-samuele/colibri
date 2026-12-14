# Q6_Kr16 vocabulary projection and prefetch on Lunar Lake

The [follow-up context study](q6-context.md) tests both T1 variants in the full model through 32K.

**The paired T1 kernel reduced median matched head time by 28.4% and forward time by 2.83%.** The larger whole-request change is confounded by host load.

## Scope

This extends the [initial head study](q6-head.md) after the [OpenMP trace](omp-decode.md) measured 391 static R16 products per token. The output head alone multiplies one 2,048-element activation by 248,320 rows. The packed matrix is 417,177,600 bytes. The target is a native GCC 13.3 CPU build on the Intel Core Ultra 7 258V with AVX2 and AVX-VNNI. Tests use CPUs 0–3, four OpenMP workers and the same Qwen4-35B-A3B-GSQ-RCO IQ3_XXS checkpoint with Q8_0 n-grams. The upstream base is `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7`. All experimental changes stay in lab files and temporary exports.

## Replay design

Use the original captured head weights, 400 aligned activation vectors and 400 sampled logit vectors. Before timing, check the parent logits SHA-256 against `123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`. The [replay](q6_replay.c) compares every output with the parent by memcmp, including warmups. Each projection arm must match 99,328,000 FP32 values per series. The rotation balances eight projection modes over eight inputs. One mode repeats stock as a placebo. Eight warmup inputs are excluded. Compare sums of elapsed times within each eight-input block, then report the median percentage change across 50 blocks. All projection times include quantizing the activation.

The scan sums every 32-bit word of the same matrix on the same team, checking its checksum on each pass. It runs last after each input. Bandwidth is matrix bytes divided by median elapsed time in decimal GB/s. This measures effective weight throughput. It excludes other traffic and is neither a DRAM counter nor an upper bound on the memory subsystem.

## What changed

The [paired kernel](q6_pair.h) loads each packed low plane for two sub-blocks together. It initializes the integer dot products with the zero-point correction, unpacks each high plane and retains the original FP32 accumulation order. It reads the existing layout with no extra weight copy. The T1 version requests data every 64 bytes in the following 3,360-byte block within the current group. The last block issues no prefetch. The [isolation test](q6_prefetch.py) extracts the upstream AVX2 kernel and inserts just the selected hints into its block loop, using a fixed-shape entry point. This controls for the arithmetic change within the limits of separate compiler code generation.

## Results on captured inputs

| Run | Spin count | Stock ms | Paired T1 ms | Median time change | Faster blocks | Stock GB/s | Paired T1 GB/s | Scan GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial | 200,000 | 8.211 | 5.919 | −27.94% | 50/50 | 50.81 | 70.48 | 79.10 |
| Short spin | 1 | 9.481 | 6.666 | −28.50% | 50/50 | 44.00 | 62.58 | 69.62 |
| Repeat | 200,000 | 10.074 | 6.947 | −27.52% | 50/50 | 41.41 | 60.05 | 68.09 |
| Hint comparison 1 | 200,000 | 11.480 | 8.222 | −26.10% | 50/50 | 36.34 | 50.74 | 59.39 |
| Hint comparison 2 | 200,000 | 9.154 | 6.393 | −29.24% | 50/50 | 45.58 | 65.26 | 75.07 |

In the first three runs paired arithmetic without hints was 3.19–5.96% slower by median block. T0 with paired arithmetic saved 20.82–25.02%. Dynamic scheduling in groups of 8 or 32 did not consistently improve the stock computation. The five placebo medians ranged from −0.49% to +1.08%.

| Fixed-shape upstream arithmetic | Hint comparison 1 | Hint comparison 2 |
| --- | ---: | ---: |
| T1 one block ahead, stride 64 | −25.12% | −25.26% |
| T1 two blocks ahead, stride 64 | −18.88% | −21.29% |
| T1 one block ahead, stride 128 | −6.27% | −6.96% |
| T1 one block ahead, stride 256 | −5.00% | −4.88% |
| T0 one block ahead, stride 64 | −12.16% | −16.35% |

Against the simpler one-block T1 variant, paired T1 saved a further 3.43% and 4.10% by median block, winning 32/50 and 41/50 blocks. Paired T1 was selected for the full-model test. Repeated inputs and adjacent blocks share machine state. The 250 wins describe these runs without assuming independent trials.

## Whole requests

The [temporary engine](q6_engine.py) switches only the 79 single-token head calls per 80-token request. Prompt processing stays on the upstream path. The limit is a single non-speculative CPU stream. This build excludes the other fork optimizations. The [verification gate](q6_session.sh) required the same 400-vector SHA-256 as stock and 79 candidate calls on each of five prompts before timing. Both checks passed.

The [session](q6_session.py) uses the [same crossover](dn-regression.md) with one resident process, spin count 200,000, no automatic tuning, no per-worker binding, FP16 KV and expert cap 256. Two warmups precede eight A/B blocks and four stock A/A blocks. Each A/B block contains two stock and two candidate requests in ABBA or BAAB order. Every response matched the reference hash for the 35-token coding prompt. The 32 A/B requests ran on AC without major server page faults. Decode throughput uses the 79 intervals from first to last token. The table shows pooled rates from equal token counts, response medians and mean time per interval.

| Arm | Pooled tok/s | Median tok/s | Head ms | Remaining ms | Mean MHz | Scheduler wait / wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 8.179 | 8.367 | 11.581 | 110.681 | 2,377 | 0.203 |
| Paired T1 | 9.462 | 9.578 | 7.874 | 97.812 | 2,500 | 0.112 |

Head time improved in eight of eight blocks, with a pooled reduction of 32.01%. The observed pooled throughput change was +15.68%. Stock-only contrasts ranged from −10.64% to +45.52%. The candidate ran at higher sampled frequencies with less scheduler wait. It saved 3.707 ms directly in the head while the remainder changed by another 12.869 ms. Holding the baseline remainder fixed gives an estimated +3.13% throughput effect from the head alone. This is a sensitivity calculation. Do not extrapolate the observed +15.68% to a deployment.

## Matched decode positions

A [second export](q6_steps.py) alternated the kernels inside each response on four other coding tasks. The [control schedule](dn_control.py) runs 36 completions including one warmup per task, eight stock/stock pairs and eight complementary stock/trial pairs. Each arm sees exactly the same 632 decode positions in each comparison. The probe checked the complete step order, one projection call per forward and matching completion hashes within each task. This diagnostic requested close binding and core places with 200,000 spins. The runtime confirmed close binding. The pinned engine's non-strict registry warned about OpenMP placement and the unavailable fork router setting. Both arms share the same process and do not include the fork router.

| Median paired time change | Forward | Head |
| --- | ---: | ---: |
| Stock vs stock | +0.102% | +0.309% |
| Paired T1 vs stock | −2.830% | −28.401% |

All eight head comparisons improved, from −29.30% to −27.24%. Seven of eight forward comparisons improved, with changes from −5.42% to +0.79%. The placebo forward range was −0.12% to +1.00%. Across the 632 positions per arm, mean head time went from 10.550 to 7.569 ms. Mean forward time went from 98.945 to 96.487 ms. The latter corresponds to about +2.55% in the reciprocal of mean forward time. This timing excludes prefill and server overhead.

**Decision.** Advance the head to production validation. Keep the candidate isolated until a narrow dispatch has passed a comparison against the simpler prefetch-only path in the full model, long-context checks and a portable build. No 4K, 8K or 32K claim follows from these short runs. The measured result supports a modest single-stream improvement on this host. It cannot establish a universal gain on other processors.

GCC issued the same aggressive-loop warning in the existing scalar tail of `gq_lane_sums` as in the original replay. This width divides evenly into vector iterations. Both replay binaries passed eight measured inputs plus eight warmups with four threads under AddressSanitizer and UndefinedBehaviorSanitizer. These checks cover the sampled shape only.

## Reproduction

Run in the fork root on the tested host. Set MODEL to the absolute imported model directory and CAP to the aligned capture from the [first study](q6-head.md), containing `c/`, `input`, `weight` and `logits`. Use a private scratch directory outside the clone on an executable volume with room for builds and a temporary 400 MB logit file. The probes use Linux CPU affinity and the laptop's ACAD and BAT1 telemetry paths. The battery current field while charging does not measure system input power.

```bash
set -eu
umask 077
d=docs/experiments/qwen4-lunar-lake
r=$(mktemp -d)
unset DN_ORDER DUMP OMP_PROC_BIND OMP_PLACES OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT
echo "123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81  ${CAP:?}/logits" | sha256sum -c -
gcc -O3 -march=native -fopenmp -I"$CAP/c" "$d/q6_replay.c" -lm -o "$r/replay"
for run in primary s1 s200000; do
    spin=200000
    if [ "$run" = s1 ]; then spin=1; fi
    (cd "$CAP" && OMP_NUM_THREADS=4 GOMP_SPINCOUNT=$spin taskset -c 0-3 "$r/replay" 400) >"$r/$run.csv"
    python3 -B "$d/q6_stats.py" "$r/$run.csv"
done
python3 -B "$d/q6_prefetch.py" "$CAP/c" "$r/q6_generated.h"
gcc -O3 -march=native -fopenmp -DHQ_COMPARE -I"$r" -I"$CAP/c" "$d/q6_replay.c" -lm -o "$r/compare"
for i in 1 2; do
    (cd "$CAP" && OMP_NUM_THREADS=4 GOMP_SPINCOUNT=200000 taskset -c 0-3 "$r/compare" 400) >"$r/prefetch-$i.csv"
    python3 -B "$d/q6_stats.py" --prefetch "$r/prefetch-$i.csv"
done
python3 -B "$d/q6_engine.py" "$r/engine" 5
bash "$d/q6_session.sh" "$r/engine/c" "${MODEL:?}" "$r/session"
python3 -B "$d/q6_session.py" "$r/session"
python3 -B "$d/q6_steps.py" "$r/engine/c" "$r/control" "$MODEL"
(cd "$d" && python3 -B -m unittest test_q6_stats test_q6_session test_dn_session test_omp_stats)
```
