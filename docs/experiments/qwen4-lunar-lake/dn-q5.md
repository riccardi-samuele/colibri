# DeltaNet QKV and Z on Lunar Lake

This page records the prototype at `9aea0743`. See the [production candidate](dn-release.md) for the current switch, validation and reproduction steps.

**On the tested laptop, the T1 kernel cut the targeted pair time by about 30% and matched-position forward time by 1.72–2.30%.** Full-request TPS remained sensitive to system load. See the [local CPU build](#local-cpu-server) and [power-source comparison](#power-source).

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

## Whole requests with mode 4 (T0 hint)

The [crossover](dn_cross.py) uses the same process, prompt and model for 18 requests at each depth. Two warmups (A then B) precede ABBA, BAAB, ABBA, BAAB. A is stock and B is mode 4. Each request runs 79 decode forwards after the first token for short prompts, or 63 for retrieval. The [checks](dn_check.py) verify 14 targeted calls per forward and identical completion hashes. All retrieval completions returned the three codes in order with the full prompt present. The first 4K run stopped after 12 requests with a termination signal. The complete restart is the only 4K series used below.

Absolute TPS columns are separate medians. Paired TPS changes use equal token counts divided by summed elapsed time per arm in each block, then the median change across blocks. These estimators can have different signs. No timed requests were trimmed within the completed series. The other phase columns show how much measured times changed elsewhere in the engine.

| Prompt tokens | Stock TPS | T0 TPS | Paired TPS change | Q5 pair time | Routed expert time | Vocabulary time |
|---:|---:|---:|---:|---:|---:|---:|
| 35 | 11.157 | 9.598 | −6.90% | −16.51% | +11.62% | +4.13% |
| 4,099 | 9.123 | 10.515 | +9.90% | −26.76% | −9.50% | −5.50% |
| 8,195 | 5.197 | 6.694 | −2.59% | −23.24% | +3.49% | +2.09% |
| 32,772 | 8.740 | 7.690 | −4.37% | −19.80% | +7.16% | +3.59% |

The targeted work took less time in all 16 blocks. Overall TPS rose in seven blocks and fell in nine. At 8K the four throughput changes were −17.54%, +41.14%, −5.39% and +0.21%. Other processes shared the laptop throughout the study. A compiler or replay smoke check also ran on efficiency cores during parts of the long prefills. The data cannot distinguish external interference, power and frequency changes, and secondary cache effects. Do not rank context depths by absolute speed from these runs.

## Prefetch sensitivity

The [second replay](dn_tune.py) uses the same 14 pairs and 120 sampled steps per thread count. Each entry is the median change in pair time against separate stock calls over 20 blocks. All alternative arms fuse activation quantization and use fixed dimensions. The first alternative retains upstream unpacking and adds a T0 prefetch. The others use the paired dots. T0 and T1 are locality hints. Actual cache residency was not measured.

| Threads in run order | Existing dots + T0 | Paired T0 | T0 two blocks ahead | Paired T1 | T0 every other line |
|---:|---:|---:|---:|---:|---:|
| 4 | −13.58% | −25.30% | −19.29% | −31.07% | −5.17% |
| 8 | −24.73% | −23.23% | −17.04% | −24.07% | −7.69% |
| 2 | −18.35% | −24.33% | −19.32% | −32.87% | −3.80% |
| 6 | −14.62% | −9.97% | −4.04% | −20.72% | +5.12% |
| 4 | −22.64% | −30.52% | −25.67% | −36.82% | −7.80% |

The T1 variant won 39/40 blocks against stock on four threads and retained the original weight layout. It was selected after these measurements for a separate short-prompt test. Thread counts ran sequentially under changing load.

## Matching token positions

The [step experiment](dn_steps.py) varies the implementation within each response. After one stock warmup, each pair of requests uses a deterministic random sequence of ABBA or BAAB quartets truncated to 79 forwards and its complement. Each arm sees exactly the same 79 token positions per pair. This yields 632 timed forwards per arm across eight pairs. The timing brackets q38_spec_step, excluding sampling and text delivery. No speculative steps are enabled. All 14 layer calls are checked in every forward. Pair percentages below are medians of eight ratios, while absolute times are pooled means. Rapid alternation reduces sensitivity to slow changes in background load, but shares power and cache conditions across arms.

The short T0 forward median changed by −1.10% (7/8 wins) and the projection pair by −21.63%. A T1 build on an efficiency core overlapped part of that trial. T1 was then evaluated separately. Its five short requests reproduced all 99,328,000 logits, byte for byte. Its short whole-request run used the same protocol as T0. For the long T1 trials, each depth uses 35 requests of 80 generated tokens. These include the same 18 whole-request comparisons with per-step tracing followed by 17 requests for the matched-position analysis. The T0 long trials used 64 generated tokens. Compare each arm against its own control.

| T1 prompt tokens | Stock forward ms | T1 forward ms | Paired forward time | Faster pairs | Q5 pair time |
|---:|---:|---:|---:|---:|---:|
| 35 | 82.898 | 81.026 | −2.30% | 8/8 | −30.34% |
| 4,099 | 131.363 | 126.460 | −1.76% | 7/8 | −30.08% |
| 8,195 | 105.488 | 103.572 | −1.89% | 8/8 | −30.32% |
| 32,772 | 174.823 | 170.716 | −1.72% | 7/8 | −30.58% |

The code-level improvement held across 32/32 paired projection comparisons, and 30/32 matched forward comparisons favored T1. A forward excludes sampling, transport and prompt processing. The 1.72–2.30% reduction in paired forward time gives a better sense of the potential gain than the isolated kernel percentage. It is not a guarantee of application throughput.

| T1 prompt tokens | Stock TPS median | T1 TPS median | Median paired TPS change | Four block changes |
|---:|---:|---:|---:|---|
| 35 | 10.836 | 12.062 | +9.82% | +13.40%, +12.81%, +4.63%, +6.82% |
| 4,099 | 8.419 | 9.042 | −1.28% | +1.15%, −3.72%, +137.08%, −8.80% |
| 8,195 | 9.353 | 9.053 | +3.94% | −11.26%, −3.84%, +11.72%, +12.28% |
| 32,772 | 6.040 | 6.075 | +10.16% | +19.36%, +80.82%, −9.93%, +0.97% |

All long requests retrieved the three codes in order with equal hashes within each depth. Large changes in untouched phases accompanied the outliers. For example, the other resident projections took 69.65% less time in the third 4K block. Keep T1 opt-in pending more controlled whole-request evidence. These runs do not establish an absolute throughput maximum or a path to 30 TPS.

## Power source

The laptop switched to battery during the T1 32K prefill. All 96 five-second samples after the first completion through the last completion showed battery operation. The performance profile stayed active. On battery and after reconnecting AC, intel_pstate reported maximum performance 100%, turbo allowed, CPU 0 EPP performance and a 4.7 GHz policy ceiling. These are configuration readings, not a sustained clock guarantee.

After 32K, the same four-thread 120-step replay took 5.046 ms median for T1 on battery. AC was connected during the next run, which is excluded. Immediately afterward the three AC runs measured 3.801, 3.914 and 3.858 ms. Stock measured 7.489 ms on battery and 5.634, 5.773 and 5.832 ms on AC. The warm T1 projection time was about 24% shorter after reconnection. There was only one transition and background work and thermals were uncontrolled. The comparison cannot assign a causal percentage to AC or predict the change in full-model TPS.

## Local CPU server

The [prototype build](https://github.com/riccardi-samuele/colibri/blob/9aea07435ebdc7cb9ba6118bceff4d4e70fcc423/docs/experiments/qwen4-lunar-lake/dn_local.py) targets the native Lunar Lake CPU and the single-request server path in the pinned export. It uses T1 for eligible Q5 pairs during decode when Q38_DN_Q5_T1=1. It leaves the original application and the default path unchanged. Its first matching call prints `[dn] Q5_Kr16 T1 active on CPU QKV and Z`. The uninstrumented local server passed the same five-prompt logit comparison with the switch both enabled and disabled. All timing results above come from the instrumented builds. The experimental build is for this host and single-stream CPU profile. It does not validate multi-session, speculative, Vulkan or other model paths.

## Reproduction

Use the scripts at `9aea0743` throughout this historical procedure. Later versions changed the server instrumentation and capture checks. Run from the fork root with MODEL set to an absolute imported model directory. Use a fresh private directory outside the clone for the model-derived files. The capture writes once to a new export. Repeating it in the same directory appends data and fails replay size checks. The trace and timing commands are separate. Unset DUMP before starting.

```bash
set -e
unset DUMP
d=docs/experiments/qwen4-lunar-lake
r=$(mktemp -d)
git archive 9aea0743 "$d" c/tools | tar -xf - -C "$r"
d="$r/$d"
python3 -B "$d/dn_build.py" "$r/capture"
DUMP="$r/logits" python3 -B "$d/decode_probe.py" "$r/capture/c" "${MODEL:?}" ref "$r/ref.usage" \
    >"$r/ref.jsonl" 2>"$r/ref.err"
sha256sum "$r/logits"
gcc -O3 -march=native -fopenmp -I"$r/capture/c" "$d/dn_replay.c" -lm -o "$r/replay"
(cd "$r/capture/c" && OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close \
    taskset -c 0-3 ../../replay 395) >"$r/primary.csv"
python3 -B "$d/dn_stats.py" "$r/primary.csv"

gcc -O1 -march=native -fopenmp -I"$r/capture/c" -fsanitize=address,undefined \
    -fno-sanitize-recover=all "$d/dn_test.c" -lm -o "$r/san"
"$r/san"
for cc in gcc clang; do
    for arch in native haswell; do
        "$cc" -O3 -march="$arch" -I"$r/capture/c" "$d/dn_test.c" -lm -o "$r/$cc-$arch"
        "$r/$cc-$arch"
    done
done

python3 -B "$d/dn_tune.py" "$r"
for t in 4 8 2 6 4; do
    file="$r/tune-$t-$RANDOM.csv"
    (cd "$r/capture/c" && OMP_NUM_THREADS=$t OMP_PLACES=cores OMP_PROC_BIND=close \
        taskset -c "0-$((t-1))" ../../tune/replay 120) >"$file"
    python3 -B "$d/dn_stats.py" --tune "$file"
done

mkdir "$r/t1"
for root in "$r" "$r/t1"; do
    options=()
    sizes=(0 4 8 32)
    if [ "$root" = "$r/t1" ]; then
        options=(--t1)
        sizes=(0)
    fi
    python3 -B "$d/dn_engine.py" "$root/engine" "${options[@]}"
    DN_ORDER=44444 DUMP="$root/test.bin" python3 -B "$d/decode_probe.py" \
        "$root/engine/c" "$MODEL" ref "$root/test.usage" >"$root/test.jsonl" 2>"$root/test.err"
    cmp "$r/logits" "$root/test.bin"
    for s in "${sizes[@]}"; do
        python3 -B "$d/dn_cross.py" "$root" "$MODEL" "$s" >"$root/$s.jsonl" 2>"$root/$s.err"
        python3 -B "$d/dn_check.py" "$root" "$s"
    done
    python3 -B "$d/dn_steps.py" build "$root"
    python3 -B "$d/dn_steps.py" run "$root" "$MODEL"
    if [ "$root" = "$r/t1" ]; then
        for s in 4 8 32; do
            python3 -B "$d/dn_cross.py" "$root" "$MODEL" "$s" --mixed >"$root/$s.jsonl" 2>"$root/$s.err"
            python3 -B "$d/dn_check.py" "$root" "$s"
        done
    fi
done

python3 -B "$d/dn_local.py" "$r/local"
for opt in 1 0; do
    Q38_DN_Q5_T1=$opt DUMP="$r/local-$opt.bin" python3 -B "$d/decode_probe.py" \
        "$r/local/c" "$MODEL" ref "$r/local-$opt.usage" >"$r/local-$opt.jsonl" 2>"$r/local-$opt.err"
    cmp "$r/logits" "$r/local-$opt.bin"
done
```
