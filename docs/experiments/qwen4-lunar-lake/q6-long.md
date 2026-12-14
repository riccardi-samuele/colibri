# Q6 T1 patch at 4K, 8K and 32K

**Keep the patch experimental.** The projection was faster in all 12 crossover blocks. Throughput rose in nine blocks, with a pooled regression at 32K. The next decision depends on an independent 32K repeat under stable load and evidence from another AVX2 CPU.

| Prompt tokens | Original TPS | T1 TPS | Change | Original head ms/token | T1 head ms/token | Head change | TPS wins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,099 | 8.570 | 8.663 | +1.09% | 10.351 | 7.977 | −22.94% | 3/4 |
| 8,195 | 7.720 | 8.177 | +5.91% | 10.718 | 8.223 | −23.28% | 4/4 |
| 32,772 | 6.531 | 6.360 | −2.62% | 10.790 | 8.435 | −21.83% | 2/4 |

[Detailed results](q6-long.json) include median rates, scheduling wait, sampled clocks and individual blocks. The stock-only controls shifted by +2.77%, −9.58% and +6.14% respectively. At 8K stock workers spent more time waiting to run. At 32K the candidate averaged 2217 MHz versus 2284 MHz for stock. Median 32K rates were nearly tied at 6.698 and 6.695 TPS. These differences complicate attribution.

Restricting the analysis to similar-load crossover blocks gives +1.09% at 4K (4 blocks), +3.51% at 8K (3) and +1.54% at 32K (2). The sign change at 32K and small sample preclude a reliable claim of higher throughput there.

All 63 completions retrieved the three codes in order and matched the historical text hash for their depth. Warm-ups matched all 58,851,840 FP32 values byte for byte across the three prompts. The machine stayed on AC with zero major faults in timed requests. Peak reported RSS reached 12.47 GB at 32K.

## Candidate and scope

The [four-line patch](q6-t1.patch) adds T1 hints to the AVX2 Q6_Kr16 kernel for a single activation row, input width 2048 and output stride 248320. A hint every 64 bytes covers the following 3360-byte block. The largest offset within that block is 3328 bytes. The last iteration issues no hints. The test applies to a row tile, so a one-row tail of a larger batch can also qualify. The guard checks dimensions and does not identify a particular model or CPU.

The pinned base is upstream dev at `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7`. The [builder](q6_engine.py) applies the patch to an export, keeps both kernels and selects between them outside the block loop. Standalone native builds produced 7425 bytes for the original row function and 7490 bytes for the candidate. Their bytes matched the corresponding benchmark functions except for the relative call displacement to __stack_chk_fail. The candidate contained prefetcht1 instructions. Whole-program timings still include common instrumentation.

## Checks

The upstream test_gq_r16 suite passed for native and x86-64-v3, including 44 Q6 cases per build. The [additional group test](q6_shape.c) exercised one group of 16 outputs using the actual stride, a neighboring stride, a different input width and two rows. All 128 comparisons against the scalar reference passed in each of native, x86-64-v3 and native with AddressSanitizer and UndefinedBehaviorSanitizer. The generic x86-64 engine compiled and its preprocessed source matched the original. All builds ran on the same laptop.

## Timing

The model and hardware match the [earlier study](q6-context.md). The machine used its performance profile. Each depth used a fresh CPU engine, four threads on CPUs 0–3, F16 KV and one repeated prompt. An untimed warm-up compared all 248320 FP32 logits at each of 79 decode steps. The [schedule](q6_long.py) then ran 20 greedy completions of 80 tokens. Four crossover blocks balanced the order of original and candidate. One stock-only control compared inner versus outer requests. Rates pool 79 timed intervals per request across eight requests per arm, excluding controls and prefill. The [similar-load check](q6-repeat.md) is descriptive. Additional build checks ran on CPUs 5–6 during the untimed 32K prefill and finished before timed decode.

## Reproduction

From the fork root, use the pinned commit, an executable temporary filesystem and the same Linux telemetry configuration. Set MODEL to the converted model directory.

```bash
(
  set -eu
  d=docs/experiments/qwen4-lunar-lake
  t=$(mktemp -d)
  trap 'rm -r -- "$t"' EXIT
  python3 -B "$d/q6_engine.py" "$t/dual" 0 --compare-patch >&2
  for s in 4 8 32; do
    python3 -B "$d/q6_long.py" "$t/dual/c" "${MODEL:?}" "$s" \
      >"$t/$s.jsonl" 2>"$t/$s.err"
  done
  python3 -B "$d/q6_long_stats.py" "$t"
)
```
