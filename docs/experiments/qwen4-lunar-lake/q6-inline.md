# Sustained Q6_Kr16 decode with inline T1 prefetch

**T1 saved 2.50 ms per token in the vocabulary projection and increased pooled decode throughput by 3.85% on the short prompt.** The 16 blocks with similar load showed a 2.89% increase. This supports testing a minimal upstream patch on longer prompts and other CPUs before selecting a default.

| Comparison | Prefetch off | T1 | Change |
|---|---:|---:|---:|
| Pooled tokens/s, 40 requests per arm | 9.980 | 10.365 | +3.85% |
| Projection ms/token | 10.310 | 7.811 | −24.23% |
| Similar-load tokens/s, 32 requests per arm | 10.007 | 10.296 | +2.89% |
| Similar-load projection ms/token | 10.333 | 7.866 | −23.87% |

The session covered 936.4 seconds of decode and 120 timed responses. T1 reduced projection time in 20 of 20 crossover blocks and improved throughput in 18, including all ten in the second half. Within similar-load blocks it won 15 of 16 on throughput. Median block throughput change was +2.81% overall. The worst crossover lost 0.70%.

[Block results](q6-inline.json) also show variation with unchanged code. The ten controls ranged from −1.43% to +16.21% with a median of +1.43%. Crossover blocks balance inner and outer positions. Controls always compare inner to outer. Sampled frequencies averaged 2,385 MHz off and 2,414 MHz on, narrowing to 2,398 and 2,406 MHz after filtering. Holding the remainder of the baseline token time constant, the measured projection saving alone would predict about +2.6% throughput. One session on a single short prompt cannot establish the exact effect on other workloads.

The parity check passed for 19,617,280 FP32 values. All 121 responses matched the reference text hash. AC remained connected, timed requests had zero major faults and peak reported RSS was 8.95 GB.

## What changed

The [earlier experiment](q6-repeat.md) used a specialized entry point. This time both arms call the same upstream gq_matmul and gq_r16h_q6_k_rows in one instrumented native executable. Only the T1 hint is toggled during the single-row 248,320 by 2,048 vocabulary projection. The loop requests the next 3,360-byte block at 64-byte intervals and skips the final block. Disassembly confirmed prefetcht1 inside gq_r16h_q6_k_rows. The shared test branch and timer remain in both arms. A separately compiled release binary may behave differently.

## Protocol

The [context study](q6-context.md) describes the model, upstream revision and CPU configuration. This session used the same short prompt, performance power profile and four threads. One untimed warm-up compared all 248,320 FP32 logits at each of 79 decode steps. Each subsequent request generated 80 tokens greedily, with the first token supplied by prefill. The run stopped after the first complete 12-request cycle reaching 900 seconds of accumulated decode including controls.

Each cycle rotated two crossover blocks (0220 and 2002) and one off-only control (AAAA). Mode 0 disables the hints and mode 2 enables them. Controls compare inner requests to outer requests. Pooled throughput uses equal token counts divided by total decode time reconstructed from reported rates. Controls are excluded from both arms. The secondary analysis uses the same [similar-load criteria](q6-repeat.md) as before. All requests reused the same prompt within one engine.

## Reproduction

From the fork root, set MODEL to the converted model directory. Use an executable temporary filesystem and the lab Linux telemetry configuration.

```bash
(
  set -eu
  d=docs/experiments/qwen4-lunar-lake
  t=$(mktemp -d)
  trap 'rm -r -- "$t"' EXIT
  python3 -B "$d/q6_engine.py" "$t/build" 0 --inline-t1 >&2
  python3 -B "$d/q6_inline.py" "$t/build/c" "${MODEL:?}" \
    >"$t/run.jsonl" 2>"$t/run.err"
  python3 -B "$d/q6_inline_stats.py" "$t"
)
```
