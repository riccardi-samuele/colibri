# Q6 T1 across three fresh engines

**The projection improved in all six comparisons. The size of the full-model gain remains uncertain.** On the 35-token prompt, simple T1 reduced mean projection time from 9.519 to 7.024 ms per token (−26.2%). Pooled decode rose from 11.333 to 12.016 tokens/s (+6.0%) across 12 requests per arm. Median request rates were 11.536 and 12.390 tokens/s.

| Session | Order | Stock TPS | T1 TPS | TPS change | Head time change | Similar load |
|---|---|---:|---:|---:|---:|---|
| 1 | ABBA | 14.181 | 14.895 | +5.04% | −24.19% | Yes |
| 1 | BAAB | 12.522 | 13.328 | +6.43% | −27.86% | No |
| 2 | BAAB | 9.819 | 10.494 | +6.88% | −26.66% | Yes |
| 2 | ABBA | 10.917 | 10.439 | −4.38% | −19.23% | No |
| 3 | ABBA | 10.820 | 12.633 | +16.76% | −32.37% | No |
| 3 | BAAB | 10.733 | 11.503 | +7.18% | −26.67% | No |

A denotes stock and B denotes the fixed-shape T1 path. [Block data](q6-repeat.json) include controls and telemetry. Stock-only changes were −10.43%, +9.67% and −0.30%. Only the last control and two crossover blocks passed the similar-load check. Even in those two crossover blocks T1 ran at higher sampled frequencies. Across all crossovers T1 averaged 3,014 MHz versus 2,868 MHz for stock.

The measured projection saving of 2.495 ms accounts for about half the observed 5.013 ms reduction per token. Holding the rest of the 88.237 ms baseline constant would give 11.66 tokens/s (+2.9%). This is a sensitivity estimate. Frequency differences can also affect the projection itself.

All 39 completions matched the reference text hash. Each warm-up compared all 248,320 logits at 79 steps against stock, totaling 58,851,840 byte-identical FP32 values per variant. Timed requests incurred zero major page faults. Peak reported RSS was 8.95 GB. GCC again warned about the scalar tail in gq_lane_sums. The AVX2 loop covers all 2,048 inputs for this shape.

Keep T1 experimental. The fixed-shape path also changes dispatch and code generation. The next comparison should insert only the prefetch into the upstream kernel, retain stock dispatch, and measure sustained decode under stable load before proposing a default. This short run does not establish a sustained or long-context gain.

## Protocol

This repeats the short prompt from the [context study](q6-context.md) on the same laptop, checkpoint and upstream revision. The OS power profile and the energy performance preference on CPUs 0–3 were set to performance. Turbo was enabled. Each of three fresh engine processes reused the same 35-token prompt for 13 greedy completions of 80 tokens. The first request checked parity and was excluded from rates. Each remaining request timed 79 decode intervals. No clock frequency was forced.

Each session included two crossover blocks (stock, T1, T1, stock and its reverse) plus a stock-only control in a rotating position. Controls compare inner requests against outer requests. Rates pool equal token counts using the harmonic mean. The overall comparison excludes controls. Projection times are arithmetic means per token. The control measures variation under unchanged code.

A secondary check flags blocks where mean sampled CPU frequency differs by at most 5% relative to the reference, mean scheduling wait per unit of wall time differs by at most 0.05, AC stays connected and timed requests have zero major page faults. This check cannot eliminate thermal or background load effects. The main comparison includes every crossover block.

## Reproduction

Run from the fork root with MODEL pointing to the converted model. The commands require the pinned upstream commit, an executable temporary filesystem and the Linux telemetry paths used by the lab. Only the aggregate summary goes to standard output.

```bash
(
  set -eu
  d=docs/experiments/qwen4-lunar-lake
  t=$(mktemp -d)
  trap 'rm -r -- "$t"' EXIT
  python3 -B "$d/q6_engine.py" "$t/build" 0 >&2
  for i in 0 1 2; do
    python3 -B "$d/q6_repeat.py" "$t/build/c" "${MODEL:?}" "$i" \
      >"$t/$i.jsonl" 2>"$t/$i.err"
  done
  python3 -B "$d/q6_repeat_stats.py" "$t"
)
```
