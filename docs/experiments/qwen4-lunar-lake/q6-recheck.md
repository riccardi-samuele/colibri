# Sustained 32K Q6 patch recheck

**The earlier 2.62% throughput loss did not repeat.** The new session gained 0.44% overall and 2.13% in eight similar-load blocks. T1 consistently saved time in the projection. The evidence for a sustained whole-model gain remains weak. Keep the [patch](q6-t1.patch) experimental while seeking measurements on another AVX2 machine.

| Measurement | Original | T1 | Difference |
|---|---:|---:|---:|
| Pooled tokens/s | 7.776 | 7.810 | +0.44% |
| Similar-load tokens/s | 7.405 | 7.563 | +2.13% |
| Projection ms/token | 9.722 | 7.365 | −2.357 |
| Remaining decode ms/token | 118.885 | 120.679 | +1.794 |
| Total ms/token | 128.608 | 128.044 | −0.564 |

In the [first 32K session](q6-long.md), the projection saved 2.355 ms but the rest took 6.475 ms longer. In this repeat the projection saved nearly the same amount. The extra time elsewhere fell to 1.794 ms. Within the similar-load subset, the remainder was 0.372 ms faster with T1. The remainder is calculated by subtracting measured projection time from 1000 divided by pooled tokens/s. It includes scheduling delays and cannot identify which other operation changed.

T1 improved projection time in all 16 crossover blocks and throughput in 10 of 16, including 6 of 8 with similar load. Throughput changes ranged from −12.10% to +13.65%. Eight stock-only controls ranged from −7.30% to +11.87%. Across blocks, changes in sampled frequency tracked changes in throughput closely (Pearson r = 0.986 for crossovers and 0.992 for controls). This association does not establish cause. Only two controls met the similar-load criteria. The filtered estimate is secondary and subject to selection effects.

## Verification and method

A fresh engine used the [same compiled-kernel comparison](q6-long.md), power profile and 32,772-token prompt. The warm-up verified 19,617,280 FP32 values byte for byte. All 97 responses matched the prior text hash and retrieved the three codes in order. Peak reported RSS was 12.46 GB. The laptop stayed on AC with no major faults during timing.

The [sustained schedule](q6-inline.md) ran eight cycles totaling 970.13 seconds of decode after warm-up. Of 96 measured requests, 32 per arm contributed to the main comparison and 32 were stock-only controls. Each generated 80 tokens with 79 timed intervals. [Aggregate data](q6-recheck.json) include the per-block time differences, clock changes and scheduling waits. The single prompt and shared laptop limit generalization.

## Reproduction

From the fork root, use the same pinned upstream revision and Linux environment as the first session. Set MODEL to the converted model directory and use an executable temporary filesystem.

```bash
(
  set -eu
  d=docs/experiments/qwen4-lunar-lake
  t=$(mktemp -d)
  trap 'rm -r -- "$t"' EXIT
  python3 -B "$d/q6_engine.py" "$t/dual" 0 --compare-patch >&2
  python3 -B "$d/q6_inline.py" "$t/dual/c" "${MODEL:?}" --size 32 \
    >"$t/run.jsonl" 2>"$t/run.err"
  python3 -B "$d/q6_recheck.py" "$t"
)
```
