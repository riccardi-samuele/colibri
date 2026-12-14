# Q6_Kr16 decode across four prompt lengths

**Keep simple T1 as the candidate for further testing.** Both variants reduced vocabulary projection time in all 24 matched blocks. Simple T1 improved pooled decode throughput at every depth but won only 15 of 24 blocks. Paired T1 led at 32K and lost 8.4% at 4K. These results do not justify enabling either kernel by default or selecting one based on context length.

## Full-model results

The table gives pooled decode tokens/s and mean projection milliseconds per token. Wins count blocks with higher decode throughput than stock, out of six per prompt.

| Prompt tokens | Stock TPS | Simple TPS | Paired TPS | Stock ms | Simple ms | Paired ms | Simple wins | Paired wins |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 35 | 9.634 | 9.802 | 9.083 | 10.465 | 7.959 | 7.718 | 2 | 3 |
| 4,099 | 7.221 | 7.284 | 6.614 | 11.631 | 9.159 | 8.497 | 4 | 2 |
| 8,195 | 7.011 | 7.866 | 7.836 | 11.516 | 8.286 | 7.971 | 6 | 4 |
| 32,772 | 7.017 | 7.151 | 7.596 | 10.291 | 7.535 | 7.114 | 3 | 5 |

Simple T1 saved 2.47–3.23 ms per token. At 8K, saving 3.23 ms on a 142.6 ms stock token would yield roughly 2.3% higher throughput if everything else held steady. The observed 12.2% includes time changes outside the head. At 32K the simple and stock median rates were essentially tied at 7.114 and 7.116 TPS.

AC stayed connected and timed requests recorded zero major page faults. Peak reported RSS rose from 8.95 GB to 12.48 GB. Frequency and scheduling varied. At 32K the stock and paired samples averaged 2,334 and 2,556 MHz. At 4K summed worker scheduling wait divided by request wall time averaged 0.138 for stock and 0.255 for paired. Worker waits can overlap. One session and one prompt per depth limit generalization. A repeat with independent sessions and matched host load is needed before attributing whole-model gains to the kernel.

## Design and verification

The [previous study](q6-prefetch.md) describes the layout and replay tests. This run used Qwen4-35B-A3B-GSQ-RCO IQ3_XXS with Q8_0 n-grams, an Intel Core Ultra 7 258V, GCC 13.3 and upstream revision `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7`. One instrumented native binary selected stock (0), fixed-shape original arithmetic with T1 prefetch (2), or paired low-plane reuse with T1 (5). Both request one 3,360-byte block ahead at 64-byte intervals. Only single-token Q6_Kr16 vocabulary projection with 2,048 inputs and 248,320 outputs was targeted.

Each depth started a fresh CPU engine with four OpenMP threads on CPUs 0–3, spin count 200000, F16 KV, tuning and speculative decoding disabled. A parity warm-up preceded six blocks in orders 025, 250, 502, 520, 205 and 052, reusing the prompt within the engine. Each greedy completion contained 80 tokens. Prefill supplied the first token. Pooled TPS is the harmonic mean of the six reported decode rates for 79 intervals each. Prompt processing and warm-up are excluded.

During each warm-up both variants matched stock byte for byte on every FP32 output for 79 steps, totaling 78,469,120 values per variant across four depths. All 19 responses at each depth shared a text hash. All 57 long responses retrieved the three codes in order. Timed requests checked text and dispatch counts without duplicating projection work.

## Build checks and reproduction

On the same laptop, x86-64-v3 passed the 79-step parity check and matched the native short completion hash. Generic x86-64 completed 80 tokens without dispatching the AVX2 experiment. Its text hash differed from native. A separate generic upstream build had identical executable .text bytes to the generic lab build. Only the build ID and compilation timestamp differed in the files. Cross-architecture output equivalence remains unproven.

The [summary](q6-context.json) retains per-block changes, aggregate timings, telemetry and text hashes. The measured runs used separate launches of the builder and session scripts followed by validation with `--summarize`. To repeat the suite from the fork root, make the upstream revision available locally and set MODEL to the converted model directory. Use an executable temporary filesystem. The runner cleans its exports and traces on exit.

```bash
d=docs/experiments/qwen4-lunar-lake
python3 -B "$d/q6_validate.py" --model "${MODEL:?}"
```
