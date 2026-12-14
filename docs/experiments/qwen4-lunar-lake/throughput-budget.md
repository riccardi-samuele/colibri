# What would 30 generated tokens per second require?

Treat 30 tok/s as an unverified research goal for this 35B checkpoint on the 258V. No set of planned changes has established that rate. Report context, decoding method, prompt class, model and numerical checks alongside each rate. A peak on repeated text cannot predict sustained coding performance.

## Plain decode

The new IQ3_S crossover uses one process per depth and six timed reference requests of 63 decode intervals each. At 8,195 prompt tokens the upstream reference pooled 8.497 tok/s. That is 117.69 ms/token. Reaching 30 requires 33.33 ms/token, or about 84.36 ms saved. The goal requires accelerating the entire step by 3.53 times. For comparison, halving every cost gives 16.99 tok/s. Cutting every cost by two thirds gives 25.49 tok/s.

In the same 8K run, median reference times per forward were 34.70 ms for all routed experts, 36.44 ms for resident matrices, 14.85 ms for selected attention, 5.44 ms for the index and 10.07 ms for the output head. Timers overlap. Never add them to infer elapsed time. The following sensitivity calculation subtracts only a single interval from pooled time, holding all other work fixed. Mixing a median interval with pooled time makes this illustrative.

| Hypothetical change at 8K | Remaining ms/token | Estimated tok/s |
|---|---:|---:|
| Halve all routed work | 100.34 | 9.97 |
| Eliminate all routed work | 82.99 | 12.05 |
| Halve resident matrix time | 99.47 | 10.05 |

IQ3_S accounts for a subset of routed work. At full residency each of the 66 IQ3_S expert tensors has 256 experts. Replacing 110-byte blocks with 138-byte codes costs 66 × 256 × 4096 × 28 bytes, or 1.8047 GiB extra, plus 57.75 MiB of nominal reads per token for eight selected experts. Faster arithmetic can shift pressure to RAM.

The [tensor audit](decode-context.md) estimates 2,292,445,696 active weight bytes per ordinary pass. At 30 passes per second that is 68.77 GB/s of nominal weights alone. The older 93.6 GB/s sequential read test is a different workload. These numbers neither establish a hard ceiling nor predict attainable effective bandwidth in inference. The packed layout would raise the nominal weight rate to 70.59 GB/s.

## Speculation

The [earlier short coding trials](decode.md) measured 316 emitted decode tokens in 128 target calls at adaptive depth. With that acceptance profile a complete cycle, including proposal generation, verification and rejected work, must finish within 82.29 ms to sustain 30 tok/s. Measured aggregate throughput was 8.14 tok/s, about 303 ms per cycle. Even a free draft head alone cannot close that gap. This workload differs from the 8K replay. Comparing the two as paired samples or multiplying their speedups would be misleading.

## Next discriminating measurements

1. Measure the 398 MiB Q6_K output projection and the large resident products separately. Compare the same activations and output logits, then verify wall time on complete requests.
2. Profile grouped multi-row verification by number of unique experts, bytes read, rejected tokens and target time per accepted token. Disable drafting when the complete cycle costs more than plain generation.
3. Recheck combined changes against unmodified upstream on both varied coding tasks and 4K, 8K and 32K retrieval. Retain all repetitions, report warm and cold costs separately and account for memory growth. Only claim a target when the full system measures it.
