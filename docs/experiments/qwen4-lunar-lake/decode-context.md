# Qwen4 single-stream decode on Lunar Lake

13 December 2026. CPU, batch one, Core Ultra 7 258V with 32 GB shared RAM, Arc 140V, Ubuntu 24.04.5, GCC 13.3 native OpenMP. [Engine revision](https://github.com/riccardi-samuele/colibri/tree/c682b91f20417f13d242c38edfb45ee0a4020f74) based on dev 5e609dfb. [ISTA-DASLab GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed), IQ3_XXS with Q8_0 n-grams. Single greedy stream, thinking off. Results refer to the specific local system and checkpoint.

## Long context changes the priority

These are the decode banks of the [six paired context runs](https://github.com/JustVugg/colibri/pull/3403), separate from the short battery study. Each pair is reference / prefill tile. The tile is inactive for a single row. Both arms use CPUs 0–3, F16 KV and 256 slots per layer. Lookup and MTP are off. All six responses retrieved three ordered codes. Generated text hashes match within each pair. The service measures (generated count − 1) divided by elapsed time from the first to the last sampled token. Startup, prefill and the first token are outside this metric.

| Input | Decode steps | tok/s | Routed ms | Resident ms | Index ms | Attention ms | Head ms | Read service ms | Decode slot misses |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,099 | 63 | 7.80 / 8.89 | 50.07 / 41.92 | 35.01 / 35.18 | 2.89 / 2.71 | 15.11 / 10.36 | 10.28 / 9.79 | 12.96 / 8.62 | 534 / 20,160 |
| 8,195 | 63 | 9.61 / 7.34 | 35.91 / 47.80 | 31.07 / 37.50 | 4.90 / 6.17 | 11.91 / 18.00 | 8.88 / 10.75 | 8.83 / 7.86 | 380 / 20,160 |
| 32,772 | 255 | 7.42 / 7.74 | 39.03 / 36.47 | 36.41 / 33.18 | 23.56 / 22.98 | 12.00 / 13.72 | 10.06 / 9.71 | 2.99 / 2.24 | 305 / 81,600 |

All times are per forward. The grouped expert interval includes fetching slots, and service time can overlap across threads. Slot misses can hit the OS page cache. DeltaNet includes resident operations. Never sum all timers. Single observations with different prompt lengths, response budgets, system swap activity and cache histories cannot establish a speedup. At 32K only 0.37% of expert accesses missed. A faster SSD alone has little room there. The index grew roughly eightfold from 4K while selected attention stayed in a similar range.

The [attention loop](https://github.com/riccardi-samuele/colibri/blob/c682b91f20417f13d242c38edfb45ee0a4020f74/c/qwen38_core.h#L4306-L4350) pools four raw keys, normalizes and rotates each complete block again, scores four query heads, fully sorts the candidates and retains 512 blocks. [vLLM describes the same QSA geometry](https://vllm-project.github.io/2026/12/04/qwen4-35b-a3b.html). Ten layers × 8,192 blocks × 32 rotary pairs means 2,621,440 angle pairs per 32K step. The per-thread frequency table saves powers, while sine and cosine still depend on position. At this depth reading raw index keys once costs 160 MiB per step across layers. Completed FP32 summaries require 40 MiB. An additional cache would cost 40 MiB per 32K sequence or 160 MiB at 128K. Replacing raw history would require redesigning prefix serialization and rollback.

For exact reuse, start with plain single-sequence text. Keep raw keys authoritative. Cache only completed blocks and preserve the original floating-point order. Invalidate from floor(first changed position / 4) on overwrite, reset, prefix restore, rewind or rejected draft. Key entries by sequence, layer and position mapping. Fall back on allocation failure, multiplexed rows and unsupported positional modes. Check boundaries 3/4/5 and 2047–2052, ties, equal prefixes with different suffixes and first divergent logits. Even with all blocks retained, changing their order can change attention rounding.

## Byte budget and limits

The [earlier tensor audit](README.md) gives 2,292,445,696 nominal bytes per token with one pass over active weights. Divide this by 43.48 ms to model 23 tok/s and obtain 52.7 GB/s. A sequential read test here reached 93.6 GB/s. That ratio does not measure bus utilization. Cache reuse, code expansion, intermediate buffers, barriers, I/O, KV traffic and instruction throughput matter. Linux denied hardware performance counters (perf_event_paranoid=4). No settings were relaxed.

The first GGUF shard has 911 tensors. Count the three routed matrices per layer excluding blk.40, using their on-disk sizes and eight selected experts out of 256. The model name hides the following distribution.

| Format | Tensors | MiB per tensor, all experts | MiB per step |
|---|---:|---:|---:|
| IQ3_S | 66 | 110 | 226.875 |
| IQ2_S | 22 | 82 | 56.375 |
| IQ2_XXS | 11 | 66 | 22.6875 |
| IQ3_XXS | 10 | 98 | 30.625 |
| IQ2_XS | 9 | 74 | 20.8125 |
| IQ1_M | 2 | 56 | 3.5 |

The 360.875 MiB of routed weights are 16.5% of nominal bytes. IQ3_S dominates with 30 down and 36 gate/up tensors. The Q6_K head reads about 398 MiB for 248,320 logits. The large attention and DeltaNet input projections account for about 440 MiB, and the Q8_0 mixers about 343 MiB. Avoid treating the GGUF filename as the hot instruction path. [Colibri's SIMD code](https://github.com/riccardi-samuele/colibri/blob/c682b91f20417f13d242c38edfb45ee0a4020f74/c/ggml_quants.h#L41-L60) already includes AVX-VNNI and the native executable contains vpdpbusd. Inspect individual dispatches before adding new intrinsics.

For the 32K run at 7.736 tok/s a step took 129.27 ms. Halving only the 36.47 ms routed interval would yield about 9.01 tok/s. Halving only the 22.98 ms index interval would yield 8.49 tok/s. Halving both would yield 10.05 tok/s under independence and unchanged remaining costs. Even deleting both entirely would leave about 69.8 ms. A 20 tok/s target needs 50 ms/token, and 23 needs 43.48 ms/token. These are sensitivity calculations. Achieving those rates at 32K needs multiple improvements or more than one useful token per pass.

## External evidence and transfer limits

- [Herbert 0.2.0](https://philippe-anel.fr/en/blog/2026/12/08/on-descend-8-qwen4-cpu/) reports 23 tok/s on a Windows 11 258V with eight threads and no gain from adaptive prediction there. Its 4-bit format, generated kernels, compressed n-gram table and benchmark differ. Its positive-score threshold selection motivates testing radix selection against a heap with deterministic tie handling. The published 128K measurements are on EPYC.
- [T-MAC](https://arxiv.org/abs/2407.00088) uses lookup tables for low-bit products. For these nonuniform GGUF grids, compare exact predecoded codes against decode-in-register and activation LUTs. Include packing, scale corrections, resident bytes and sign handling. No published multiplier transfers directly.
- [Speculative decoding](https://arxiv.org/abs/2211.17192) motivates amortizing a target pass across accepted tokens. [Colibri's verifier](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/docs/qwen38.md#speculative-decoding-with-the-mtp-head) must also roll back recurrent state. Compare total time per emitted token including rejected proposals, draft head, snapshots and replay. A single-draft cycle wins when its average time divided by the ordinary step time is below 1 + acceptance probability. Acceptance alone cannot justify enabling it.
- [Ostinato](https://arxiv.org/abs/2611.11533) studies expert placement on split-memory CPU/GPU systems. On this shared-memory laptop, duplicating layers competes for the same RAM. The previous 16K profiles measured CPU 7.84, Vulkan 7.49 and hybrid 4.77 tok/s with different thread and residency settings. Hybrid reported 31,189 loads. Revisit GPU work with synchronized timestamps for uploads, dispatch, waits and readbacks, measuring complete token latency. Test a permanently resident head or expert group before expanding placement. A [different Intel iGPU report](https://github.com/ggml-org/llama.cpp/issues/34069) illustrates the need for device-specific profiles. It supplies no Arc 140V performance estimate.
