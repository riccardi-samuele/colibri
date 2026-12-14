# Qwen4 on Lunar Lake · Engineering study, 13 December 2026

[OpenMP decode study](omp-decode.md) measures worker synchronization, whole-expert scheduling and the 391 static R16 products per token.

[DeltaNet production candidate](dn-release.md) covers dispatch, parity and controlled timings. The [prototype study](dn-q5.md) covers the Q5_Kr16 T1 kernel, matched decode positions, long-context retrieval and AC versus battery measurements.

[Q6 calibration and CPU affinity](q6-scale.md) measures 32 team and build combinations across two passes and reproduces cross-team profile reuse.

[Cross-host Q6 results](q6-host.md) show why the T1 patch stays experimental on AVX2.

[Sustained 32K recheck](q6-recheck.md) separates projection savings from changes in the rest of decode.

[Q6 T1 patch at long contexts](q6-long.md) covers the candidate kernel, correctness checks and the pooled 32K throughput regression.

[Sustained inline Q6 T1](q6-inline.md) measures the prefetch hint in the original AVX2 dispatch across 120 timed requests.

[Repeated Q6 T1 measurements](q6-repeat.md) include three independent engines and stock-only controls.

[Q6 context results](q6-context.md) compare stock, simple T1 and paired T1 decode from 35 to 32,772 prompt tokens.

[Q6_Kr16 head prefetch](q6-prefetch.md) measures the paired T1 kernel on captured data and matched decode positions. The [initial head study](q6-head.md) covers the original capture and three earlier variants.

[PR 3416 dispatch verification](iq3-dispatch.md) identifies the active IQ3_S path and profiles the next projections.

[Decode study](decode.md) covers the single-stream CPU path, output parity and the long-context index.
[Controlled IQ3_S trials](iq3-controlled.md) cover 4K, 8K and 32K decode and the [throughput budget](throughput-budget.md).

[IQ3_S experiment](iq3.md) compares exact eight-row kernels and full-model throughput.


[Second study with real router logits and paired runs](second-pass.md) updates the priority order below.

**Start with CPU prompt processing and exact sparse selection.** Keep four CPU threads as the reference for interactive use. Validate the existing upstream memory change before extending context. The strongest GPU lead is a missing matrix shape plus a format restriction. Neither observation establishes a driver defect.

This tracks a single conversation on Linux with the Core Ultra 7 258V, Arc 140V, 32 GB shared RAM, xe, Mesa ANV 25.2.8 and AC power. The comparison uses [Colibri 3f367b9b](https://github.com/JustVugg/colibri/tree/3f367b9bd0b426db1856948c0df94219e1b1a0b7), the [context probe](../../../c/tools/benchmark_qwen4_context.py) and [GSQ-RCO IQ3_XXS with Q8_0 n-grams](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/5ad37d0645bfce69cab202c1077fad1243e25bed). Both file hashes matched. Keep the table fixed. The publisher's BF16-table quality measurements leave Q8_0 coding quality open.

## Where the user waits

Each cell gives generated tokens/s and seconds to first visible text after submission. One completed observation per cell. All retrieved three codes in order. Settings and the seed convention are in the [run plan](../qwen4-lunar-lake.md#full-model-context-probe). The first two depths shared a process per profile. Use fresh processes thereafter with filler depths 16268 and 32652, capacities 16896 and 33280.

| Input | CPU | Vulkan | Hybrid | Output budget |
| ---: | ---: | ---: | ---: | ---: |
| 4,099 | 8.30 / 129.5 | 7.15 / 132.2 | 4.68 / 136.9 | 64 |
| 8,195 | 10.20 / 261.3 | 6.89 / 289.0 | 5.01 / 288.6 | 64 |
| 16,388 | 7.84 / 566.3 | 7.49 / 598.3 | 4.77 / 608.3 | 128 |
| 32,772 | 8.02 / 1121.2 | untested | untested | 256 |

CPU used four threads and 256 cache slots per layer. Vulkan used eight threads, chain 1, 13 GiB requested, 512 rows and 10,240 device experts. Hybrid used four threads, chain 2, 2 GiB requested, 256 rows, 48 host slots per layer and 1,744 device experts. The hybrid reported 31,189 loads at 16K. OS caching can absorb logical misses. Several settings changed together. A first CPU 16K run stopped under memory pressure and passed on retry. Swap occupancy approached 8 GiB during GPU testing. At 32K CPU, available memory stayed above 3,179 MiB with 0.2 MiB of system swap writes.

The 32K answer finished in 1,152.94 s. Waiting for text took 97.2% of that time. Doubling generation speed alone saves about 16 s. Halving first-text latency saves 561 s. For a follow-up that reuses nearly all input, the balance can reverse. Record first turn and subsequent edits separately.

## Controlled short input

Run from the repository root with the imported model directory in MODEL. Use the same binaries and settings for both layouts. The third prompt has SHA-256 `7ba6302bb9dd4883c248d943b337ecc39668b3d93673aa22ee10cf32651f9f27`.

```bash
for layout in 1 0; do
  COLI_TIMERS=1 COLI_PREFIX_LOG=1 OMP_NUM_THREADS=4 COLI_VULKAN=0 Q38_ILV16=$layout \
    python3 c/tools/benchmark_qwen4_context.py "$MODEL" --ctx 4096 --cap 256 \
    --depths 32 512 1024 --tokens 48 --repeat 1 --seed 41
done
PYTHONPATH=c/tools python3 -c 'from benchmark_qwen4_context import make_prompt; print(make_prompt(1024,1024000041)[0],end="")' > /tmp/q4-study.txt
llama-completion -m "$FIRST_GGUF" -f /tmp/q4-study.txt -ngl 0 -t 4 -tb 4 -c 4096 \
  -n 48 --temp 0 --no-conversation --no-display-prompt --no-warmup
```

[llama.cpp 5dbb191](https://github.com/ggml-org/llama.cpp/tree/5dbb191752a217f1269217fbaa3cb71b811da5d8) was built Release with GGML_NATIVE enabled and Vulkan disabled. FIRST_GGUF points to part one beside the linked second part. The Colibri probe uses greedy decoding, thinking off, f16 KV rounding, no MTP, lookup or prefix store. Confirm zero reuse in logs.

| Input | Default first text, s | Row layout first text, s | Default decode | Row decode |
| ---: | ---: | ---: | ---: | ---: |
| 149 | 6.65 | 7.06 | 13.00 | 10.47 |
| 630 | 15.73 | 17.62 | 13.08 | 8.84 |
| 1,143 | 32.37 | 35.52 | 8.85 | 9.71 |

All three output hashes matched across layouts. System swap writes were 1.7 vs 515 MiB across the respective runs. Order was fixed. Keep existing defaults until replicated. On the last prompt the routed phase fell from 41.37 to 30.55 ms per decode forward while resident matrix time rose from 37.01 to 41.53 ms. Test independent layout switches for resident and expert matrices.

llama.cpp counted the same 1,143 tokens. Prompt evaluation took 21.95 s (52.08 tokens/s), then 47 evaluations at 12.11 tokens/s. At a 160-token budget it measured 53.09 and 11.62 tokens/s respectively. Neither output contained all three codes in order within budget. The longer output began with the same explanation. Colibri returned the codes within 48 tokens. Input bytes and counts agree. Check token IDs, PLE handling, batch boundaries, and first divergent logits before attributing the output difference. Engine prompt evaluation and client first-text timing have different boundaries. Process history and cache warmth differ too.

[Herbert 0.2.0](https://philippe-anel.fr/en/blog/2026/12/08/on-descend-8-qwen4-cpu/) reports 67 prompt tokens/s at 1,184 tokens and 23 generated tokens/s on a Windows 11 258V with eight threads and no gain from prediction. Its weight representation, prompt and quality evaluation differ. Treat 23 as a comparison target. No controlled record for this exact Linux checkpoint was established.

## CPU work and performance limits

The last default prompt used two prefill forwards and 47 decode forwards. Timers overlap, especially resident matrix work within architecture phases. Expert read measures service time. Avoid adding columns or inferring exclusive time.

| Timer | Prompt seconds | Decode ms per forward |
| --- | ---: | ---: |
| resident-mm | 12.800 | 37.01 |
| routed-expert | 7.747 | 41.37 |
| shared-expert | 0.838 | 2.65 |
| deltanet | 6.827 | 23.13 |
| dn-recur | 2.654 | 4.15 |
| qsa-index | 0.096 | 0.95 |
| qsa-attn | 1.125 | 8.45 |
| lm-head | 0.018 | 10.24 |
| ple | 0.425 | 1.74 |
| expert-read | 0.244 | 2.23 |

At 8.851 tokens/s a step costs about 113 ms. Even eliminating the entire 41.37 ms routed interval in isolation would give about 14 tokens/s. Reaching 20 or 30 requires removing 56% or 70.5% of wall time, or amortizing passes over multiple accepted tokens. The last decode reported 14,986 expert hits and 54 misses. Start with compute and synchronization for this resident case.

Sum GGUF tensor nbytes excluding blk.40, token_embd and per_layer_token_embd. Weight each routed _exps tensor by 8/256. This gives 2,292,445,696 nominal bytes per token, including 378,404,864 routed bytes. The Q6_K output alone contributes 417,177,600 bytes. The mixed Q5_K, IQ4_XS and Q4_K attention/DeltaNet qkv_gate projections total 460,849,152 bytes. The four Q8_0 stream mixer down-inject and up families total 359,301,120 bytes.

One nominal pass at 20, 23 and 30 tokens/s corresponds to 45.8, 52.7 and 68.8 GB/s. A local sequential RAM read probe reached 93.6 GB/s. Cache hits, repacking, activation traffic, scattered lookups, shared bandwidth and dequantization change this relation. These figures are a workload model. The local model_fit sensitivity check gave 35.1 tokens/s at 1.45 tokens/pass and 24.2 at one. Neither is a measured engine rate.

In [qwen38_core.h](../../../c/qwen38_core.h), q38_moe_ex already groups up to 256 prompt rows at full expert capacity. At 48 slots with top-eight routing the grouping bound can drop to six rows when that CPU path applies. Instrument actual group sizes, reuse, packing time and OpenMP waits. Compare one, two, four and eight activation rows per weight tile in [ggml_quants.h](../../../c/ggml_quants.h) with AVX2 and AVX-VNNI. Keep a scalar reference and inspect emitted instructions. Benchmark the mixed expert types separately. The first layer alone uses IQ2_XXS gate/up and IQ3_S down. Test 2048→512 and 512→2048 experts, 2048→12288 projections and 2048→248320 output. Separate matrix-vector decode from matrix-matrix prompt work. For [Gated DeltaNet](https://arxiv.org/abs/2412.06464), profile recurrence after projection changes before testing chunked accumulation against recurrent state checkpoints.

## Context capacity and the cost of selection

The [model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) and local import give ten attention layers, two KV heads of width 256, an index width of 128, four positions per block and a budget of 2,048 positions. The checkpoint advertises 1,048,576 positions. With MTP off the original host allocation is 10 × (2 × 2 × 256 + 128) × 4 bytes per position. [Upstream change 1a6e879d](https://github.com/JustVugg/colibri/commit/1a6e879d5661b442cb329e2fa03c896e8e55e45c) stores rounded K/V as halves while retaining FP32 indices, reducing 46,080 to 25,600 bytes. The [Vulkan mirror](../../../c/qwen38_chain.h) with half K/V and pooled keys adds about 26,880 bytes per position if fully allocated.

| Capacity | Original host GiB | Upstream half host GiB | Additional full mirror GiB |
| ---: | ---: | ---: | ---: |
| 32,768 | 1.41 | 0.78 | 0.82 |
| 65,536 | 2.81 | 1.56 | 1.64 |
| 131,072 | 5.63 | 3.13 | 3.28 |
| 262,144 | 11.25 | 6.25 | 6.56 |
| 1,048,576 | 45 | 25 | 26.25 |

These are logical capacities. Add resident weights, expert cache, n-gram pages, recurrent and prefix snapshots, rank scratch, driver allocations and the desktop. GPU and CPU draw from the same RAM. Full residency at 1M would exceed the machine with the current model. A split mirror changes the calculation. The 15.54 GB main file and 21.76 GB table on disk have different access patterns. Measure page faults and actual storage reads independently.

The CPU implementation in [dev 5e609dfb](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/qwen38_core.h#L4299-L4331) scores complete blocks and sorts every block, then uses at most 512 plus the incomplete tail. At 128K that is 32,768 candidates per row per attention layer. A 1,024-row rank array alone takes 256 MiB at that depth. Sparse attention still pays for indexing.

[rank.c](rank.c) compares the original comparator and full sort with a bounded worst-first heap and a final sort of the retained blocks. The medians below are microseconds for **one row in one layer** on CPU 0, GCC 13.3. Each size used 51 finite pseudo-random rows with alternating method order. Copy time is excluded. Four additional checks cover identical, ascending, descending and heavily tied scores. All 550 rows across ten sizes matched at every retained rank, including 511, 512 and 513 candidates. Address and undefined behavior sanitizers passed.

| Complete blocks | Positions | Full sort µs | Heap µs |
| ---: | ---: | ---: | ---: |
| 513 | 2,052 | 29.29 | 31.52 |
| 2,048 | 8,192 | 119.49 | 62.10 |
| 8,192 | 32,768 | 565.41 | 101.14 |
| 16,384 | 65,536 | 1,235.98 | 123.46 |
| 32,768 | 131,072 | 2,661.93 | 151.11 |

The 5.6× and 17.6× ratios at 32K and 128K apply only to sorting synthetic scores. The probe still materializes all candidates. Real score distributions, per-row parallelism and score generation can dominate. The short 1,143-token case never needs pruning. Keep full sorting for small sizes. Compare partial partition plus ordered prefix and a heap on recorded scores. Require the exact tie break by ascending block ID, the same attention order and a fallback for nonfinite scores. Test zero blocks, tails, multiple sequences, snapshot restore and MTP rollback. A later tiled pass could bound scratch by merging thread-local winners. Cache pooled keys only after measuring the extra 1,280 bytes per position and invalidating changed blocks.

## Xe2 and shared memory

[tiles.c](tiles.c) queries [KHR cooperative matrix properties](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_cooperative_matrix.html). On this device the FP16 input with FP32 accumulation reports M×N×K = 8×16×16, and signed INT8 with INT32 accumulation reports 8×16×32. The corresponding numeric type tuples are (0,0,1,1) and (3,3,5,5) at subgroup scope 3. Vulkan reports subgroups 16–32 and accelerated packed 4×8-bit integer dot products. The engine logs subgroup 16 and memory type 1, consistent with [PR 2685](https://github.com/JustVugg/colibri/pull/2685).

1. [Device setup on dev](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/backend_vulkan.c#L1819) requires 16×16×16. Changing subgroup width cannot supply the missing shape.
2. [qmatmul_coop.comp](../../../c/shaders/qmatmul_coop.comp) depends on that geometry and splits activations to preserve precision. The coop_fmt predicate accepts only specific formats and group sizes. The device expert tier reported format 121 for the predominant case, outside that predicate. Simply relaxing the shape check would leave incompatible shader addressing and incomplete coverage.
3. Count dispatches, rows, formats and GPU timestamps by operation. For large prefill batches prototype two M=8 tiles per logical M=16 with FP32 accumulation, appropriate loads and tail masks. Compare generic GEMM, conversion plus GEMM, and fused GGUF unpacking. Include repack cost and peak RAM. For small groups and decode compare packed dot products and existing GEMV. Require numerical checks and real dispatch coverage before enabling a device path.
4. Isolate synchronization with CPU submit/wait spans and device timestamps. On [unified memory](https://docs.vulkan.org/guide/latest/memory_allocation.html) test one owner per cache range and explicit barriers against copies. Keep a portable fallback. The 13 GiB tier left only 675.9 MiB in its own budget for mirror and prompt scratch. Sweep tier size with chain and thread count fixed. Only overlap CPU and GPU when combined wall time and memory pressure improve.

The original Vulkan suite had ten DeepSeek attention/cache mismatches. Replacing only the three shader binaries from [1369f512](https://github.com/JustVugg/colibri/commit/1369f512ee9816f47f2002c5cc3e778aaa68f2d8) in a temporary build yielded two clean 8,172-frame runs. Verify full dev independently. A Mesa or xe proposal needs a minimized reproducer, version comparison and trace isolating compiler, allocation or synchronization behavior. Until then maintain kernel work in Colibri.

Run both experiments from this directory on Linux with Vulkan development headers and loader.

```bash
out=$(mktemp -d)
cc -std=c11 -O3 -march=native -Wall -Wextra -Werror rank.c -o "$out/rank"
taskset -c 0 "$out/rank"
cc -std=c11 -O1 -fsanitize=address,undefined -fno-sanitize-recover=all rank.c -o "$out/check"
"$out/check"
cc -std=c11 -O2 -Wall -Wextra -Werror tiles.c -lvulkan -o "$out/tiles"
"$out/tiles"
```

## Ordered contribution plan

1. **Reproduce on upstream dev.** Verify half KV storage, CPU reference outputs, memory planner and Vulkan tests. Keep benchmark tooling separate from runtime changes. Publish failures. Recheck open contributions before submission.
2. **First bounded performance PR.** Instrument sorting separately from pooling and scoring. Replay real rows at 8K, 16K and 32K. Integrate exact partial selection only if the total request benefits. Keep the 1K and 4K controls. If sorting is negligible, move directly to resident kernels.
3. **Highest absolute time opportunity.** Profile resident projections by format and row count. Compare independent expert packing and prompt tiles. Then measure shared-prefix continuation at 0%, 50%, 90% and 99% common input with mutations near the start, middle and end. Validate restored DeltaNet, PLE history and output against a clean replay.
4. **Context track.** Repeat 32K, then 48K, 64K, 96K and 128K with room for a 256-token answer plus template overhead. Log occupied tokens and first failing depth. Bisect failures under the same memory conditions. Stop for declining headroom or sustained swapping. Investigate duplicate allocations before lossy methods such as [KIVI](https://arxiv.org/abs/2402.02750). Retain full-precision selection keys as the reference and measure selection agreement if quantization changes them.
5. **GPU track.** Gate the Xe2 kernel on demonstrated format coverage. Compare chain 0, 2 and 1 at identical tier size, chunk size and threads. Record promotion, fallback and thermal behavior. A CPU decode and GPU prefill handoff has to recover its state transfer cost on each edit.
6. **Prediction last.** Compare lookup alone, MTP alone and baseline on repetitive edits and novel code. For [speculative decoding](https://arxiv.org/abs/2211.17192) measure accepted output per verification cycle divided by total draft, verification and rollback seconds. Check actual MTP activation in logs. Reject regressions in exact greedy output or usable context.

For decisions, pair identical prompt hashes and alternate baseline/candidate order. Begin with five pairs per workload. Report all runs, paired median change, spread and peak memory. Increase repetitions if the sign varies. Separate cold starts, warm runs and sustained sessions. Record AC policy, affinity, frequency, package energy where readable, page faults and swap deltas. Compare four performance cores, four efficiency cores and all eight explicitly. Thread count alone does not establish placement.

Proposed acceptance criteria are at least 5% median improvement on the targeted end-to-end workload, no repeatable regression above 2% elsewhere and no correctness loss. Treat noisy results as unresolved. Exact paths must preserve selected IDs, order and greedy output. For numerical changes also report maximum logit errors and first divergence. Evaluate at least 20 fixed coding tasks with executable tests, including cross-file edits and tool calls. Report pass rate, time to passing solution and timeouts together. For context add multi-key retrieval, aggregation and multi-hop tasks inspired by [RULER](https://arxiv.org/abs/2404.06654), with multiple seeds and distractors. Report allocated, completed and quality-verified lengths separately. A 30-token/s result and a 128K result remain independent goals until measured together.
