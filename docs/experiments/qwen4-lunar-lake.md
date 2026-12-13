# Qwen4-35B-A3B on Intel Lunar Lake

The goal is to make local coding with Qwen4-35B-A3B fast and reliable on a Core Ultra 7 258V with Arc 140V graphics, 32 GB of shared memory and NVMe storage. The first workload is a single text conversation on Linux. We want other Lunar Lake owners to reproduce the results with a stock Colibri build and adopt each improvement independently.

## Two operating profiles

| Profile | Primary measure | Validation |
| --- | --- | --- |
| Interactive coding | Median time to a correct solution at 8K and 32K occupied tokens | Run the same coding tasks and executable tests. Report completion rate, first-token latency and sustained decode rate. |
| Long context | Largest verified input with room for a 256-token answer | Check the actual prompt length, retrieve randomized keys near the beginning, middle and end, and reject truncation, crashes or sustained swap traffic. |

Measure these profiles separately. A configuration that fits the longest prompt may take longer to answer short questions. Publish the trade-off and the first failing depth. Treat 30 tokens/s and 128K context as independent research targets until both have been measured.

## Baseline

Start with the [GSQ-RCO IQ3_XXS checkpoint](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and the Q8_0 n-gram table. Keep the weights fixed during backend comparisons. Test another quantization separately. See [Qwen4 import instructions](../qwen38.md#qwen4-35b-a3b).

1. Record the stock setup decision. Compare CPU runs with four and eight threads. Start controlled comparisons with `Q38_MTP=0`.
2. Run Vulkan with automatic chain selection. With the expert tier held fixed, compare `COLI_VK_CHAIN=0`, `2` and `1`. These disable the dense chain, use it for prompts, or allow it during generation too. Check the actual device, layer placement and fallback messages. Log software rendering separately.
3. Start with 4K and 8K occupied tokens. Advance through 16K, 32K, 64K and 128K while memory allows. Double again only after checking headroom. Record both allocated capacity and occupied positions.
4. Test multi-token prediction on the winning profiles. Include accepted tokens per step, verification time and extra memory. Compare llama.cpp with identical weights and inputs when supported.

## What to optimize

Use profiles to choose the next change. Inspect CPU vector kernels, expert routing and quantized matrix operations, DeltaNet, sparse attention, n-gram reads, synchronization and duplicate cache storage. For long prompts, separate page faults and storage traffic from compute time. Test Xe2 subgroup choices and matrix instructions against the generic path before changing dispatch.

If a trace isolates a compiler or driver issue, reduce it to a standalone reproducer and send the fix to the responsible project. Keep the Colibri change portable, with an explicit override and a working CPU fallback.

## Evidence for a contribution

Record the commit, build flags, model hashes, template, reasoning mode, sampling settings, prompts, power state and driver versions. Separate cold starts from warmed runs. Warm each variant once, then alternate at least five measured runs per variant. Report medians and dispersion, prefill, decode, time to first token, peak resident memory, Vulkan budget, major faults, swap and disk traffic. Check sustained performance over 15 minutes. Shared RAM and the Vulkan heap overlap.

Compare greedy output and logits against the reference before benchmarking a kernel. Investigate differences and test quality changes separately. Keep each performance comparison to one variable. Follow [the contribution guide](../../CONTRIBUTING.md) for correctness checks and the [experiment manifest](manifest.example.json). Submit focused patches with evidence, including regressions and workloads where the old path wins.
