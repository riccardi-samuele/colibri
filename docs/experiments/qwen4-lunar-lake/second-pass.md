# Qwen4 on the 258V · Tests on real activations

13 December 2026. Follow-up to the [first study](README.md). Same IQ3_XXS and Q8_0 files, CPU-only builds of [Colibri dev 5e609dfb](https://github.com/JustVugg/colibri/tree/5e609dfb0e9273c095425664ce6f84eef11d8193), GCC 13.3 with native optimization, OpenMP on CPUs 0–3, AC power and a live desktop. The experiments export a temporary source snapshot. The shipping engine stays unchanged.

**Change the order of work.** Put the FP32 router ahead of sparse selection for prompt speed. Review the attention workspace estimate separately for long context. For repeated chats measure the fraction of the prompt that the runtime actually restores. These decisions address three different workloads.

## What the real 4K run changed

A diagnostic build ran the same 4,099-token input three times at capacity 16,896, with 64 generated tokens and 256 expert slots per layer. All three output hashes matched the original CPU run. The first request had zero prefix reuse. The next requests restored 4,097 and 4,099 positions from the prompt-end snapshot. Time to first visible text fell from 139.884 s to 0.147 s and 0.018 s. Total request time was 149.826, 6.495 and 7.070 s. This measures exact replay. An edit that invalidates a recurrent checkpoint may cost a full prefill. Keep stable repository instructions and files before the changing query and test branching conversations against clean replay.

The trace writes per-matrix timings and runs both selection algorithms. Compilation overlapped part of the trace. Use the trace to rank work, with separate timed builds for comparisons. An earlier uninstrumented attempt stopped after 96 s at a conservative cumulative swap-write threshold despite 15,039 MiB available. The subsequent runs guarded available memory below 4,096 MiB and swap writes over 128 MiB per ten seconds. The trace reached a minimum of 12,412 MiB available with 2.68 MiB of system swap writes. Existing swap occupancy was high throughout. Package energy counters were inaccessible.

| First prefill component | Time | Interpretation |
| --- | ---: | --- |
| Resident matrix operations | 59.881 s | Includes router and mixer projections |
| Routed experts | 33.473 s | Computation after selection, plus associated work |
| DeltaNet | 29.706 s | Includes projections and 11.808 s of recurrence |
| QSA attention | 12.567 s | Attention over selected positions |
| QSA indexing | 1.536 s | Includes both selection methods and checking |

Phases overlap. Of the resident operations, **640 calls** at 256 rows × 2,048 inputs × 256 outputs took **16.266 s**. The [grouped expert path](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/qwen38_core.h#L5845) computes those logits before choosing eight experts. Four Q8 mixer streams also merit attention. Across multi-row calls the 8192→256, 256→8192 and 8192→4 projections took 7.154, 7.004 and 4.092 s. The last has 64 times fewer output rows than the down projection, yet consumes over half its time. Both use the same normalized input. Profile shared quantization and reuse the activation between down and inject before trying a new weight format. Measure normalization, activation packing and dot products separately.

### Why the first synthetic result did not settle the question

The [trace builder](build_trace.py) checks every prunable row against a full sort, comparing IDs and scores in order. Across the three requests, 22,390 layer-rows passed, covering 11,463,680 retained positions in the ranked block lists. For the 20,450 such rows in 2,048-row chunks, full sort consumed 1.372 summed worker seconds and the heap 1.284. That is only 1.07×. Neither total is wall time. The 4K run reaches roughly twice the retained block count. The previous synthetic 128K case had 64 times the retained count. Those ratios describe different problems. At 4K even removing the whole instrumented index phase would save about 1.1% of first-text time. Keep a threshold and test real 32K and longer distributions before a sorting PR.

## New AVX2 experiment

The [original FP32 loop](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/qwen38_core.h#L416-L427) compiled to vector multiplies followed by serial scalar additions. A horizontal reduction or fast math can change a near tie and route a token differently. [router.h](router.h) packs eight output channels per thread into a 64 KiB panel, broadcasts each activation and advances eight independent row accumulators. Each lane sums in the original input order. Disassembly confirmed separate packed multiplies and adds. Repacking is included in the time. The prototype targets GCC/AVX2 and FP32 calls of this shape with 8–256 rows. Decoding a single token takes the existing path.

The verification build alternated execution order within each pair, compared the entire result with memcmp and fed the candidate into the next stage. All **360 calls and 19,619,840 logits** matched bit for bit over the 149, 630 and 1,143-token sequence. All three final outputs matched the first study. The candidate was faster in 360 of 360 calls. Instrumented totals were **7.355 s vs 0.354 s**, about **20.75× for this projection**. Calls share weights, thread state and caches. This is a local kernel comparison. The scalar, tail and zero-input checks at eleven row counts also passed under AddressSanitizer and UndefinedBehaviorSanitizer.

Holding the 4K trace fixed, replacing 16.266 seconds by 16.266 / 20.75 would save about 15.5 seconds, roughly 11% of its first-text time. That is an extrapolation from shorter inputs. The following separate-process comparison tests whether gains survive other costs.

### End-to-end results with verification disabled

One experimental binary, four fresh processes in reference / tile / tile / reference order. Each process used the same three prompts in increasing order and generated 48 tokens per turn. Logs showed zero prefix reuse. The comparison script checked requested settings, lengths, input and output hashes and retrieval. All twelve responses passed. System swap writes were zero with at least 13,668 MiB available.

| Pair | Input | Reference first text, s | Tile first text, s | Reference total, s | Tile total, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 149 | 8.942 | 6.490 | 14.962 | 11.627 |
| 1 | 374 | 11.612 | 9.889 | 16.362 | 14.799 |
| 1 | 630 | 19.227 | 19.650 | 24.273 | 23.579 |
| 2 | 149 | 6.997 | 5.271 | 11.993 | 8.967 |
| 2 | 374 | 9.398 | 8.578 | 13.327 | 12.515 |
| 2 | 630 | 19.402 | 16.466 | 24.671 | 21.554 |

Median paired reductions were 29.86% in prefill resident matrix time, 14.99% to first text and 11.09% in total request time. Total time decreased in all six comparisons, ranging from 2.86% to 25.24%. At 630 tokens first text regressed by 2.20% in pair one. Turn times exclude startup. The two process pairs share fixed prompts and a changing thermal and desktop load. Only two observations per shape exist. Single-token decode varied even though the tile was inactive there. Do not assign that variation to the kernel. These results justify a larger trial before enabling a default.

## Long-context memory audit

All twelve dev Qwen4 MoE unit tests passed, including half-storage planning. With this imported configuration the planner charges 25,604 bytes per position for served half K/V, float index keys and token IDs, against 46,084 in float mode. At 128K that saves 2.5 GiB. Model state, experts and scratch use additional memory.

A separate issue appears when [the planner](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/family_registry.py#L517-L547) prices the attention workspace. Its block-ranking term is fixed per forward. The [runtime](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/qwen38_core.h#L4290-L4302) allocates an eight-byte score/ID pair for every row times the maximum number of complete blocks. The selected positions and query index also scale with rows. [audit_workspace.py](audit_workspace.py) counts the live outer arrays, projection buffers, heads, index queries, two counts, selection and ranking. It excludes stack, thread pools, allocator overhead and other layers. It evaluates a full CPU segment ending at each depth. All entries below are MiB.

| Segment | End position count | Rank alone | Concurrent allocation floor | Planner workspace |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 32,768 | 128 | 353.07 | 226.20 |
| 2,048 | 65,536 | 256 | 481.07 | 226.20 |
| 2,048 | 131,072 | 512 | 737.07 | 226.29 |
| 1,024 | 131,072 | 256 | 368.54 | 113.28 |
| 512 | 131,072 | 128 | 184.27 | 56.77 |
| 2,048 | 262,144 | 1,024 | 1,249.07 | 226.54 |

The table **explicitly sets COLI_PROMPT_SEGMENT** so both sides use the same row count. The default CPU segment is 2,048, while the unset planner budgets up to 8,192 rows to cover chains. At 128K the unset planner allows 904.39 MiB, which exceeds this CPU floor. At 256K its 904.64 MiB falls below the floor. Additional runtime reserves can absorb part of a gap. These are allocation estimates and cannot establish a crash or a usable context. The CPU score heap experiment still allocates the whole ranking matrix.

A focused planner contribution should compare the peak of simultaneous QSA allocations with the other phase peaks, preserve the distinction between explicit and default segment sizes, and test 512, 2,048 and 8,192 rows on both Qwen families. A separate runtime experiment should scan blocks in bounded tiles, merge per-thread winners deterministically and avoid ever allocating the full score matrix. Measure memory and index latency together. For the next capacity sweep, start at 32K with explicit 2,048 and 512 rows, then increase through 48K and 64K. Keep 256 output positions free and rerun retrieval and coding checks. The measured lower bound remains 32,772 input positions from the earlier CPU run.

## Graphics and external comparisons

The [Vulkan matrix properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkCooperativeMatrixPropertiesKHR.html) describe supported operand shapes. An [independent Xe2 report](https://github.com/ggml-org/llama.cpp/issues/30503) observed a similar gate in llama.cpp flash attention on a discrete B580 with another driver. A successful unadvertised shape there gives no portability guarantee on ANV. Use an advertised tile and verify the actual IQ formats before changing dispatch. [External Qwen4 benchmarks](https://github.com/ibockowsky/qwen4-llama-bench) separate code, tool use and retrieval on a 32 GB discrete GPU. Borrow the workload distinction. Comparing its raw speeds to this integrated system would confound memory topology, model files and software.

On the full pinned dev source, the memory-type suite passed and two Vulkan chain runs passed on Intel Graphics LNL, each with 8,174 frames, 12,697 operations and 749 matmuls. Both used the available path and skipped cooperative full attention. The build emitted two missing-initializer warnings for the snap field in the Vulkan test. The earlier ten attention mismatches did not recur. These tests cover the backend, leaving the full-model GPU comparison on dev open.

## Reproduction

Run in this directory on the study host with the pinned Git object available and MODEL pointing to the imported model directory. Use a fresh external directory. The commands below show the workload. Monitor system memory separately and stop on pressure. The original host also isolated usage files and set COLI_PARK_MIN to 1048576. The build scripts use exact source markers and refuse existing destinations. The installed model and shipping executable stay separate.

```bash
set -e
out=$(mktemp -d)
model=$(realpath "${MODEL:?Set MODEL to the imported directory}")
export OMP_NUM_THREADS=4 COLI_VULKAN=0 COLI_TIMERS=1 COLI_PREFIX_LOG=1 COLI_PARK_MIN=1048576
gcc -O3 -march=native -Wall -Wextra -Werror -fopenmp check_router.c -o "$out/check"
"$out/check"
python3 build_trace.py "$out/trace"
python3 build_router.py "$out/router"
python3 audit_workspace.py "$out/trace/c" "$model" > "$out/workspace.csv"

measure_qwen4() {
  local name=$1 build=$2 mode=$3 ctx=$4 tokens=$5
  shift 5
  mkdir "$out/$name"
  TRIAL_ROUTER="$mode" COLI_USAGE="$out/$name/usage" taskset -c 0-3 \
    python3 "$out/$build/c/tools/benchmark_qwen4_context.py" "$model" \
      --ctx "$ctx" --cap 256 --tokens "$tokens" --repeat 1 --seed 41 --depths "$@" \
      > "$out/$name/turns.jsonl" 2> "$out/$name/engine.log"
}
measure_qwen4 replay trace ref 16896 64 3980 3980 3980
measure_qwen4 check-live router verify 4096 48 32 512 1024
for name in ref1 tile1 tile2 ref2; do
  measure_qwen4 "$name" router "${name%?}" 4096 48 32 256 512
done
python3 compare_runs.py "$out/ref1" "$out/tile1" "$out/ref2" "$out/tile2"
```

For the independent upstream checks, export the unmodified c directory with git archive at 5e609dfb. From that directory run `python3 -m unittest discover -s tests -p test_qwen4_moe.py`, then `make VK=1 vk-memtype-check vk-chain-check` and repeat `make VK=1 vk-chain-check`.

## Decision before a PR

Keep the prototype opt-in. Repeat at least five independent pairs per workload including 4K and 8K, then validate 32K. Test real coding edits with a small suffix, mid-file changes and new sessions. Record time to a passing solution. Check output and routing near ties under compiler and ISA variations, add a reference fallback and test stack limits. Restrict any dispatch to confirmed CPU shapes. Run the upstream oracle and targeted tests before submission. Keep the planner correction and any tiling of QSA scratch separate from the router change.
