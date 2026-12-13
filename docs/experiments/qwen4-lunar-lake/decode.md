# Decode experiments on the Core Ultra 7 258V

[Integrated QSA benchmarks](qsa-integration.md) measure the full decode rate with the request-local cache enabled and disabled.

[Real-context verification](decode-shadow.md) checks cached index scoring and heap selection at 4K, 8K and 32K.

13 December 2026. Read the [latency and memory analysis](decode-context.md) for the model revision, context benchmarks, external comparisons and the budget for 20–23 tok/s. Everything below runs outside the shipping engine.

**Use four P cores, native interleaving, 256 expert slots per layer, F16 KV and plain decode as the reference.** No tested configuration established a consistent improvement with matching outputs. First investigate exact IQ3_S products at short depth and completed-block index reuse at long depth. Keep the two workstreams separately measurable.

## How to interpret these measurements

Linux laptop on battery, interactive desktop. Four P cores (0–3) except the eight-core arm (0–7, adding four E cores). Each process receives the same five tasks in order, one stream, greedy, thinking off, no disk prefix cache, 2,048 capacity, F16 KV, 256 slots per layer, prefill tile enabled. All responses hit the 80-token budget. Exclude the first task from rates, include it in parity. The four measured tasks ask for an LRU cache, a binary search explanation, repetitive dataclasses and a Rust iterator. There are 79 decode intervals per answer. Cache contents accumulate across turns. Equality means matching prompt and completion counts, stop reason and SHA-256 of visible output. The tests measure throughput and agreement. They do not grade code correctness or prove equivalent logits.

The initial sequence was reference, eight, lookup, row, row, lookup, eight, reference. The system changed from balanced to performance during the first row warm-up. Keep the two sweeps separate. Later trials use performance. CPU pressure reached over 50% on the ten-second Linux PSI metric during the second eight-thread process. A busy desktop and changing package conditions can dominate these small differences. The CPU policy stayed under OS thermal controls. No frequency lock or isolated cores. Each entry is one process median across four different tasks, so treat this as screening. Independent paired repetitions per workload on stable power are needed for performance claims.

| Arm | First median tok/s (range) | Second median tok/s (range) | Matching tasks in each | Target forwards over 316 intervals |
|---|---:|---:|---:|---:|
| Four P cores | 9.35 (9.01–10.02) | 7.12 (5.89–9.60) | 5/5 | 316 |
| Four P + four E | 4.76 (4.31–5.07) | 2.95 (1.38–5.35) | 5/5 | 316 |
| Prompt lookup | 6.66 (6.35–7.37) | 6.11 (5.56–6.87) | 5/5 | 313 / 310 |
| File rows, ILV16 off | 10.26 (9.43–10.92) | 8.04 (6.74–10.48) | 2/5 | 316 |
| MTP, two drafts | 7.52 (5.38–7.99) | 6.49 (5.25–6.68) | 5/5 | 124 |

Eight threads increased median resident work from 37.11 to 91.48 ms/token in the initial sweep. Routed work rose from 44.04 to 74.41 while head time rose only from 10.23 to 11.59. Test thread placement and synchronization before adding workers to small projections. Compare fixed P-core teams to dynamic tiles and persistent teams, then schedule independent I/O or packing on E cores. Measure barrier wait and worker imbalance before blaming any core type. In the first lookup process three saved target calls out of 316 leave little room to cover verification overhead. Test patch copying separately before generalizing to code editing. Turning off interleaving changed the LRU, search and Rust responses in both runs.

## Where a short step goes

[Trace builder](build_decode.py) inserts markers into the measured revision. [Reader](decode_trace.py) requires exactly 40 grouped waves and ten index calls per decode step. All five output hashes matched. The 316 post-warm-up steps cover 12,640 expert waves and 3,160 index calls. Times below are means of elapsed intervals per step. The diagnostic writes to stderr and takes timestamps on the primary thread after existing work-sharing barriers. Scheduling, skew and waiting affect the figures. Use uninstrumented builds for throughput.

| Interval or matrix family | ms/step | Next measurement |
|---|---:|---|
| Gate and up projections | 24.23 | Separate codebook extraction from dot products and compare tile sizes |
| Down projections | 12.13 | Preserve per-expert activation scales and output order |
| Expert slot acquisition | 10.46 | Separate cold loads, repacking, page-cache hits and waits |
| Activation and input setup | 0.48 + 0.17 | Low leverage in isolation |
| 2048→8192, Q5_K / IQ4_XS / Q4_K | 5.86 / 4.21 / 1.98 | Measure row unpacking, prefetch distance and dot throughput |
| Q8_0 mixer down, up, inject | 3.21 + 2.91 + 0.61 | Share normalization and input quantization where identical |
| 2048→256, other (router geometry) | 4.97 | Compare an ordered prepacked single-row implementation against the reference |
| QSA index including sort | 0.19 | Sorting alone cost 0.02 at this short depth |

The separate LM head, DeltaNet recurrence and PLE timers had medians of 10.77, 4.33 and 1.73 ms/token. The recurrence is inside DeltaNet and excludes other projections. Profile n-gram page faults with cold and warm histories before optimizing PLE. An exact full-vocabulary GEMV is the target baseline. Vocabulary pruning requires a separate quality test or full verification. The existing router PR handles 16–256 rows. For one row, packing weights every step would add work.

By expert format, gate/up plus down took 20.32 ms for IQ3_S, 6.11 for IQ2_S, 3.26 for IQ2_XS, 3.03 for IQ2_XXS, 2.74 for IQ3_XXS and 0.90 for IQ1_M. IQ3_S alone accounts for 56% of the two product intervals. Prioritize a byte-preserving IQ3_S fast path, with the current row kernel as numerical oracle. Keep gate/up activation reuse already present in grouped decode. Test the actual 2048→512 and 512→2048 shapes with eight experts, single rows and partial draft overlap. Require per-block and complete-logit comparisons before timing.

## Larger expert codes

[Experimental build](build_expert_codes.py) requests existing expanded R16 codes for IQ3_S, IQ3_XXS and IQ2_XXS in CPU expert slots only. At full residency the three changes add 2.625 GiB, bringing routed payload from 11.277 to 13.902 GiB and adding 84 MiB per nominal step. The native test_gq_r16 suite passed, including round trips and its own reference. Its row-kernel gaps were nonzero. Packing reversibility does not establish equality to the deployed GEMV.

The four-process sequence was stock 8.92, expanded 9.26, expanded 9.72, stock 10.39 tok/s. Maximum reported RSS rose from 12.12 to 14.50 GB. Both stock runs matched all responses. Both expanded runs matched only the repetitive dataclass answer. Median routed intervals were 47.49, 40.84, 37.73 and 38.46 ms/token. Changed routing, cache activity, memory and run order confound any throughput comparison. Reject this substitution as a transparent optimization.

Two additional runs with DUMP wrote 400 × 248,320 finite float32 logits each. Stock reproduced the stock hashes and the expansion reproduced its own failures. The first prediction already differed numerically in all five tasks. Maximum absolute differences on the first row were 1.94, 2.63, 1.45, 4.74 and 3.62. The first greedy token differences were at output positions 76, 41, 20, none and 16 (one-based). Even the output with equal text had different logits. Comparing after a different token would mix numerical error with different input histories. Bisect earlier, comparing one layer and the same captured activations before attributing the gap to a particular arithmetic operation.

## Long-index microbenchmark

[decode_index.c](decode_index.c) uses the engine's text RoPE, RMS normalization and dot product, ten layers, four query heads, one query position and synthetic finite vectors. Compare the full sort against a worst-at-root heap and a bytewise radix threshold on nonnegative binary32 scores. Both alternatives finish by sorting the retained blocks, including the block-ID tie break. Each arm checks all 512 score/ID pairs per layer against uncached full sort. A separate all-equal case checks radix ties. The same query is reused across layers with different raw keys. One warm-up, twelve timed repetitions per depth and arm, rotated order, one extra reference before each group. All 288 timed cases passed. These are medians in milliseconds for scoring and ranking together across ten layers.

| Depth | Full sort | Cached + sort | Heap | Cached + heap | Radix | Cached + radix |
|---:|---:|---:|---:|---:|---:|---:|
| 4K | 1.671 | 0.867 | 1.516 | 0.750 | 1.396 | 0.646 |
| 8K | 3.342 | 1.796 | 2.715 | 1.186 | 2.530 | 0.985 |
| 32K | 15.999 | 8.419 | 10.099 | 2.775 | 9.906 | 2.897 |
| 128K | 82.075 | 45.418 | 45.700 | 10.302 | 48.579 | 12.468 |

The cached arms exclude initial key construction. Query preparation, token expansion, attention, the rest of the model, session state and cache invalidation are outside this test. The 128K result is a synthetic geometry test only. At 32K, caching alone reduced the median scoring interval from 9.60 to 2.20 ms. Heap selection with cached keys reduced the median ranking interval from 6.22 to 1.17 ms. Prefer a simple stable heap for the first long-depth experiment. Radix wins here at 4K and 8K but requires a finite-score guard, deterministic threshold handling and architecture-specific crossover validation.

## Speculation

The two-draft head accepted 192 of 239 proposals in the four measured tasks per run. It emitted 316 decode tokens in 124 target calls. With 100% acceptance on the repetitive task it still needed 27 calls, plus the draft and verification work. The Q6_K output has no host int8 rows for the current shortlist path. The log confirmed a full vocabulary scan. Trials below change one setting from the two-draft MTP arm per fresh process. All matched five of five text hashes. Median draft scoring uses the lm-draft clock divided by emitted decode intervals, including rejected work.

| MTP mode | Target calls | Median tok/s | Range | Draft ms/token |
|---|---:|---:|---:|---:|
| Two proposals, run 1 | 124 | 7.52 | 5.38–7.99 | 10.16 |
| Two proposals, run 2 | 124 | 6.49 | 5.25–6.68 | 11.69 |
| INT4 draft head | 127 | 8.44 | 5.13–10.89 | 6.63 |
| One proposal | 168 | 7.33 | 5.27–8.09 | 7.49 |
| Adaptive depth | 128 | 8.90 | 5.52–11.72 | 8.35 |

The INT4 draft copy occupied 0.27 GiB and took 0.5 s to build. Adaptive depth reached 11.72 tok/s on repetitive code and 5.52 on the LRU task. The range matters more than a single peak. For adaptive depth 316/128 = 2.47 useful tokens/call. To beat 10 tok/s each complete cycle including drafting must average below 247 ms. The observed four-task aggregate was 8.14 tok/s, about 303 ms/cycle. Even removing 8 ms/token of head cost alone would be insufficient. Next compare a Q6_K-compatible draft shortlist and shared expert reads across verification rows, retaining full target checks. Test one and two proposals against an online cost gate with a no-draft option and rollback under rejection.

## Reproduction

Use an external empty directory for results and all exports. Set MODEL to the absolute path of the imported two-shard model. Use the fork with the measured commit available. Run from the repository root on Linux. Record power, CPU pressure and effective affinity for every run. Do not mix trace, DUMP and throughput measurements.

```bash
set -eu
d="$PWD/docs/experiments/qwen4-lunar-lake"
out=$(mktemp -d)
rev=c682b91f20417f13d242c38edfb45ee0a4020f74
git archive "$rev" c | tar -xf - -C "$out"
make -C "$out/c" qwen38
run_probe() {
    python3 "$d/decode_probe.py" "$1" "$MODEL" "$2" "$out/$3" \
      >"$out/$3.jsonl" 2>"$out/$3.log"
}
for tag in ref1 eight1 lookup1 row1 row2 lookup2 eight2 ref2 mtp1 mtp2; do
    run_probe "$out/c" "${tag%?}" "$tag"
done
python3 "$d/build_decode.py" "$out/trace-engine"
run_probe "$out/trace-engine/c" ref trace
python3 "$d/decode_trace.py" "$out/trace.log"
gcc -O3 -march=native -fopenmp -I"$out/c" "$d/decode_index.c" -lm -pthread -o "$out/index"
OMP_NUM_THREADS=4 taskset -c 0-3 "$out/index" >"$out/index.csv"
python3 "$d/build_expert_codes.py" "$out/expanded"
make -C "$out/expanded/c" tests/test_gq_r16
OMP_NUM_THREADS=4 "$out/expanded/c/tests/test_gq_r16"
run_probe "$out/c" ref ref3
run_probe "$out/expanded/c" ref codes1
run_probe "$out/expanded/c" ref codes2
run_probe "$out/c" ref ref4
DUMP="$out/stock.bin" run_probe "$out/c" ref stock-dump
DUMP="$out/codes.bin" run_probe "$out/expanded/c" ref codes-dump
sha256sum "$out/stock.bin" "$out/codes.bin"
Q38_DRAFT_HEAD=int4 run_probe "$out/c" mtp draft4
Q38_MTP_DRAFTS=1 run_probe "$out/c" mtp single
Q38_MTP_DRAFTS=0 run_probe "$out/c" mtp autoDepth
(cd "$out" && python3 "$d/analyze_decode.py" ref1 eight1 lookup1 row1 row2 lookup2 eight2 ref2 mtp1 mtp2 trace ref3 codes1 codes2 ref4 draft4 single autoDepth)
```

The first sweep used the same five tasks and controls in a local wrapper with taskset. The published probe sets Linux affinity directly before launching the engine. The index CSV arm numbers 0–5 follow the six columns in table order. Compute the median of (score_us + rank_us) / 1000 per depth and arm.

## AC follow-up after the 32K trace

The same test ran on AC after the longer index checks. All 85 five-second telemetry samples recorded AC and the performance profile. The earlier battery trials and this sequence total 125 short requests and 10,000 output tokens including warm-ups, diagnostics and parity runs. The separate long-context traces are excluded from that count. All five AC processes reproduced the five stock response hashes.

| In execution order | LRU | Search | Dataclasses | Rust | Median tok/s | Target calls | Max reported GB | CPU pressure range % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Four P cores | 7.754 | 7.811 | 8.200 | 8.263 | 8.01 | 316 | 12.12 | 1.57–9.13 |
| Eight cores | 2.276 | 2.310 | 4.094 | 4.588 | 3.20 | 316 | 12.17 | 6.98–63.65 |
| Adaptive MTP | 7.752 | 7.745 | 7.637 | 9.787 | 7.75 | 128 | 12.73 | 14.41–31.69 |
| Adaptive MTP + INT4 draft | 7.608 | 9.009 | 12.224 | 8.203 | 8.61 | 131 | 13.05 | 6.68–12.90 |
| Four P cores, repeat | 6.477 | 6.905 | 6.036 | 6.966 | 6.69 | 316 | 12.12 | 8.19–25.24 |

Pressure is the system-wide Linux CPU PSI some avg10. Reference drift exceeds the median difference between the combined arm and the first reference. The combined arm won on two tasks against the first reference and four against the second. Its INT4 draft-only copy cost 0.27 GiB and 0.6 seconds to construct. The full head checked proposals. Eight threads had 171.44 ms of median resident work per token against 43.23 in the first reference, while full head time was 11.16 versus 11.34 ms. The high CPU pressure confounds attributing that difference to E cores. Keep the four-P-core reference and focus another controlled trial on the combined arm. Require stable power and comparable pressure across randomized blocks. Measure useful task completion, including load, prefill, time to first text and checks on generated code, alongside steady decode.

```bash
run_probe "$out/c" ref acRef1
run_probe "$out/c" eight acEight
Q38_MTP_DRAFTS=0 run_probe "$out/c" mtp acAuto
Q38_MTP_DRAFTS=0 Q38_DRAFT_HEAD=int4 run_probe "$out/c" mtp acCombo
run_probe "$out/c" ref acRef2
(cd "$out" && python3 "$d/analyze_decode.py" ref1 acRef1 acEight acAuto acCombo acRef2)
```
