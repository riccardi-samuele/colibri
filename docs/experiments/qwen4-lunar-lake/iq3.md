# Single-activation IQ3_S on Lunar Lake

## Question

Can we reduce the work between decoding an IQ3_S code and consuming its integer product while preserving every float32 result? The [earlier trace](decode.md) attributed 20.32 ms per step to these expert products on a different run. The useful ceiling is much smaller than the isolated kernel percentage. For example, saving 8% of 20.32 ms would save 1.63 ms. At a hypothetical 80 ms per step this gives about 2.1% more tokens per second. That is a sensitivity calculation only.

## Design choices

- [Colibri dev at 5e609dfb](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/qwen38_core.h#L5649-L5651) calls the eight-row path for eligible grouped expert products even when there is just one activation. The [reference implementation](https://github.com/JustVugg/colibri/blob/5e609dfb0e9273c095425664ce6f84eef11d8193/c/ggml_quants.h#L4298-L4324) creates eight unsigned vectors and eight sign vectors before consuming them. The candidate consumes each pair immediately, unrolls the row loop and shifts the packed scales by four bits per group. These changes are tested together. Compiler scheduling and register allocation may differ between the probe and the full binary.
- The same grid, sign handling, eight-row reduction, scale multiplication order and per-32 FMA sequence stay in place. There is no repacking, new model allocation, change to GGUF or change to the context limit. Only the disposable single-activation build uses the candidate. A group with more activations stays on the upstream path.
- [llama.cpp x86 IQ3_S](https://github.com/ggml-org/llama.cpp/blob/5dbb191752a217f1269217fbaa3cb71b811da5d8/ggml/src/ggml-cpu/arch/x86/quants.c#L3569-L3579) motivates testing scalar grid loads. The probe builds indices directly from bytes. This tests that design choice here, without porting the Q8_K arithmetic or reproducing its benchmark.
- [T-MAC](https://arxiv.org/abs/2407.00088) uses activation-dependent lookup tables for low-bit inference. IQ3_S already uses a nonuniform grid with independent signs. A direct table for one group of four would need up to 512 grid entries times 16 signs for each activation quartet, before scales. Building it for 512 output rows would require substantial reuse or factorization. The [ik_llama.cpp repacked kernels](https://github.com/ikawrakow/ik_llama.cpp) motivate studying compact row layouts separately. IQ3_K_R4 and IQ3_S have different formats. Neither source establishes a speedup for this checkpoint.

## Measurement protocol

Intel Core Ultra 7 258V, AC power, performance profile, four P cores, GCC 13.3 with native instructions. The [probe](iq3_probe.c) scans all 256 experts from each of two IQ3_S tensors in the first Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shard. The gate tensor is blk.7 (2048 to 512), the down tensor blk.0 (512 to 2048). Each sweep reads 110 MiB in a fixed permutation, synchronizing every eight experts. The gate shape also represents up. The eight activation vectors and scales are synthetic. This excludes routing, paired gate/up scheduling, cache misses during expert admission and attention.

Each arm runs once for warmup, then 24 times in rotating forward and reverse order. A preliminary run had an unbalanced order and is excluded. The default uses two dynamic tiles per expert. The static and four-tile variants both use the fused kernel. AVX2 replaces just the dot instruction with multiply-adds. The probe compares every output byte with the upstream eight-row path after each sweep. Separate synthetic checks compare the fused path at each of eight successive block boundaries for 1,024 inputs across 64 starting offsets.

The engine comparison uses two clean exports of the same upstream revision, independent of both open PRs. The [injector](iq3_build.py) edits one exported header. The [decode probe](decode_probe.py) runs five greedy 80-token requests per process in A/B then B/A order, with fresh usage paths, 256 expert slots per layer, F16 KV, no MTP, lookup or prefix store. Discard the first request per process only for timing. Equal decode counts allow pooling by harmonic mean. The four remaining prompts differ and may still incur expert misses. The phase timers overlap. A separate first-prompt replay with DUMP enabled checks all sampled logits outside timed trials.

## Results and decision

**Keep the upstream default.** The isolated gain replicated. Full-model throughput changed direction across the two process pairs. The evidence supports a controlled follow-up before proposing an upstream dispatch change.

Median paired reduction in time per eight experts, in percent. Positive values mean less time than the reference in the same round.

| Variant | Gate 1 | Gate 2 | Down 1 | Down 2 |
|---|---:|---:|---:|---:|
| Fused with AVX-VNNI | 6.48 | 6.85 | 7.18 | 7.10 |
| Fused with scalar grid loads | −42.71 | −42.99 | −43.09 | −39.72 |
| Fused with AVX2 multiply-adds | 7.47 | 7.38 | 7.56 | 7.57 |
| Fused with static scheduling | 6.60 | 5.37 | 7.55 | 8.45 |
| Fused with four tiles | 5.52 | 4.38 | 5.67 | 6.20 |

The native fused version won 38 of 48 gate rounds and 47 of 48 down rounds. AVX2 multiply-adds warrant a separate full-model trial. The sub-percentage-point differences between the instruction choices are too small to establish a universal winner. Retain the gather for this design.

| Process order | Pooled decode TPS | Routed ms | Resident matrix ms | Output head ms |
|---|---:|---:|---:|---:|
| Reference 1 | 12.437 | 30.938 | 29.120 | 8.447 |
| Fused 1 | 10.863 | 33.062 | 32.119 | 9.323 |
| Fused 2 | 12.012 | 30.703 | 30.927 | 8.958 |
| Reference 2 | 10.917 | 35.022 | 31.473 | 9.257 |

Phase columns are medians of the four post-warmup requests per process in milliseconds per decode forward. Across eight measured requests per arm, pooled throughput moved from 11.627 to 11.409 TPS (−1.88%). The median paired change was +1.35% with five wins in eight comparisons. The pooled figure weights slow requests by their elapsed time. The 8.721 TPS fused request also took 40.867 ms in resident matrices. No samples were trimmed. Changes in unrelated phases and only two process pairs leave the end-to-end effect unresolved.

All synthetic prefix checks and both balanced sweeps passed. Generated text matched by task in all 20 requests, including warmups. The separate replay produced identical 79,462,400-byte buffers (80 rows of 248,320 float32 values each, SHA-256 `a702428b7064d182ff64c261a93d9521da70a71e47e6e60fe8e4eef948b37841`). This covers one short prompt at logit level. Long contexts, speculative overlap, other compilers and other processors remain untested for this experiment.

The next discriminating test is to alternate upstream, fused VNNI and fused multiply-adds inside one warmed process on identical requests, balancing order and logging misses, package power and clocks. Verify that only the intended expert calls switch. Repeat at 4K, 8K and 32K if an end-to-end advantage survives. Separate the scale hoist and unrolling in further trials to identify the smallest useful change.

## Reproduction

Use an empty external directory for RESULTS. MODEL is the linked Colibri model folder. SHARD points to the exact first GGUF file above. Verify offsets with GGUFReader before use on another artifact. The probe reads raw bytes without parsing GGUF metadata.

```bash
set -eu
d=docs/experiments/qwen4-lunar-lake
r="${RESULTS:?}"
rev=5e609dfb0e9273c095425664ce6f84eef11d8193
for a in base fused; do
    mkdir "$r/$a"
    git archive "$rev" c | tar -xf - -C "$r/$a"
done
python3 "$d/iq3_build.py" "$r/fused/c"
for a in base fused; do make -C "$r/$a/c" ARCH=native qwen38; done
for a in base1 fused1 fused2 base2; do
    python3 "$d/decode_probe.py" "$r/${a%?}/c" "$MODEL" ref "$r/$a.usage" \
        > "$r/$a.jsonl" 2> "$r/$a.err"
done
gcc -O3 -march=native -fopenmp -I"$r/base/c" "$d/iq3_probe.c" -lm -o "$r/probe"
for a in balanced repeat; do
    OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close taskset -c 0-3 \
        "$r/probe" "$SHARD" 3600550176 1467880224 > "$r/$a.csv"
done
sed 's/enumerate(TASKS)/enumerate(TASKS[:1])/' "$d/decode_probe.py" > "$r/one.py"
for a in base fused; do
    DUMP="$(realpath "$r")/$a.bin" python3 "$r/one.py" "$r/$a/c" "$MODEL" ref \
        "$r/$a.dump.usage" > "$r/$a.dump.jsonl" 2> "$r/$a.dump.err"
done
python3 "$d/iq3_summary.py" "$r"
```
