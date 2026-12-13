# Checking QSA index reuse on real Qwen4 decode steps

13 December 2026. Follow-up to the [decode study](decode.md) and [time budget](decode-context.md). Same engine, model, 256 expert slots, four P cores and half-precision K/V as the context pairs. The strongest measured long-context opportunity is to reuse completed, normalized and rotated index keys and select the best 512 blocks with a bounded heap. This changes neither the retained budget nor the precision.

## What was measured

[build_index_shadow.py](build_index_shadow.py) exports a diagnostic executable. During prefill it copies completed pooled keys. At each eligible single-row step, two implementations compute the ordered positions. One pools raw keys, normalizes, rotates, scores and fully sorts. The other reads cached vectors, computes any newly completed key, scores, maintains a heap and sorts the retained set. The test alternates which implementation runs first. It aborts on a byte mismatch in any retained score/ID pair or any selected token position, including the tail. The attention computation uses the agreed selection once.

| Input + generated | Decode steps | Original median ms | Cached + heap median ms | Paired saving ms, median [Q1, Q3] | Faster steps |
|---|---:|---:|---:|---:|---:|
| 4,099 + 64 | 63 | 3.008 | 1.292 | 1.669 [1.549, 1.812] | 59/63 |
| 8,195 + 64 | 63 | 5.950 | 1.790 | 4.117 [3.999, 4.241] | 63/63 |
| 32,772 + 256 | 255 | 24.366 | 4.014 | 20.361 [19.974, 20.914] | 255/255 |

Sum the ten index intervals within each decode step before computing medians. A single-row prefill chunk at 4K and 8K is excluded. Paired savings use original minus candidate on the same step. Quartiles use Python statistics.quantiles with n=4. All 3,810 decode layer comparisons passed, covering 1,950,720 retained block records. Prompt and visible output SHA-256 matched the earlier full-model runs at all three depths. Three codes were recovered in order each time. At 32K the median per-layer saving was 2.003 ms with reference first and 2.056 ms with candidate first.

The 4K run was on battery, power changed during the 8K prefill, and 32K ran on AC. The OS performance profile was active. CPU contention varied. One process and one retrieval workload per depth. Consecutive steps within a request are correlated. Shared setup, allocation of the cache, copying keys during prefill, diagnostic comparison and subsequent attention are outside these intervals. The cache and heap are combined here. Use the synthetic ablation to separate them, then repeat on real data. The diagnostic ran both paths and therefore cannot establish a full-model throughput improvement.

At 32K the median component ratio is 6.07×. For scale only, subtracting 20.361 ms from the earlier 129.27 ms/token yields 108.91 ms/token or 9.18 tok/s. That mixes separate runs and a median component with an average step. It is an estimate, with no allowance for integration costs. The 4K saving offers much less leverage.

## Reproduce

Use the shell setup from [the decode study](decode.md#reproduction), including the external export at the measured revision. Use a fresh process for every depth and arm. The diagnostic requires append-only text in one sequence. Never deploy this executable as a server.

```bash
python3 "$d/build_index_shadow.py" "$out/shadow"
cp c/tools/benchmark_qwen4_context.py "$out/c/tools/"
export OMP_NUM_THREADS=4 COLI_VULKAN=0 COLI_TIMERS=1 COLI_PREFIX_LOG=1
export COLI_PARK_MIN=1048576 Q38_ROUTER_AVX2=1
check_depth() {
    local arm engine dir
    for arm in baseline shadow; do
        engine="$out/c"
        if [ "$arm" = shadow ]; then engine="$out/shadow/c"; fi
        dir="$out/$arm-$1"
        mkdir "$dir"
        COLI_USAGE="$dir/usage" taskset -c 0-3 python3 "$engine/tools/benchmark_qwen4_context.py" "$MODEL" \
          --ctx "$1" --cap 256 --tokens "$2" --repeat 1 --depths "$3" \
          >"$dir/turns.jsonl" 2>"$dir/engine.log"
    done
    python3 "$d/analyze_shadow.py" "$out/shadow-$1" "$out/baseline-$1"
}
check_depth 4608 64 3980
check_depth 8704 64 8076
check_depth 33280 256 32652
```

## Next contribution

1. Keep diagnostic storage out of production. Attach allocation, ownership and per-layer valid lengths to the sequence. Model the extra 40 MiB at 32K and 160 MiB at 128K, with a lazy allocation fallback. Preserve raw keys and prefix compatibility initially.
2. Isolate cached summaries from selection. Time a cache-only build first. Then test the heap independently above a measured crossover. Preserve ordering, fall back on nonfinite scores, and make the heap verify the original tie break.
3. Exercise reset, overwritten suffixes, prefix restore, rollback after rejected drafts, partial blocks, multiple independent sequences, low memory and non-text positions. A single static cache shared between conversations would be incorrect. The research executable intentionally supports only a fresh append-only process.
4. Require the exact same logits and generated tokens on fresh and resumed requests. Add negative tests that corrupt a summary or selected ID. Measure candidate-only decode separately from the shadow executable. Alternate at least five independent pairs per workload on stable power, plus sustained runs, cold/warm prefill, peak RSS, swap and AC/battery reporting. Keep short-context regressions visible.
