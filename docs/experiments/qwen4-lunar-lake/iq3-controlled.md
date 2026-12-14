# IQ3_S controlled decode trials on Lunar Lake

## Original file layout

One 258V laptop, Linux, GCC 13.3, native build, performance profile on AC, CPU IDs 0–3. The checkpoint was Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with Q8_0 ngrams. The [runner](iq3_cross.py) exports upstream dev at [5e609dfb](https://github.com/JustVugg/colibri/commit/5e609dfb0e9273c095425664ce6f84eef11d8193) and instruments one binary. Neither open PR was included. The reference uses upstream arithmetic inside the same dispatcher. The switch surrounds the decode step only and targets single-activation IQ3_S file rows with 512 or 2048 input columns. The two fused versions differ in the dot instruction. See [the earlier study](iq3.md) for the kernel design.

Each depth has its own process with 256 slots per layer, F16 KV and greedy sampling. Lookup, MTP, disk prefix storage and Vulkan were off. The prompt encodes three random keys and requests the keys in order followed by integers. Each process runs one initial request, three untimed logit captures, then all six permutations of the three variants in lexicographic order. Each variant appears twice in each position. The reported rate is the harmonic mean of the six engine rates for 63 decode intervals each. Measurement runs from the first to the last sampled token. Startup, prompt processing and logit capture are excluded. Results apply to warm repeats of one prompt per depth. The continuous timing samples are correlated.

| Prompt tokens | Upstream TPS | Fused VNNI | Pooled change | Wins | Fused AVX2 multiply-adds | Pooled change | Wins |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4,099 | 9.645 | 9.625 | −0.21% | 4/6 | 9.683 | +0.39% | 3/6 |
| 8,195 | 8.497 | 8.577 | +0.94% | 3/6 | 8.144 | −4.15% | 1/6 |
| 32,772 | 8.051 | 8.340 | +3.59% | 5/6 | 8.771 | +8.95% | 5/6 |
| Equal token counts pooled | 8.681 | 8.813 | +1.52% | 12/18 | 8.822 | +1.62% | 9/18 |

The median paired changes were +3.77%, +5.11%, +5.22% for VNNI and −2.17%, −4.14%, +7.50% for multiply-adds in increasing context order. No observations were trimmed. At 32K the median resident matrix time also fell from 33.37 to 30.45 ms in the multiply-add arm even though this code was unchanged. Assigning the entire 8.95% gain to IQ3_S would overstate the evidence. At 8K the same arm lost five comparisons. **Keep the default file kernel.**

All 66 responses delivered 64 tokens, retrieved the keys in order and matched the generated text hash at their depth. Every timed request logged 20,160 routed hits with zero disk loads during decode. Three separate captures per depth matched byte for byte across 64 × 248,320 float32 logits. The first sampled distribution precedes the first candidate step. Timed runs compared text only.

| Depth | SHA-256 per logit capture |
|---|---|
| 4K | `1ebbf51a5fd2b5a1e9297b42ed05270b1af76849b673e3905877b5f73248f87c` |
| 8K | `061a42b8d236754196aa0ffa4d840b2ad249f65d3db0bd61a839e793ffe03ca7` |
| 32K | `784e0faa5df7d8e617cb3cf6a650e37707b8103eb832571dcee5a167a9000ade` |

Five-second samples during timed turns showed median CPU 0 frequencies of 2.57, 2.60 and 2.69 GHz respectively. The system swap-out counter increased by 0, 15 and 0 pages. Available memory stayed above 12 GiB during these timed samples. RAPL energy was inaccessible. Other E-core diagnostics ran during parts of the untimed 8K and 32K prefill. CPU frequency, temperature and background load were uncontrolled. See [the 30 TPS budget](throughput-budget.md) for the difference between accelerating one kernel and accelerating generation.

## Lossless layouts

The [layout probe](iq3_layout.c) compares the original rows, fused VNNI, existing IQ3_S_R16, and two offset-binary kernels. In each signed odd level, n = (w + 15) / 2 is an integer from 0 to 15. Use two times the nibble dot product minus 15 times the activation sum for each 32 values. One implementation uses one dependency chain, the other accumulates low and high nibbles separately. The existing activation quantizer clamps to [−127,127]. Even the largest corrected integer sum has magnitude at most 60,960. The same group scales and FMA order are preserved.

A model-free scalar oracle uses the upstream grid and separately decodes file indices, signs, half values and scales. All six paths matched in 1,024 cases × 16 rows at widths 256 through 2048, covering unaligned starts, extreme activations, sign patterns and scale nibbles. Checks passed under GCC native, x86-64-v3 without VNNI and native ASan plus UBSan. The earlier combined expansion of IQ3_S, IQ3_XXS and IQ2_XXS [changed outputs](decode.md). The present test isolates IQ3_S.

Three single-process sweeps each used 20 ordered rounds per shape with four pinned P cores. Each round tests all five implementations, rotating and reversing the order. The same two real tensors, permutation and synthetic activation vectors as the [file probe](iq3.md) are used. Each output is compared with file rows. The offset implementations share their input buffer. Adjacent arms may share cache state. Earlier exploratory E-core runs are excluded.

| Median paired time saved against file rows | Gate 2048 to 512, three runs | Down 512 to 2048, three runs |
|---|---|---|
| Fused VNNI | 18.7%, 13.3%, 11.7% | 9.3%, 10.3%, 11.2% |
| Existing R16 | 44.8%, 37.1%, 48.9% | 43.8%, 49.5%, 55.5% |
| Offset, one chain | 43.6%, 29.3%, 51.1% | 43.7%, 50.1%, 55.4% |
| Offset, two chains | 39.1%, 34.8%, 50.2% | 43.7%, 49.9%, 55.0% |

Packing 256 experts of one tensor with the existing R16 packer took 64–153 ms across six trials, excluded from kernel timing. Offset conversion would require extra work or a modified packer. All expanded forms cost 138 bytes per 256 weights instead of 110. Replacing all IQ3_S routed weights adds 1.805 GiB at full residency. The custom arithmetic has no consistent advantage over the existing R16 kernel in these sweeps.

## Reproduce the file and layout studies

Use a fresh external directory for RUN. MODEL is the linked model, SHARD the exact first GGUF part whose offsets are specified in [the earlier study](iq3.md). Commands assume Bash, Python 3.11 or newer and the same AVX2/FMA/F16C host. Run from the repository root with DUMP and GQ_EXACT unset.

```bash
set -eu
d=docs/experiments/qwen4-lunar-lake
python3 -B "$d/iq3_cross.py" "$RUN" "$MODEL"
for k in 4 8 32; do
    python3 -B "$d/iq3_cross.py" "$RUN" "$MODEL" --size "$k" \
        > "$RUN/$k.jsonl" 2> "$RUN/$k.log"
done
python3 -B "$d/iq3_analysis.py" "$RUN"
mkdir "$RUN/stock"
git archive 5e609dfb0e9273c095425664ce6f84eef11d8193 c | tar -xf - -C "$RUN/stock"
for mode in fallback sanitize native; do
    case "$mode" in
        fallback) flags=(-O3 -march=x86-64-v3) ;;
        sanitize) flags=(-O2 -march=native -fsanitize=address,undefined -fno-sanitize-recover=all) ;;
        native) flags=(-O3 -march=native) ;;
    esac
    gcc "${flags[@]}" -fopenmp -I"$RUN/stock/c" "$d/iq3_layout.c" -lm -o "$RUN/$mode"
    "$RUN/$mode" --selftest
done
for i in 1 2 3; do
    OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close taskset -c 0-3 \
        "$RUN/native" "$SHARD" 3600550176 1467880224 > "$RUN/layout$i.csv"
done
```

For each run, shape and arm, match by round and take the median of 100 × (1 − arm time / file time).
