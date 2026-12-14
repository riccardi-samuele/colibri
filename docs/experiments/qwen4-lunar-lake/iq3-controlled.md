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

## Whole-model layout screen and rejection

The [4K shadow experiment](iq3_packed.py) uses a separate build, original prefill and three copies of the observed IQ3_S weights. Alternate buffers are accessible only to the grouped decode call. No alternate bytes are installed in generic model slots. Selection uses the cold decode trace, so it assumes foreknowledge of subsequent requests. All three arms in this experiment share the extra allocation. Compare them only within this experiment.

| 4,099 tokens | Pooled TPS | Wins over file rows | Median routed ms | Median resident ms |
|---|---:|---:|---:|---:|
| File rows | 8.136 | — | 38.733 | 37.178 |
| Existing R16 | 10.690 | 6/6 | 22.788 | 31.640 |
| Offset with two chains | 10.040 | 5/6 | 25.029 | 33.837 |

All three logit captures matched the earlier 4K hash. The existing R16 arm gained 31.39% pooled and 25.92% by median paired change. It also benefited from variation in unrelated resident work. Building both alternate copies for 6,417 matrices took 6.329 s and 6.76 GiB extra. System swap-outs rose by about 3.4 GiB through warmup. Memory placement and first touch also differed. These conditions rule out adopting the measured gain as a production estimate. The two-copy screen stopped at 4K.

The [single-representation test](iq3_admit.py) selected existing R16 only for IQ3_S at expert admission in a disposable upstream build. That selection also affects prefill. Both arms ran the same five short prompts of 80 generated tokens with DUMP enabled. All 248,320 logits in each first row differed, with maximum absolute errors of 2.26 to 4.29. Four of five generated text hashes differed. The first divergence precedes single-token decode. A byte-exact converter and single-activation equivalence do not imply equivalence of the full multi-row path. The earlier success applies only when keeping the original prefill path. No R16 admission change belongs in the upstream submission.

A follow-up should capture the first differing layer and projection before trying to change format selection. For a decode-only promotion policy, require exact prefill after the next user message, a measured hit-rate break-even including conversion, a memory budget, safe eviction and live rollback. Avoid retaining two alternate buffers on this 32 GB laptop.

## Faster packing in isolation

[The converter change](https://github.com/riccardi-samuele/colibri/commit/33f6d03d12018f3bac67931b119e9a39676d85d8) handles four codes at once. It preserves the selection policy and output format. The existing Qwen36 paths that request grown codes can call this packer. Qwen4's default file-row path does not use this conversion. The [paired harness](iq3_pack.c) compiles separate objects from clean and patched upstream headers. Each timing covers 256 matrices, 110 MiB input and 138 MiB output. The buffers are allocated before timing. Each shape gets one warmup per arm and 12 alternating AB/BA pairs. Every sweep after initialization checks all packed bytes, outside timing.

| Build and run | Width | Before median ms | After median ms | Median paired time saved |
|---|---:|---:|---:|---:|
| Native 1 | 2048 | 92.32 | 26.13 | 72.11% |
| Native 1 | 512 | 86.69 | 25.55 | 71.88% |
| Native 2 | 2048 | 79.75 | 17.46 | 77.40% |
| Native 2 | 512 | 83.70 | 17.85 | 78.34% |
| x86-64-v3 | 2048 | 91.88 | 25.92 | 73.23% |
| x86-64-v3 | 512 | 77.75 | 17.43 | 76.91% |

All 72 timed pairs favored the new packing code. The instrumented candidate also passed ASan and UBSan against the original reference. The focused R16 tests passed at 1, 4 and 8 threads in both builds. A separate build with the endian macro undefined exercised the portable sign construction on the same little-endian host. No physical big-endian machine was tested. Strict GLM checks passed at 32/32 teacher-forced positions and 20/20 greedy tokens. All 17 GLM harness tests passed. The full project test suite was not run.

For a second parity check, both builds used the same disposable IQ3_S admission override. Only the packer differed. All 400 × 248,320 logits matched byte for byte (SHA-256 `e03c9e25529fa9eeb3eee26b8b4c3d37919b992f3042377d1ad5c73db667599e`). This confirms parity against existing R16 on those prompts. The default-versus-R16 failure above still applies. The instrumented token rates include DUMP and are excluded from throughput claims.

### Reproduce the packing comparison

Use the stock export above. Run the following from the fork with the experiment scripts available. The patch applies to dev independently of the Qwen4 experiments.

```bash
set -eu
d=docs/experiments/qwen4-lunar-lake
mkdir "$RUN/patched"
git archive 5e609dfb0e9273c095425664ce6f84eef11d8193 c | tar -xf - -C "$RUN/patched"
git show --format= 33f6d03d12018f3bac67931b119e9a39676d85d8 | (cd "$RUN/patched" && git apply -)
for arch in native x86-64-v3; do
    gcc -O3 -march="$arch" -fopenmp -I"$RUN/stock/c" -DIQ3_REFERENCE \
        -c "$d/iq3_pack.c" -o "$RUN/ref.o"
    gcc -O3 -march="$arch" -fopenmp -I"$RUN/patched/c" \
        "$d/iq3_pack.c" "$RUN/ref.o" -lm -o "$RUN/pack"
    OMP_NUM_THREADS=4 OMP_PLACES=cores OMP_PROC_BIND=close taskset -c 0-3 \
        "$RUN/pack" "$SHARD" 3600550176 1467880224 > "$RUN/$arch.csv"
done
```

For the high-memory shadow experiment, use a separate new output directory and replace iq3_cross.py with iq3_packed.py in the build and size 4 commands. Pass the new directory and 4 to iq3_analysis.py. For the disposable admission screen run iq3_admit.py on a fresh exported c directory, build qwen38 with ARCH=native and run decode_probe.py in ref mode twice with LAB_IQ3 set to 0 then 1. Use distinct usage and DUMP paths. Never enable the lab admission override for production.
