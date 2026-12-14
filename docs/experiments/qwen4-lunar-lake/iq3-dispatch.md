# Does PR 3416 speed up default Qwen4 decode?

**No direct benefit from this conversion on the measured CPU path.** [PR 3416](https://github.com/JustVugg/colibri/pull/3416) changes how an IQ3_S matrix is packed into expanded R16 codes. The [72 paired conversion measurements](iq3-controlled.md#faster-packing-in-isolation) apply when that representation is requested. They cannot be applied to Qwen4 token throughput.

## Source and execution

On this [Qwen4 engine revision](https://github.com/riccardi-samuele/colibri/blob/78ff7eb3fa19f8116f558f03e334bc799a943a73/c/qwen38_core.h#L1463-L1473), enabling interleaving still calls gq_r16_of. [The selector](https://github.com/riccardi-samuele/colibri/blob/78ff7eb3fa19f8116f558f03e334bc799a943a73/c/ggml_quants.h#L165-L177) excludes expanded forms, including IQ3_S_R16. [Expert admission](https://github.com/riccardi-samuele/colibri/blob/78ff7eb3fa19f8116f558f03e334bc799a943a73/c/qwen38_core.h#L3224-L3242) retains the file rows for IQ3_S. The decision does not depend on prompt depth. The actual row kernel used can depend on batch size.

A separate [instrumented build](iq3_calls.py) counts entries into the specific IQ3_S_R16 packing case, eight-row IQ3_S products and 16-row IQ3_S_R16 products. Both parent and PR produced these counts on the first coding task. A packing entry converts one 16-row group of 256 columns. Counts through prefill include model loading. Decode covers 79 forwards after sampling the first token.

| CPU configuration | Packing entries through prefill | Packing entries during decode | File output rows during decode | R16 output rows during decode |
|---|---:|---:|---:|---:|
| Standard | 0 | 0 | 50,479,104 | 0 |
| Forced R16 positive control | 21,684,224 | 11,649,024 | 0 | 50,479,104 |

The expected count is (36 × 512 + 30 × 2048) × 8 selected experts × 79 steps = 50,479,104. It accounts for every expected IQ3_S output row. Forcing the format in a disposable build demonstrates counter sensitivity. It changes the default logits, so it remains unsuitable as a transparent production optimization. Within either format the PR and parent agreed exactly.

## Speed and output checks

Two uninstrumented native builds, [parent ee60884e](https://github.com/JustVugg/colibri/commit/ee60884ecadbae477f9b3fc0a7b9e61bd78441f7) and [PR 78ff7eb3](https://github.com/riccardi-samuele/colibri/commit/78ff7eb3fa19f8116f558f03e334bc799a943a73), used the same Qwen4-35B-A3B-GSQ-RCO IQ3_XXS checkpoint with Q8_0 ngrams. Core Ultra 7 258V, performance profile on AC, CPU IDs 0–3, GCC 13.3, native OpenMP, F16 KV, 256 expert slots per layer. Lookup, MTP and Vulkan were off. Five greedy short tasks per fresh process with 80 tokens each. The first task warms the process. Rates pool equal decode counts by harmonic mean. Each task had identical generated text hashes across all eight processes.

| Process order, A = parent and B = PR | A tok/s | B tok/s | Pooled difference | Paired wins |
|---|---:|---:|---:|---:|
| ABBA | 5.814 | 9.843 | +69.29% | 7/8 |
| BAAB | 9.126 | 8.761 | −4.00% | 4/8 |
| Both | 7.103 | 9.270 | +30.51% | 11/16 |

The rates are confounded by concurrent CPU activity. The first parent process delivered 3.059–7.608 tok/s after warmup and the second 7.953–9.784. No samples were trimmed. These numbers do not estimate the causal effect of the patch. Zero calls rules out direct savings from the changed code. The runs cannot exclude indirect effects such as binary layout or establish an exact zero wall-time difference. This check covers short prompts. The earlier 4K, 8K and 32K trials tested different decode kernels and are separate experiments.

Two additional uninstrumented runs with DUMP enabled outside the timing series produced identical 397,312,000-byte buffers, 400 × 248,320 float32 values each. SHA-256 was `123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`. The two traced standard runs also matched the first 80 rows of these buffers. The forced runs matched each other and differed from standard.

## Reproduction

Run from the fork root using a new external OUT directory and the linked MODEL directory. Fetch the PR head if missing. The two commits are pinned. The trace probe targets this AVX2 host. Run the tests sequentially without unrelated compute loads for cleaner timing.

```bash
set -eu
d=docs/experiments/qwen4-lunar-lake
git fetch https://github.com/JustVugg/colibri.git refs/pull/3416/head
bash "$d/iq3_proof.sh" "$OUT" "$MODEL"
python3 -B "$d/iq3_calls.py" "$OUT" "$MODEL"
bash "$d/iq3_proof.sh" "$OUT" "$MODEL" --reverse
python3 -B "$d/iq3_verify.py" "$OUT" --reverse
python3 -B "$d/resident_profile.py" "$OUT/resident" "$MODEL" "$OUT/base1.jsonl"
```

## Next measured target

The [projection profile](resident_profile.py) runs the same five tasks in a separate build, tracks only single-stream generation steps and verifies output hashes against the uninstrumented parent. Summed matrix times agreed with the engine's resident-mm timer within 0.1% for each post-warmup request. Each entry below is the median across those four requests, aggregating formats before taking the median. The output head is timed separately by the engine.

| Operation | Milliseconds per decode step |
|---|---:|
| Output head, separate phase | 10.020 |
| DeltaNet QKV | 8.286 |
| DeltaNet output | 4.747 |
| DeltaNet Z | 4.181 |
| FP32 router | 4.122 |

The output projection is the largest individual entry in this breakdown. For a first targeted experiment, benchmark the Q6_K output head on identical captured activations, preserve the complete 248,320 logits and measure total generation time. The largest resident projection is DeltaNet QKV, with 14 Q5_Kr16, 10 IQ4_XSr16 and 6 Q4_Kr16 calls per step. Isolate Q5_Kr16 first within this group. Only a fraction of those costs may be recoverable. The routed expert phase remains a separate large cost.
