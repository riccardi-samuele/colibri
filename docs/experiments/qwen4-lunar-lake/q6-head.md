# Qwen4 vocabulary projection on Lunar Lake

The native CPU head is **Q6_Kr16** (type 67). The GGML call received one 2,048-element FP32 input and produced 248,320 logits. The matrix contains 417,177,600 bytes. This confirms the dispatch for the [projection profile](iq3-dispatch.md) on the linked IQ3_XXS checkpoint. The profile's 10.020 ms/forward was a separate run.

See the [prefetch follow-up](q6-prefetch.md) for a subsequent candidate and the updated decision.

## Replay against the unmodified engine

The capture build exported the matrix once and recorded inputs immediately before the GGML call. Each prompt had two prefill forwards. The first projection had no corresponding sample. A naive one-to-one replay failed on the first row even for stock. Matching the last prefill projection and all 79 decode projections per request resolved it. The entire sampled logit file matched the earlier unmodified parent dump byte for byte (SHA-256 `123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81`).

Each of the three variants matched **99,328,000 FP32 values** by memcmp on four threads across five tasks. Fixed calls the existing AVX2 kernel with constant dimensions. Compact unrolls the block and starts each integer dot with the activation sum correction. Wide also expands each 6-bit code into a byte before timing. It needs about 121 MiB more for a replacement matrix, or 519 MiB extra if the original stays live. All variants retain the same FP32 reduction order. This experiment targets AVX2 with AVX-VNNI on the Core Ultra 7 258V.

Each input exercises all four paths. Four warmup inputs are excluded. A balanced four-input rotation places every path in every position and balances consecutive pairs within rows. Times include activation quantization. Changes use the median of ratios of summed times per four-input block. Negative means faster. Other CPU workloads varied during the experiment. Compare paths within each row only.

| Threads | Inputs | Stock median ms | Fixed | Compact | Wide |
|---:|---:|---:|---:|---:|---:|
| 4 | 400 | 16.910 | +1.22% | +1.75% | +6.18% |
| 8 | 64 | 8.785 | −1.80% | −1.07% | +17.10% |
| 2 | 64 | 14.472 | −2.01% | −1.27% | +1.61% |
| 6 | 64 | 9.218 | +1.16% | −2.10% | −2.49% |

Fixed and compact each won 44/100 blocks on four threads. Wide won 33/100. The smaller secondary runs have only 16 blocks each. No general thread-count recommendation follows from these sequential runs. GCC 13.3 emitted an aggressive-loop warning in the upstream gq_lane_sums scalar tail during replay compilation. The 2,048-element vector divides evenly into the AVX2 loop, leaving no scalar iterations for this shape.

## End-to-end crossover

The fixed path has the smallest code change and uses no extra weight storage. One native engine alternates stock A and fixed B for decode only, with four threads, MTP and lookup disabled, no logit dumping, and the same first task repeated. Exclude one stock warmup and keep both ABBA and BAAB blocks. Compare equal token budgets by summing elapsed times (reciprocal rates) within each arm.

All nine completions had the same text hash and 80 tokens for a 35-token prompt. Every B request executed the candidate exactly 79 times. The stock warmup took 3.394 TPS. Post-warmup results follow in request order.

| Order | TPS | Head ms/forward | B throughput change | B head time change |
|---|---|---|---:|---:|
| ABBA | 10.105, 10.046, 10.059, 10.683 | 10.364, 10.209, 10.235, 9.956 | −3.21% | +0.61% |
| BAAB | 12.673, 13.327, 12.970, 12.539 | 8.948, 8.785, 8.866, 9.072 | −4.11% | +2.09% |

A second 400-input replay on four threads after the crossover measured stock at 11.202 ms median. Fixed, compact and wide took +0.51%, +0.30% and +2.94% by paired block, winning 47, 47 and 35 of 100 blocks. The difference in absolute stock time between runs illustrates why pairing matters.

**Keep the stock kernel.** These short, cache-hot repeats show no speedup. Two blocks under changing system load cannot establish a precise regression or attribute the full TPS difference to the head. Only fixed was tested in the full model. No long-context speedup is inferred. There is no candidate here to promote to 4K, 8K or 32K trials or submit upstream. The next independent target is the Q5_Kr16 portion of DeltaNet QKV.

## Reproduction

Run from the fork root with MODEL set to the absolute imported model directory. Use a fresh private directory outside the clone for the checkpoint data. The export pins upstream dev at ee60884ecadbae477f9b3fc0a7b9e61bd78441f7 through iq3_calls.py. The engine modification is for this single-model experiment only.

```bash
set -e
d=docs/experiments/qwen4-lunar-lake
r=$(realpath ../results)/q6-head
python3 -B "$d/head_capture.py" "$r"
HEAD_INPUT="$r/raw" HEAD_WEIGHT="$r/weight" DUMP="$r/logits" \
  python3 -B "$d/decode_probe.py" "$r/c" "${MODEL:?}" ref "$r/ref.usage" \
  >"$r/ref.jsonl" 2>"$r/ref.err"
grep -F '[head] Q6_Kr16 type=67 bytes=417177600' "$r/ref.err"
python3 -B "$d/head_align.py" "$r"
gcc -O3 -march=native -fopenmp -I"$r/c" "$d/head_replay.c" -lm -o "$r/replay"
for t in 4 8 2 6; do
  n=64
  if [ "$t" = 4 ]; then n=400; fi
  (cd "$r" && OMP_NUM_THREADS=$t OMP_PROC_BIND=close OMP_PLACES=cores \
    taskset -c "0-$((t-1))" ./replay "$n") >"$r/t$t.csv"
  python3 -B "$d/head_stats.py" "$r/t$t.csv"
done
mkdir "$r/engine"
cp -r "$r/c" "$r/engine/"
python3 -B "$d/head_engine.py" "$r/engine"
(cd "$d" && HEAD_MODE=1 HEAD_ORDER=AABBABAAB python3 -B -c \
  'import decode_probe as p; p.TASKS=p.TASKS[:1]*9; p.main()' \
  "$r/engine/c" "$MODEL" ref "$r/cross.usage") >"$r/cross.jsonl" 2>"$r/cross.err"
python3 -B "$d/head_check.py" "$r"
(cd "$r" && OMP_NUM_THREADS=4 OMP_PROC_BIND=close OMP_PLACES=cores taskset -c 0-3 ./replay 400) >"$r/repeat.csv"
python3 -B "$d/head_stats.py" "$r/repeat.csv"
```
