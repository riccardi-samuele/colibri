# Request-local QSA cache and ordered block selection

13–14 December 2026. Follow-up to the [shadow comparison](decode-shadow.md). The measured [implementation](https://github.com/riccardi-samuele/colibri/commit/185291da81609f79c4c46b5d7143d46569173255) runs one index path per request. The [later safeguards](https://github.com/riccardi-samuele/colibri/commit/b4a3f315) exclude device chains, DFlash, Metal and additional image cases. The timings apply to the earlier CPU implementation. Keep the feature opt-in while collecting more workloads.

## Measured single-stream decode

Intel Core Ultra 7 258V, four P cores pinned to CPUs 0–3, 32 GB LPDDR5X, Kingston OM8PGP41024Q-AA NVMe, ext4, Ubuntu 24.04.5, Linux 7.0.0-44, GCC 13.3 native OpenMP. All 208 telemetry samples showed AC and the performance profile with unchanged system swap-out count. [Same mixed IQ3_XXS GGUF and Q8_0 table](decode-context.md), CPU, greedy, thinking off, F16 KV, 256 slots per layer, router tile enabled, no MTP or prompt lookup. Separate process per depth. One warm-up per arm then six alternating pairs on the same retrieval prompt. Each timed request restored the entire prompt. Derived QSA keys start empty on every turn, so rebuilding them is included. Additional builds overlapped part of the 32K warm-up prefill. Timed decode excludes prefill and the first token.

| Input + output | Median tok/s off → on | Ratio change | Median paired change | Pairs won | Index ms/step off → on |
|---|---:|---:|---:|---:|---:|
| 4,099 + 64 | 9.827 → 9.797 | −0.31% | +0.79% | 3/6 | 2.492 → 1.203 |
| 8,195 + 64 | 9.270 → 10.779 | +16.28% | +2.64% | 5/6 | 5.301 → 1.464 |
| 32,772 + 256 | 7.893 → 9.386 | +18.92% | +18.83% | 4/6 | 22.455 → 3.625 |

Ratio change divides the two arm medians. Paired change takes the median of the six within-pair changes. All 42 responses, including warm-ups, retrieved the three codes in order and matched earlier input and output hashes. Only enabled turns logged reuse in ten layers. These are repeated measurements of one prompt per depth. The 8K estimators disagree in magnitude and 4K shows no clear benefit. At 32K both estimators agree but two comparisons lost. Test diverse prompts, edits, colder caches and other CPUs before changing defaults.

## Scope and correctness

Set `Q38_QSA_CACHE=1` in serve mode. The CPU retains completed four-token block summaries within the current turn only. It initially computes all visible summaries from authoritative index keys. Subsequent single rows reuse them and append newly completed blocks. A rewind, skipped position or multi-row call invalidates reuse. The bounded heap preserves score order and block-ID tie breaks. Nonfinite scores select the original full sort. Only the retained prefix is consumed. The implementation allocates lazily and falls back on allocation failure. Allow up to 40 MiB extra for 32K requested positions across ten index layers. Slot allocation can be smaller than the configured context capacity. The cache is released on loop exit before a later request can restore a different prefix.

The normal flag-controlled executable ran the 4K prompt twice per arm with DUMP, including a 4,097-token prefix restore. Both sets of 128 × 248,320 float32 logits were byte-identical (SHA-256 `8bb20a5dd6451126c38ca1b1e4099f3cdd23b2f34aba6335b883bd39a4fe06bc`). The 8K and 32K trials checked text hashes and retrieval. Full-logit parity at those depths remains untested.

The CPU fixture covers finite and nonfinite scores, signed zero, ties, different retained counts, rollback, repeated turns, multi-row invalidation and attention output parity. The focused C tests ran on main and on an export of upstream dev 5e609dfb with the QSA changes alone. The fixture passed with 1, 4 and 8 OpenMP threads and under ASan plus UBSan on main. Registry checks, prefix and speculative allocation tests and Makefile dependency checks passed. The full repository suite, accelerator builds, forced cache allocation failure and live cancellation under multi-client load remain open checks.

## Reproduction

From the fork root, set MODEL to the absolute imported model directory. Use a new external location. The [benchmark](paired_qsa.py) exports the pinned engine and replaces only the flag decision with a repeating off/on/on/off schedule. It requires a new process per depth and checks each response against the first. For the unmodified production dispatch use the environment flag directly.

```bash
set -eu
out=$(mktemp -d)
for n in 32 8 4; do
    python3 docs/experiments/qwen4-lunar-lake/paired_qsa.py "$out/run-$n" "$MODEL" --size "$n" \
      >"$out/$n.jsonl" 2>"$out/$n.log"
done
```

Exclude pair zero, group tokens_per_second by cache, and compare rows with the same pair number. The index column uses the median of each request's decode-bank qsa-index milliseconds per forward. The local raw evidence and three validator-checked experiment manifests remain outside the repository.
