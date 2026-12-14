# Q6 T1 prefetch across AVX2 hosts

**Keep the four-line patch out of the default AVX2 path.** On the Lunar Lake performance cores T1 won 48 of 48 synthetic comparisons. On the [hosted Xeon](https://github.com/riccardi-samuele/colibri/actions/runs/49410451061) it lost all 48. The [patch](q6-t1.patch) checks the matrix shape but cannot distinguish these CPUs or even the two core types on the same laptop.

| CPU and affinity | Build | Original ms | T1 ms | Median paired time change | T1 wins |
|---|---|---:|---:|---:|---:|
| Core Ultra 7 258V, CPUs 0–3 | v3 | 8.915 | 6.393 | −28.45% | 24/24 |
| Core Ultra 7 258V, CPUs 0–3 | v3 + AVX-VNNI | 11.011 | 8.465 | −24.25% | 24/24 |
| Core Ultra 7 258V, CPUs 4–7 | v3 | 14.021 | 13.772 | −1.35% | 18/24 |
| Core Ultra 7 258V, CPUs 4–7 | v3 + AVX-VNNI | 13.992 | 14.002 | +0.15% | 11/24 |
| Xeon 6975P-C, GitHub Actions | v3 | 13.543 | 16.188 | +18.99% | 0/24 |
| Xeon 6975P-C, GitHub Actions | v3 + AVX-VNNI | 12.637 | 15.414 | +21.62% | 0/24 |

Lower times are better. The Xeon result applies to a hosted VM running the AVX2 code path. A native build may select another kernel. The local runs used the performance profile on battery. The builds ran sequentially, so compare paired changes within each row. Neither clock speed nor host contention was fixed. These measurements cover a synthetic projection only. The [full-model 32K repeat](q6-recheck.md) showed +0.44% pooled decode throughput on the laptop.

## Method

The [runner](q6_host.py) exports upstream `ee60884ecadbae477f9b3fc0a7b9e61bd78441f7` twice, patches one copy and compiles separate objects using GCC 13.3, four OpenMP workers and x86-64-v3 with and without AVX-VNNI. Both entry points disable interprocedural specialization. An early asymmetric pilot was discarded.

The [benchmark](q6_host.c) generates a deterministic synthetic 248320 by 2048 Q6_K matrix and packs it once into 417177600 bytes. Each of 24 blocks uses a different activation and checks all 248320 FP32 outputs byte for byte before timing. Each timed batch contains four projections and checks the final output again. Blocks alternate ABBA and BAAB. Each [pair](q6-host.json) records the mean milliseconds per projection for each arm within a block. The table shows separate medians and the median of within-block percentage changes.

A future experiment could select the hint by measured performance on the active worker set. A CPU feature flag alone would have selected both the winning and losing cases. Any selection overhead and changes to worker placement would need separate validation.

## Reproduction

Use a Linux x86-64-v3 host with GCC, Python, the pinned Git object and an executable temporary directory. Adjust affinity for the machine. The runner removes its temporary exports and binaries on exit.

```bash
d=docs/experiments/qwen4-lunar-lake
taskset -c 0-3 python3 -B "$d/q6_host.py"
taskset -c 4-7 python3 -B "$d/q6_host.py"
```

The public fork also has a [manual workflow](../../../.github/workflows/q6-host.yml) that runs without model files. The hosted CPU can vary between runs.
