# Q6 prefetch selection, core placement and calibration cost

**Prioritize a separate fix for profile reuse across CPU sets. Keep Q6 T1 experimental.** The same processor can benefit strongly, break even or slow down as the team and working set change. A short automatic probe made a harmful choice with all eight cores. For this laptop the strongest full-model evidence remains four performance cores, with a modest decode gain. No production default changes here.

## Two different problems

1. **Profile identity.** A synthetic accepted profile saved on CPUs 0–3 loaded on 4–7 and on 0,1,4,5. The same number of logical CPUs can represent different execution resources. This is reproducible with the upstream loader today, independently of any Q6 code.
2. **Choice of kernel.** A valid profile key alone cannot determine whether prefetch pays off. An experiment needs the actual team and representative weight traffic. Prefer an explicit tuning run over adding latency to every new chat.

## What the laptop measured

Core Ultra 7 258V, Linux, GCC 13.3, performance profile on battery. CPUs 0–3 are performance cores and 4–7 are efficiency cores according to the host's cpu_core and cpu_atom masks. The two builds were x86-64-v3 and the same target with AVX-VNNI enabled. Each column gives two runs, first in forward order and then in reverse build and CPU-set order. Negative percentages mean less time. Values are median paired changes on the last 12 of 16 full scans per configuration.

| Team | CPU IDs | AVX2 forward / reverse | AVX-VNNI forward / reverse |
|---|---|---:|---:|
| 1 P | 0 | −23.59% / −25.73% | −23.86% / −18.35% |
| 2 P | 0–1 | −29.72% / −28.33% | −30.12% / −19.91% |
| 4 P | 0–3 | −33.84% / −8.79% | −32.19% / −24.00% |
| 1 E | 4 | −32.25% / −25.42% | −33.20% / −23.09% |
| 2 E | 4–5 | −27.08% / −27.46% | −29.91% / −21.18% |
| 4 E | 4–7 | −2.55% / −7.93% | −2.04% / −5.19% |
| 2 P + 2 E | 0–1,4–5 | −22.14% / −24.47% | −24.34% / −14.23% |
| 4 P + 4 E | 0–7 | +7.07% / −8.20% | +3.00% / −13.95% |

The largest relative reduction can still produce a slower projection. For example, in the forward AVX-VNNI run one E-core took 31.65 ms with T1 and four P-cores took 5.99 ms. Choose the worker team by absolute throughput before comparing kernels. Eight cores changed sign in both builds. The [earlier hosted Xeon](q6-host.md) lost every comparison, even though its guest exposed both instruction sets.

The [probe](q6_scale.c) packs deterministic synthetic weights and calls the original and patched row functions from separate objects. The activation is already quantized. Static OpenMP scheduling uses one worker per requested logical CPU with thread places and binding enabled. Each scan compares output bytes, with checks after warm-up and each timed batch. Four scan sizes rotate in each block. Within each size, timing alternates ABBA and BAAB. Blocks share machine state. The reverse run showed large variations, including a +62% single-block outlier on four P-cores. All measurements are retained in the [summary](q6-scale.json), including full-size pairs. These tests do not measure text generation.

## Why size matters

| Packed groups | Footprint | Repetitions per timed batch | Opposite direction from full scan |
|---:|---:|---:|---:|
| 32 | 0.82 MiB | 64 | 28/32 |
| 256 | 6.56 MiB | 8 | 11/32 |
| 2,048 | 52.50 MiB | 1 | 2/32 |
| 15,520 | 397.85 MiB | 1 | reference |

Each partial scan repeatedly uses the start of the same matrix with the real output stride. The small test mixes reuse, scheduling overhead and cache effects. For four P-cores with AVX-VNNI, the 6.56 MiB test lost 7.73% and 10.2% while the full matrix won both times. The 52.5 MiB subset deserves further testing as a rejection filter. Its two disagreements rule out treating it as definitive.

On this host sysfs exposes a 2.5 MiB L2 per P-core, a 4 MiB L2 shared across the four E-cores and 64-byte lines. The patch requests 53 addresses per next block, seven times per group, or 5,757,920 hints per full projection. This source-level count cannot establish the number of memory transactions. [Intel's instruction reference](https://cdrdv2-public.intel.com/874240/325462-090-sdm-vol-1-2abcd-3abcd-4.pdf#page=1699) allows the processor to interpret or ignore locality hints. The [optimization manual](https://cdrdv2-public.intel.com/671488/248966-Software-Optimization-Manual-V1-048.pdf#page=306) describes bandwidth and resource pressure from excessive prefetching.

One plausible explanation is that advance requests hide latency on large scans until concurrency or the hardware prefetcher already supplies the data. Extra instructions and cache contention can then outweigh the benefit. The one-to-four E-core shift is consistent with that explanation. It cannot distinguish memory saturation, cache pressure, clock changes, compiler effects or interference on the hosted VM. Hardware counters were unavailable under the laptop's perf policy. No security settings were changed. A follow-up on a counter-enabled host should compare retired instructions, cycles, load stalls, cache misses and memory traffic on identical blocks, checking the events supported by each core type.

## Does a quick selector pay for itself?

The [offline rule](q6_scale.py) uses four full calibration blocks. It picks T1 only after four wins and at least 8% median savings. The threshold is exploratory. The remaining twelve blocks determine the outcome. It enabled T1 in 25 of 32 cases, changed its answer for three of sixteen configurations between passes and chose a slower kernel once. That case was the forward eight-core AVX-VNNI run, with +3.00% median paired time and +6.48% total elapsed scan time. Replaying the same decision rule on the earlier [host pairs](q6-host.json) selects both four-P builds and rejects both four-E and both Xeon builds. Those results were already known when designing the rule.

For four P-cores with AVX-VNNI, the estimated cost of 24 standalone full scans was 175–198 ms. This estimate uses the timed mean for each untimed warm-up and excludes allocation, validation and process startup. At the [sustained 32K](q6-recheck.md) projection saving of 2.357 ms/token, recovering that cost alone takes roughly 75–84 tokens. At the observed net saving of 0.564 ms/token the estimate rises to 311–352 tokens. A new calibration at every request is hard to justify. Reusing the result across sessions requires a reliable key.

At 32K a 128.608 ms token includes a 9.722 ms head. Saving 2.357 ms there predicts +1.87% throughput with other costs fixed. Even eliminating the entire head would give only 8.41 tokens/s on that baseline. Sustaining 30 tokens/s requires 33.33 ms per emitted token. Review the [larger decode budget](throughput-budget.md) before spending more effort on hint variants.

## How to integrate safely

Colibri already has an explicit tuner. At [the pinned revision](https://github.com/JustVugg/colibri/blob/ee60884ecadbae477f9b3fc0a7b9e61bd78441f7/c/autotune.py#L416-L612) it measures greedy output, checks for drift, evaluates throughput and available safety metrics, and confirms a winner in reverse order. The [launcher](https://github.com/JustVugg/colibri/blob/ee60884ecadbae477f9b3fc0a7b9e61bd78441f7/c/coli#L4486) defaults to a 3% minimum gain. The sustained 32K pooled and similar-load gains of 0.44% and 2.13% are both below that threshold. They were measured with a different harness. A direct tuning run would need to make its own decision.

[PR 2932](https://github.com/JustVugg/colibri/pull/2932) accounted for thread limits. The [current planner](https://github.com/JustVugg/colibri/blob/ee60884ecadbae477f9b3fc0a7b9e61bd78441f7/c/resource_plan.py#L3569-L3582) counts allowed CPUs. The [fingerprint](https://github.com/JustVugg/colibri/blob/ee60884ecadbae477f9b3fc0a7b9e61bd78441f7/c/autotune.py#L59-L115) includes that plan but omits their identities. The [reproducer](q6_affinity.py) created a temporary scheduling profile using a real Qwen model plan and engine file. It did not train a kernel or change the user's saved profiles.

| Saved on 0–3, then loaded on | Upstream | [Prototype](affinity-profile.patch) |
|---|---|---|
| 0–3 | Hit | Hit |
| 4–7 | Hit | Miss |
| 0,1,4,5 | Hit | Miss |
| 0–3 again | Hit | Hit |

The prototype adds sorted CPU IDs when the caller has a restricted mask. It passed 31 tuner tests including a new regression test. It can invalidate old restricted profiles and duplicate equivalent profiles on homogeneous hosts. It falls back to the original identity if affinity is unavailable. [Linux affinity is per thread](https://man7.org/linux/man-pages/man2/sched_getaffinity.2.html), so a launcher mask cannot prove OpenMP worker placement.

The next steps are ordered by dependency.

1. Review the identity change independently. Add tests for unrestricted hosts, unavailable APIs, homogeneous containers, changing quotas and CPU hotplug before submission.
2. Keep the unmodified path as fallback. If exploring Q6 further, use an explicit tuning candidate after thread selection. Record the effective team, worker placement, build, model layout and shape. Reject a stale choice when placement changes. A process-global mutable switch is unsafe for concurrent requests.
3. Test on real greedy workloads with fresh sessions, short and long prompts, latency, throughput, output equality and an independent reverse-order confirmation. Keep the existing acceptance threshold. The [Triton tuner](https://triton-lang.org/main/python-api/generated/triton.autotune.html) illustrates keyed re-evaluation and isolation of mutable outputs. Qwen's KV and recurrent state must never advance twice during a probe.
4. Prioritize a wider decode target if full-request wins remain small. The [earlier trace](omp-decode.md) identifies grouped expert work and the paired Q8 residual projections as measurable next targets.

## Reproduction

Use the same eight-core topology and pinned upstream commit, an executable temporary filesystem, GCC 13.3 and Python 3.10 or later. Run from the fork root. The first pass used the same compiler and affinity commands individually. The reverse pass used the combined runner. The summary stores both passes under forward and reverse.

```bash
d=docs/experiments/qwen4-lunar-lake
python3 -B "$d/q6_scale.py"
python3 -B "$d/q6_scale.py" --reverse
(
  set -eu
  t=$(mktemp -d)
  trap 'rm -r -- "$t"' EXIT
  git archive ee60884ecadbae477f9b3fc0a7b9e61bd78441f7 c | tar -xf - -C "$t"
  python3 -B "$d/q6_affinity.py" "$t/c" "${MODEL:?}" "${ENGINE:?}"
  patch=$(realpath "$d/affinity-profile.patch")
  (cd "$t" && git apply "$patch")
  python3 -B "$d/q6_affinity.py" "$t/c" "$MODEL" "$ENGINE"
  (cd "$t/c" && python3 -B -m unittest discover -s tests -p 'test_autotune*.py')
)
```
