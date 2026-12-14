# Investigating the DeltaNet battery regression

**Keep the switch off by default.** The [first battery series](dn-release.md) lost 24.83% and 4.54% throughput in two blocks. Reversing the process order on the same laptop and production binary gave +3.97% and −2.09%. Neither series isolates the effect of the power source. Both are retained.

## What the timer measures

The single-request serve path in [qwen38.c](../../../c/qwen38.c) reports `(generated - 1) / (last_token_at - first_token_at)`. An 80-token response has 79 measured intervals. Model loading and first-token latency are outside this metric. The Python harness independently timed the full generate call, including prompt processing. For equal output lengths the aggregate rate change is the ratio of summed baseline durations to summed trial durations minus one. Server durations are reconstructed from rates rounded to three decimals.

## Production replication

On the Core Ultra 7 258V, the same native binary and model as the initial study ran on CPUs 0–3 with four threads, FP16 KV, expert cap 256 and automatic OpenMP tuning disabled. Each fresh process generated one warmup and three timed completions. A is stock and B enables T1. The 35-token prompt, 80-token completion and reference text hash stayed fixed. All new runs used battery power. The performance profile was selected.

| Battery run | Process order | A median tok/s | B median tok/s | Block 1 | Block 2 |
| --- | --- | ---: | ---: | ---: | ---: |
| Original | ABBA BAAB | 7.3340 | 5.9975 | −24.83% | −4.54% |
| Repeat | BAAB ABBA | 8.5005 | 8.5000 | +3.97% | −2.09% |

The repeat pooled 12 timed responses per arm. Aggregate decode throughput changed by +0.95%, full-call throughput by +0.93%. Request-average frequency was 2,244–2,332 MHz. There were no server major page faults during the 24 timed calls. The old run lacks per-request counters. System-wide ten-minute samples overlapping the earlier battery test show swap traffic and memory reclaim, but cannot attribute stalls to this process.

## Same-process diagnostics

The diagnostic export adds per-pair timers and a schedule to the isolated patch. Each session has two warmups followed by eight A/B and four placebo A/A blocks. Each group of three blocks contains one ABBA, one BAAB and one A/A block in seeded random order. All four A/A blocks happen to compare outer versus inner positions with the stock kernel throughout. They indicate noise and order sensitivity. They are too few to estimate a precise correction. No outlier was discarded.

In the first A/A block the four rates were 12.639, 12.276, 8.514 and 7.710 tokens/s. Mean sampled frequency fell from 4,045 to 2,217 MHz between the first and fourth calls. All subsequent A/B calls averaged 2,207–2,329 MHz. The transient occurred with T1 disabled. This trace alone cannot identify a thermal or firmware limit.

In the unbound session the 16 stock calls averaged 9.340 s of decode, including 0.640 s in QKV and Z. The 16 T1 calls averaged 9.437 s, including 0.466 s in the pair. The pair saved 174 ms while the remaining time grew by 271 ms. Holding the remainder constant would yield about 1.9% higher throughput. This is a counterfactual estimate. The observed pooled change was −1.03%.

The worst A/B block lost 17.71% throughput. Summed thread run-queue wait was 2.07, 3.87, 6.56 and 1.21 seconds in ABBA order. Package temperature averaged 72–74 °C per request. Worker waits can overlap and cannot be subtracted from elapsed time. The correlation is consistent with CPU contention. It does not establish a unique cause.

### Worker placement

| Diagnostic session | Stock median tok/s | T1 median tok/s | Median A/B TPS change | Pooled TPS change | Median pair time change | Faster TPS blocks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared CPU mask | 8.3175 | 8.5180 | +1.13% | −1.03% | −28.46% | 6/8 |
| One worker per core | 7.7205 | 7.8720 | −2.07% | +2.24% | −33.90% | 3/8 |

The shared mask allowed all four workers on CPUs 0–3. The second session used `OMP_PLACES=cores OMP_PROC_BIND=close`. The upstream registry warned that these settings belonged to other engines. All 103 process mask samples showed four separate singleton CPU assignments on 0, 1, 2 and 3. The sessions occurred sequentially under different loads. They do not establish which placement is universally faster.

Across all 16 A/B blocks QKV and Z took less time with T1. The placebo TPS changes ranged from −3.11% to +5.22% with the shared mask and −8.60% to +6.64% with binding. Both median A/B changes fit inside their respective placebo ranges. The 132 responses across three runs matched the reference text hash. Each of the 100 diagnostic responses recorded 1,106 eligible pairs. None of the 88 timed A/B requests incurred a major server fault.

**Decision.** Leave binding optional and hold the throughput PR. The projection benefit is reproducible. Sustained whole-request benefit remains unresolved. For the next experiment, compare scheduling and barrier time on a quiet host after reaching a sustained clock, then profile the remaining decode work on the same tokens. Avoid selecting only the fastest requests.

## Reproduction

Use the fork at `eea54cdd` with the isolated patch from the review packet and the same imported model as the [release study](dn-release.md). Set PATCH and MODEL to absolute paths. The sampler uses this laptop's Linux ACAD and BAT1 paths and x86 package temperature sensor. It reads four scaling frequencies, temperature, AC status, battery current and voltage, and load every 0.5 s on CPU 4. Battery watts estimate whole-machine draw. The process CPU, scheduler wait and major-fault counters span each full call. Frequency readings are samples, not hardware cycle counts. The diagnostic engine uses non-strict mode for its private schedule. The production repeat uses strict mode.

```bash
set -eu
umask 077
d=docs/experiments/qwen4-lunar-lake
r=$(mktemp -d)
python3 -B "$d/dn_local.py" "$r/up" --patch "${PATCH:?}"
python3 -B "$d/dn_engine.py" "$r/engine" --t1 --patch "$PATCH"
mkdir "$r/session" "$r/bound"
python3 -B "$d/dn_session.py" "$r/engine/c" "${MODEL:?}" >"$r/session/run.jsonl" 2>"$r/session/run.err"
bash "$d/dn_reverse.sh" "$r/up/c" "$MODEL" "$r/reverse"
python3 -B "$d/dn_session.py" "$r/engine/c" "$MODEL" --bind >"$r/bound/run.jsonl" 2>"$r/bound/run.err"
python3 -B "$d/dn_session_stats.py" "$r/session"
python3 -B "$d/dn_session_stats.py" "$r/reverse" --reverse
python3 -B "$d/dn_session_stats.py" "$r/bound"
(cd "$d" && python3 -B -m unittest test_dn_session test_dn_control test_dn_stats)
```
