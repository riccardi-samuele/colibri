#!/usr/bin/env bash
# Collect decode-only GCC region timings separately from production measurements.
set -eu
umask 077
dir=$(dirname "$0")
mkdir "${3:?provide a new output directory}"
python3 -B "$dir/omp_build.py" "$3/engine" "$1"
unset OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT
for spin in default 0 200000; do
    unset GOMP_SPINCOUNT
    if [[ $spin != default ]]; then export GOMP_SPINCOUNT=$spin; fi
    OMP_DISPLAY_ENV=VERBOSE python3 -B "$dir/dn_session.py" "$3/engine/c" "$2" --production 0 \
        >"$3/$spin.jsonl" 2>"$3/$spin.err"
done
