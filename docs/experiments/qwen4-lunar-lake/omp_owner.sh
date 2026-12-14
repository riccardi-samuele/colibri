#!/usr/bin/env bash
# Require parent logit equality and 40 measured expert waves per decode step.
set -eu
umask 077
dir=$(dirname "$0")
mkdir "${3:?provide a new output directory}"
unset OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT GOMP_SPINCOUNT DN_ORDER
python3 -B "$dir/omp_owner.py" "$3/engine" "$1"
python3 -B "$dir/dn_verify.py" "$3/engine/c" "$2" 0 --verify >"$3/check.jsonl" 2>"$3/check.err"
grep -q '123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81' "$3/check.jsonl"
test "$(grep -c '^\[owner\] mode=4 waves=3160$' "$3/check.err")" -eq 5
OMP_DISPLAY_ENV=VERBOSE python3 -B "$dir/dn_session.py" "$3/engine/c" "$2" \
    >"$3/run.jsonl" 2>"$3/run.err"
