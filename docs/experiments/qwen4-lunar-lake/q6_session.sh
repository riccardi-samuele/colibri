#!/usr/bin/env bash
# Verify candidate logits before allowing the whole-request crossover.
set -eu
umask 077
dir=$(dirname "$0")
mkdir "${3:?provide a new results directory}"
unset OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT DN_ORDER DUMP
export GOMP_SPINCOUNT=200000 OMP_DISPLAY_ENV=VERBOSE
python3 -B "$dir/dn_verify.py" "$1" "$2" unset --verify >"$3/check.jsonl" 2>"$3/check.err"
grep -q '123bc0ae27c22dc53acce1cca05e2d192b6c3e4eff3861fc5f370630e1ca3d81' "$3/check.jsonl"
test "$(grep -c '^\[hq\] mode=4 calls=79 ' "$3/check.err")" -eq 5
python3 -B "$dir/dn_session.py" "$1" "$2" >"$3/run.jsonl" 2>"$3/run.err"
