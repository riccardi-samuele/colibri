#!/usr/bin/env bash
# Isolate libgomp spin count with no implicit tuning or per-worker binding.
set -eu
umask 077
dir=$(dirname "$0")
mkdir "${3:?provide a new output directory}"
unset OMP_WAIT_POLICY OMP_DYNAMIC OMP_THREAD_LIMIT
i=0
case ${4:-sweep} in
    sweep) order=(default 0 20000 200000 200000 20000 0 default) ;;
    confirm) order=(1 200000 200000 1 200000 1 1 200000) ;;
    *) exit 2 ;;
esac
for spin in "${order[@]}"; do
    unset GOMP_SPINCOUNT
    if [[ $spin != default ]]; then export GOMP_SPINCOUNT=$spin; fi
    echo "$i $spin" >>"$3/order"
    OMP_DISPLAY_ENV=VERBOSE python3 -B "$dir/dn_session.py" "$1" "$2" --production 0 \
        >"$3/$i.jsonl" 2>"$3/$i.err"
    i=$((i+1))
done
