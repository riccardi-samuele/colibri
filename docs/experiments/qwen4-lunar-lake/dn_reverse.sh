#!/usr/bin/env bash
# Repeat the eight-process experiment in the opposite order, with telemetry.
set -eu
umask 077
dir=$(dirname "$0")
mkdir "${3:?provide a new output directory}"
i=0
for flag in 1 0 0 1 0 1 1 0; do
    python3 -B "$dir/dn_session.py" "$1" "$2" --production "$flag" \
        >"$3/$i.jsonl" 2>"$3/$i.err"
    i=$((i+1))
done
