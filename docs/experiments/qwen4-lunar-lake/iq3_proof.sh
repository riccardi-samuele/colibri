#!/usr/bin/env bash
# Run from the fork root. The output directory must be new and outside the clone.
set -euo pipefail
out=$(realpath -m "${1:?output directory}")
model=$(realpath "${2:?model directory}")
d=docs/experiments/qwen4-lunar-lake
pr=78ff7eb3fa19f8116f558f03e334bc799a943a73
base=ee60884ecadbae477f9b3fc0a7b9e61bd78441f7
[[ $(git rev-parse "$pr^") == "$base" && "$out/" != "$(git rev-parse --show-toplevel)/"* ]]
unset DUMP LAB_IQ3 GQ_EXACT
if [[ ${3:-} != --reverse ]]; then
    mkdir "$out"
    for arm in base pr; do
        mkdir "$out/$arm"
        git archive "${!arm}" c | tar -xf - -C "$out/$arm"
        make -C "$out/$arm/c" ARCH=native qwen38 >"$out/$arm.log" 2>&1
    done
fi
cd "$(git rev-parse --show-toplevel)"
run_probe() {
    local engine=$1 tag=$2
    [[ ! -e "$out/$tag.jsonl" ]]
    python3 -B "$d/decode_probe.py" "$out/$engine/c" "$model" ref "$out/$tag.usage" \
        >"$out/$tag.jsonl" 2>"$out/$tag.err"
    [[ $(wc -l <"$out/$tag.jsonl") == 5 ]]
    echo "$tag complete"
}
if [[ ${3:-} == --reverse ]]; then
    for tag in pr3 base3 base4 pr4; do
        run_probe "${tag%?}" "$tag"
    done
    exit 0
fi
for tag in base1 pr1 pr2 base2; do
    run_probe "${tag%?}" "$tag"
done
for arm in base pr; do
    DUMP="$out/$arm.bin" run_probe "$arm" "$arm-dump"
done
cmp "$out/base.bin" "$out/pr.bin"
