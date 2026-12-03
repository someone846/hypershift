#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bits=${1:?usage: reverify_comparison.sh bits [results-directory]}
root="${2:-results-matched}/$bits"
mask=$(<"$root/cpus.txt")
cpu="${mask%%,*}"
cpu="${cpu%%-*}"
hyper=${HYPERSHIFT_BIN:-target/release/hypershift}
whir=${WHIR_BIN:-compare-whir/target/release/hypershift-compare-whir}
printf '%s\n' "$cpu" > "$root/verifier-cpu.txt"
for sample in 1 2 3; do
    h="$root/hypershift-$sample"
    w="$root/whir-$sample"
    taskset -c "$cpu" "$hyper" verify "$h/instance.bin" --samples "$h/verify-pinned.csv"
    taskset -c "$cpu" "$whir" matched-verify "$bits" "$sample" "$w"
done
