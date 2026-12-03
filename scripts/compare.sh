#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

bits=${1:?usage: compare.sh bits [results-directory] [both|whir|hypershift]}
results=${2:-results-matched}
phase=${3:-both}
case "$bits" in
    24) default_cpus=0-7 ;;
    26) default_cpus=32-39 ;;
    28) default_cpus=64-71 ;;
    *) echo "expected bits 24, 26 or 28" >&2; exit 2 ;;
esac
cpus=${CPUSET:-$default_cpus}

mkdir -p "$results/$bits"
printf '%s\n' "$cpus" > "$results/$bits/cpus.txt"
hyper=target/release/hypershift
whir=compare-whir/target/release/hypershift-compare-whir
case "$phase" in
    both|whir|hypershift) ;;
    *) echo "expected phase both, whir or hypershift" >&2; exit 2 ;;
esac
for sample in 1 2 3; do
    if [[ "$phase" != hypershift ]]; then
        out="$results/$bits/whir-$sample"
        mkdir -p "$out"
        taskset -c "$cpus" "$whir" matched "$bits" "$sample" 8 "$out" 2>&1 | tee "$out/run.log"
    fi
    if [[ "$phase" != whir ]]; then
        out="$results/$bits/hypershift-$sample"
        mkdir -p "$out"
        taskset -c "$cpus" "$hyper" prove --domain gold --bits "$bits" --pow 20 \
            --threads 8 --height 10 --sample "$sample" --verify-reps 30 --out "$out" 2>&1 | tee "$out/run.log"
    fi
done
