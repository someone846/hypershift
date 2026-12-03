#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

suite=${1:-main}
results=${2:-results}
bin=${HYPERSHIFT_BIN:-target/release/hypershift}
if [[ ! -x "$bin" ]]; then
    cargo build --release --locked
fi

run() {
    local domain=$1 threads=$2 height=$3 sample=$4 cpus=$5
    shift 5
    local suffix=
    if [[ $# -gt 0 ]]; then suffix=-split; fi
    local out="$results/$domain-$threads-h$height-$sample$suffix"
    mkdir -p "$out"
    taskset -c "$cpus" "$bin" prove --domain "$domain" --bits 28 --pow 20 \
        --threads "$threads" --height "$height" --sample "$sample" \
        --verify-reps 30 --out "$out" "$@" 2>&1 | tee "$out/run.log"
}

case "$suite" in
    main)
        for sample in 1 2 3; do run p64 8 10 "$sample" "${CPUSET:-0-7}"; done
        ;;
    streaming)
        for sample in 1 2 3; do
            for height in 8 12; do run p64 8 "$height" "$sample" "${CPUSET:-0-7}"; done
        done
        ;;
    separated)
        for sample in 1 2 3; do run p64 8 10 "$sample" "${CPUSET:-0-7}" --separated; done
        ;;
    gold)
        for sample in 1 2 3; do run gold 8 10 "$sample" "${CPUSET:-32-39}"; done
        ;;
    physical32)
        for sample in 1 2 3; do run p64 32 10 "$sample" "${CPUSET:-64-95}"; done
        ;;
    whir)
        cargo build --release --locked --manifest-path compare-whir/Cargo.toml
        whir_bin=compare-whir/target/release/hypershift-compare-whir
        for sample in 1 2 3; do
            out="$results/whir-gold-8-$sample"
            mkdir -p "$out"
            taskset -c "${CPUSET:-32-39}" "$whir_bin" 28 "$sample" 8 "$out" 2>&1 | tee "$out/run.log"
        done
        ;;
    *)
        echo "usage: $0 main|streaming|separated|gold|physical32|whir [results-directory]" >&2
        exit 2
        ;;
esac
