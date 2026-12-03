#!/usr/bin/env python3
"""Summarize completed HyperShift runs. Times stay in milliseconds."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

KEY = ("domain", "bits", "threads", "pow", "height", "fused", "scalar")
VERIFY_PARTS = ("decode_ms", "fs_ms", "pow_ms", "query_layout_ms", "merkle_ms",
                "scalar_ms", "bottom_history_ms", "tail_inner_product_ms")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def numbers(rows, name):
    return [float(row[name]) for row in rows]


def percentile(values, p):
    return sorted(values)[math.ceil(len(values) * p) - 1]


def median(rows, name):
    return statistics.median(numbers(rows, name))


def emit(path, rows):
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def main(root):
    groups = defaultdict(list)
    runs = []
    for path in sorted(root.glob("*/run.csv")):
        folder = path.parent
        if not all((folder / f).is_file()
                   for f in ("fold.csv", "merkle.csv", "verify.csv", "instance.bin")):
            continue
        status, = read(path)
        status["run"] = folder.name
        runs.append(status)
        groups[tuple(status[field] for field in KEY)].append(
            (status, read(folder / "fold.csv"), read(folder / "merkle.csv"),
             read(folder / "verify.csv")))
    emit(root / "raw-runs.csv", runs)

    summaries, merkle, folds = [], [], []
    for key, group in sorted(groups.items(), key=lambda x: (x[0][0] != "p64", x[0])):
        params = dict(zip(KEY, key))
        status, binary, trees, repeats = zip(*group)
        ver = [row for proof in repeats for row in proof]
        summaries.append(dict(
            **params, proofs=len(status), verify_samples=len(ver),
            commit_bytes=median(status, "commit_bytes"),
            proof_bytes=median(status, "proof_bytes"),
            total_bytes=median(status, "total_bytes"),
            proof_bytes_min=min(numbers(status, "proof_bytes")),
            proof_bytes_max=max(numbers(status, "proof_bytes")),
            commit_ms=median(status, "commit_ms"), open_ms=median(status, "open_ms"),
            prover_ms=statistics.median(float(s["commit_ms"]) + float(s["open_ms"]) for s in status),
            serialize_ms=median(status, "serialize_ms"),
            verify_ms=median(ver, "verify_ms"), verify_p95_ms=percentile(numbers(ver, "verify_ms"), .95),
            peak_rss_kib=max(numbers(status, "rss_kib")),
            **{f"verify_{p}": median(ver, p) for p in VERIFY_PARTS},
        ))
        for r in range(len(trees[0])):
            rows = [t[r] for t in trees]
            first = rows[0]
            measures = ("unique", "hit_subtrees", "recomputed_leaves", "recomputed_hashes",
                        "auth_nodes", "upper_bytes", "native_bytes", "opening_ms", "binding_ms",
                        "next_refresh_ms", "next_root_ms", "pow_ms", "attempts")
            merkle.append(dict(
                **params, round=r, leaves=first["leaves"], subtree_height=first["subtree_height"],
                upper_edges=first["upper_edges"], queries=first["queries"],
                **{m: median(rows, m) for m in measures},
            ))
        measures = [k for k in binary[0][0] if k != "binary_round"]
        totals = {m: statistics.median(sum(numbers(rows, m)) for rows in binary)
                  for m in measures}
        folds.append(dict(**params, proofs=len(binary), scan_passes=median(status, "scan_passes"),
                          peak_rss_kib=max(numbers(status, "rss_kib")), **totals))
    emit(root / "summary.csv", summaries)
    emit(root / "summary-merkle.csv", merkle)
    emit(root / "summary-fold.csv", folds)
    whir = [p.parent for p in sorted(root.glob("whir-gold-*/run.csv"))]
    if whir:
        raw = [read(p / "run.csv")[0] for p in whir]
        files = [(p / "verify-single.csv") if (p / "verify-single.csv").exists()
                 else (p / "verify.csv") for p in whir]
        samples = [r for path in files for r in read(path)]
        emit(root / "summary-whir.csv", [dict(
            proofs=len(raw), verify_samples=len(samples),
            commit_bytes=median(raw, "commit_bytes"),
            proof_bytes=median(raw, "proof_bytes"), total_bytes=median(raw, "total_bytes"),
            commit_ms=median(raw, "commit_ms"), open_ms=median(raw, "open_ms"),
            prover_ms=statistics.median(float(r["commit_ms"]) + float(r["open_ms"]) for r in raw),
            serialize_ms=median(raw, "serialize_ms"),
            verify_ms=median(samples, "verify_ms"),
            verify_p95_ms=percentile(numbers(samples, "verify_ms"), .95),
            peak_rss_kib=max(numbers(raw, "rss_kib")),
        )])



if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results"))
