#!/usr/bin/env python3
"""Summarize clean latency and separately instrumented verification."""
import argparse
import csv
import math
from pathlib import Path
from statistics import median

CONFIGS = (("gold",24),("gold",26),("gold",28),("p64",28))
BACKENDS = ("baseline","a","b","ab","ab-table")


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def med(rows, key):
    return median(float(r[key]) for r in rows)


def quantile(times, q):
    return sorted(times)[math.ceil(len(times)*q)-1]


def profile_parts(rows, backend):
    merkle = [float(r["merkle_ms"]) for r in rows]
    total = [float(r["verify_ms"]) for r in rows]
    if backend == "whir":
        algebra = [float(r["algebra_ms"]) for r in rows]
    else:
        keys = ("scalar_ms","bottom_encode_ms","history_ms","tail_inner_product_ms")
        algebra = [sum(float(r[k]) for k in keys) for r in rows]
    other = [t-m-a for t,m,a in zip(total,merkle,algebra)]
    parts = dict(profile_ms=median(total), merkle_ms=median(merkle),
                 algebra_ms=median(algebra), other_ms=median(other))
    if backend == "whir":
        return dict(**parts, history_ms="", bottom_encode_ms="", tail_inner_product_ms="")
    return {**parts, **{k: med(rows,k) for k in ("history_ms","bottom_encode_ms","tail_inner_product_ms")}}


def main(root):
    summary, pairs = [], []
    for field,bits in CONFIGS:
        times = {b:[] for b in (*BACKENDS,"whir")} if field == "gold" else {b:[] for b in BACKENDS}
        for backend, dest in times.items():
            for sample in (1,2,3):
                rows = read(root / "clean" / f"{backend}-{field}-{bits}-{sample}.csv")
                assert len(rows) == 30
                dest.append([float(row["verify_ms"]) for row in rows])

        flatten = lambda backend: [x for r in times[backend] for x in r]
        base = median(flatten("baseline"))
        whir = median(flatten("whir")) if "whir" in times else None
        for backend in times:
            values = flatten(backend)
            row = dict(field=field,bits=bits,backend=backend,proofs=3,reps_per_proof=30,
                       verify_ms=median(values),verify_p95_ms=quantile(values,.95),
                       speedup=base/median(values),whir_ms=whir,
                       gap_to_whir_ms=median(values)-whir if whir is not None else None)
            profiles = []
            meta = []
            for i,v in enumerate(times[backend],1):
                name = f"{backend}-{field}-{bits}-{i}"
                profiles.extend(read(root / "profile" / f"{name}.csv"))
                pairs.append(dict(field=field,bits=bits,backend=backend,sample=i,
                                  median_ms=median(v),p95_ms=quantile(v,.95),
                                  baseline_ms=median(times["baseline"][i-1]),
                                  paired_speedup=median(times["baseline"][i-1])/median(v)))
                if backend != "whir":
                    meta.extend(read(root / "clean" / f"{name}.meta.csv"))
            row.update(profile_parts(profiles,backend))
            if meta:
                row.update(table_bytes=int(meta[0]["table_bytes"]),
                           table_setup_ms=med(meta,"table_setup_ms"),
                           first_verify_ms=med(meta,"first_verify_ms"),
                           first_with_table_ms=median(float(r["first_verify_ms"])+float(r["table_setup_ms"]) for r in meta),
                           disk_read_ms=med(meta,"disk_read_ms"))
            else:
                row.update(table_bytes=0,table_setup_ms=0,first_verify_ms="",
                           first_with_table_ms="",disk_read_ms=med(profiles,"disk_read_ms"))
            summary.append(row)
    write(root/"summary.csv",summary)
    write(root/"paired.csv",pairs)


if __name__ == "__main__":
    args=argparse.ArgumentParser()
    args.add_argument("results",type=Path)
    main(args.parse_args().results)
