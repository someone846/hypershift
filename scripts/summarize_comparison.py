#!/usr/bin/env python3
"""Check and summarize the matched HyperShift/WHIR proof runs."""
from pathlib import Path
import csv
import math
import re
import statistics
import sys

from check_measurements import audit, POW20


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, records):
    with path.open("w", newline="") as stream:
        csv_writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        csv_writer.writeheader()
        csv_writer.writerows(records)


def median(samples, key):
    return statistics.median(float(row[key]) for row in samples)


def main(root):
    summary = []
    raw = []
    for dim in (24, 26, 28):
        folder = root / str(dim)
        cpus = (folder / "cpus.txt").read_text().strip()
        verifier_cpu = (folder / "verifier-cpu.txt").read_text().strip()
        audit(folder)
        for seed in (1, 2, 3):
            h = folder / f"hypershift-{seed}"
            w = folder / f"whir-{seed}"
            offset = 130 + 24*dim
            expected = (w / "claimed-value.bin").read_bytes()
            actual = (h / "instance.bin").read_bytes()[offset:offset+24]
            assert len(expected) == 24 and expected == actual, (dim, seed)
            queries = [int(r["queries"]) for r in rows(h / "merkle.csv")]
            correct = list(POW20[:len(queries)])
            if dim == 26:
                correct[0] = 184
            assert queries == correct, (dim, seed, queries)

        for system in ("hypershift", "whir"):
            samples, verification, difficulties = [], [], []
            for seed in (1, 2, 3):
                directory = folder / f"{system}-{seed}"
                sample, = rows(directory / "run.csv")
                assert int(sample["sample"]) == seed and int(sample["threads"]) == 8
                assert int(sample["bits"]) == dim
                assert int(sample.get("pow", sample.get("max_pow", 0))) == 20
                if system == "whir":
                    log = (directory / "run.log").read_text()
                    assert "Security level: 100.00 bits" in log
                    difficulties = re.findall(r"^  pow\s+(\d+\.\d+)\s*bits", log, re.M)
                    assert difficulties and all(float(x) <= 20 for x in difficulties)
                    assert len((directory / "whir-proof.bin").read_bytes()) == int(sample["total_bytes"]) + 8
                else:
                    difficulties = ["20"] * len(rows(directory / "merkle.csv"))
                vs = [float(r["verify_ms"]) for r in rows(directory / "verify-pinned.csv")]
                assert len(vs) == 30
                verification.extend(vs)
                info = dict(bits=dim, system=system, sample=seed, cpus=cpus, verifier_cpu=verifier_cpu, prover_threads=8,
                            verifier_threads=1, pow_cap=20, pow_schedule="/".join(difficulties))
                cols = ("commit_bytes","proof_bytes","total_bytes","commit_ms","open_ms","serialize_ms","rss_kib")
                line = dict(**info, **{key: sample[key] for key in cols},
                            prover_ms=f"{float(sample['commit_ms']) + float(sample['open_ms']):.6f}",
                            verify_median_ms=f"{statistics.median(vs):.6f}",
                            verify_p95_ms=f"{sorted(vs)[math.ceil(.95*len(vs))-1]:.6f}")
                raw.append(line)
                samples.append(line)
            info = dict(bits=dim, system=system, cpus=cpus, verifier_cpu=verifier_cpu, prover_threads=8, verifier_threads=1,
                        pow_cap=20, pow_schedule="/".join(difficulties), proof_samples=len(samples),
                        verify_samples=len(verification))
            durations = dict(**{key: f"{median(samples,key):.6f}" for key in
                                ("commit_ms","open_ms","serialize_ms","prover_ms")},
                             verify_median_ms=f"{statistics.median(verification):.6f}",
                             verify_p95_ms=f"{sorted(verification)[math.ceil(.95*len(verification))-1]:.6f}")
            sizes = {key: int(median(samples,key)) for key in ("commit_bytes","proof_bytes","total_bytes")}
            summary.append(dict(**info, **durations, **sizes,
                                total_bytes_min=min(int(s["total_bytes"]) for s in samples),
                                total_bytes_max=max(int(s["total_bytes"]) for s in samples),
                                peak_rss_kib=max(int(s["rss_kib"]) for s in samples)))
    write(root / "raw-runs.csv", raw)
    write(root / "summary.csv", summary)
    print("Compared 9 paired claimed values and audited all HyperShift wire sizes.")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results-matched"))
