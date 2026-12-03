#!/usr/bin/env python3
"""Replay frozen proof bytes in seeded randomized process order on one CPU."""
import argparse
import csv
from pathlib import Path
import random
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--hyper", type=Path, required=True)
    parser.add_argument("--whir", type=Path)
    parser.add_argument("--cpu", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--legacy", action="store_true")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--backends", nargs="+", default=["baseline"])
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = []
    for field, sizes in (("gold", (24, 26, 28)), ("p64", (28,))):
        for bits in sizes:
            for sample in (1, 2, 3):
                cases.extend((backend, field, bits, sample) for backend in args.backends)
                if field == "gold" and args.whir:
                    cases.append(("whir", field, bits, sample))
    random.Random(args.seed).shuffle(cases)
    with (out / "order.csv").open("w", newline="") as log, tempfile.TemporaryDirectory() as tmp:
        writer = csv.writer(log)
        writer.writerow(("order", "seed", "cpu", "backend", "field", "bits", "sample"))
        for index, (backend, field, bits, sample) in enumerate(cases, 1):
            name = f"{backend}-{field}-{bits}-{sample}"
            dst = out / f"{name}.csv"
            cpu = ["taskset", "-c", str(args.cpu)]
            if backend == "whir":
                scratch = Path(tmp) / name
                scratch.mkdir()
                for file in ("whir-proof.bin", "claimed-value.bin"):
                    (scratch / file).symlink_to(ROOT / f"results-matched/{bits}/whir-{sample}/{file}")
                subprocess.run(cpu + [args.whir.resolve(), "matched-verify", str(bits), str(sample), scratch], check=True)
                shutil.copyfile(scratch / "verify-pinned.csv", dst)
            else:
                proof = (ROOT / f"results-matched/{bits}/hypershift-{sample}/instance.bin" if field == "gold"
                         else ROOT / f"results/p64-8-h10-{sample}/instance.bin")
                cmd = cpu + [args.hyper.resolve(), "verify", proof, "--samples", dst]
                if not args.legacy:
                    cmd += ["--backend", backend]
                if args.audit:
                    cmd += ["--audit", out / f"{name}.audit"]
                subprocess.run(cmd, check=True)
            writer.writerow((index,args.seed,args.cpu,*cases[index-1]))
            log.flush()


if __name__ == "__main__":
    main()
