#!/usr/bin/env python3
"""Reconcile communication against every stored proof and report the model."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import sys

HEIGHTS = (25, 25, 24, 22, 19)
POW20 = (180, 39, 25, 19, 17)
POW0 = (230, 49, 31, 23, 21)


def occupied(count, query_count):
    if count == 1:
        return 1.0
    return count * -math.expm1(query_count * math.log1p(-1 / count))


def model(qs, base, ext, nonce):
    auth = leaves = 0.0
    for i, (h, q) in enumerate(zip(HEIGHTS, qs)):
        leaves += occupied(1 << h, q) * 16 * (base if i == 0 else ext)
        auth += sum(2 * occupied(1 << (l - 1), q) - occupied(1 << l, q)
                    for l in range(1, h + 1)) * 32
    # Paper convention: all roots/answers, five optional nonces, and claimed value.
    fixed = 5 * (32 + nonce) + (1 + 5 * 2 + 20 * 10 + 256) * ext
    return tuple(x / 1024 for x in (leaves, auth, fixed, leaves + auth + fixed))


def audit(root):
    comparable = defaultdict(list)
    for m in sorted(root.glob("*/merkle.csv")):
        with m.open() as stream:
            trees = list(csv.DictReader(stream))
        with (m.parent / "run.csv").open() as stream:
            run, = csv.DictReader(stream)
        bits = int(run["bits"])
        size = sum((8 if i == 0 else 24) * (1 << min(4, bits - 8 - 4*i)) * int(row["unique"])
                   + 32 * int(row["auth_nodes"]) for i, row in enumerate(trees))
        rounds = len(trees)
        size += (bits - 8) * 10 * 24 + rounds * 8 + (rounds - 1) * 80 + 256 * 24
        assert size == int(run["proof_bytes"]), m.parent.name
        assert size + 80 == int(run["total_bytes"])
        artifact = (m.parent / "instance.bin").read_bytes()
        assert len(artifact) == size + 80 + 50 + 24 * (int(run["bits"]) + 1)
        for row in trees:
            n = 1 << int(row["subtree_height"])
            mhash = int(row["recomputed_hashes"])
            hit = int(row["hit_subtrees"])
            assert int(row["recomputed_leaves"]) == n * hit
            assert mhash == (hit * (2 * n - 1) if n > 1 else 0)
        key = tuple(run[n] for n in ("domain", "bits", "pow", "sample"))
        comparable[key].append(artifact)
    for key, artifacts in comparable.items():
        assert all(artifacts[0] == a for a in artifacts), key
    print(f"Reconciled {sum(map(len, comparable.values()))} byte streams")


if __name__ == "__main__":
    print("domain,PoW,leaves_KiB,auth_KiB,fixed_KiB,total_KiB")
    for name, base, ext in (("p64/gold", 8, 24), ("M127", 16, 32)):
        for pow_bits, queries, nonce in ((20, POW20, 8), (0, POW0, 0)):
            print(name, pow_bits, *(f"{v:.4f}" for v in model(queries, base, ext, nonce)), sep=",")
    if len(sys.argv) > 1:
        audit(Path(sys.argv[1]))
