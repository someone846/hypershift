#!/usr/bin/env python3
"""Check authentic and corrupted disk proofs across verifier implementations."""
import argparse
import csv
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent.parent
MODULI = {"gold": 2**64 - 2**32 + 1, "p64": 2**64 - 59}
BACKENDS = ("baseline", "a", "b", "ab", "ab-table")


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def audit_equal(root, field, bits, sample):
    prefix = f"{field}-{bits}-{sample}"
    files = lambda backend, part: root / "profile" / f"{backend}-{prefix}.{part}.csv"
    old = rows(files("baseline","trees"))
    common = ["tree", "leaves", "siblings", "internal", "levels", "root", "sibling_stream", "indices"]
    assert all(int(r["internal"]) == int(r["leaves"]) + int(r["siblings"]) - 1 for r in old)
    for backend in BACKENDS[1:]:
        new = rows(files(backend,"trees"))
        assert [[r[k] for k in common] for r in old] == [[r[k] for k in common] for r in new]
        for part in ("claim", "queries"):
            assert files("baseline",part).read_bytes() == files(backend,part).read_bytes(), (prefix,backend,part)
    return old


def offsets(bits, trees):
    start = 154 + 24*bits
    cursor = start
    records = []
    for i, tree in enumerate(trees):
        folds = min(4, bits - 8 - 4*i)
        width = (1 << folds)*(8 if i == 0 else 24)
        coeff = cursor
        switch = coeff + 240*folds
        nonce = switch + (80 if i+1<len(trees) else 256*24)
        leaf = nonce+8
        auth = leaf + int(tree["leaves"])*width
        records.append((coeff,switch,nonce,leaf,auth,width))
        cursor = auth+32*int(tree["siblings"])
    return records, cursor


def mutations(data, field, bits, trees):
    rows, end = offsets(bits,trees)
    assert end == len(data)
    _, switch, nonce, leaf, auth, _ = rows[0]
    fold, _, _, next_leaf, _, width = rows[1]
    arity_bits = min(4, bits-8-4)
    native = 1 << (bits+1-4-arity_bits)
    first_sparse = next(i for i,q in enumerate(trees[1]["indices"].split("/")) if int(q) >= native)
    for label, pos in (("initial_root",50),("new_root",switch),("nonce",nonce),("leaf",leaf),
                       ("sibling",auth),("sparse_leaf",next_leaf+width*first_sparse),
                       ("sparse_related_sumcheck",fold+192),("tail",rows[-1][1])):
        damaged = bytearray(data)
        damaged[pos] ^= 1
        yield label, damaged
    damaged = bytearray(data)
    damaged[leaf:leaf+8] = MODULI[field].to_bytes(8,"little")
    yield "noncanonical", damaged
    yield "truncated", data[:-1]
    yield "trailing", data+b"\0"


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("results",type=Path)
    cli.add_argument("--hyper",type=Path,required=True)
    cli.add_argument("--frozen",type=Path)
    args = cli.parse_args()
    with (args.results / "regressions.csv").open("w",newline="") as out, tempfile.TemporaryDirectory() as td:
        writer = csv.writer(out)
        writer.writerow(("field","bits","sample","mutation","frozen","baseline","a","b","ab","ab-table"))
        def accepts(path, backend, binary):
            cmd = [binary.resolve(),"verify",path]
            if backend is not None:
                cmd += ["--backend", backend]
            return subprocess.run(cmd, stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode == 0

        for field,bits in (("gold",24),("gold",26),("gold",28),("p64",28)):
            for sample in (1,2,3):
                trees = audit_equal(args.results,field,bits,sample)
                path = (ROOT / f"results-matched/{bits}/hypershift-{sample}/instance.bin" if field == "gold"
                        else ROOT / f"results/p64-8-h10-{sample}/instance.bin")
                for label,data in (("honest",path.read_bytes()),*mutations(path.read_bytes(),field,bits,trees)):
                    temp = Path(td)/"instance.bin"
                    temp.write_bytes(data)
                    verdicts = [accepts(temp,b,args.hyper) for b in BACKENDS]
                    assert verdicts == [label == "honest"]*len(BACKENDS), (field,bits,sample,label,verdicts)
                    frozen = accepts(temp,None,args.frozen) if args.frozen else "unavailable"
                    assert not args.frozen or frozen == verdicts[0], (field,bits,sample,label,frozen)
                    writer.writerow((field,bits,sample,label,frozen,*verdicts))
    print("Compared every authenticated tree and scheduled query across all backends.")


if __name__ == "__main__":
    main()
