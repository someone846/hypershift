#!/usr/bin/env python3
"""Random-code and IOR parameter model for the Goldilocks comparison.

The entropy/bin and sparse-stage bounds follow the supplied constructions.
This script does not certify the distance of a particular public seed.
"""
from dataclasses import dataclass
from decimal import Decimal, localcontext
from functools import cache
from math import isqrt

P = 2**64 - 2**32 + 1
E = P**3
FACTORS = (1, 16, 128, 512, 1024)
DEGREES = (0, 12, 12, 16, 16)
COUNTS = (180, 39, 25, 19, 17)
POW = 20


@cache
def lg(x):
    return Decimal(x).ln() / Decimal(2).ln()


def log_choose(n, k):
    """Entropy upper bound on log2(binomial(n,k))."""
    return n * lg(n) - k * lg(k) - (n-k) * lg(n-k) if 0 < k < n else Decimal(0)


def first_below(lo, hi, condition):
    assert condition(hi), (lo, hi)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if condition(mid):
            hi = mid
        else:
            lo = mid
    return hi


def native_threshold(n, tau, arity):
    # Symmetric induction for the generator and dual at rate 1/2.
    step = (tau + 2047) // 2048
    bins = []
    for a in range(0, tau, step):
        b = min(tau-1, a+step-1)
        slots = arity * (n-a)
        dimension = min(tau, n//2 + max(0, b-(n-tau)))
        bins.append((a, b, slots, dimension, log_choose(n, min(b, max(a,n//2)))))

    def good(T):
        for a, b, slots, dimension, entropy in bins:
            lo = T-arity*b
            hi = min(slots,T-arity*a)
            if lo > hi or lo > (arity-1)*(n-a):
                continue
            power = arity*dimension-T
            count = min(hi,max(lo,slots//2))
            if power >= 0 or entropy + log_choose(slots,count) + 63*power + lg(n+1) + 3 >= -128:
                return False
        return True

    return first_below(arity*tau-1, arity*n, good)


def sparse_threshold(n, z, factor, degree):
    m = (factor-1)*n
    entropy = log_choose(n,min(z,n//2))
    log_fraction = lg(z) - lg(n)
    u = first_below(0,m,lambda u: entropy + log_choose(m,u) + degree*u*log_fraction < -126)
    w = first_below(0,n,lambda w: log_choose(factor*n,z+1+w) - 63*w < -126)
    return z+u+w


@dataclass(frozen=True)
class Round:
    leaves: int
    zeros: int
    radius: int
    list_size: int
    queries: int
    binary_folds: int


def profile(bits):
    total = bits - 8
    folds = [min(4, total-j) for j in range(0,total,4)]
    n, tau = 512, 267
    assert log_choose(512,tau) + 63*(256-tau) < -128
    native = [(n,tau-1)]
    for arity in reversed([1 << a for a in folds[1:]]):
        tau = native_threshold(n,tau,arity)
        n *= arity
        native.append((n,tau-1))

    for i, (n,z) in enumerate(reversed(native)):
        factor, degree = FACTORS[i], DEGREES[i]
        if factor > 1:
            z = sparse_threshold(n,z,factor,degree)
            n *= factor
        h = 2**18
        v = h*h*z*n
        root = isqrt(v)
        radius = ((h-1)*n-root-(root*root < v))//h
        denominator = (n-radius)**2-z*n
        cap = (n*n + denominator-1)//denominator
        queries = 184 if bits == 26 and i == 0 else COUNTS[i]
        yield Round(n,z,radius,cap,queries,folds[i])


def error_terms(bits, rounds):
    e = Decimal(E)
    def binding(cap, dim):
        return (Decimal(cap**2)/2)*(Decimal(dim)/e)**2 + Decimal(cap)/e
    nonquery = binding(rounds[0].list_size,bits)
    missed = Decimal(0)
    dim = bits
    for i, r in enumerate(rounds):
        L = r.list_size
        missed += (1 - Decimal(r.radius)/r.leaves)**r.queries
        for _ in range(r.binary_folds):
            dim -= 1
            nonquery += (e*L)**3/(r.radius+1)**2 * (Decimal(dim)/e)**4
            nonquery += Decimal(r.radius+1+3*L)/e
        if i+1 < len(rounds):
            nonquery += binding(rounds[i+1].list_size,dim)
    assert dim == 8
    return missed, nonquery


def main():
    print("bits,folds,queries,query_bits,nonquery_bits,pow_bits,modeled_total_bits")
    with localcontext() as context:
        context.prec = 45
        for bits in (24,26,28):
            rounds = list(profile(bits))
            q, nq = error_terms(bits,rounds)
            total = -lg(q/2**POW+nq)
            print(bits, "/".join(str(r.binary_folds) for r in rounds),
                  "/".join(str(r.queries) for r in rounds),
                  f"{-lg(q):.6f}", f"{-lg(nq):.6f}", POW, f"{total:.6f}",sep=",",flush=True)
            assert total > 100, (bits, total)


if __name__ == "__main__":
    main()
