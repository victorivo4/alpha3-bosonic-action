#!/usr/bin/env python3
"""Recompute the Lovelock (eps10 eps10 R^4) check from the stored rows. Python 3 only, exact integer arithmetic mod p.

For each prime p:
  rank of the four-graviton rows (expected 6 = 7 - 1: the four-Riemann part of eps10 eps10 R^4 is invisible),
  rank of four- and five-graviton rows together (expected 7 = the number of independent four-graviton terms),
  rank of the five-graviton rows on the null space of the four-graviton rows (expected 1),
  the action's coefficients (hhhh_words.tsv) satisfy every four- and five-graviton equation exactly.
Run:  python3 verify.py"""
import os
from fractions import Fraction
HERE = os.path.dirname(os.path.abspath(__file__))

def rank_mod(rows, p):
    A = [[x % p for x in r] for r in rows]
    rk, col, n = 0, 0, len(A[0]) if A else 0
    while rk < len(A) and col < n:
        piv = next((i for i in range(rk, len(A)) if A[i][col]), None)
        if piv is None:
            col += 1; continue
        A[rk], A[piv] = A[piv], A[rk]
        inv = pow(A[rk][col], -1, p)
        A[rk] = [x * inv % p for x in A[rk]]
        for i in range(len(A)):
            if i != rk and A[i][col]:
                f = A[i][col]; A[i] = [(a - f * b) % p for a, b in zip(A[i], A[rk])]
        rk += 1; col += 1
    return rk, A

def nullspace(rows, p, n):
    rk, R = rank_mod(rows, p)
    pivots = []
    for r in R[:rk]:
        pivots.append(next(j for j, x in enumerate(r) if x))
    free = [j for j in range(n) if j not in pivots]
    basis = []
    for f in free:
        v = [0] * n; v[f] = 1
        for r, pc in zip(R[:rk], pivots):
            v[pc] = (-r[f]) % p
        basis.append(v)
    return basis

def read(name):
    rows = []
    for line in open(os.path.join(HERE, name)):
        if line.startswith('#'):
            continue
        rows.append([int(x) for x in line.split('\t')])
    return rows

coef = [Fraction(line.split('\t')[2]) for line in open(os.path.join(HERE, 'hhhh_words.tsv')) if not line.startswith('#')]
n = len(coef)
r4, r5 = read('rows_4graviton.tsv'), read('rows_5graviton.tsv')
ok = True
for p in sorted({r[0] for r in r4}, reverse=True):
    M4 = [r[2:2 + n] for r in r4 if r[0] == p]; t4 = [r[2 + n] for r in r4 if r[0] == p]
    M5 = [r[2:2 + n] for r in r5 if r[0] == p]; t5 = [(r[2 + n] - r[3 + n]) % p for r in r5 if r[0] == p]
    c = [x.numerator * pow(x.denominator, -1, p) % p for x in coef]
    res4 = sum(1 for M, t in zip(M4, t4) if (sum(a * b for a, b in zip(M, c)) - t) % p)
    res5 = sum(1 for M, t in zip(M5, t5) if (sum(a * b for a, b in zip(M, c)) - t) % p)
    rk4, _ = rank_mod(M4, p); rk45, _ = rank_mod(M4 + M5, p)
    N = nullspace(M4, p, n)
    M5N = [[sum(a * b for a, b in zip(M, v)) % p for v in N] for M in M5]
    rk_new, _ = rank_mod(M5N, p)
    seen = sum(1 for row in M5N if any(row))
    print(f'p={p}: four-graviton rows {len(M4)}, rank {rk4}; five-graviton rows {len(M5)}; rank of both {rk45}; '
          f'new directions from five gravitons {rk_new} (seen on {seen} rows); '
          f'equations violated by the action: {res4} (4-graviton), {res5} (5-graviton)')
    ok &= (rk4, rk45, rk_new, res4, res5) == (6, 7, 1, 0, 0)
print('PASS' if ok else 'FAIL')
