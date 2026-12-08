"""Re-solve two eight-field IIB sectors from their stored rows modulo a prime and check our published coefficients.

    python3 check_kit.py                 # both sectors (about 6 minutes for 2798 columns, 30 s for 1201)
    python3 check_kit.py GGGbGbF5F5F5F5  # one sector

For each sector (data/<SECTOR>.npz, made by make_kit.py from the stored T-duality rows; see README.md):
  1. rank of the row matrix M modulo P: must equal the number of columns, so the system has one solution;
  2. that solution, by Gauss-Jordan elimination of [M | rhs] modulo P, must equal our published coefficients
     (data/<SECTOR>.coefficients.txt.gz, one exact rational per column of the sector's basis) reduced modulo P;
  3. the published coefficients must satisfy every stored row, the hold-out rows included (rows the solve did
     not use: seeds >= 900000000), and the system must be consistent (no row left over with a nonzero right side).
Requires Python 3 and numpy. Gauss-Jordan elimination modulo the prime.
"""
import gzip
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SECTORS = ['GGGbGbF5F5F5F5', 'GGGGbGbGbF5F5']


def eliminate(A, m, p):
    """Gauss-Jordan elimination modulo p (p < 2^31), pivots in the first m columns. -> (rank, reduced matrix, pivot columns)"""
    A = A.copy() % p
    n = A.shape[0]
    r, piv_cols = 0, []
    for c in range(m):
        if r == n:
            break
        piv = np.nonzero(A[r:, c])[0]
        if not len(piv):
            continue
        k = r + piv[0]
        if k != r:
            A[[r, k]] = A[[k, r]]
        inv = pow(int(A[r, c]), -1, p)
        A[r] = A[r] * inv % p
        col = A[:, c].copy()
        col[r] = 0
        nz = np.nonzero(col)[0]
        if len(nz):
            A[nz] = (A[nz] - np.outer(col[nz], A[r]) % p) % p
        piv_cols.append(c)
        r += 1
    return r, A, piv_cols


def check(sector):
    t0 = time.time()
    z = np.load(HERE / 'data' / f'{sector}.npz')
    p = int(z['prime'][0])
    M = z['M'].astype(np.int64)
    rhs = z['rhs'].astype(np.int64)
    seeds = z['seeds']
    with gzip.open(HERE / 'data' / f'{sector}.coefficients.txt.gz', 'rt') as f:
        coef = [Fraction(l.strip()) for l in f if l.strip() and not l.startswith('#')]
    n = M.shape[1]
    assert len(coef) == n, (len(coef), n)
    x_pub = np.array([c.numerator % p * pow(c.denominator % p, -1, p) % p for c in coef], dtype=np.int64)
    hold = seeds >= 900000000
    print(f'{sector}: {M.shape[0]} rows ({int(hold.sum())} hold-out), {n} columns, prime {p}', flush=True)
    resid = (M.astype(object).dot(x_pub.astype(object)) - rhs.astype(object)) % p
    bad = int(np.count_nonzero(resid))
    bad_hold = int(np.count_nonzero(resid[hold]))
    r, A, piv = eliminate(np.column_stack([M, rhs]), n, p)
    leftover = int(np.count_nonzero(A[r:, n]))
    x = np.zeros(n, dtype=np.int64)
    x[piv] = A[:r, n]
    same = r == n and bool(np.array_equal(x, x_pub))
    ok = r == n and leftover == 0 and same and bad == 0
    print(f'  rank M mod p = {r} of {n} columns; rows with a nonzero right side left over after elimination: {leftover}', flush=True)
    print(f'  the solution equals our published coefficients mod p: {same} ({int(np.count_nonzero(x != x_pub)) if r == n else "n/a"} columns differ)')
    print(f'  rows the published coefficients violate: {bad} (hold-out: {bad_hold})')
    print(f'  {"PASS" if ok else "FAIL"}  ({time.time() - t0:.0f} s)', flush=True)
    return ok


if __name__ == '__main__':
    todo = sys.argv[1:] or SECTORS
    results = [check(s) for s in todo]
    print('ALL PASS' if all(results) else 'FAILURES')
    sys.exit(0 if all(results) else 1)
