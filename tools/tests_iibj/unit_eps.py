from itertools import permutations
import mpmath as mp
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(0, __file__.rsplit('/', 1)[0] + '/old')   # tests_iibj/old/contract_old.py = an earlier version of iibj/contract.py (md5 2a5c788b)
from iibj import contract as S, prec
import contract_old as SO
rng = np.random.default_rng(1)
def rnd(rank, n):
    idx = rng.integers(0, 10, size=(n, rank)); val = rng.normal(size=(n, 2)) + 1j * rng.normal(size=(n, 2))
    return idx, val
worst = 0; nz = 0
for trial in range(60):
    # factors: A_{a b x}, B_{x c d e}, C_{f g h}, D_{i j}, eps(a b c d e f g h i j)
    A, B, C, D = rnd(3, 60), rnd(4, 80), rnd(3, 50), rnd(2, 30)
    fac = [(A, [1, 2, 11]), (B, [11, 3, 4, 5]), (C, [6, 7, 8]), (D, [9, 10])]
    eps = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)
    if trial % 2: eps = (3, 1, 2, 4, 6, 5, 7, 8, 10, 9)
    a = S.contract([(S.T(*x), l) for x, l in fac], eps)
    b = SO.contract([(SO.T(*x), l) for x, l in fac], eps)
    a = np.atleast_1d(a) * np.ones(2); b = np.atleast_1d(b) * np.ones(2)
    worst = max(worst, np.abs(a - b).max() / max(1e-300, np.abs(b).max())); nz += bool(np.abs(b).max() > 0)
print('random eps networks: max relative difference', worst, 'nonzero cases', nz, 'of 60')


def two_blocks(dps):
    # With 2001 rows on each side the 4,000,000-pair limit splits the left
    # tensor after row 1999. Every pair initially repeats index 0.
    idx = np.array([(0,) + p for p in permutations(range(1, 10), 4)][:2001])
    left, right = list(range(5)), list(range(5, 10))
    with prec.working(dps):
        ones = np.ones(len(idx)) if dps is None else np.full(len(idx), mp.mpf(1), dtype=object)
        a = S.T(idx.copy(), ones.copy())
        b = S.T(idx, ones)
        empty, _ = S.join_distinct(a, left, b, right)
        assert len(empty.idx) == 0

        # Only the last left row can now contribute. Its partners are
        # (0, perm(1,2,3,4)). Their signs cancel until we double the first.
        a.idx[-1] = np.arange(5, 10)
        b.val[0, 0] *= 2
        # Give both inputs a 1/8 allowance, exactly representable in binary.
        for t in (a, b):
            t.mag = np.abs(t.val).astype(float)
            t.emag = t.mag * (0.125 if dps is not None else 1.125)
        joined, _ = S.join_distinct(a, left, b, right)
        expected = [(5, 6, 7, 8, 9, 0) + p for p in permutations(range(1, 5))]
        np.testing.assert_array_equal(joined.idx, expected)
        value, mag, emag = S.contract_full([(a, left), (b, right)], tuple(range(10)))
        assert value[0] == 1 and mag[0] == 25
        assert emag[0] == 25 * (1.125**2 - (1 if dps is not None else 0))
        print(f'PASS two-block epsilon join dps={dps}: 0 then 24 pairs, contraction +1, magnitude 25')


two_blocks(None)
two_blocks(30)
