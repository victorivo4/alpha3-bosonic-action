import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 2)[0]); sys.path.insert(0, __file__.rsplit('/', 1)[0] + '/old')   # tests_iibj/old/contract_old.py = an earlier version of iibj/contract.py (md5 2a5c788b)
from iibj import contract as S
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
