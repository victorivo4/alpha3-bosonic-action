"""The sparse F5^8 tensor B of W(C,T) (action.b48) against the dense einsums it replaced (code of 4f8179d7), and the
macro value from both, on (1) a random constant F5 (B != 0), (2) the Freund-Rubin F5 = 4 (vol5 + vol S5) frame values
(B == 0: the step is skipped, value 0 as before).  The old code read the macro weights with float('1193/56')
and so failed whenever B != 0 (it never ran on such a background); the reference here reads them as fractions.  python3 -B tests_iibj/b48_sparse.py"""
import itertools
from fractions import Fraction
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iibj import action as AC, contract as S     # noqa: E402


def dense_B(F, eta):                      # the old code, verbatim
    Fu = np.einsum('abcmn,mp,nq->abcpq', F, eta, eta)
    T0 = np.einsum('abcmn,defmn->abcdef', F, Fu)
    X = np.zeros_like(T0)
    for i in range(3):
        for j in range(3):
            a = 'abc'[:i] + 'abc'[i + 1:] + 'def'[j]
            b = 'def'[:j] + 'def'[j + 1:] + 'abc'[i]
            X = X + (-1) ** (i + j) * np.einsum(f'{a}mn,{b}mn->abcdef', F, Fu)
    B48 = 3 * T0 - X
    B48[np.abs(B48) < 1e-12 * max(1e-300, np.abs(T0).max())] = 0
    return B48


def full(comp):
    F = np.zeros((10,) * 5, complex)
    for I, v in comp.items():
        for p in itertools.permutations(range(5)):
            s = np.linalg.det(np.eye(5)[list(p)])
            F[tuple(I[k] for k in p)] = round(s) * v
    return F


def selfdual_frame(X):
    out = dict(X)
    for I, v in X.items():
        J = tuple(x for x in range(10) if x not in I)
        perm = list(I + J)
        s = round(np.linalg.det(np.eye(10)[perm]))
        out[J] = out.get(J, 0) + (-s) * (-1 if 0 in I else 1) * v
    return out


def macro_value(TB):
    tot = 0
    for _, wt, macro in AC.w5_macros():
        if all(k == 'A' for k, _ in macro) and len(TB.val):
            tot += float(Fraction(str(wt))) * complex(np.sum(S.contract([(TB, list(I)) for _, I in macro]))) / 48.0 ** 4
    return tot


rng = np.random.default_rng(7)
eta = np.diag([-1.0] + [1.0] * 9)
S.LORENTZIAN = True
sets = [I for I in itertools.combinations(range(10), 5) if 0 in I]
pick = [sets[k] for k in rng.choice(len(sets), 3, replace=False)]
cases = {'random F5 (3 electric components + duals)': selfdual_frame({I: rng.normal() for I in pick}),
         'Freund-Rubin': selfdual_frame({(5, 6, 7, 8, 9): 4.0})}
ok = True
for name, comp in cases.items():
    F = full(comp)
    t0 = time.time()
    Bd = dense_B(F, eta)
    td = time.time() - t0
    nz = np.argwhere(F != 0)
    t0 = time.time()
    bi, bv = AC.b48(nz, F[tuple(nz.T)], True)
    ts = time.time() - t0
    Bs = np.zeros_like(Bd)
    if len(bv):
        Bs[tuple(bi.T)] = bv[:, 0]
    rel = np.abs(Bs - Bd).max() / max(1e-300, np.abs(Bd).max()) if np.abs(Bd).max() else np.abs(Bs).max()
    same_support = ((Bs != 0) == (Bd != 0)).all()
    vd = macro_value(S.T.from_dense(Bd)) if np.count_nonzero(Bd) else 0
    vs = macro_value(S.T(bi, bv)) if len(bv) else 0
    rv = abs(vs - vd) / max(abs(vd), 1e-300) if vd else abs(vs)
    good = same_support and rel < 1e-13 and rv < 1e-13
    ok &= good
    print(f"{'PASS' if good else 'FAIL'} {name}: nonzero B {np.count_nonzero(Bd)} (sparse {len(bv)}), max rel diff B {rel:.1e}, "
          f"macro dense {vd!r} sparse {vs!r} rel {rv:.1e}; time dense {td:.2f} s sparse {ts:.3f} s", flush=True)
print('ALL PASS' if ok else 'SOME FAILED')
