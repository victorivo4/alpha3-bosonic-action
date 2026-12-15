"""Numerical exterior algebra in 10d with matrix-valued forms.

A p-form is an array [..., C(10,p)] of components w_I (I sorted), so that
w = sum_I w_I dx^I. Matrix-valued forms carry two leading indices [a, b]
(first index up, second down). top(w) returns the dx^0...dx^9 component.
"""
import numpy as np
from itertools import combinations
from functools import lru_cache

D = 10
ETA = np.diag([-1.0] + [1.0] * 9)


@lru_cache(None)
def basis(p):
    combos = list(combinations(range(D), p))
    return combos, {c: i for i, c in enumerate(combos)}


@lru_cache(None)
def table(p, q):
    bp, _ = basis(p)
    bq, _ = basis(q)
    _, ir = basis(p + q)
    I, J, K, S = [], [], [], []
    for i, a in enumerate(bp):
        sa = set(a)
        for j, b in enumerate(bq):
            if sa.intersection(b):
                continue
            seq = a + b
            inv = sum(1 for x in range(len(seq)) for y in range(x + 1, len(seq)) if seq[x] > seq[y])
            I.append(i); J.append(j); K.append(ir[tuple(sorted(seq))]); S.append((-1) ** inv)
    return np.array(I), np.array(J), np.array(K), np.array(S, float)


def deg(w):
    n = w.shape[-1]
    for p in range(D + 1):
        if len(basis(p)[0]) == n:
            return p
    raise ValueError


def wedge(a, b, pa=None, pb=None):
    """Scalar-valued forms (1d arrays)."""
    pa = deg(a) if pa is None else pa
    pb = deg(b) if pb is None else pb
    I, J, K, S = table(pa, pb)
    out = np.zeros(len(basis(pa + pb)[0]), complex)
    np.add.at(out, K, S * a[I] * b[J])
    return out


def mwedge(A, B, pa, pb):
    """Matrix-valued forms [10,10,n]: (A^B)^a_c = A^a_b ^ B^b_c."""
    I, J, K, S = table(pa, pb)
    prod = np.einsum('abm,bcm->acm', A[:, :, I], B[:, :, J]) * S
    out = np.zeros((D, D, len(basis(pa + pb)[0])), complex)
    for idx in range(len(K)):
        pass
    np.add.at(out.transpose(2, 0, 1), K, prod.transpose(2, 0, 1))
    return out


def mtrace(A):
    return np.einsum('aam->m', A)


def from_tensor(T, p):
    """Fully antisymmetric covariant tensor (p indices) -> components w_I."""
    b, _ = basis(p)
    idx = tuple(np.array(c) for c in zip(*b)) if p else ()
    return np.array([T[c] for c in b]) if p else np.array([T])


def top(w):
    return w[0]
