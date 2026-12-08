"""Check 4 of conventions/CONVENTIONS.md (section 3.1): the Buscher-image f3 of the T-duality code is F3 - chi H3.

The T-duality code builds the IIB RR forms from the IIA field strengths (y = the circle, all fields y-independent):

    F2^A = v2 - f1 ^ (dy + kA),   F4^A = v4 - h3 ^ (dy + kA),   f1 = -F2v,   f3 = h3 + v2 ^ (dy + kB),
    B^B = B^A_hor + kA ^ kB + kA ^ dy,   kA = g^A_my / g^A_yy,   kB = B^A_my,

with the IIA forms of the reference (F2 = dC1, H = dB, F4 = dC3 + B ^ F2).  The IIB letters use P = (dphi + i e^phi f1)/2
= (dphi + i e^phi dchi)/2, so f1 = dchi.  This script checks exactly (sympy, random integer polynomials) that

    d f1 = 0   and   d f3 = H^B ^ f1  (= -dchi ^ H3),

which is the Bianchi identity of F3 - chi H3 (d(dC2 - chi H3) = -dchi ^ H3), and not that of a closed F3.  The identity
does not depend on the dimension; four base coordinates plus the circle are enough for every component of d f3.

Run: python3 -B item4_f3_bianchi.py      (a few seconds)
"""
import itertools
import random

import sympy as sp
import sympy.combinatorics  # noqa: F401

N = 5                     # x0..x3 and the circle y = x4
Y = N - 1
X = sp.symbols(f'x0:{N}')
random.seed(7)


def poly(base_only=True):
    """A random polynomial of degree 2 in the base coordinates (fields do not depend on y)."""
    v = [X[i] for i in range(N) if not (base_only and i == Y)]
    terms = [sp.Integer(1)] + v + [a * b for a, b in itertools.combinations_with_replacement(v, 2)]
    return sum(random.randint(-3, 3) * t for t in terms)


def form(p, horizontal=False):
    idx = [i for i in range(N) if not (horizontal and i == Y)]
    return {c: poly() for c in itertools.combinations(idx, p)}


def clean(a):
    return {k: sp.expand(v) for k, v in a.items() if sp.expand(v) != 0}


def add(*fs):
    out = {}
    for f in fs:
        for k, v in f.items():
            out[k] = out.get(k, 0) + v
    return clean(out)


def scale(c, f):
    return {k: c * v for k, v in f.items()}


def wedge(a, b):
    out = {}
    for ka, va in a.items():
        for kb, vb in b.items():
            if set(ka) & set(kb):
                continue
            k = ka + kb
            perm = sorted(range(len(k)), key=lambda i: k[i])
            sign = sp.combinatorics.Permutation(perm).signature()
            key = tuple(sorted(k))
            out[key] = out.get(key, 0) + sign * va * vb
    return clean(out)


def d(a):
    out = {}
    for k, v in a.items():
        for m in range(N):
            if m in k:
                continue
            dv = sp.diff(v, X[m])
            if dv == 0:
                continue
            kk = (m,) + k
            perm = sorted(range(len(kk)), key=lambda i: kk[i])
            sign = sp.combinatorics.Permutation(perm).signature()
            key = tuple(sorted(kk))
            out[key] = out.get(key, 0) + sign * dv
    return clean(out)


def split(F):
    """F = F' + F'' ^ dy (F', F'' horizontal) = (F' - F'' ^ kA) + F'' ^ (dy + kA): returns (Fh, Fv) with F = Fh + Fv ^ e."""
    Fp = {k: v for k, v in F.items() if Y not in k}
    Fpp = {}
    for k, v in F.items():
        if Y in k:                                  # F_k dx^k with y last in the sorted key: dx^rest ^ dy
            rest = tuple(i for i in k if i != Y)
            Fpp[rest] = Fpp.get(rest, 0) + v
    return add(Fp, scale(-1, wedge(Fpp, kA))), clean(Fpp)


# IIA potentials and the KK one-form (kA horizontal)
C1, B, C3 = form(1), form(2), form(3)
kA = form(1, horizontal=True)
dy = {(Y,): sp.Integer(1)}
F2 = d(C1)
H = d(B)
F4 = add(d(C3), wedge(B, F2))
assert not d(F2) and add(d(F4), scale(-1, wedge(H, F2))) == {}, 'IIA Bianchi identities'

# the T-duality code's map
F2h, F2v = split(F2)
F4h, F4v = split(F4)
f1 = scale(-1, F2v)
v2 = F2h
h3 = scale(-1, F4v)
kB = {(m,): B.get((m, Y), 0) for m in range(N) if m != Y}           # B^A_{m y}
kB = clean(kB)
B_hor = {k: v for k, v in B.items() if Y not in k}
BB = add(B_hor, wedge(kA, kB), wedge(kA, dy))
HB = d(BB)
f3 = add(h3, wedge(v2, add(dy, kB)))

print('d f1 = 0:', d(f1) == {})
lhs, rhs = d(f3), wedge(HB, f1)
print('d f3 = H^B ^ f1:', add(lhs, scale(-1, rhs)) == {}, f'({len(lhs)} nonzero components of d f3)')
print('d f3 = 0 (a closed F3) would be:', lhs == {})
ok = d(f1) == {} and add(lhs, scale(-1, rhs)) == {} and lhs != {}
print('PASS' if ok else 'FAIL')
