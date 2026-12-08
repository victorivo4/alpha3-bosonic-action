"""The J8 density of a background given as functions of coordinates (part 2 of C7/J; exact mode).

A background is a Python file (or a `Background` object) with sympy expressions:

    coordinates = [t, r, ...]          ten symbols; the time coordinate first if the signature is Lorentzian
    metric      = sympy.Matrix(...)    the string-frame metric g, 10 x 10, lower indices, in those coordinates
    dilaton     = ...                  phi
    H  = {(a, b, c): ...}              field strengths with lower indices, one entry per component up to
    F2 = {(a, b): ...}                 antisymmetry (keys: coordinate symbols or their places 0...9).  They are
    F4 = {(a, b, c, d): ...}           the forms of conventions/CONVENTIONS.md: dH = 0, dF2 = 0, dF4 = H ^ F2.
    B, C1, C3 = {...}                  or the potentials instead: H = dB, F2 = dC1, F4 = dC3 + B ^ F2
    parameters  = {symbol: value}      optional exact values for other symbols
    orientation = 1                    -1 reverses epsilon_{0...9} (the order of the coordinates is +1)

What is computed (CONVENTIONS section 1): h = exp(-2 phi/3) g and rho = exp(2 phi/3); the letters R (Riemann
of h, [D_a, D_b] V^c = R^c_dab V^d, positive on spheres), P (covariant derivatives of phi, at least one),
H, F2, F4 and their covariant derivatives with h, in order, the outermost derivative index first; all of it
at one point, in an orthonormal frame of h there.  The J8 density at the point is

    J8 = sum over sectors of rho^(n(F2) - n(H)) * (the sector's table on those letters),

and the action is zeta(3) alpha'^3 / (384 * 2 kappa^2) * integral of sqrt|h| rho^-2 J8 (J8 units; times 16
for t8 t8 R^4 units).  sqrt|h| rho^-2 = sqrt|g| exp(-14 phi/3).

How: every function is expanded around the point as a truncated power series in the coordinates it depends
on, modulo a prime (exact: the Taylor coefficients must be rational numbers at the point; a function value
such as sqrt(2) or exp(1) stops with `NotExact`).  Christoffel symbols, curvature and the ordered covariant
derivatives are series operations; one derivative costs one order of the series.  The frame at the point
comes from h = L D L^T (L rational); the square roots of |D| are taken modulo each prime, which is why a
prime is skipped when one of them is not a square there.  core.evaluate_with then values the tables at
several primes and reconstructs the fractions.
"""
import importlib.util
import itertools
from collections.abc import Mapping
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

from . import core

RANK = core.RANK


def exact_decimal(v):
    """A coordinate value for the exact mode: a decimal (a sympy Float or a Python float) is taken as the exact
    fraction it writes (0.97 -> 97/100; a float by its shortest repr), anything else is left as it is.  The one rule
    for run.py, engine.evaluate and alpha3 (30 Nov)."""
    if isinstance(v, float):
        return sp.Rational(repr(v))
    v = sp.sympify(v)
    return sp.Rational(str(v)) if isinstance(v, sp.Float) else v


def exact_point(point):
    """The point with its decimals taken as exact fractions (exact_decimal)."""
    return {s: exact_decimal(v) for s, v in point.items()}


class NotExact(ArithmeticError):
    """A value at the point is not a rational number: the exact mode cannot represent it."""


def frac(x):
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    x = sp.sympify(x)
    if not x.is_Rational:
        x = sp.nsimplify(sp.simplify(x))
        if not x.is_Rational:
            raise NotExact(f'{x} is not a rational number')
    return Fraction(int(x.p), int(x.q))


def residue(x, p):
    q = frac(x)
    if q.denominator % p == 0:
        raise ZeroDivisionError(f'the prime {p} divides the denominator of {q}')
    return q.numerator % p * pow(q.denominator, -1, p) % p


def sqrt_mod(a, p):
    """A square root of a modulo the odd prime p, or None."""
    a %= p
    if a == 0:
        return 0
    if pow(a, (p - 1) // 2, p) != 1:
        return None
    q, s = p - 1, 0
    while q % 2 == 0:
        q //= 2
        s += 1
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, t, r = s, pow(z, q, p), pow(a, q, p), pow(a, (q + 1) // 2, p)
    while t != 1:
        i, t2 = 0, t
        while t2 != 1:
            t2 = t2 * t2 % p
            i += 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, t, r = i, b * b % p, t * b * b % p, r * b % p
    return r


class Basis:
    """Monomials of total degree at most N in nvars variables, ordered by degree; products and derivatives."""

    def __init__(self, nvars, N):
        self.nvars, self.N = nvars, N

        def exponents(v, left):                                  # every way to give at most `left` to the variables from v on
            if v == nvars:
                yield ()
                return
            for e in range(left + 1):
                for rest in exponents(v + 1, left - e):
                    yield (e,) + rest

        mons = sorted(exponents(0, N), key=lambda m: (sum(m), m)) if nvars else [()]
        self.mons = mons
        self.index = {m: j for j, m in enumerate(mons)}
        M = self.M = len(mons)
        E = np.array(mons, dtype=np.int64).reshape(M, nvars)
        self.deg = E.sum(axis=1)
        self.count = [int((self.deg <= n).sum()) for n in range(N + 1)]
        weight = (N + 1) ** np.arange(nvars, dtype=np.int64)       # a monomial as one number; products add without carry
        code = E @ weight if nvars else np.zeros(M, dtype=np.int64)
        by_code = np.argsort(code)
        ranked = code[by_code]
        place = lambda c: by_code[np.searchsorted(ranked, c)]     # noqa: E731
        self.pair_k = [place(code[:self.count[N - self.deg[j]]] + code[j]) for j in range(M)]   # pair_k[j][i] = place of mons[i] * mons[j]
        I = np.concatenate([np.arange(len(k), dtype=np.int64) for k in self.pair_k])
        J = np.concatenate([np.full(len(k), j, dtype=np.int64) for j, k in enumerate(self.pair_k)])
        K = np.concatenate(self.pair_k)
        order = np.argsort(K, kind='stable')
        self.all_i, self.all_j = I[order], J[order]        # every pair, ordered by the place of the product
        self.kstart = np.searchsorted(K[order], np.arange(self.M + 1))
        self.dmap = []                                     # d/dx_v: out[dst] = factor * s[src]
        for v in range(nvars):
            src = np.flatnonzero(E[:, v] > 0)
            self.dmap.append((src, place(code[src] - weight[v]), E[src, v].copy()))


def smul(B, p, x, y, n):
    """The product of two series, valid to degree n."""
    M = B.count[n]
    out = np.zeros(B.M, dtype=np.int64)
    nx, ny = np.flatnonzero(x[:M]), np.flatnonzero(y[:M])
    if not len(nx) or not len(ny):
        return out
    if len(nx) < len(ny):
        x, y, ny = y, x, nx
    if len(ny) > 40:                                       # both dense: every pair at once
        top = B.kstart[M]
        out[:M] = np.add.reduceat(x[B.all_i[:top]] * y[B.all_j[:top]] % p, B.kstart[:M]) % p
        return out
    for j in ny:
        lim = B.count[n - B.deg[j]]
        k = B.pair_k[j][:lim]
        out[k] = (out[k] + x[:lim] * int(y[j])) % p
    return out


def bmul(B, p, X, g, n):
    """Rows of series times one series, valid to degree n: [rows, count[n]]."""
    M = B.count[n]
    out = np.zeros((X.shape[0], M), dtype=np.int64)
    nz = np.flatnonzero(g[:M])
    top = B.kstart[M]
    if len(nz) > 40 and X.shape[0] * top <= 30_000_000:    # a dense series: every pair at once
        return np.add.reduceat(X[:, B.all_i[:top]] * g[B.all_j[:top]] % p, B.kstart[:M], axis=1) % p
    for j in nz:
        lim = B.count[n - B.deg[j]]
        k = B.pair_k[j][:lim]
        out[:, k] = (out[:, k] + X[:, :lim] * int(g[j])) % p
    return out


def bder(B, p, X, v, n):
    """d/dx_v of rows of series valid to degree n: [rows, count[n - 1]]."""
    src, dst, fac = B.dmap[v]
    keep = src < B.count[n]
    out = np.zeros((X.shape[0], B.count[n - 1]), dtype=np.int64)
    out[:, dst[keep]] = X[:, src[keep]] * fac[keep] % p
    return out


class Expand:
    """sympy expressions -> series around the point, modulo p.  A value is (c, u): the exact constant and
    the series without its constant term."""

    def __init__(self, B, p, point, active):
        self.B, self.p, self.point, self.active = B, p, point, {s: v for v, s in enumerate(active)}
        self.zero = np.zeros(B.M, dtype=np.int64)
        self.cache = {}

    def const(self, c):
        return residue(c, self.p)

    def full(self, value):
        c, u = value
        out = u.copy()
        out[0] = self.const(c)
        return out

    def scale(self, u, c):
        return u * self.const(c) % self.p if u.any() else u

    def mul(self, a, b):
        (ca, ua), (cb, ub) = a, b
        if not ua.any():
            return ca * cb, self.scale(ub, ca)
        if not ub.any():
            return ca * cb, self.scale(ua, cb)
        u = smul(self.B, self.p, self.full(a), self.full(b), self.B.N)
        u[0] = 0
        return ca * cb, u

    def poly(self, coefficients, t):
        """sum_k coefficients[k] t^k for a series t without constant term (exact coefficients)."""
        acc = self.zero.copy()
        for c in reversed(coefficients):
            acc = smul(self.B, self.p, acc, t, self.B.N)
            acc[0] = (acc[0] + self.const(c)) % self.p
        return acc

    def power(self, base, q):
        c, u = base
        q = frac(q)
        if q.denominator == 1 and 0 <= q.numerator <= 4:
            out = (sp.Integer(1), self.zero.copy())
            for _ in range(q.numerator):
                out = self.mul(out, base)
            return out
        if q.denominator == 1 and q.numerator > 4:                 # any natural power (also of a series vanishing at the point)
            out, sq, n = (sp.Integer(1), self.zero.copy()), base, q.numerator
            while n:
                if n & 1:
                    out = self.mul(out, sq)
                n >>= 1
                if n:
                    sq = self.mul(sq, sq)
            return out
        f0 = sp.Pow(c, sp.Rational(q.numerator, q.denominator))
        if not u.any():
            return f0, self.zero.copy()
        t = self.scale(u, 1 / sp.sympify(c))
        binom, row = Fraction(1), []
        for k in range(self.B.N + 1):
            row.append(binom)
            binom = binom * (q - k) / (k + 1)
        series = self.poly(row, t)
        series[0] = 0
        return f0, self.scale(series, f0)

    def __call__(self, e):
        e = sp.sympify(e)
        if e not in self.cache:
            self.cache[e] = self.ev(e)
        return self.cache[e]

    def ev(self, e):
        B, p, N = self.B, self.p, self.B.N
        if e.is_Number or e.is_NumberSymbol:
            return e, self.zero.copy()
        if e.is_Symbol:
            if e not in self.point:
                raise ValueError(f'the symbol {e} is not a coordinate and has no value in `parameters`')
            u = self.zero.copy()
            if e in self.active and N >= 1:
                u[B.index[tuple(int(v == self.active[e]) for v in range(B.nvars))]] = 1
            return sp.sympify(self.point[e]), u
        if e.is_Add:
            c, u = sp.Integer(0), self.zero.copy()
            for arg in e.args:
                ca, ua = self(arg)
                c, u = c + ca, (u + ua) % p
            return c, u
        if e.is_Mul:
            out = (sp.Integer(1), self.zero.copy())
            for arg in e.args:
                out = self.mul(out, self(arg))
            return out
        if e.is_Pow:
            base, ex = e.args
            if ex.is_Rational:
                return self.power(self(base), ex)
            return self(sp.exp(ex * sp.log(base)))
        f = e.func
        if f is sp.log:                                                # log(x^q) = q log(x), log(x y) = log(x) + log(y)
            wider = sp.expand_log(e, force=True)
            if wider != e:
                return self(wider)
        if f in (sp.exp, sp.log, sp.sin, sp.cos):
            c, u = self(e.args[0])
            fact = [Fraction(1)]
            for k in range(1, N + 1):
                fact.append(fact[-1] * k)
            if f is sp.exp:
                f0 = sp.exp(c)
                series = self.poly([1 / x for x in fact], u)
                series[0] = 0
                return f0, self.scale(series, f0)
            if f is sp.log:
                t = self.scale(u, 1 / sp.sympify(c))
                series = self.poly([Fraction(0)] + [Fraction((-1) ** (k + 1), k) for k in range(1, N + 1)], t)
                return sp.log(c), series
            s0, c0 = sp.sin(c), sp.cos(c)
            S = self.poly([Fraction((-1) ** (k // 2)) / fact[k] if k % 2 else Fraction(0) for k in range(N + 1)], u)
            C = self.poly([Fraction((-1) ** (k // 2)) / fact[k] if k % 2 == 0 else Fraction(0) for k in range(N + 1)], u)
            a, b = (s0, c0) if f is sp.sin else (c0, -s0)                  # sin: s0 C + c0 S;  cos: c0 C - s0 S
            out = self.zero.copy()
            if a != 0:
                out = (out + C * self.const(a)) % p
            if b != 0:
                out = (out + S * self.const(b)) % p
            out[0] = 0
            return a, out
        if f is sp.tan:
            return self.mul(self(sp.sin(e.args[0])), self.power(self(sp.cos(e.args[0])), -1))
        other = e.rewrite(sp.exp)
        if other != e:
            return self(other)
        raise NotImplementedError(f'no power series rule for {f}')


def combine(keys, data, p):
    """Rows with equal keys added; rows that are zero dropped."""
    if not len(keys):
        return keys, data
    order = np.argsort(keys, kind='stable')
    keys, data = keys[order], data[order]
    starts = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    data = np.add.reduceat(data, starts, axis=0) % p
    keys = keys[starts]
    keep = data.any(axis=1)
    return keys[keep], data[keep]


def christoffel_rows(keys, rank, gamma, r=0):
    """What the connection terms of a covariant derivative read, for one derivative direction c after the
    other, in pieces (yields c, whether it is the first piece of c, and the lists or None): for every row of the result, the row of the tensor, the
    Christoffel series (a place in the returned list), the new key (derivative index first) and a sign.
    The last r indices are form slots kept sorted, one entry for every set of values: a connection term on
    one of them is put back in order, with the sign of that, and dropped if a value repeats."""
    base = rank - r
    groups = [groups_by_value((keys >> np.int64(4 * i)) & 15) for i in range(rank)]
    slot = [(keys >> np.int64(4 * (base + m))) & 15 for m in range(r)]
    low = np.int64((1 << (4 * base)) - 1)
    for c in range(10):                                          # one derivative direction at a time, in pieces of a few million rows
        src, gid, newk, sign, glist, rows_now, first = [], [], [], [], [], 0, True
        for d, a, g in gamma.get(c, ()):
            if rows_now > 3_000_000:
                yield c, first, (np.concatenate(src), np.concatenate(gid), np.concatenate(newk), np.concatenate(sign), glist)
                src, gid, newk, sign, glist, rows_now, first = [], [], [], [], [], 0, False
            rows_now = sum(len(x) for x in src)
            glist.append(g)
            for i in range(base):
                rows = groups[i][d]
                if len(rows):
                    src.append(rows)
                    gid.append(np.full(len(rows), len(glist) - 1, dtype=np.int64))
                    newk.append((((keys[rows] & ~np.int64(15 << (4 * i))) | np.int64(a << (4 * i))) << np.int64(4)) | c)
                    sign.append(np.ones(len(rows), dtype=np.int8))
            for q in range(r):
                rows = groups[base + q][d]
                if not len(rows):
                    continue
                others = [slot[m][rows] for m in range(r) if m != q]
                ok, j = np.ones(len(rows), dtype=bool), np.zeros(len(rows), dtype=np.int64)
                for o in others:
                    ok &= o != a
                    j += o < a
                if not ok.all():
                    rows, j, others = rows[ok], j[ok], [o[ok] for o in others]
                if not len(rows):
                    continue
                key = keys[rows] & low
                for m in range(r):                              # the new value a goes to place j among the others
                    below = others[m] if m < r - 1 else 0
                    above = others[m - 1] if m >= 1 else 0
                    key = key | (np.where(m < j, below, np.where(m == j, a, above)) << np.int64(4 * (base + m)))
                src.append(rows)
                gid.append(np.full(len(rows), len(glist) - 1, dtype=np.int64))
                newk.append((key << np.int64(4)) | c)
                sign.append(np.where((q - j) % 2 == 0, 1, -1).astype(np.int8))
        yield c, first, ((np.concatenate(src), np.concatenate(gid), np.concatenate(newk), np.concatenate(sign), glist) if src else None)


def group_trace_rows(keys, rank, r, s, hinv):
    """The trace of the first index with the form slot at place s, for a tensor whose last r indices are
    sorted form slots: [(series of hinv, rows, their new keys, sign)].  The new keys have rank - 2 indices,
    the last r - 1 of them sorted form slots."""
    base = rank - r
    j0 = s - base
    front = keys & 15
    slot = [(keys >> np.int64(4 * (base + m))) & 15 for m in range(r)]
    ordinary = (keys >> np.int64(4)) & np.int64((1 << (4 * (base - 1))) - 1)
    out = []
    for q in range(r):                                          # the slot value that is traced: the q-th in order
        rest, place = ordinary.copy(), base - 1
        for m in range(r):
            if m != q:
                rest |= slot[m] << np.int64(4 * place)
                place += 1
        pair = front * 16 + slot[q]
        order = np.argsort(pair.astype(np.uint8), kind='stable')        # below 256: a counting sort, the same order as before
        cut = np.searchsorted(pair[order], np.arange(257))
        sign = 1 if (q - j0) % 2 == 0 else -1
        for (a, b), series in hinv.items():
            rows = order[cut[16 * a + b]:cut[16 * a + b + 1]]
            if len(rows):
                out.append((series, rows, rest[rows], sign))
    return out


def expand_slots(keys, rank, r):
    """Every order of the last r indices of sorted form slots: [(keys, sign)], one pair for each order."""
    base = rank - r
    low = keys & np.int64((1 << (4 * base)) - 1)
    slot = [(keys >> np.int64(4 * (base + m))) & 15 for m in range(r)]
    out = []
    for perm in itertools.permutations(range(r)):
        k = low.copy()
        for m, source in enumerate(perm):
            k |= slot[source] << np.int64(4 * (base + m))
        out.append((k, -1 if sum(perm[x] > perm[y] for x in range(r) for y in range(x + 1, r)) & 1 else 1))
    return out


def covariant(B, p, keys, data, rank, n, gamma, active, r=0):
    """One covariant derivative of a tensor field with lower indices.  keys: the indices of a component, four
    bits each, the first index lowest; data [components, count[n]].  Result: rank + 1 (the derivative index
    first), valid to degree n - 1.  gamma[c] = [(d, a, series of Gamma^d_ca)].  r: the last r indices are
    form slots kept sorted (see christoffel_rows)."""
    M1 = B.count[n - 1]
    npairs = int(B.kstart[M1])
    minus = lambda block, s: np.where(s[:, None] > 0, (p - block) % p, block)      # noqa: E731  the term is -Gamma T
    out = []
    pieces = 0
    for c, first, found in christoffel_rows(keys, rank, gamma, r):
        pieces += not first
        part_keys, part_data = [], []
        if c in active and first:
            part_keys.append((keys << np.int64(4)) | c)
            part_data.append(bder(B, p, data, active[c], n))
        if found:
            src, gid, newk, sign, glist = found
            if npairs <= 256:                                   # short series: every product at once
                Gs = np.stack([g[:M1] for g in glist])
                I, J, ks = B.all_i[:npairs], B.all_j[:npairs], B.kstart[:M1]
                step = max(1, 4_000_000 // npairs)
                for lo in range(0, len(src), step):
                    block = np.add.reduceat(data[src[lo:lo + step]][:, I] * Gs[gid[lo:lo + step]][:, J] % p, ks, axis=1) % p
                    part_keys.append(newk[lo:lo + step])
                    part_data.append(minus(block, sign[lo:lo + step]))
            else:                                               # long series: one Christoffel symbol at a time
                order = np.argsort(gid, kind='stable')
                cut = np.searchsorted(gid[order], np.arange(len(glist) + 1))
                for gi, g in enumerate(glist):
                    sel = order[cut[gi]:cut[gi + 1]]
                    for lo in range(0, len(sel), 20000):
                        rows = sel[lo:lo + 20000]
                        part_keys.append(newk[rows])
                        part_data.append(minus(bmul(B, p, data[src[rows]], g, n - 1), sign[rows]))
        if part_keys:
            out.append(combine(np.concatenate(part_keys), np.concatenate(part_data), p))
    if not out:
        return np.zeros(0, dtype=np.int64), np.zeros((0, M1), dtype=np.int64)
    keys, data = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    return combine(keys, data, p) if pieces else (keys, data)       # pieces of one direction meet again here


def pack(indices):
    key = 0
    for i, a in enumerate(indices):
        key |= a << (4 * i)
    return key


class Background:
    @property
    def h(self):
        """h = exp(-2 phi/3) g, each component simplified when the dilaton is a short formula (see __init__)."""
        if self._h is None:
            self._h = self.h_plain.applyfunc(lambda e: sp.simplify(e) if e != 0 else sp.Integer(0))
        return self._h

    def __init__(self, coordinates, metric, dilaton=0, H=None, F2=None, F4=None, B=None, C1=None, C3=None, parameters=None, orientation=1, name=''):
        self.x = list(coordinates)
        if len(self.x) != 10:
            raise ValueError('ten coordinates are needed')
        self.name, self.orientation = name, int(orientation)
        par = dict(parameters or {})
        sub = lambda e: sp.sympify(e).subs(par)                         # noqa: E731
        place = {s: j for j, s in enumerate(self.x)}
        key = lambda k: tuple(place.get(a, a) for a in (k if isinstance(k, tuple) else (k,)))   # noqa: E731
        g = sp.Matrix(metric).applyfunc(sub)
        phi = sub(dilaton)
        self.phi, self.g = phi, g
        factor = sp.exp(-2 * phi / 3)
        # exp(-2 phi/3) should cancel against the metric's own powers (the exact mode needs rational numbers at
        # the point), so the product is simplified - when the dilaton is a short formula.  sympy takes minutes
        # on a long one (a polynomial in several coordinates), and the series do not need it.
        # Only the exact mode needs that: `h` is simplified when it is first asked for, `h_plain` never.
        self.h_plain = g.applyfunc(lambda e: factor * e if e != 0 else sp.Integer(0))
        self._h = None if phi.free_symbols and sp.count_ops(phi) <= 24 else self.h_plain
        self.rho = sp.exp(2 * phi / 3)
        forms = {}
        for label, rank, given, potential in (('H', 3, H, B), ('F2', 2, F2, C1), ('F4', 4, F4, C3)):
            if given is not None:
                forms[label] = self.antisymmetric({key(k): sub(v) for k, v in given.items()}, rank)
            elif potential is not None:
                forms[label] = self.exterior({key(k): sub(v) for k, v in potential.items()}, rank - 1)
            else:
                forms[label] = {}
        if F4 is None and C3 is not None and B is not None and forms['F2']:
            pot = self.antisymmetric({key(k): sub(v) for k, v in B.items()}, 2)
            f2 = forms['F2']
            for ix in itertools.combinations(range(10), 4):
                a, b, c, d = ix
                v = sum(s * pot.get(q[:2], 0) * f2.get(q[2:], 0) for q, s in (((a, b, c, d), 1), ((a, c, b, d), -1), ((a, d, b, c), 1),
                                                                             ((b, c, a, d), 1), ((b, d, a, c), -1), ((c, d, a, b), 1)))
                if v != 0:
                    for q in itertools.permutations(range(4)):
                        t = tuple(ix[j] for j in q)
                        forms['F4'][t] = forms['F4'].get(t, 0) + core_sign(q) * v
        self.forms = {k: {ix: v for ix, v in comp.items() if v != 0} for k, comp in forms.items()}

    @staticmethod
    def antisymmetric(components, rank):
        out = {}
        for ix, v in components.items():
            if len(ix) != rank or len(set(ix)) != rank:
                raise ValueError(f'component {ix} of a {rank}-form')
            for q in itertools.permutations(range(rank)):
                out[tuple(ix[j] for j in q)] = core_sign(q) * v
        return out

    def exterior(self, potential, rank):
        """d of a form given by its components (one per component up to antisymmetry)."""
        pot = self.antisymmetric(potential, rank) if rank > 1 else {ix: v for ix, v in potential.items()}
        out = {}
        for ix in itertools.combinations(range(10), rank + 1):
            v = sum((-1) ** j * sp.diff(pot.get(ix[:j] + ix[j + 1:], 0), self.x[ix[j]]) for j in range(rank + 1))
            if v != 0:
                for q in itertools.permutations(range(rank + 1)):
                    out[tuple(ix[j] for j in q)] = core_sign(q) * v
        return out


def core_sign(q):
    s = 1
    for a in range(len(q)):
        for b in range(a + 1, len(q)):
            if q[a] > q[b]:
                s = -s
    return s


FIELD_NAMES = {'H': 'H (the NS-NS three-form)', 'F2': 'F2 (the RR two-form)', 'F4': 'F4 (the RR four-form)',
               'B': 'B (the NS-NS potential, H = dB)', 'C1': 'C1 (the RR potential, F2 = dC1)', 'C3': 'C3 (the RR potential, F4 = dC3 + B ^ F2)'}


def load(path):
    """A background from a Python file that defines coordinates, metric, dilaton and forms (see the module text)."""
    spec = importlib.util.spec_from_file_location('c7_background_file', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    names = ('coordinates', 'metric', 'dilaton', 'H', 'F2', 'F4', 'B', 'C1', 'C3', 'parameters', 'orientation')
    for k in FIELD_NAMES:                                          # a field name used for something else (30 Nov: a harmonic function H)
        if hasattr(module, k) and not isinstance(getattr(module, k), Mapping):
            raise ValueError(f'{path}: the name {k} is read as the field {FIELD_NAMES[k]} and must be a dict of components '
                             f'{{(index, ...): expression}}, but it is a {type(getattr(module, k)).__name__} ({str(getattr(module, k))[:60]}). '
                             f'Rename that variable (for example {k}_ instead of {k}).')
    bg = Background(**{k: getattr(module, k) for k in names if hasattr(module, k)}, name=Path(path).stem)
    return bg, getattr(module, 'points', None)


def present_letters(bg):
    """The letters a background can have: R always, P with a dilaton that varies, the forms that are there."""
    return {'R'} | ({'P'} if bg.phi.free_symbols else set()) | {k for k, comp in bg.forms.items() if comp}


def groups_by_value(column):
    """For an array of index values 0..9: the rows with each value, [rows of 0, rows of 1, ...]."""
    order = np.argsort(column, kind='stable')
    cut = np.searchsorted(column[order], np.arange(11))
    return [order[cut[v]:cut[v + 1]] for v in range(10)]


def needed_orders(letters, tables):
    """The highest derivative order of every letter in the tables whose letters are all present."""
    out = {}
    for t in tables.values():
        if set(core.parse_sector(t['sector'])) <= letters:
            for x in t['terms']:
                for letter, ds, _ in x['m']:
                    out[letter] = max(out.get(letter, 0), len(ds))
    return out


class Point:
    """The letters of a background at one point: the series work for one prime at a time (`atoms`)."""

    def __init__(self, bg, point, tables, max_derivatives=None, log=None, exact=True, orders=None):
        self.bg, self.log = bg, log or (lambda *a: None)
        self.point = {s: sp.sympify(point[s]) if s in point else sp.Integer(0) for s in bg.x}
        metric = bg.h if exact else bg.h_plain                       # the floating-point mode does not need it simplified
        used = set().union(*(e.free_symbols for e in list(metric) + [bg.phi] + [v for comp in bg.forms.values() for v in comp.values()]))
        extra = used - set(bg.x)
        if extra:
            raise ValueError(f'symbols without a value: {sorted(map(str, extra))} (give them in `parameters`)')
        self.active = [s for s in bg.x if s in used]
        self.place = {bg.x.index(s): v for v, s in enumerate(self.active)}       # coordinate -> series variable
        letters = present_letters(bg)
        self.present = letters
        self.orders = dict(orders) if orders is not None else needed_orders(letters, tables)
        if max_derivatives is not None:
            self.orders = {k: min(v, max_derivatives + (1 if k == 'P' else 0)) for k, v in self.orders.items()}
        self.N = max([self.orders.get('R', 0) + 2, self.orders.get('P', 1)] + [self.orders.get(k, 0) for k in ('H', 'F2', 'F4')])
        self.basis = Basis(len(self.active), self.N)
        self.cache, self.root_cache = {}, {}
        if exact:
            self.exact_frame()

    def exact_frame(self):
        """The frame at the point over the rationals: h = L D L^T, signs, rho, the measure."""
        bg = self.bg
        h0 = sp.Matrix(bg.h).subs(self.point)
        self.h0 = [[frac(sp.simplify(h0[a, b])) for b in range(10)] for a in range(10)]
        self.L, self.D = ldl(self.h0)
        signs = [d > 0 for d in self.D]
        if not (all(signs) or (not signs[0] and all(signs[1:]))):
            raise ValueError(f'the metric at the point has the signs {["+" if s else "-" for s in signs]}: put the time coordinate first')
        self.lorentzian = not signs[0]
        self.rho0 = sp.simplify(bg.rho.subs(self.point))
        self.measure0 = sp.simplify(sp.sqrt(sp.Abs(sp.Matrix(bg.g).subs(self.point).det())) * sp.exp(-14 * bg.phi.subs(self.point) / 3))   # sqrt|h| rho^-2
        self.det = sp.Integer(1)
        for dvalue in self.D:
            self.det *= sp.Rational(abs(dvalue).numerator, abs(dvalue).denominator)       # |det h| at the point

    # -- everything below is modulo one prime
    def geometry(self, p):
        """The series modulo p: (fields, gamma, hinv, start time).  fields[letter] = ({indices: series}, degree
        to which they are valid, derivative indices already there); gamma[c] = [(d, a, Gamma^d_ca)];
        hinv[a, b] the inverse of h."""
        B, bg, N = self.basis, self.bg, self.N
        ex = Expand(B, p, self.point, self.active)
        began = time.process_time()
        h = {(a, b): ex.full(ex(bg.h[a, b])) for a in range(10) for b in range(10) if bg.h[a, b] != 0}
        # inverse metric: X = X0 - X0 (h - h0) X, N times
        inv0 = inverse([[residue(v, p) for v in row] for row in self.h0], p)
        delta = {k: np.concatenate(([0], v[1:])) for k, v in h.items() if v[1:].any()}
        X = {(a, b): constant(B, inv0[a][b]) for a in range(10) for b in range(10) if inv0[a][b]}
        for _ in range(N if delta else 0):
            Y = matmul(B, p, delta, X, N)
            Z = matmul(B, p, {k: v for k, v in ((k, constant(B, inv0[k[0]][k[1]])) for k in itertools.product(range(10), repeat=2)) if v.any()}, Y, N)
            X = {k: constant(B, inv0[k[0]][k[1]]) for k in itertools.product(range(10), repeat=2) if inv0[k[0]][k[1]]}
            for k, v in Z.items():
                X[k] = (X.get(k, 0) - v) % p
        hinv = {k: v for k, v in X.items() if v.any()}
        # Christoffel symbols, valid to degree N - 1
        def d(series, c, n):
            if c not in self.place or n < 1:
                return None
            out = np.zeros(B.M, dtype=np.int64)
            out[:B.count[n - 1]] = bder(B, p, series[None, :], self.place[c], n)[0]
            return out if out.any() else None
        half = pow(2, -1, p)
        lower = {}
        for k in range(10):
            for a in range(10):
                for b in range(a, 10):
                    acc = np.zeros(B.M, dtype=np.int64)
                    for sign, comp, c in ((1, (k, b), a), (1, (k, a), b), (-1, (a, b), k)):
                        if comp in h:
                            t = d(h[comp], c, N)
                            if t is not None:
                                acc = (acc + sign * t) % p
                    if acc.any():
                        lower[k, a, b] = lower[k, b, a] = acc * half % p
        gam = {}
        for (m, k), g in hinv.items():
            for (k2, a, b), s in lower.items():
                if k2 == k:
                    gam[m, a, b] = (gam.get((m, a, b), 0) + smul(B, p, g, s, N - 1)) % p
        gam = {k: v for k, v in gam.items() if v.any()}
        gamma = {}
        for (m, a, b), s in gam.items():
            gamma.setdefault(a, []).append((m, b, s))                  # gamma[c] = [(d, a, Gamma^d_ca)]
        out = {}
        self.log(f'  prime {p}: series of {B.M} monomials ({len(self.active)} variables, degree {N}), {len(gam)} Christoffel symbols, {time.process_time() - began:.1f} s')
        # curvature: R^e_bcd = d_c G^e_db - d_d G^e_cb + G^e_cf G^f_db - G^e_df G^f_cb, valid to degree N - 2
        fields = {}
        if N >= 2 and gam:
            up = {}
            n = N - 2
            for (e, dd, b), s in gam.items():
                for c in range(10):
                    t = d(s, c, N - 1)
                    if t is not None:
                        up[e, b, c, dd] = (up.get((e, b, c, dd), 0) + t) % p
                        up[e, b, dd, c] = (up.get((e, b, dd, c), 0) - t) % p
            for (e, c, f), s1 in gam.items():
                for (f2, dd, b), s2 in gam.items():
                    if f2 == f:
                        t = smul(B, p, s1, s2, n)
                        up[e, b, c, dd] = (up.get((e, b, c, dd), 0) + t) % p
                        up[e, b, dd, c] = (up.get((e, b, dd, c), 0) - t) % p
            low = {}
            for (a, e), g in h.items():
                for (e2, b, c, dd), s in up.items():
                    if e2 == e and s[:B.count[n]].any():
                        low[a, b, c, dd] = (low.get((a, b, c, dd), 0) + smul(B, p, g, s, n)) % p
            fields['R'] = ({k: v for k, v in low.items() if v[:B.count[n]].any()}, n, 0)
        if 'P' in self.orders:
            c, u = ex(bg.phi)
            grad = {(a,): d(u, a, N) for a in range(10)}
            fields['P'] = ({k: v for k, v in grad.items() if v is not None}, N - 1, 1)
        for label in ('H', 'F2', 'F4'):
            if bg.forms[label]:
                fields[label] = ({ix: ex.full(ex(v)) for ix, v in bg.forms[label].items()}, N, 0)
        return fields, gamma, hinv, began

    def letters(self, p):
        """{atom: (keys, values)}: components at the point in the frame of h = L D L^T (not yet normalised)."""
        if p in self.cache:
            return self.cache[p]
        B = self.basis
        fields, gamma, hinv, began = self.geometry(p)
        out = {}
        for label, (comp, n, k) in fields.items():
            top = self.orders.get(label, 0)
            n = min(n, top - k)                                         # the order this letter needs
            if n < 0 or not comp:
                continue
            keys = np.array([pack(ix) for ix in comp], dtype=np.int64)
            data = np.stack([v[:B.count[n]] for v in comp.values()])
            keys, data = combine(keys, data, p)
            rank = RANK[label] + k
            while len(keys):
                out[f'{label}.{k}'] = (keys, data[:, 0].copy(), rank)
                if k >= top or n == 0:
                    break
                keys, data = covariant(B, p, keys, data, rank, n, gamma, self.place)
                rank, n, k = rank + 1, n - 1, k + 1
            self.log(f'  prime {p}: {label} to {k} derivatives, {time.process_time() - began:.1f} s')
        out = {a: v for a, v in out.items() if v[1].any()}
        self.cache = {p: out}                                           # one prime at a time: an atom can be hundreds of MB
        return out

    def roots(self, p):
        """Square roots of |D| modulo p: the positive rational one where there is one, else either of the two."""
        if p not in self.root_cache:
            out = []
            for dvalue in self.D:
                exact = sp.sqrt(sp.Rational(abs(dvalue).numerator, abs(dvalue).denominator))
                s = residue(exact, p) if exact.is_Rational else sqrt_mod(residue(abs(dvalue), p), p)
                if s is None:
                    raise ZeroDivisionError(f'|D| = {abs(dvalue)} of the frame is not a square modulo {p}')
                out.append(s)
            self.root_cache[p] = out
        return self.root_cache[p]

    def eps_factor(self, p):
        """The product of the chosen roots, times the orientation: an epsilon term times this is
        sqrt|det h| times its value, whatever the signs of the roots."""
        out = self.bg.orientation % p
        for s in self.roots(p):
            out = out * s % p
        return out

    def atoms(self, p, root):
        """The Euclidean frame of the tables: C7.A.sparse.Sparse atoms modulo p with i -> root."""
        from C7.A.sparse import Sparse
        scale = [pow(s, -1, p) for s in self.roots(p)]
        wick = (p - root) % p
        out = {}
        table = np.array(scale, dtype=np.int64)
        powers = np.array([pow(wick, k, p) for k in range(4)], dtype=np.int64)
        for atom, (keys, values, rank) in self.letters(p).items():
            keys, values = self.frame(keys, values, rank, p, table, powers)
            if len(keys):
                out[atom] = Sparse(1, rank, np.zeros(len(keys), dtype=np.int64), keys.astype(np.uint64), values)
        return out

    def frame(self, keys, values, rank, p, table, powers):
        """Coordinate components with lower indices -> the Euclidean frame of the tables (zeros dropped).
        table: the inverse roots of |D|; powers: (-i)^k for k = 0..3."""
        if rank == 0:
            keep = values % p != 0
            return keys[keep], values[keep] % p
        keys, values = to_frame(keys, values, rank, self.L, p)
        values = values.copy()
        n0 = np.zeros(len(keys), dtype=np.int8)
        for i in range(rank):                                         # one index at a time: an atom can have 10^7 components
            column = ((keys >> np.int64(4 * i)) & 15).astype(np.int8)
            values *= table[column]
            values %= p
            if self.lorentzian:
                n0 += column == 0
        if self.lorentzian:
            values *= powers[n0 % 4]
            values %= p
        keep = values != 0
        return keys[keep], values[keep]


def constant(B, c):
    out = np.zeros(B.M, dtype=np.int64)
    out[0] = c
    return out


def matmul(B, p, X, Y, n):
    """Product of two 10 x 10 matrices of series given as {(a, b): series}."""
    out = {}
    for (a, k), x in X.items():
        for (k2, b), y in Y.items():
            if k2 == k:
                out[a, b] = (out.get((a, b), 0) + smul(B, p, x, y, n)) % p
    return {k: v for k, v in out.items() if v.any()}


def inverse(m, p):
    """Inverse of a 10 x 10 matrix modulo p (Gauss-Jordan)."""
    n = len(m)
    a = [list(row) + [int(i == j) for j in range(n)] for i, row in enumerate(m)]
    for c in range(n):
        piv = next(r for r in range(c, n) if a[r][c] % p)
        a[c], a[piv] = a[piv], a[c]
        inv = pow(a[c][c], -1, p)
        a[c] = [v * inv % p for v in a[c]]
        for r in range(n):
            if r != c and a[r][c]:
                f = a[r][c]
                a[r] = [(v - f * w) % p for v, w in zip(a[r], a[c])]
    return [row[n:] for row in a]


def ldl(h):
    """h = L D L^T with L unit lower triangular, over the rationals."""
    n = len(h)
    L = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    D = [Fraction(0)] * n
    for j in range(n):
        D[j] = h[j][j] - sum(L[j][k] ** 2 * D[k] for k in range(j))
        if D[j] == 0:
            raise ValueError('the metric at the point has a vanishing pivot: change the order of the coordinates')
        for i in range(j + 1, n):
            L[i][j] = (h[i][j] - sum(L[i][k] * L[j][k] * D[k] for k in range(j))) / D[j]
    return L, D


def to_frame(keys, values, rank, L, p):
    """Components T_mu... -> T_a... = E^mu_a ... T_mu..., E = (L^T)^-1, so that E^T h E = D."""
    n = len(L)
    if not len(keys) or all(L[i][j] == 0 for i in range(n) for j in range(i)):      # an empty leaf: nothing to turn
        return keys, values
    # E = L^-T: solve L^T E = 1 over the rationals
    E = [[Fraction(int(i == j)) for j in range(n)] for i in range(n)]
    for col in range(n):
        for i in range(n - 1, -1, -1):
            E[i][col] = Fraction(int(i == col)) - sum(L[k][i] * E[k][col] for k in range(i + 1, n))
    data = values.reshape(-1, 1)
    for i in range(rank):
        index = (keys >> np.int64(4 * i)) & 15
        new_keys, new_data = [], []
        for mu in range(n):
            rows = np.flatnonzero(index == mu)
            if not len(rows):
                continue
            for a in range(n):
                if E[mu][a]:
                    new_keys.append((keys[rows] & ~np.int64(15 << (4 * i))) | np.int64(a << (4 * i)))
                    new_data.append(data[rows] * residue(E[mu][a], p) % p)
        if not new_keys:                                         # nothing left (every entry was zero)
            return keys[:0], values[:0]
        keys, data = combine(np.concatenate(new_keys), np.concatenate(new_data), p)
        if not len(keys):                                           # everything cancelled
            break
    return keys, data[:, 0]


def evaluate(bg, point, tables, primes=None, max_derivatives=None, log=None, program=None):
    """The J8 density of the background at the point.

    Returns core's report (its `values` are the tables on the letters of the h-frame, the odd ones times
    sqrt|det h|) plus: `sectors` {table: exact value, with its power of rho and without that square root},
    `J8` their sum, `even`, `odd`, `fields` {field count: value}, `rho`, `measure` (sqrt|h| rho^-2 at the
    point; J8 * measure is the integrand of the action), `orders`, `variables`, `series_degree`, `monomials`."""
    began = time.process_time()
    P = Point(bg, point, tables, max_derivatives, log)
    primes = list(primes or usable_primes(P))
    first = P.letters(primes[0])
    report = core.evaluate_with(P.atoms, set(first), tables, primes, log=log, eps_factor=P.eps_factor, program=program)
    return finish(report, P, tables, began)


def finish(report, P, tables, began):
    """core's report with the powers of rho, the square root of the odd tables, and the sums."""
    sectors, fields, parity = {}, {}, {'even': sp.Integer(0), 'odd': sp.Integer(0)}
    for name, (a, b) in report['values'].items():
        counts = core.parse_sector(tables[name]['sector'])
        value = (sp.Rational(a.numerator, a.denominator) + sp.I * sp.Rational(b.numerator, b.denominator)) * P.rho0 ** (counts.get('F2', 0) - counts.get('H', 0))
        kind = name.rsplit('.', 1)[1]
        if kind == 'odd':
            value = value / sp.sqrt(P.det)
        sectors[name] = value
        n = sum(counts.values())
        fields[n] = fields.get(n, 0) + value
        parity[kind] += value
    tidy = lambda v: sp.radsimp(sp.together(v)) if not sp.sympify(v).is_Rational else sp.sympify(v)   # noqa: E731
    report.update(sectors=sectors, J8=tidy(sum(sectors.values(), sp.Integer(0))), even=tidy(parity['even']), odd=tidy(parity['odd']),
                  fields={n: tidy(v) for n, v in sorted(fields.items())}, rho=P.rho0, measure=P.measure0, orders=P.orders,
                  variables=[str(x) for x in P.active], series_degree=P.N, monomials=P.basis.M, total_cpu_s=round(time.process_time() - began, 2))
    return report


def usable_primes(P, want=12):
    """Primes 1 mod 4 below 2^31, from the largest down, at which the frame's square roots exist."""
    return list(itertools.islice(prime_stream(P), want))


def prime_stream(P, limit=None):
    """usable_primes(P, limit) one at a time, made only when they are asked for (limit None: no end), so that
    the exact mode can be given many primes and use only those it needs."""
    p, made = 2 ** 31 - 1, 0
    need = sorted({abs(d) for d in P.D})
    while limit is None or made < limit:
        p -= 2
        if p % 4 != 1 or not is_prime(p):
            continue
        try:
            if all(sqrt_mod(residue(d, p), p) is not None for d in need):
                made += 1
                yield p
        except ZeroDivisionError:
            continue


def is_prime(n):
    if n < 2:
        return False
    for q in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n % q == 0:
            return n == q
    r, s = n - 1, 0
    while r % 2 == 0:
        r //= 2
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, r, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True
