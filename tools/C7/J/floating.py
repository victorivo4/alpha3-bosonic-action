"""The J8 density in floating point: any point, one pass.

The exact engine (engine.py) works modulo primes and needs a point where every Taylor coefficient is a
rational number.  Here the same steps run once in complex doubles: truncated power series of the fields in the
coordinates they depend on, the leaves of the contraction program with their traces taken first, the program.

    program = C7.J.program.compile_tables(tables)          # once (or Program.load)
    report = evaluate(bg, point, tables, program)

A sum whose terms cancel to rounding noise is taken to be zero (below 1e-12 of the size of its terms): this is
what keeps the tensors of a symmetric background as sparse as in exact arithmetic.  The test is made for every
Taylor coefficient on its own, against the size of the terms of that coefficient (`size` arrays have the shape
of the series they go with; a coefficient of a product of series counts every product of coefficients that
makes it, so that what cancels inside a product is seen as noise too): the orders of a series can differ by
many powers of ten (a coordinate far from the local scale: 1/z^4 at z = 1/100 has coefficients 10^8, 10^10 / 4,
..., 10^24 / 165), and a test against one size per row would drop genuine low orders (30 Nov: the F4 leaves of
AdS4 x CP3 at z = 1/100).  The tests are then the same in any units of the coordinates.  The result carries the usual rounding error of sums of large
terms; `report['size']` is the sum of the absolute values of the terms, so J8 is good to about 1e-15 * size,
and the leaves add their own error (see `evaluate`).
"""
import cmath
import concurrent.futures
import threading
import time

import numpy as np
import sympy as sp

from . import background as G
from . import core, engine, letters
from . import program as runner

RANK = G.RANK
TOL = 1e-12
TOL_CHECK = 1e-14                                                 # the check pass keeps what cancelled to between TOL and this: it sees the zero tests too
ROUNDING = 1e-15                                                  # error of a floating-point result: about ROUNDING x (sum of |terms|)
MIN_DIGITS = 6                                                    # fewer reliable digits than this: a warning (run.py switches to exact)
DENSE_PAIRS = 2000                                                # geometry with whole arrays up to this many series pairs (above, entry by entry is faster)
CHECK_FACTOR = 10                                                 # error of the letters: CHECK_FACTOR x |J8 of the check pass - J8|
CHECK_SCALES = np.array([1 + (5 ** 0.5 - 1) * (k + 1) / 11 for k in range(10)])   # units of the coordinates in the check pass


# The check pass of the precision guard (evaluate, check=True; Point.check).  In it the series are made in other
# units of the coordinates (x / CHECK_SCALES: J8 is a scalar, so its value is the same; every rounding is
# different) and the zero tests are TOL_CHECK instead of TOL.  The J8 of that pass differs from the first by about
# the error that the letters carry into J8: genuine coefficients that cancel so much that the 1e-12 zero tests take
# them for zero (most of what is lost near a horizon), and rounding where large terms cancel inside a letter.  The
# size of the contraction terms sees neither.  The pass is a property of the Point (its `check` and `tol`), so
# evaluations in threads of one process do not affect each other; the module functions take `tol` as an argument.


def fmul(B, x, y, n):
    """Product of two series to degree n: count[n] coefficients (the factors may be longer)."""
    M = B.count[n]
    kernel = getattr(B, 'kernel', None)
    if kernel is not None and M >= 256:                          # long series: the compiled product
        return kernel.mul(x, y, n)
    out = np.zeros(M, dtype=np.result_type(x, y))
    nx, ny = np.flatnonzero(x[:M]), np.flatnonzero(y[:M])
    if not len(nx) or not len(ny):
        return out
    if len(nx) < len(ny):
        x, y, ny = y, x, nx
    if len(ny) > 40:
        top = B.kstart[M]
        return np.add.reduceat(x[B.all_i[:top]] * y[B.all_j[:top]], B.kstart[:M])
    for j in ny:
        lim = B.count[n - B.deg[j]]
        k = B.pair_k[j][:lim]
        out[k] += x[:lim] * y[j]
    return out


def fmul_sized(B, x, y, n):
    """fmul and the size of the terms of every coefficient of the product (the sum of |x_i| |y_j| over the
    products that make it: a coefficient that cancels inside the product is then seen as rounding noise)."""
    kernel = getattr(B, 'kernel', None)
    if kernel is not None and B.count[n] >= 256:
        return kernel.mul(x, y, n, sized=True)
    return fmul(B, x, y, n), fmul(B, np.abs(x), np.abs(y), n)


def fbmul(B, X, g, n):
    """Rows of series times one series, valid to degree n: [rows, count[n]]."""
    M = B.count[n]
    nz = np.flatnonzero(g[:M])
    top = B.kstart[M]
    if len(nz) > 40 and X.shape[0] * top <= 30_000_000:
        return np.add.reduceat(X[:, B.all_i[:top]] * g[B.all_j[:top]], B.kstart[:M], axis=1)
    out = np.zeros((X.shape[0], M), dtype=np.result_type(X, g))
    for j in nz:
        lim = B.count[n - B.deg[j]]
        k = B.pair_k[j][:lim]
        out[:, k] += X[:, :lim] * g[j]
    return out


def fbder(B, X, v, n):
    """d/dx_v of rows of series valid to degree n: [rows, count[n - 1]]."""
    src, dst, fac = B.dmap[v]
    keep = src < B.count[n]
    out = np.zeros((X.shape[0], B.count[n - 1]), dtype=X.dtype)
    out[:, dst[keep]] = X[:, src[keep]] * fac[keep]
    return out


def flush(data, size, tol=TOL):
    """The coefficients that cancelled (at most tol times the size of their terms) set to zero, in place; the
    rows with a coefficient left."""
    if not data.shape[1]:
        return np.zeros(len(data), bool)
    small = np.abs(data) <= tol * size
    data[small] = 0
    return ~small.all(axis=1)


def fcombine(keys, data, size, tol=TOL):
    """Rows with equal keys added; a coefficient below TOL times the size of its terms is zero, and a row with
    no coefficient left is dropped.  `size` [rows, coefficients]: the size of what was added to make every
    coefficient.  Returns keys, data, size."""
    if not len(keys):
        return keys, data, size
    order = np.argsort(keys)                                     # equal keys in any order: they are added
    keys, data, size = keys[order], data[order], size[order]
    starts = np.flatnonzero(np.concatenate(([True], keys[1:] != keys[:-1])))
    if len(starts) < len(keys):
        data = np.add.reduceat(data, starts, axis=0)
        size = np.add.reduceat(size, starts, axis=0)
        keys = keys[starts]
    else:
        data = data.copy()
    keep = flush(data, size, tol)
    return keys[keep], data[keep], size[keep]


def rows_size(block):
    """The size of the terms of a block of series: their absolute values, coefficient by coefficient."""
    return np.abs(block)


def fcovariant(B, keys, data, size, rank, n, gamma, active, r=0, tol=TOL):
    """One covariant derivative (the new index first), valid to degree n - 1; as background.covariant."""
    M1 = B.count[n - 1]
    npairs = int(B.kstart[M1])
    out = []
    pieces = 0
    for c, first, found in G.christoffel_rows(keys, rank, gamma, r):
        pieces += not first
        part_keys, part_data = [], []
        if c in active and first:
            part_keys.append((keys << np.int64(4)) | c)
            part_data.append(fbder(B, data, active[c], n))
        if found:
            src, gid, newk, sign, glist = found
            if npairs <= 256:                                   # short series: every product at once
                Gs = np.stack([g[:M1] for g in glist])
                I, J, ks = B.all_i[:npairs], B.all_j[:npairs], B.kstart[:M1]
                step = max(1, 4_000_000 // npairs)
                for lo in range(0, len(src), step):
                    part_keys.append(newk[lo:lo + step])
                    part_data.append(np.add.reduceat(data[src[lo:lo + step]][:, I] * Gs[gid[lo:lo + step]][:, J], ks, axis=1) * -sign[lo:lo + step, None])
            else:                                               # long series: one Christoffel symbol at a time
                order = np.argsort(gid, kind='stable')
                cut = np.searchsorted(gid[order], np.arange(len(glist) + 1))
                for gi, g in enumerate(glist):
                    sel = order[cut[gi]:cut[gi + 1]]
                    for lo in range(0, len(sel), 20000):
                        rows = sel[lo:lo + 20000]
                        part_keys.append(newk[rows])
                        part_data.append(fbmul(B, data[src[rows]], g, n - 1) * -sign[rows, None])
        if part_keys:
            block = np.concatenate(part_data)
            out.append(fcombine(np.concatenate(part_keys), block, rows_size(block), tol))
    if not out:
        return np.zeros(0, dtype=np.int64), np.zeros((0, M1), dtype=data.dtype), np.zeros((0, M1))
    keys, data, size = (np.concatenate([o[j] for o in out]) for j in range(3))
    return fcombine(keys, data, size, tol) if pieces else (keys, data, size)   # pieces of one direction meet again here


def ftrace(B, keys, data, i, j, n, hinv, tol=TOL):
    """Sum over a, b of hinv[a, b] T[.. a at place i .. b at place j ..], i < j; valid to degree n."""
    data = data[:, :B.count[n]]
    if not len(keys):
        return keys, data, np.zeros(data.shape)
    ia, ib = (keys >> np.int64(4 * i)) & 15, (keys >> np.int64(4 * j)) & 15
    low = keys & np.int64((1 << (4 * i)) - 1)
    mid = (keys >> np.int64(4 * (i + 1))) & np.int64((1 << (4 * (j - i - 1))) - 1)
    high = keys >> np.int64(4 * (j + 1))
    rest = low | (mid << np.int64(4 * i)) | (high << np.int64(4 * (j - 1)))
    out_keys, out_data, out_size = [], [], []
    for (a, b), g in hinv.items():
        rows = np.flatnonzero((ia == a) & (ib == b))
        for lo in range(0, len(rows), 20000):
            sel = rows[lo:lo + 20000]
            out_keys.append(rest[sel])
            out_data.append(fbmul(B, data[sel], g, n))
            out_size.append(fbmul(B, np.abs(data[sel]), np.abs(g), n))
    if not out_keys:
        return np.zeros(0, dtype=np.int64), np.zeros((0, B.count[n]), dtype=data.dtype), np.zeros((0, B.count[n]))
    return fcombine(np.concatenate(out_keys), np.concatenate(out_data), np.concatenate(out_size), tol)


def ftrace_slot(B, keys, data, rank, r, s, n, hinv, tol=TOL):
    """The trace of the first index with the form slot at place s (the last r indices are sorted form slots)."""
    data = data[:, :B.count[n]]
    out_keys, out_data, out_size = [], [], []
    for series, rows, new, sign in G.group_trace_rows(keys, rank, r, s, hinv):
        for lo in range(0, len(rows), 20000):
            out_keys.append(new[lo:lo + 20000])
            out_data.append(sign * fbmul(B, data[rows[lo:lo + 20000]], series, n))
            out_size.append(fbmul(B, np.abs(data[rows[lo:lo + 20000]]), np.abs(series), n))
    if not out_keys:
        return np.zeros(0, dtype=np.int64), np.zeros((0, B.count[n]), dtype=data.dtype), np.zeros((0, B.count[n]))
    return fcombine(np.concatenate(out_keys), np.concatenate(out_data), np.concatenate(out_size), tol)



def smul(B, spec, X, Y, n):
    """A contraction of two arrays of series (the series on the last axis), valid to degree n: `spec` is the
    einsum of the index part with the series axis p last everywhere, e.g. 'mkp,kabp->mabp'."""
    M = B.count[n]
    top = B.kstart[M]
    Z = np.einsum(spec, X[..., B.all_i[:top]], Y[..., B.all_j[:top]], optimize=True)
    return np.add.reduceat(Z, B.kstart[:M], axis=-1)


def sder(B, X, place, c, n):
    """d/dx_c of an array of series valid to degree n (zero if the fields do not depend on x_c)."""
    if c not in place or n < 1:
        return np.zeros(X.shape[:-1] + (B.count[n - 1],), dtype=X.dtype)
    shape = X.shape[:-1]
    return fbder(B, X.reshape(-1, X.shape[-1]), place[c], n).reshape(shape + (B.count[n - 1],))


def kept(V, size, tol=TOL):
    """{index tuple: series} of the entries of V that did not cancel: the coefficients at most TOL times the
    size of their terms (`size`, the shape of V) set to zero, the entries with none left dropped."""
    small = np.abs(V) <= tol * size
    good = ~small.all(axis=-1)
    V = np.where(small, 0, V)
    return {tuple(int(x) for x in ix): V[tuple(ix)].copy() for ix in np.argwhere(good)}


class Sum(dict):
    """Series added under a key, with the size of what was added (coefficient by coefficient); `done()` sets
    the coefficients that cancelled (at most `tol` times their size) to zero and drops the sums with none left."""

    def __init__(self, tol=TOL):
        super().__init__()
        self.tol = tol

    def add(self, key, t, size=None):
        """t added under key; `size`: the size of its terms (default |t|)."""
        size = np.abs(t) if size is None else size
        if not size.any():
            return
        if key in self:
            entry = self[key]
            entry[0] = entry[0] + t
            entry[1] = entry[1] + size
        else:
            self[key] = [t.copy(), size]

    def done(self):
        out = {}
        for k, (s, size) in self.items():
            small = np.abs(s) <= self.tol * size
            if not small.all():
                s[small] = 0
                out[k] = s
        return out


class FExpand:
    """sympy expressions -> power series around the point in complex doubles (constant term first)."""

    def __init__(self, B, at, active, scale=None):
        """scale {symbol: l}: the series variable of that coordinate is (x - x0) / l."""
        self.B, self.at, self.active = B, at, {s: v for v, s in enumerate(active)}
        self.scale = scale or {}
        self.cache = {}

    def const(self, c):
        out = np.zeros(self.B.M, dtype=np.complex128)
        out[0] = c
        return out

    def __call__(self, e):
        e = sp.sympify(e)
        if e in self.cache:
            return self.cache[e]
        out = self.ev(e)
        if not (e.is_Add or e.is_Mul):                           # sums and products (the terms of polynomials) are many: not kept
            self.cache[e] = out
        return out

    def poly(self, coefficients, t):
        """sum_k coefficients[k] t^k for a series t without constant term."""
        acc = self.const(0)
        for c in reversed(coefficients):
            acc = fmul(self.B, acc, t, self.B.N)
            acc[0] += c
        return acc

    def split(self, s):
        t = s.copy()
        t[0] = 0
        return s[0], t

    def power(self, s, q):
        if q == int(q) and q >= 0 and (q <= 4 or s[0] == 0):            # a natural power: products (also of a series that vanishes at the point)
            out, base, k = self.const(1), s, int(q)
            while k:
                if k & 1:
                    out = fmul(self.B, out, base, self.B.N)
                k >>= 1
                if k:
                    base = fmul(self.B, base, base, self.B.N)
            return out
        c, t = self.split(s)
        if c == 0:
            raise ZeroDivisionError('a power of a function that vanishes at the point')
        if not t.any():
            return self.const(c ** q)
        binom, row = 1.0 + 0j, []
        for k in range(self.B.N + 1):
            row.append(binom)
            binom = binom * (q - k) / (k + 1)
        return self.poly(row, t / c) * c ** q

    def ev(self, e):
        B, N = self.B, self.B.N
        if e.is_Symbol:
            if e not in self.at:
                raise ValueError(f'the symbol {e} is not a coordinate and has no value in `parameters`')
            out = self.const(self.at[e])
            if e in self.active and N >= 1:
                out[B.index[tuple(int(v == self.active[e]) for v in range(B.nvars))]] = self.scale.get(e, 1)
            return out
        if e.is_number:
            return self.const(complex(sp.N(e, 30)))
        if e.is_Add:
            out = self.const(0)
            for arg in e.args:
                out = out + self(arg)
            return out
        if e.is_Mul:
            c, rest = e.as_coeff_Mul()                           # the number apart: one product fewer
            factors = rest.args if rest.is_Mul else (rest,)
            out = self(factors[0])
            for arg in factors[1:]:
                out = fmul(B, out, self(arg), N)
            return out * complex(c) if c != 1 else out
        if e.is_Pow:
            base, ex = e.args
            if ex.is_number:
                q = complex(sp.N(ex, 30))
                return self.power(self(base), q.real if q.imag == 0 else q)
            return self(sp.exp(ex * sp.log(base)))
        f = e.func
        if f in (sp.exp, sp.log, sp.sin, sp.cos):
            c, t = self.split(self(e.args[0]))
            fact = [1.0]
            for k in range(1, N + 1):
                fact.append(fact[-1] * k)
            if f is sp.exp:
                return self.poly([1 / x for x in fact], t) * cmath.exp(c)
            if f is sp.log:
                out = self.poly([0.0] + [(-1) ** (k + 1) / k for k in range(1, N + 1)], t / c)
                out[0] = cmath.log(c)
                return out
            S = self.poly([(-1) ** (k // 2) / fact[k] if k % 2 else 0.0 for k in range(N + 1)], t)
            C = self.poly([(-1) ** (k // 2) / fact[k] if k % 2 == 0 else 0.0 for k in range(N + 1)], t)
            s0, c0 = cmath.sin(c), cmath.cos(c)
            # at a multiple of pi/2 one of them is rounding noise (cos(pi/2) = 6e-17): zero, as in exact arithmetic,
            # or the noise would enter every odd order of the series as if it were a value
            noise = 4 * 2.0 ** -52 * max(1.0, abs(c))
            s0, c0 = (0 if abs(s0) <= noise else s0), (0 if abs(c0) <= noise else c0)
            return s0 * C + c0 * S if f is sp.sin else c0 * C - s0 * S
        if f is sp.tan:
            return fmul(B, self(sp.sin(e.args[0])), self.power(self(sp.cos(e.args[0])), -1), N)
        other = e.rewrite(sp.exp)
        if other != e:
            return self(other)
        raise NotImplementedError(f'no power series rule for {f}')


def fmatmul(B, X, Y, n, tol=TOL):
    """Matrix product of two sparse matrices of series: {(a, b): series}."""
    by_row = {}
    for (b, c), s in Y.items():
        by_row.setdefault(b, []).append((c, s))
    out = Sum(tol)
    for (a, b), s in X.items():
        for c, t in by_row.get(b, ()):
            out.add((a, c), *fmul_sized(B, s, t, n))
    return out.done()


class Point(engine.Point):
    """engine.Point in doubles.  The series of a real background at a real point are real, and the letters are
    then made in real numbers (`self.real`); complex numbers otherwise.  With a time direction the frame
    components of real letters are real numbers times (-i)^(indices equal to 0); the leaves are then given
    as those real numbers (`self.wick`, the convention of exec.c REAL)."""

    def __init__(self, bg, point, tables, program, max_derivatives=None, log=None):
        super().__init__(bg, point, tables, program, max_derivatives, log, exact=False)
        self.at = {s: complex(sp.N(v, 30)) for s, v in self.point.items()}
        self.kernel = self.basis.kernel = letters.Kernel(self.basis, self.place)
        self.check = False                                              # True during the check pass of the precision guard

    @property
    def tol(self):
        """The zero tests of this pass: TOL, or TOL_CHECK in the check pass."""
        return TOL_CHECK if self.check else TOL

    def geometry(self):
        """As background.Point.geometry, in doubles: fields[letter] = ({indices: series}, degree, derivative
        indices already there), gamma, hinv; also sets the frame (L, D), rho and the measure at the point."""
        B, bg, N = self.basis, self.bg, self.N
        lam = CHECK_SCALES if self.check else None                     # the check pass: other units for every coordinate
        ex = FExpand(B, self.at, self.active, {s: lam[bg.x.index(s)] for s in self.active} if lam is not None else None)
        began = time.process_time()
        h = {(a, b): ex(bg.h_plain[a, b]) for a in range(10) for b in range(10) if bg.h_plain[a, b] != 0}
        phi = ex(bg.phi)
        forms = {label: {ix: ex(v) for ix, v in bg.forms[label].items()} for label in ('H', 'F2', 'F4') if bg.forms[label]}
        if lam is not None:                                            # components in the coordinates x / lam
            h = {(a, b): v * (lam[a] * lam[b]) for (a, b), v in h.items()}
            forms = {label: {ix: v * float(np.prod([lam[i] for i in ix])) for ix, v in f.items()} for label, f in forms.items()}
        self.real = not any(x.imag.any() for x in [*h.values(), phi, *(v for f in forms.values() for v in f.values())])
        cast = (lambda x: np.ascontiguousarray(x.real)) if self.real else (lambda x: x)                    # noqa: E731
        h, phi = {k: cast(v) for k, v in h.items()}, cast(phi)
        forms = {label: {ix: cast(v) for ix, v in f.items()} for label, f in forms.items()}
        h0 = np.zeros((10, 10), dtype=np.complex128)
        for (a, b), s in h.items():
            h0[a, b] = s[0]
        if np.abs(h0.imag).max() > 1e-12 * np.abs(h0).max():
            raise ValueError('the metric at the point is not real')
        self.h0 = h0.real.copy()
        self.frame_of(self.h0)
        self.wick = self.real and self.lorentzian
        self.rho0 = cmath.exp(2 * phi[0] / 3)
        self.measure0 = float(np.sqrt(np.prod(np.abs(self.D)))) / abs(self.rho0) ** 2            # sqrt|h| rho^-2
        inv0 = np.linalg.inv(self.h0)
        # rounding noise of the inverse set to zero: an entry against the size of the terms that make it,
        # inv0 = E D^-1 E^T with the E of frame_of (the same in any units of the coordinates)
        Eraw = self.Ereal * np.sqrt(np.abs(self.D))[None, :]
        inv0[np.abs(inv0) <= 1e-14 * (np.abs(Eraw) / np.abs(self.D)[None, :]) @ np.abs(Eraw).T] = 0
        C0 = {(a, b): cast(ex.const(inv0[a, b])) for a in range(10) for b in range(10) if inv0[a, b]}
        if B.kstart[B.M] <= DENSE_PAIRS:                                    # few series coefficients: whole arrays at once
            gamma, hinv, fields = self.geometry_arrays(h, inv0, cast, began)
        else:
            gamma, hinv, fields = self.geometry_sums(h, C0, began)

        def d(series, c, n):                                           # count[n - 1] coefficients: a series is kept to the degree it is valid to
            if c not in self.place or n < 1:
                return None
            out = fbder(B, series[None, :], self.place[c], n)[0]
            return out if out.any() else None
        if 'P' in self.orders:
            grad = {(a,): d(phi, a, N) for a in range(10)}
            fields['P'] = ({k: v for k, v in grad.items() if v is not None}, N - 1, 1)
        for label, f in forms.items():
            fields[label] = (f, N, 0)
        return fields, gamma, hinv, began

    def geometry_sums(self, h, C0, began):
        """Inverse metric, Christoffel symbols and curvature as sums of series products, entry by entry."""
        B, N = self.basis, self.N

        def d(series, c, n):                                           # count[n - 1] coefficients: a series is kept to the degree it is valid to
            if c not in self.place or n < 1:
                return None
            out = fbder(B, series[None, :], self.place[c], n)[0]
            return out if out.any() else None

        delta = {}
        for k, v in h.items():
            if v[1:].any():
                dv = v.copy()
                dv[0] = 0
                delta[k] = dv
        X = dict(C0)
        for _ in range(N if delta else 0):                                 # X = X0 - X0 (h - h0) X
            Z = fmatmul(B, C0, fmatmul(B, delta, X, N, self.tol), N, self.tol)
            acc = Sum(self.tol)
            for k, v in C0.items():
                acc.add(k, v)
            for k, v in Z.items():
                acc.add(k, -v)
            X = acc.done()
        hinv = X


        lower = Sum(self.tol)                                                       # Gamma_k,ab, valid to degree N - 1
        for k in range(10):
            for a in range(10):
                for b in range(a, 10):
                    for sign, comp, c in ((1, (k, b), a), (1, (k, a), b), (-1, (a, b), k)):
                        if comp in h:
                            t = d(h[comp], c, N)
                            if t is not None:
                                lower.add((k, a, b), 0.5 * sign * t)
        lower = lower.done()
        by_k = {}
        for (k, a, b), s in lower.items():
            by_k.setdefault(k, []).append((a, b, s))
        gam = Sum(self.tol)
        for (m, k), g in hinv.items():
            for a, b, s in by_k.get(k, ()):
                t, ts = fmul_sized(B, g, s, N - 1)
                gam.add((m, a, b), t, ts)
                if a != b:
                    gam.add((m, b, a), t, ts)
        gam = gam.done()
        gamma = {}
        for (m, a, b), s in gam.items():
            gamma.setdefault(a, []).append((m, b, s))                      # gamma[c] = [(d, a, Gamma^d_ca)]
        self.log(f'  series of {B.M} monomials ({len(self.active)} variables, degree {N}), {len(gam)} Christoffel symbols, {time.process_time() - began:.1f} s')
        fields = {}
        if N >= 2 and gam:                                                  # R^e_bcd = d_c G^e_db - d_d G^e_cb + G^e_cf G^f_db - G^e_df G^f_cb
            n = N - 2
            up = Sum(self.tol)
            for (e, dd, b), s in gam.items():
                for c in range(10):
                    t = d(s, c, N - 1)
                    if t is not None:
                        up.add((e, b, c, dd), t)
                        up.add((e, b, dd, c), -t)
            by_first = {}
            for (f, dd, b), s in gam.items():
                by_first.setdefault(f, []).append((dd, b, s))
            for (e, c, f), s1 in gam.items():
                for dd, b, s2 in by_first.get(f, ()):
                    t, ts = fmul_sized(B, s1, s2, n)
                    up.add((e, b, c, dd), t, ts)
                    up.add((e, b, dd, c), -t, ts)
            up = up.done()
            by_e = {}
            for (e, b, c, dd), s in up.items():
                by_e.setdefault(e, []).append((b, c, dd, s))
            low = Sum(self.tol)
            for (a, e), g in h.items():
                for b, c, dd, s in by_e.get(e, ()):
                    low.add((a, b, c, dd), *fmul_sized(B, g, s, n))
            fields['R'] = (low.done(), n, 0)
        return gamma, hinv, fields

    def geometry_arrays(self, h, inv0, cast, began):
        """The same as geometry_sums with whole arrays of series [10, ..., 10, coefficients] (einsum over the
        indices, the series product through the table of pairs); for a few hundred coefficients or less.
        Every array has a twin with the sizes of its terms, to drop what cancels as Sum does."""
        B, N, M = self.basis, self.N, self.basis.M
        dtype = np.float64 if self.real else np.complex128
        H = np.zeros((10, 10, M), dtype)
        for (a, b), v in h.items():
            H[a, b] = v[:M]
        aH = np.abs(H)
        C = np.zeros((10, 10, M), dtype)
        C[:, :, 0] = inv0
        aC = np.abs(C)
        delta, adelta = H.copy(), aH.copy()
        delta[:, :, 0] = 0
        adelta[:, :, 0] = 0
        X, aX = C, aC
        for _ in range(N if delta.any() else 0):                            # X = X0 - X0 (h - h0) X
            X = C - smul(B, 'abp,bcp->acp', C, smul(B, 'abp,bcp->acp', delta, X, N), N)
            aX = aC + smul(B, 'abp,bcp->acp', aC, smul(B, 'abp,bcp->acp', adelta, aX, N), N)
        hinv = {k: cast(v) for k, v in kept(X, aX, self.tol).items()}
        dH = np.stack([sder(B, H, self.place, c, N) for c in range(10)])    # dH[c, a, b] = d_c h_ab
        adH = np.abs(dH)
        lower = 0.5 * (np.einsum('akbp->kabp', dH) + np.einsum('bkap->kabp', dH) - dH)
        alower = 0.5 * (np.einsum('akbp->kabp', adH) + np.einsum('bkap->kabp', adH) + adH)
        G = smul(B, 'mkp,kabp->mabp', X, lower, N - 1)                        # Gamma^m_ab
        aG = smul(B, 'mkp,kabp->mabp', aX, alower, N - 1)
        small = np.abs(G) <= self.tol * aG
        keep = ~small.all(axis=-1)
        G = np.where(small, 0, G)
        gamma = {}
        for m, a, b in np.argwhere(keep):
            gamma.setdefault(int(a), []).append((int(m), int(b), G[m, a, b].copy()))
        self.log(f'  series of {M} monomials ({len(self.active)} variables, degree {N}), {int(keep.sum())} Christoffel symbols, {time.process_time() - began:.1f} s')
        fields = {}
        if N >= 2 and keep.any():                                             # R^e_bcd = d_c G^e_db - d_d G^e_cb + G^e_cf G^f_db - G^e_df G^f_cb
            n = N - 2
            aG = np.where(keep[..., None], np.abs(G), 0)
            dG = np.stack([sder(B, G, self.place, c, N - 1) for c in range(10)])   # dG[c, e, d, b]
            adG = np.abs(dG)
            up = np.einsum('cedbp->ebcdp', dG) - np.einsum('decbp->ebcdp', dG)
            aup = np.einsum('cedbp->ebcdp', adG) + np.einsum('decbp->ebcdp', adG)
            for e in range(10):                                               # one first index at a time: smaller arrays
                Q = smul(B, 'cfp,fdbp->bcdp', G[e], G, n)
                aQ = smul(B, 'cfp,fdbp->bcdp', aG[e], aG, n)
                up[e] += Q - np.einsum('bcdp->bdcp', Q)
                aup[e] += aQ + np.einsum('bcdp->bdcp', aQ)
            low = np.zeros((10, 10, 10, 10, B.count[n]), dtype)
            alow = np.zeros((10, 10, 10, 10, B.count[n]))
            for a in range(10):
                low[a] = smul(B, 'ep,ebcdp->bcdp', H[a], up, n)
                alow[a] = smul(B, 'ep,ebcdp->bcdp', aH[a], aup, n)
            fields['R'] = ({k: cast(v) for k, v in kept(low, alow, self.tol).items()}, n, 0)
        return gamma, hinv, fields

    def frame_of(self, h0):
        """h0 = L D L^T (L with ones on the diagonal); the matrix that takes lower coordinate indices to the
        Euclidean frame of the tables: E = L^-T, a factor 1 / sqrt|D_a| and -i for the time direction."""
        n = 10
        L, D = np.eye(n), np.zeros(n)
        for j in range(n):
            D[j] = h0[j, j] - sum(L[j, k] ** 2 * D[k] for k in range(j))
            if D[j] == 0:
                raise ZeroDivisionError('the metric at the point is degenerate in the order of the coordinates given')
            for i in range(j + 1, n):
                L[i, j] = (h0[i, j] - sum(L[i, k] * L[j, k] * D[k] for k in range(j))) / D[j]
        signs = D > 0
        if not (signs.all() or (not signs[0] and signs[1:].all())):
            raise ValueError(f'the metric at the point has the signs {["+" if s else "-" for s in signs]}: put the time coordinate first')
        self.L, self.D, self.lorentzian = L, D, bool(not signs[0])
        E = np.linalg.inv(L.T)
        # rounding noise set to zero; E[mu, a] sqrt|D_mu / D_a| is the same in any units of the coordinates
        E[np.abs(E) * np.sqrt(np.abs(D))[:, None] < 1e-14 * np.sqrt(np.abs(D))[None, :]] = 0
        E = E / np.sqrt(np.abs(D))[None, :]
        self.Ereal = E                                                   # without the -i of the time direction
        E = E.astype(np.complex128)
        if self.lorentzian:
            E[:, 0] *= -1j
        self.E = E

    def to_frame(self, keys, values, size, rank):
        """T_mu... -> T_a... with the matrix E on every index; sums that cancel are dropped.  `size`: the size of
        the terms of every value (of its constant coefficient, not of the whole series).  With `self.wick` the
        result is the real number x of the component x (-i)^(indices equal to 0).  Returns keys, values, size."""
        E = self.Ereal if self.wick else self.E
        diagonal = not (E - np.diag(np.diag(E))).any()
        data = values.reshape(-1, 1).astype(E.dtype)
        size = np.asarray(size, dtype=np.float64).reshape(-1, 1)
        for i in range(rank):
            if not len(keys):                                       # everything cancelled
                break
            index = (keys >> np.int64(4 * i)) & 15
            if diagonal:
                data = data * np.diag(E)[index][:, None]
                size = size * np.abs(np.diag(E))[index][:, None]
                continue
            new_keys, new_data, new_size = [], [], []
            for mu in range(10):
                rows = np.flatnonzero(index == mu)
                if not len(rows):
                    continue
                for a in range(10):
                    if E[mu, a]:
                        new_keys.append((keys[rows] & ~np.int64(15 << (4 * i))) | np.int64(a << (4 * i)))
                        new_data.append(data[rows] * E[mu, a])
                        new_size.append(size[rows] * abs(E[mu, a]))
            keys, data, size = fcombine(np.concatenate(new_keys), np.concatenate(new_data), np.concatenate(new_size), self.tol)
        values, size = data[:, 0], size[:, 0]
        keep = np.abs(values) > self.tol * size
        return keys[keep], values[keep], size[keep]

    def leaves(self, threads=1):
        """The leaves in the frame of the tables, in the program's order: [(ordinary keys, group keys, values)]
        (program.pack_leaf).  The letters are independent of each other: `threads` of them are made at the
        same time."""
        B = self.basis
        fields, gamma, hinv, began = self.geometry()
        empty = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.float64 if self.wick else np.complex128))
        out = [empty] * len(self.program.leaves)
        count, count_lock = [0, 0], threading.Lock()
        kernel = self.kernel
        conn = kernel.connection(gamma, max(self.N - 1, 0), np.float64 if self.real else np.complex128)
        kernel.lib('real' if self.real else 'complex')                 # loaded before the threads start
        mixing = bool((self.E - np.diag(np.diag(self.E))).any())

        def traced(keys, data, rank, r, op, n):
            """A trace ('X', s) or ('T', i, j) of a tensor: keys, data, size and the form slots left."""
            if op[0] == 'X' and op[1] >= rank - r:                  # the first index with a form slot
                return ftrace_slot(B, keys, data, rank, r, op[1], n, hinv, self.tol) + (r - 1,)
            i, j = (0, op[1]) if op[0] == 'X' else (op[1], op[2])
            return ftrace(B, keys, data, i, j, n, hinv, self.tol) + (r,)

        def walk(node, keys, data, size, rank, r):
            """r: the last r indices are form slots, kept with one entry for every set of values."""
            if node.leaves and len(keys):
                lk, lv, ls = keys, data[:, 0], size[:, 0]               # the constant coefficient, and the size of its own terms
                if r >= 2 and mixing:                               # the frame mixes directions: every order of the form slots
                    parts = G.expand_slots(keys, rank, r)
                    lk, lv, ls = np.concatenate([k for k, _ in parts]), np.concatenate([s * lv for _, s in parts]), np.tile(ls, len(parts))
                fk, fv, fs = self.to_frame(lk, lv, ls, rank)
                if len(fk):
                    for k in node.leaves:
                        out[k] = runner.pack_leaf(fk.astype(np.uint64), fv, rank, self.program.leaf_groups[k])
            with count_lock:
                count[0] += 1
                count[1] = max(count[1], data.size)
            for op, child in node.children.items():
                if not len(keys):
                    continue
                if op == 'D':
                    m = child.need + 1
                    traced_only = not child.leaves and all(o != 'D' and not (o[0] == 'T' and r) for o in child.children)
                    if traced_only and len(keys) * B.count[m - 1] > 200_000:
                        # the derivative is only wanted traced: one direction at a time, traced at once, so that
                        # the whole derivative is never held
                        parts = {o: [] for o in child.children}
                        for c in range(10):
                            piece = kernel.covariant(conn, keys, data, rank, r, m, directions=1 << c, tol=self.tol)
                            for o, grandchild in child.children.items():
                                parts[o].append(traced(piece[0], piece[1], rank + 1, r, o, grandchild.need)[:3])
                        for o, grandchild in child.children.items():
                            kk, dd, ss = (np.concatenate([x[j] for x in parts[o]]) for j in range(3))
                            parts[o] = None
                            slot = o[0] == 'X' and o[1] >= rank + 1 - r
                            walk(grandchild, *fcombine(kk, dd, ss, self.tol), rank - 1, r - 1 if slot else r)
                    else:
                        walk(child, *kernel.covariant(conn, keys, data, rank, r, m, tol=self.tol), rank + 1, r)
                elif op[0] == 'T' and r:                            # two slots of a form: zero
                    continue
                else:
                    k2, d2, s2, r2 = traced(keys, data, rank, r, op, child.need)
                    walk(child, k2, d2, s2, rank - 2, r2)

        def letter(label):
            comp, n, k = fields[label]
            root = self.tries.get(label)
            if root is None or not comp:
                return
            if root.need > n:
                raise ArithmeticError(f'{label}: the series are valid to degree {n}, {root.need} derivatives are wanted')
            r = RANK[label] if label in ('H', 'F2', 'F4') else 0
            if r:                                                   # a form: one entry for every set of slot values
                comp = {ix: v for ix, v in comp.items() if all(ix[x] < ix[x + 1] for x in range(r - 1))}
            keys = np.array([G.pack(ix) for ix in comp], dtype=np.int64)
            data = np.stack([v[:B.count[root.need]] for v in comp.values()])
            keys, data, size = fcombine(keys, data, rows_size(data), self.tol)
            walk(root, keys, data, size, RANK[label] + k, r)
            self.log(f'  leaves of {label}, {time.process_time() - began:.1f} s of processor time so far')

        order = [label for label in ('F4', 'R', 'H', 'F2', 'P') if label in fields]        # the long ones first
        if threads > 1 and len(order) > 1:
            with concurrent.futures.ThreadPoolExecutor(min(threads, len(order))) as pool:
                for done in [pool.submit(letter, label) for label in order]:
                    done.result()
        else:
            for label in order:
                letter(label)
        self.log(f'  {count[0]} objects, the largest of {count[1]} numbers')
        return out


def _totals(P, bg, tables, program, values):
    """The values of the terms -> sectors (with their powers of rho), fields, parity, J8 and the size."""
    odd = np.asarray(program.odd)
    values = np.where(odd, values * (-1j * bg.orientation), values)          # the -i of an epsilon term; the frame is oriented
    coef = np.array([c.numerator / c.denominator for c in program.coefficient])
    table = np.asarray(program.table)
    total = np.zeros(len(program.tables), np.complex128)
    np.add.at(total, table, coef * values)
    sectors, fields, parity = {}, {}, {'even': 0j, 'odd': 0j}
    for name, v in zip(program.tables, total):
        counts = core.parse_sector(tables[name]['sector'])
        if not set(counts) <= P.present:
            continue
        v = v * P.rho0 ** (counts.get('F2', 0) - counts.get('H', 0))
        sectors[name] = complex(v)
        n = sum(counts.values())
        fields[n] = fields.get(n, 0j) + v
        parity[name.rsplit('.', 1)[1]] += v
    J8 = complex(sum(sectors.values()))
    return J8, sectors, fields, parity, float(np.abs(coef * values).sum()), values


def evaluate(bg, point, tables, program, max_derivatives=None, log=None, threads=None, check=True):
    """The J8 density at the point in floating point.  Returns J8 (complex; the imaginary part of a real
    background is rounding noise), `sectors` {table: value}, `even`, `odd`, `fields` {number of fields: value},
    `size` (sum of the absolute values of all terms), rho, measure, orders, timings in seconds (leaves_s and
    contraction_s by the clock, total_cpu_s summed over the cores).  `threads`: cores for the contractions
    (default: all this process may use, or C7J_THREADS); the values do not depend on it.

    Precision guard: `error` = the larger of `error_contraction` (ROUNDING x size: the rounding of the sum of
    the terms) and `error_letters` (CHECK_FACTOR x |J8_check - J8|, J8_check from a second pass in other units
    of the coordinates and with zero tests at TOL_CHECK, see the note at CHECK_SCALES; it sees the digits lost inside the
    letters, which the size cannot); `digits` = log10(|J8| / error); `warning` below MIN_DIGITS.  check=False
    skips the second pass (half the time; `error_letters` is then None and the guard does not see losses
    inside the letters)."""
    t0, c0 = time.perf_counter(), time.process_time()
    P = Point(bg, point, tables, program, max_derivatives, log)
    threads = threads or runner.threads_default()
    leaves = P.leaves(threads)
    t1 = time.perf_counter()
    P.log(f'  leaves done: {sum(len(x[0]) for x in leaves)} entries, the largest leaf {max(len(x[0]) for x in leaves)}')
    stats = {}
    values = runner.run(program, leaves, None, stats, threads, wick=P.wick)
    t2 = time.perf_counter()
    P.log(f'  contractions done: {stats}')
    J8, sectors, fields, parity, size, values = _totals(P, bg, tables, program, values)
    rho0, measure0 = P.rho0, P.measure0
    error_contraction = ROUNDING * size
    error_letters, J8_check = None, None
    if check:                                                               # the second pass: other units of the coordinates, zero tests at TOL_CHECK
        P.check = True
        try:
            leaves_check = P.leaves(threads)
        finally:
            P.check = False
        J8_check = _totals(P, bg, tables, program, runner.run(program, leaves_check, None, None, threads, wick=P.wick))[0]
        P.rho0, P.measure0 = rho0, measure0
        error_letters = CHECK_FACTOR * abs(J8_check - J8)
    t3 = time.perf_counter()
    error = max(error_contraction, error_letters or 0.0)
    digits = float(np.log10(abs(J8) / error)) if abs(J8) > 0 and error > 0 else (float('inf') if error == 0 else float('-inf'))
    warning = None
    if digits < MIN_DIGITS:
        why = (f'the terms add up to {size:.2e} for a value of {abs(J8):.3e}' if error == error_contraction else
               f'digits are lost inside the letters (large terms cancel there, e.g. near a horizon or a coordinate singularity): '
               f'the same evaluation in other units of the coordinates, with finer zero tests, moves J8 by {abs(J8_check - J8):.1e}')
        warning = (f'LOSS OF PRECISION: {why}, so only about {max(digits, 0):.1f} digits are '
                   f'reliable (the error is about {error:.1e}){"; the value is 0 within that error" if abs(J8) <= error else ""}. Use the exact mode '
                   f'(--exact) at a point where the fields have rational Taylor coefficients.')
    return dict(J8=J8, digits=digits, error=error, warning=warning, sectors=sectors, even=parity['even'], odd=parity['odd'], fields=dict(sorted(fields.items())),
                size=size, error_contraction=error_contraction, error_letters=error_letters,
                J8_check=J8_check, rho=P.rho0, measure=P.measure0, orders=P.orders, variables=[str(x) for x in P.active],
                series_degree=P.N, monomials=P.basis.M, leaves_s=round(t1 - t0, 2), contraction_s=round(t2 - t1, 2), check_s=round(t3 - t2, 2),
                total_cpu_s=round(time.process_time() - c0, 2), nonzero_terms=int((values != 0).sum()), **stats)
