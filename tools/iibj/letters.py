"""IIB letters (reference conventions) of a background given as functions of coordinates, at one point.

Reuses the series layer of the IIA engine C7/J (Basis, FExpand, fmul, fbder, fbmul, fmatmul, fcovariant).
The folder that contains `C7/` is found by _find_c7j() (env C7J_ROOT first).  Extended precision: Point(..., dps=k)
(see iibj/prec.py); the zero tests of the series layer are given the working threshold FL.TOL in every call.

A background (class Background below, sympy expressions):
    coordinates : ten symbols, time first if Lorentzian
    metric      : EINSTEIN-frame metric, lower indices
    phi, chi    : dilaton and RR axion (tau = chi + i exp(-phi))
    F3, H3      : {(a, b, c): expr}, one entry per component up to antisymmetry (closed forms; F3 = dC2)
    F5          : {(a, b, c, d, e): expr}, the complete self-dual five-form (helpers selfdual, any metric and
                  either signature, and selfdual_diag)
Letters (conventions/CONVENTIONS.md, section 3.1):
    P = (dphi + i e^phi dchi)/2, Pb its conjugate, Q = -e^phi dchi/2,
    G = e^{phi/2}(F3 - chi H3) - i e^{-phi/2} H3, Gb its conjugate, F5, R = Riemann of the metric
    ([D_a, D_b] V^c = R^c_dab V^d, positive on spheres), D = nabla - i q Q with q(P) = 2, q(G) = 1,
    q(Pb) = -2, q(Gb) = -1; derivative indices outermost first.
Output: frame components (orthonormal frame at the point from metric = L D L^T; index 0 timelike if
Lorentzian; REAL frame, the sign of time contractions is applied by the contraction code), as
{(letter, number of derivatives): (index array [n, rank], complex values [n])}.
"""
import itertools
import os
import sys
from pathlib import Path

import mpmath
import numpy as np
import sympy as sp

def _find_c7j():
    """The folder that contains `C7/` (the C7/J series layer, read-only): env C7J_ROOT, else this repository's own
    tools/ folder (tools/C7 next to tools/iibj).  Raises with instructions if none is found."""
    here = Path(__file__).resolve().parents[1]
    cands = [os.environ.get('C7J_ROOT')] if os.environ.get('C7J_ROOT') else []
    cands += [str(here)]                    # this repository: tools/C7 next to tools/iibj
    for c in cands:
        if c and (Path(c) / 'C7' / 'J' / 'floating.py').exists():
            return c
    raise ImportError('iibj needs the C7/J series layer: run from this repository (tools/), or set C7J_ROOT to the '
                      'folder that contains C7/J')


C7J_ROOT = _find_c7j()
if C7J_ROOT not in sys.path:
    sys.path.insert(0, C7J_ROOT)
from C7.J import background as GB      # noqa: E402
from C7.J import floating as FL        # noqa: E402
from . import prec as PR                # noqa: E402

RANK = {'R': 4, 'P': 1, 'Pb': 1, 'G': 3, 'Gb': 3, 'F5': 5}
CHARGE = {'R': 0, 'P': 2, 'Pb': -2, 'G': 1, 'Gb': -1, 'F5': 0}
INTRINSIC = {'R': 2, 'P': 1, 'Pb': 1, 'G': 0, 'Gb': 0, 'F5': 0}     # coordinate derivatives already inside the letter


def perm_sign(q):
    s = 1
    for a in range(len(q)):
        for b in range(a + 1, len(q)):
            if q[a] > q[b]:
                s = -s
    return s


def antisymmetric(components, rank, place):
    out = {}
    for ix, v in (components or {}).items():
        ix = tuple(place.get(a, a) for a in ix)
        if len(ix) != rank or len(set(ix)) != rank:
            raise ValueError(f'component {ix} of a {rank}-form')
        for q in itertools.permutations(range(rank)):
            key = tuple(ix[j] for j in q)
            out[key] = out.get(key, 0) + perm_sign(q) * sp.sympify(v)
    return {k: v for k, v in out.items() if v != 0}


def selfdual_diag(X, metric, coordinates, lorentzian=True):
    """X + *X for a DIAGONAL metric, with the reference orientation (conventions/CONVENTIONS.md):
    frame components (*X)_J = s(I) X_I, J the complement of I (both sorted),
    s(I) = -sign(I J) * (-1 if 0 in I else 1).  X: {sorted coordinate places (or symbols): expr}.
    lorentzian=False: handed to selfdual() (the Wick rotation of the Lorentzian form; before 30 Nov this branch
    returned a real X + *X that is not self-dual in Euclidean signature)."""
    if not lorentzian:
        return selfdual(X, metric, coordinates, lorentzian=False)
    place = {s: j for j, s in enumerate(coordinates)}
    root = [sp.sqrt(-metric[i, i] if (i == 0 and lorentzian) else metric[i, i]) for i in range(10)]
    out = {}
    for I, v in X.items():
        I = tuple(place.get(a, a) for a in I)
        s0 = perm_sign(sorted(range(5), key=lambda j: I[j]))
        I = tuple(sorted(I))
        v = s0 * sp.sympify(v)
        J = tuple(x for x in range(10) if x not in I)
        s = -perm_sign(I + J) * (-1 if 0 in I else 1)
        frame = v / sp.prod([root[i] for i in I])
        out[I] = out.get(I, 0) + v
        out[J] = out.get(J, 0) + s * frame * sp.prod([root[j] for j in J])
    # square roots of squares: taken positive (the point must be where those expressions are positive)
    return {k: sp.powsimp(sp.simplify(sp.sympify(v).replace(sp.Abs, lambda z: z)), force=True).replace(sp.Abs, lambda z: z) for k, v in out.items()}


def _blocks(metric):
    """the coordinate places split into blocks that the metric does not mix"""
    n = metric.shape[0]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if metric[i, j] != 0 or metric[j, i] != 0:
                parent[find(i)] = find(j)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return sorted(out.values())


def _positive_root(e):
    """sqrt of an expression that is positive at the points used (squares come out without Abs, as in selfdual_diag)"""
    e = sp.factor(sp.simplify(e))
    r = sp.powsimp(sp.sqrt(e), force=True)
    r = sp.powdenest(r, force=True).replace(sp.Abs, lambda z: z)
    return sp.simplify(r).replace(sp.Abs, lambda z: z)


def selfdual(X, metric, coordinates, lorentzian=True, sqrtg=None, simplify=True):
    """F5 = X + *X for ANY metric (block structure used), in coordinate components, with the reference orientation of the
    letters (the same as selfdual_diag on diagonal metrics):
        Lorentzian:  (*X)_J = -sqrt|g| sum_M sign(M J) X^M      (M, J complementary sorted 5-sets, X^M raised with g^-1)
        Euclidean:   (*X)_J = +i sqrt|g| sum_M sign(M J) X^M    (= the Wick rotation t = -i tau of the Lorentzian
                     self-dual form; F5 is then complex and the scalar density equals the Lorentzian one)
    X: {5 coordinate places or symbols (any order): expr}, the 'electric' or 'magnetic' half; returns all components
    (sorted keys) of X + *X.  sqrtg: sqrt|det g| if known (else computed block by block, sqrt(-det) for the block with
    time, sqrt(det) for the others; it must be positive at the points used, square roots of squares are taken
    positive).  sqrt|g| enters as a placeholder and is put in at the end without simplification; simplify=False skips
    the one final simplification of each component (use it for heavy metrics).  Index 0 is time if Lorentzian."""
    place = {s: j for j, s in enumerate(coordinates)}
    g = sp.Matrix(metric)
    n = g.shape[0]
    blocks = _blocks(g)
    of_block = {i: b for b, idx in enumerate(blocks) for i in idx}
    ginv = sp.zeros(n, n)
    roots = []
    for idx in blocks:
        sub = g.extract(idx, idx)
        inv = sp.simplify(sub.inv()) if len(idx) > 1 else sp.Matrix([[1 / sub[0, 0]]])
        for a, i in enumerate(idx):
            for b, j in enumerate(idx):
                ginv[i, j] = inv[a, b]
        if sqrtg is None:
            d = sp.simplify(sub.det()) if len(idx) > 1 else sub[0, 0]
            roots.append(_positive_root(-d if (lorentzian and 0 in idx) else d))
    if sqrtg is None:
        sqrtg = sp.prod(roots)
    SG = sp.Dummy('sqrtg')
    Xs = {}
    for I, v in X.items():
        I = tuple(place.get(a, a) for a in I)
        if len(set(I)) != 5:
            raise ValueError(f'component {I} of a five-form')
        s0 = perm_sign(sorted(range(5), key=lambda j: I[j]))
        I = tuple(sorted(I))
        Xs[I] = Xs.get(I, 0) + s0 * sp.sympify(v)
    up = {}
    for N, v in Xs.items():
        count = {}
        for i in N:
            count[of_block[i]] = count.get(of_block[i], 0) + 1
        choices = [itertools.combinations(blocks[b], c) for b, c in sorted(count.items())]
        for parts in itertools.product(*choices):
            M = tuple(sorted(sum(parts, ())))
            minor = sp.Matrix(5, 5, lambda a, b: ginv[M[a], N[b]]).det()
            if minor != 0:
                up[M] = up.get(M, 0) + minor * v
    factor = -1 if lorentzian else sp.I
    out = dict(Xs)
    for M, v in up.items():
        v = sp.cancel(v)          # zero test only; the one simplification is at the end
        if v == 0:
            continue
        J = tuple(x for x in range(n) if x not in M)
        out[J] = out.get(J, 0) + factor * SG * perm_sign(M + J) * v
    res = {}
    for k, v in out.items():
        v = sp.sympify(v)
        if simplify:                 # once, with sqrt|g| still a symbol; it is put in afterwards as it is
            v = sp.simplify(v)
        v = v.subs(SG, sqrtg)
        if v != 0:
            res[k] = v
    return res


class Background:
    def __init__(self, coordinates, metric, phi=0, chi=0, F3=None, H3=None, F5=None, name=''):
        self.x = list(coordinates)
        assert len(self.x) == 10
        self.place = {s: j for j, s in enumerate(self.x)}
        self.g = sp.Matrix(metric)
        self.phi, self.chi = sp.sympify(phi), sp.sympify(chi)
        self.F3 = antisymmetric(F3, 3, self.place)
        self.H3 = antisymmetric(H3, 3, self.place)
        self.F5 = antisymmetric(F5, 5, self.place)
        self.name = name
        e = sp.exp(self.phi / 2)
        keys = set(self.F3) | set(self.H3)
        self.G = {k: e * (self.F3.get(k, 0) - self.chi * self.H3.get(k, 0)) - sp.I * self.H3.get(k, 0) / e for k in keys}
        self.Gb = {k: e * (self.F3.get(k, 0) - self.chi * self.H3.get(k, 0)) + sp.I * self.H3.get(k, 0) / e for k in keys}
        d = lambda f, a: sp.diff(f, self.x[a])                                        # noqa: E731
        ep = sp.exp(self.phi)
        self.P = {(a,): (d(self.phi, a) + sp.I * ep * d(self.chi, a)) / 2 for a in range(10)}
        self.Pb = {(a,): (d(self.phi, a) - sp.I * ep * d(self.chi, a)) / 2 for a in range(10)}
        self.Q = {a: -ep * d(self.chi, a) / 2 for a in range(10)}
        for name_ in ('G', 'Gb', 'P', 'Pb'):
            setattr(self, name_, {k: v for k, v in getattr(self, name_).items() if v != 0})
        self.Q = {k: v for k, v in self.Q.items() if v != 0}

    def present(self):
        return {'R'} | {k for k in ('P', 'Pb', 'G', 'Gb', 'F5') if getattr(self, k)}


def pack(ix):
    key = 0
    for i, a in enumerate(ix):
        key |= a << (4 * i)
    return key


def unpack(keys, rank):
    return np.stack([(keys >> np.int64(4 * i)) & 15 for i in range(rank)], axis=1) if rank else np.zeros((len(keys), 0), np.int64)


class MPExpand(FL.FExpand):
    """FL.FExpand in mpmath numbers (object arrays): sympy expressions -> power series around the point with dps
    digits.  Only the number and elementary-function rules differ; products, sums and derivatives are C7/J's own
    (they work on object arrays unchanged)."""

    def __init__(self, B, at, active, dps):
        super().__init__(B, at, active)
        self.dps = dps

    def const(self, c):
        out = np.full(self.B.M, mpmath.mpf(0), dtype=object)     # mpmath zeros, never Python ints (int / int = double)
        out[0] = mpmath.mpmathify(c)
        return out

    def power(self, s, q):
        if q == int(q) and 0 <= q <= 4:
            out = self.const(1)
            for _ in range(int(q)):
                out = FL.fmul(self.B, out, s, self.B.N)
            return out
        c, t = self.split(s)
        if c == 0:
            raise ZeroDivisionError('a power of a function that vanishes at the point')
        cq = mpmath.power(c, q)
        if not t.any():
            return self.const(cq)
        binom, row = mpmath.mpf(1), []
        for k in range(self.B.N + 1):
            row.append(binom)
            binom = binom * (q - k) / (k + 1)
        return self.poly(row, t / c) * cq

    def ev(self, e):
        B, N = self.B, self.B.N
        if e.is_Symbol:
            if e not in self.at:
                raise ValueError(f'the symbol {e} is not a coordinate and has no value in `parameters`')
            out = self.const(self.at[e])
            if e in self.active and N >= 1:
                out[B.index[tuple(int(v == self.active[e]) for v in range(B.nvars))]] = mpmath.mpf(1)
            return out
        if e.is_number:
            return self.const(PR.number(e, self.dps))
        if e.is_Add:
            out = self.const(0)
            for arg in e.args:
                out = out + self(arg)
            return out
        if e.is_Mul:
            out = self.const(1)
            for arg in e.args:
                out = FL.fmul(B, out, self(arg), N)
            return out
        if e.is_Pow:
            base, ex = e.args
            if ex.is_number:
                if ex.is_Integer:
                    q = int(ex)
                else:
                    q = PR.number(ex, self.dps)
                return self.power(self(base), q)
            return self(sp.exp(ex * sp.log(base)))
        f = e.func
        if f in (sp.exp, sp.log, sp.sin, sp.cos):
            c, t = self.split(self(e.args[0]))
            fact = [mpmath.mpf(1)]
            for k in range(1, N + 1):
                fact.append(fact[-1] * k)
            if f is sp.exp:
                return self.poly([1 / x for x in fact], t) * mpmath.exp(c)
            if f is sp.log:
                out = self.poly([0] + [mpmath.mpf((-1) ** (k + 1)) / k for k in range(1, N + 1)], t / c)
                out[0] = mpmath.log(c)
                return out
            S = self.poly([(-1) ** (k // 2) / fact[k] if k % 2 else 0 for k in range(N + 1)], t)
            C = self.poly([(-1) ** (k // 2) / fact[k] if k % 2 == 0 else 0 for k in range(N + 1)], t)
            s0, c0 = mpmath.sin(c), mpmath.cos(c)
            return s0 * C + c0 * S if f is sp.sin else c0 * C - s0 * S
        if f is sp.tan:
            return FL.fmul(B, self(sp.sin(e.args[0])), self.power(self(sp.cos(e.args[0])), -1), N)
        other = e.rewrite(sp.exp)
        if other != e:
            return self(other)
        raise NotImplementedError(f'no power series rule for {f}')


class LetterSet(dict):
    """{(letter, nd): (idx, values)} as before (a dict), plus .dps (None = doubles) and .sizes {(letter, nd): per-row
    size of the terms that made each frame component (C7/J's size bookkeeping), for error estimates}."""
    dps = None
    sizes = None
    cond = 1.0          # loss of digits of the frame (LDL pivots), per point; scales the letters' error allowance


class Point:
    """Series of the background around one point and the letters there.

    dps=None: complex doubles (unchanged).  dps=k: every step in mpmath numbers with k digits (see iibj/prec.py);
    use it where the action's pieces cancel far below themselves (AdS black branes near the boundary)."""

    def __init__(self, bg, point, orders, log=None, dps=None):
        """orders: {letter: highest number of covariant derivatives wanted}."""
        self.bg, self.log = bg, log or (lambda *a: None)
        self.dps = dps
        self.orders = {k: v for k, v in orders.items() if k in bg.present()}
        exprs = list(bg.g) + [bg.phi, bg.chi] + [v for f in (bg.F3, bg.H3, bg.F5) for v in f.values()]
        used = set().union(*(sp.sympify(e).free_symbols for e in exprs))
        extra = used - set(bg.x)
        if extra:
            raise ValueError(f'symbols without a value: {sorted(map(str, extra))}')
        self.active = [s for s in bg.x if s in used]
        self.place = {bg.x.index(s): v for v, s in enumerate(self.active)}
        self.N = max([2] + [self.orders[k] + INTRINSIC[k] for k in self.orders])
        self.B = GB.Basis(len(self.active), self.N)
        if dps is None:
            self.at = {s: complex(sp.N(point.get(s, 0), 30)) for s in bg.x}
            self._geometry()
        else:
            with PR.working(dps):
                self.at = {s: PR.number(point.get(s, 0), dps) for s in bg.x}
                self._geometry()

    # ---- series of metric, inverse, connection, curvature (as C7.J.floating.Point.geometry, with h = metric)
    def _geometry(self):
        B, bg, N = self.B, self.bg, self.N
        ex = self.ex = FL.FExpand(B, self.at, self.active) if self.dps is None else MPExpand(B, self.at, self.active, self.dps)
        h = {(a, b): ex(bg.g[a, b]) for a in range(10) for b in range(10) if bg.g[a, b] != 0}
        if self.dps is None:
            h0 = np.zeros((10, 10), dtype=np.complex128)
            for (a, b), s in h.items():
                h0[a, b] = s[0]
            # a complex metric is allowed (analytic continuation in a parameter, e.g. complex deformation gh): every
            # step below is analytic (no complex conjugation); square roots on the principal branch near the real values
            self.complex_metric = bool(np.abs(h0.imag).max() > 1e-12 * np.abs(h0).max())
            self.h0 = h0.copy() if self.complex_metric else h0.real.copy()
            self._frame(self.h0)
            inv0 = np.linalg.inv(self.h0)
            inv0[np.abs(inv0) < 1e-14 * np.abs(inv0).max()] = 0
        else:
            h0 = np.zeros((10, 10), dtype=object)
            for (a, b), s in h.items():
                h0[a, b] = s[0]
            big = max(abs(x) for x in h0.ravel())
            self.complex_metric = bool(max(abs(mpmath.im(x)) for x in h0.ravel()) > PR.scale(self.dps) * 1e-12 * big)
            self.h0 = h0 if self.complex_metric else np.vectorize(mpmath.re, otypes=[object])(h0)
            self._frame_mp(self.h0)
            inv0 = np.array(mpmath.inverse(mpmath.matrix(self.h0.tolist())).tolist(), dtype=object)
            cut = PR.scale(self.dps) * 1e-14 * max(abs(x) for x in inv0.ravel())
            inv0[np.vectorize(lambda z: abs(z) < cut, otypes=[bool])(inv0)] = 0
        C0 = {(a, b): ex.const(inv0[a, b]) for a in range(10) for b in range(10) if inv0[a, b]}
        delta = {}
        for k, v in h.items():
            if v[1:].any():
                dd = v.copy()
                dd[0] = 0
                delta[k] = dd
        X = dict(C0)
        for _ in range(N if delta else 0):
            Z = FL.fmatmul(B, C0, FL.fmatmul(B, delta, X, N, FL.TOL), N, FL.TOL)
            acc = FL.Sum(FL.TOL)
            for k, v in C0.items():
                acc.add(k, v)
            for k, v in Z.items():
                acc.add(k, -v)
            X = acc.done()
        hinv = X

        def d(series, c, n):
            if c not in self.place or n < 1:
                return None
            out = FL.fbder(B, series[None, :], self.place[c], n)[0]
            return out if out.any() else None
        self._d = d
        lower = FL.Sum(FL.TOL)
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
        gam = FL.Sum(FL.TOL)
        for (m, k), g in hinv.items():
            for a, b, s in by_k.get(k, ()):
                t = FL.fmul(B, g, s, N - 1)
                gam.add((m, a, b), t)
                if a != b:
                    gam.add((m, b, a), t)
        gam = gam.done()
        self.gamma = {}
        for (m, a, b), s in gam.items():
            self.gamma.setdefault(a, []).append((m, b, s))
        self.fields = {}
        n = N - 2
        up = FL.Sum(FL.TOL)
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
                t = FL.fmul(B, s1, s2, n)
                up.add((e, b, c, dd), t)
                up.add((e, b, dd, c), -t)
        up = up.done()
        by_e = {}
        for (e, b, c, dd), s in up.items():
            by_e.setdefault(e, []).append((b, c, dd, s))
        low = FL.Sum(FL.TOL)
        for (a, e), g in h.items():
            for b, c, dd, s in by_e.get(e, ()):
                low.add((a, b, c, dd), FL.fmul(B, g, s, n))
        self.fields['R'] = (low.done(), n)
        for name in ('P', 'Pb', 'G', 'Gb', 'F5'):
            comp = getattr(bg, name)
            if comp and name in self.orders:
                self.fields[name] = ({k: ex(v) for k, v in comp.items()}, N)
        self.Qs = {a: ex(v) for a, v in bg.Q.items()}

    def _frame(self, h0):
        n = 10
        dt = np.complex128 if np.iscomplexobj(h0) else np.float64
        L, D = np.eye(n, dtype=dt), np.zeros(n, dtype=dt)
        cond = 1.0
        for j in range(n):
            D[j] = h0[j, j] - sum(L[j, k] ** 2 * D[k] for k in range(j))
            if D[j] != 0:       # loss of digits in this pivot (1 for a diagonal metric): for error estimates only
                cond = max(cond, float((abs(h0[j, j]) + sum(abs(L[j, k]) ** 2 * abs(D[k]) for k in range(j))) / abs(D[j])))
            if D[j] == 0:
                raise ZeroDivisionError('the metric at the point is degenerate in the order of the coordinates given')
            for i in range(j + 1, n):
                L[i, j] = (h0[i, j] - sum(L[i, k] * L[j, k] * D[k] for k in range(j))) / D[j]
        signs = D.real > 0
        if not (signs.all() or (not signs[0] and signs[1:].all())):
            raise ValueError('put the time coordinate first')
        self.lorentzian = bool(not signs[0])
        self.frame_cond = cond
        E = np.linalg.inv(L.T)
        E[np.abs(E) < 1e-14] = 0
        Dpos = D * np.where(signs, 1, -1)
        if np.iscomplexobj(h0):
            self.E = E / np.sqrt(Dpos.astype(np.complex128))[None, :]
            self.sqrtg = complex(np.sqrt(np.prod(Dpos.astype(np.complex128))))
        else:
            self.E = E / np.sqrt(np.abs(D))[None, :]
            self.sqrtg = float(np.sqrt(np.prod(np.abs(D))))

    def _frame_mp(self, h0):
        """_frame in mpmath numbers (same LDL^T, same frame)"""
        n = 10
        L = np.eye(n, dtype=object)
        D = np.zeros(n, dtype=object)
        cond = 1.0
        for j in range(n):
            D[j] = h0[j, j] - sum(L[j, k] ** 2 * D[k] for k in range(j))
            if D[j] != 0:
                cond = max(cond, float((abs(h0[j, j]) + sum(abs(L[j, k]) ** 2 * abs(D[k]) for k in range(j))) / abs(D[j])))
            if D[j] == 0:
                raise ZeroDivisionError('the metric at the point is degenerate in the order of the coordinates given')
            for i in range(j + 1, n):
                L[i, j] = (h0[i, j] - sum(L[i, k] * L[j, k] * D[k] for k in range(j))) / D[j]
        signs = np.array([mpmath.re(d) > 0 for d in D])
        if not (signs.all() or (not signs[0] and signs[1:].all())):
            raise ValueError('put the time coordinate first')
        self.lorentzian = bool(not signs[0])
        self.frame_cond = cond
        E = np.array(mpmath.inverse(mpmath.matrix(L.T.tolist())).tolist(), dtype=object)
        cut = PR.scale(self.dps) * 1e-14
        E[np.vectorize(lambda z: abs(z) < cut, otypes=[bool])(E)] = 0
        Dpos = np.array([d if sg else -d for d, sg in zip(D, signs)], dtype=object)
        if self.complex_metric:
            self.E = E / np.array([mpmath.sqrt(mpmath.mpc(d)) for d in Dpos], dtype=object)[None, :]
            self.sqrtg = mpmath.sqrt(mpmath.mpc(mpmath.fprod(Dpos)))
        else:
            self.E = E / np.array([mpmath.sqrt(abs(d)) for d in D], dtype=object)[None, :]
            self.sqrtg = mpmath.sqrt(abs(mpmath.fprod(D)))

    def _to_frame(self, keys, values, rank):
        return self._to_frame_sized(keys, values, rank)[:2]

    def _to_frame_sized(self, keys, values, rank):
        """-> frame keys, values, and per row the size (sum of |terms|) of what made each value"""
        if len(keys) == 0:                                     # a letter that vanishes identically (e.g. D F5 = 0)
            return keys, values, np.zeros(0)
        E = self.E
        size = np.abs(values)
        diagonal = not (E - np.diag(np.diag(E))).any()
        data = values.reshape(-1, 1)
        data = data.astype(np.complex128) if self.dps is None else data
        for i in range(rank):
            index = (keys >> np.int64(4 * i)) & 15
            if diagonal:
                data = data * np.diag(E)[index][:, None]
                size = size * np.abs(np.diag(E))[index]
                continue
            nk, nd, ns = [], [], []
            for mu in range(10):
                rows = np.flatnonzero(index == mu)
                if not len(rows):
                    continue
                for a in range(10):
                    if E[mu, a]:
                        nk.append((keys[rows] & ~np.int64(15 << (4 * i))) | np.int64(a << (4 * i)))
                        nd.append(data[rows] * E[mu, a])
                        ns.append(size[rows] * abs(E[mu, a]))
            # companion repository: C7/J here is the 30 Nov version, whose fcombine takes the size per coefficient
            # ([rows, coefficients]); iibj was written against the earlier one (size per row).  One column here.
            keys, data, size = FL.fcombine(np.concatenate(nk), np.concatenate(nd), np.concatenate(ns)[:, None], FL.TOL)
            size = size[:, 0]
        values = data[:, 0]
        keep = np.abs(values) > FL.TOL * size
        return keys[keep], values[keep], np.asarray(size[keep], dtype=np.float64)

    def letters(self):
        """{(letter, nd): (idx [n, nd + rank], values [n])} for nd = 0 .. orders[letter], in the frame (a LetterSet:
        also .dps and .sizes)."""
        if self.dps is None:
            return self._letters()
        with PR.working(self.dps):
            return self._letters()

    def _letters(self):
        B = self.B
        out = LetterSet()
        out.dps, out.sizes, out.cond = self.dps, {}, self.frame_cond
        for name, (comp, n) in self.fields.items():
            top = self.orders.get(name, 0)
            if n < top:
                raise ArithmeticError(f'{name}: series valid to degree {n}, {top} derivatives wanted')
            rank = RANK[name]
            if not comp:
                continue
            keys = np.array([pack(ix) for ix in comp], dtype=np.int64)
            data = np.stack([v[:B.count[top]] for v in comp.values()])
            if self.dps is None:
                data = data.astype(np.complex128)
            keys, data, size = FL.fcombine(keys, data, FL.rows_size(data), FL.TOL)
            q = CHARGE[name]
            empty = np.zeros(0, np.complex128) if self.dps is None else np.zeros(0, dtype=object)
            for nd in range(top + 1):
                fk, fv, fs = self._to_frame_sized(keys, data[:, 0].copy(), rank + nd)
                out[(name, nd)] = (unpack(fk, rank + nd), fv)
                out.sizes[(name, nd)] = fs
                if nd == top or not len(keys):
                    if nd < top:
                        for m in range(nd + 1, top + 1):
                            out[(name, m)] = (np.zeros((0, rank + m), np.int64), empty)
                            out.sizes[(name, m)] = np.zeros(0)
                        break
                    continue
                m = top - nd                                              # the series are valid to degree m here
                k2, d2, s2 = FL.fcovariant(B, keys, data, size, rank + nd, m, self.gamma, self.place, 0, FL.TOL)
                if q and self.Qs:                                         # D = nabla - i q Q
                    pk, pd = [k2], [d2]
                    for c, Qc in self.Qs.items():
                        pk.append((keys << np.int64(4)) | c)
                        pd.append(-1j * q * FL.fbmul(B, data, Qc, m - 1))
                    blk = np.concatenate(pd)
                    k2, d2, s2 = FL.fcombine(np.concatenate(pk), blk, FL.rows_size(blk), FL.TOL)
                keys, data, size = k2, d2, s2
        return out


def stack(points_letters):
    """letters of several points -> one dict with the union of index sets and values [n, K]."""
    out = LetterSet()
    dps = {getattr(L, 'dps', None) for L in points_letters}
    if len(dps) > 1:
        raise ValueError('stack: points computed in different precisions')
    out.dps = dps.pop()
    out.sizes = {}
    out.cond = np.array([float(np.max(getattr(L, 'cond', 1.0))) for L in points_letters])
    K = len(points_letters)
    for key in points_letters[0]:
        rank = points_letters[0][key][0].shape[1]
        keys = [np.array([pack(ix) for ix in L[key][0]], dtype=np.int64) if len(L[key][1]) else np.zeros(0, np.int64) for L in points_letters]
        allk = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
        val = np.zeros((len(allk), K), dtype=np.complex128 if out.dps is None else object)
        size = np.zeros((len(allk), K))
        for k, L in enumerate(points_letters):
            if len(keys[k]):
                val[np.searchsorted(allk, keys[k]), k] = L[key][1]
                sz = (getattr(L, 'sizes', None) or {}).get(key)
                if sz is not None and len(sz) == len(keys[k]):
                    size[np.searchsorted(allk, keys[k]), k] = sz
        out[key] = (unpack(allk, rank), val)
        out.sizes[key] = size
    return out
