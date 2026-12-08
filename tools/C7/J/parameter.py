"""Exact Taylor coefficients of the J8 density in one parameter of the background (IIA, C7/J).

Port of C7/IIB/parameter.py to the IIA engine (engine.py).  A background whose fields depend
on a parameter t (the graviphoton amplitude of the ABJM ellipsoid, the mass mu of thermal BMN) can have a density
that is a small difference of huge pieces, which floating point cannot resolve, and an exact point at t != 0 gives
only one value.  Here t is carried exactly:

* t is one more variable of the series (modulo p), never differentiated; the series run to degree N + K, so every
  coefficient x^a t^b with |a| <= N, b <= K is exact (K = `order`);
* the frame at the point is a series in t: h(t) = L D L^T modulo t^(K+1), the frame vectors E(t) D(t)^(-1/2);
* every leaf is then a polynomial of degree K in t, and the program (a polynomial of degree at most W in the
  leaves, W the largest number of letters in a term) is run at K W + 1 values of t; interpolation gives the
  coefficients t^0 .. t^K of every table exactly (the higher ones are not used).
  even=True (every table even in t, e.g. a background even under t -> -t up to signs of forms that come in pairs):
  K W / 2 + 1 values of t^2 and one more value as a check.
* rho(t)^(n(F2) - n(H)) and the measure sqrt|h| rho^-2 are series too; the epsilon terms carry sqrt|det h(0)|
  (their frame value does not depend on t).

    P = program.cached(tables)
    rep = evaluate(bg, point, tables, P, parameter=t, order=2)
    rep['J8'][b]           # the coefficient of t^b of J8 at the point, exact
    rep['integrand'][b]    # of sqrt|h| rho^-2 J8
    rep['groups'][b]       # {(parity, rho weight, n(H) + n(F4) mod 4, number of letters): value}
    rep['J8_imaginary_forms'][b]   # each table times i^(n(H) + n(F4)) (forms given real, physical ones imaginary)

multi=n: the values of t go through the IIB port's multi-value executor (C7/IIB/exec_nv.c, a copy of exec.c with
vectors of n residues; the program format is the same): the pairs are found once for n values of t.
"""
import time
from fractions import Fraction

import numpy as np
import sympy as sp

from . import background as G
from . import core
from . import engine as E
from . import letters
from . import program as JP

EMPTY = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.int64))


# -- series in t modulo t^(K+1) and p (int64 arrays of K + 1 residues)
def _red(q, p):
    q = Fraction(q)
    return q.numerator % p * pow(q.denominator, -1, p) % p


def one(K):
    out = np.zeros(K + 1, np.int64)
    out[0] = 1
    return out


def smul(a, b, K, p):
    out = np.zeros(K + 1, np.int64)
    for i in range(K + 1):
        if a[i]:
            out[i:] = (out[i:] + int(a[i]) * b[:K + 1 - i]) % p
    return out


def sinv(a, K, p):
    a0 = pow(int(a[0]), -1, p)
    out = np.zeros(K + 1, np.int64)
    out[0] = a0
    for k in range(1, K + 1):
        acc = sum(int(a[j]) * int(out[k - j]) for j in range(1, k + 1)) % p
        out[k] = (-a0 * acc) % p
    return out


def spow(x, q, K, p):
    """(1 + x)^q for a series x without constant term (q a Fraction)."""
    out, term, binom = one(K), one(K), Fraction(1)
    for k in range(1, K + 1):
        binom = binom * (Fraction(q) - k + 1) / k
        term = smul(term, x, K, p)
        out = (out + term * _red(binom, p)) % p
    return out


def sexp(x, K, p):
    """exp(x) for a series x without constant term."""
    out, term = one(K), one(K)
    for k in range(1, K + 1):
        term = smul(term, x, K, p) * pow(k, -1, p) % p
        out = (out + term) % p
    return out


def rows_times(X, e, K, p):
    """Rows of series X [n, K+1] times the series e."""
    out = np.zeros_like(X)
    for i in range(K + 1):
        if e[i]:
            out[:, i:] = (out[:, i:] + X[:, :K + 1 - i] * int(e[i])) % p
    return out


def vandermonde_inverse(taus, p):
    n = len(taus)
    M = [[pow(x, j, p) for j in range(n)] + [int(i == k) for k in range(n)] for i, x in enumerate(taus)]
    for c in range(n):
        piv = next(r for r in range(c, n) if M[r][c] % p)
        M[c], M[piv] = M[piv], M[c]
        inv = pow(M[c][c], -1, p)
        M[c] = [v * inv % p for v in M[c]]
        for r in range(n):
            if r != c and M[r][c]:
                f = M[r][c]
                M[r] = [(v - f * w) % p for v, w in zip(M[r], M[c])]
    return [row[n:] for row in M]


def letter_count(tables, names):
    """The largest number of letters in a term of these tables."""
    return max([0] + [len(x['m']) for n in names for x in tables[n]['terms']])


class _Base(G.Point):
    """background.Point with the parameter as one more series variable (set _t, _K before __init__)."""

    def __init__(self, bg, point, tables, max_derivatives=None, log=None, exact=True, orders=None):
        t, K = self._t, self._K
        self.bg, self.log = bg, log or (lambda *a: None)
        self.point = {s: sp.sympify(point[s]) if s in point else sp.Integer(0) for s in bg.x}
        self.point[t] = sp.Integer(0)
        metric = bg.h
        used = set().union(*(e.free_symbols for e in list(metric) + [bg.phi] + [v for comp in bg.forms.values() for v in comp.values()]))
        extra = used - set(bg.x) - {t}
        if extra:
            raise ValueError(f'symbols without a value: {sorted(map(str, extra))} (give them in `parameters`)')
        if t not in used:
            raise ValueError(f'the background does not depend on the parameter {t}')
        self.active = [s for s in bg.x if s in used] + [t]
        self.place = {bg.x.index(s): v for v, s in enumerate(self.active) if s in bg.x}    # t is never differentiated
        self.present = G.present_letters(bg)
        self.orders = dict(orders) if orders is not None else G.needed_orders(self.present, tables)
        if max_derivatives is not None:
            self.orders = {k: min(v, max_derivatives + (1 if k == 'P' else 0)) for k, v in self.orders.items()}
        self.N0 = max([self.orders.get('R', 0) + 2, self.orders.get('P', 1)] + [self.orders.get(k, 0) for k in ('H', 'F2', 'F4')])
        self.N = self.N0 + K
        self.basis = G.Basis(len(self.active), self.N)
        z = (0,) * (len(self.active) - 1)
        self.tcol = np.array([self.basis.index[z + (b,)] for b in range(K + 1)], dtype=np.int64)
        self.cache, self.root_cache = {}, {}
        self.exact_frame()


class Point(E.Point, _Base):
    """engine.Point (leaves straight from the series) with the parameter t as a series variable, t = 0 at the point."""

    def __init__(self, bg, point, tables, program, parameter, order, max_derivatives=None, log=None):
        self._t, self._K = sp.sympify(parameter), int(order)
        super().__init__(bg, point, tables, program, max_derivatives, log)

    def _need(self, node):                                   # every leaf is wanted to degree K in t
        node.need = max([self._K] + [self._need(child) + (1 if op == 'D' else 0) for op, child in node.children.items()])
        return node.need

    # -- modulo one prime
    def geometry(self, p):
        out = super().geometry(p)
        self.series_frame(p)
        return out

    def series_frame(self, p):
        """F[(mu, a)]: the frame vectors E(t) D(t)^(-1/2) as series in t (with the root of |D(0)| chosen in roots(p));
        the ratios rho(t)/rho(0) and measure(t)/measure(0)."""
        K, bg = self._K, self.bg
        ex = G.Expand(self.basis, p, self.point, self.active)
        zero = np.zeros(K + 1, np.int64)
        H = [[ex.full(ex(bg.h[a, b]))[self.tcol] % p if bg.h[a, b] != 0 else zero for b in range(10)] for a in range(10)]
        L = [[(one(K) if i == j else zero) for j in range(10)] for i in range(10)]
        D = [None] * 10
        for j in range(10):
            acc = H[j][j].copy()
            for k in range(j):
                if L[j][k].any():
                    acc = (acc - smul(smul(L[j][k], L[j][k], K, p), D[k], K, p)) % p
            D[j] = acc
            if D[j][0] != _red(self.D[j], p):
                raise ArithmeticError('the series frame does not agree with the frame at the point')
            dinv = sinv(D[j], K, p)
            for i in range(j + 1, 10):
                acc = H[i][j].copy()
                for k in range(j):
                    if L[i][k].any() and L[j][k].any():
                        acc = (acc - smul(smul(L[i][k], L[j][k], K, p), D[k], K, p)) % p
                L[i][j] = smul(acc, dinv, K, p) if acc.any() else zero
        Einv = [[None] * 10 for _ in range(10)]                       # L^-T (upper unitriangular)
        for col in range(10):
            for i in range(9, -1, -1):
                acc = one(K) * int(i == col)
                for k in range(i + 1, 10):
                    if L[k][i].any() and Einv[k][col].any():
                        acc = (acc - smul(L[k][i], Einv[k][col], K, p)) % p
                Einv[i][col] = acc
        roots = self.roots(p)
        inv_s, ratio = [], one(K)
        for a in range(10):
            x = D[a] * pow(int(D[a][0]), -1, p) % p
            x[0] = 0
            inv_s.append(spow(x, Fraction(-1, 2), K, p) * pow(roots[a], -1, p) % p)
            ratio = smul(ratio, spow(x, Fraction(1, 2), K, p), K, p)        # sqrt|det h(t)| / sqrt|det h(0)|
        self.F = {(mu, a): smul(Einv[mu][a], inv_s[a], K, p) for mu in range(10) for a in range(10) if Einv[mu][a].any()}
        self._mixing = any(mu != a for (mu, a) in self.F)
        c, u = ex(bg.phi)
        dphi = u[self.tcol] % p
        dphi[0] = 0                                                     # phi(t) - phi(0) at the point
        self.rratio = sexp(dphi * 2 % p * pow(3, -1, p) % p, K, p)      # rho = exp(2 phi/3)
        self.mratio = smul(ratio, sexp((p - dphi) * 4 % p * pow(3, -1, p) % p, K, p), K, p)   # sqrt|h| rho^-2 = sqrt|h| exp(-4 phi/3)

    def frame_series(self, keys, values, rank, p, root):
        """Coordinate components (values [n, K+1]) -> the Euclidean frame of the tables, as series in t."""
        K = self._K
        data = values.reshape(len(keys), K + 1) % p
        for i in range(rank):
            index = (keys >> np.int64(4 * i)) & 15
            nk, nd = [], []
            for mu in range(10):
                rows = np.flatnonzero(index == mu)
                if not len(rows):
                    continue
                for a in range(10):
                    e = self.F.get((mu, a))
                    if e is not None:
                        nk.append((keys[rows] & ~np.int64(15 << (4 * i))) | np.int64(a << (4 * i)))
                        nd.append(rows_times(data[rows], e, K, p))
            if not nk:
                return np.zeros(0, np.int64), np.zeros((0, K + 1), np.int64)
            keys, data = G.combine(np.concatenate(nk), np.concatenate(nd), p)
        if rank and self.lorentzian:
            powers = np.array([pow((p - root) % p, k, p) for k in range(4)], dtype=np.int64)
            n0 = sum((((keys >> np.int64(4 * i)) & 15) == 0).astype(np.int64) for i in range(rank))
            data = data * powers[n0 % 4][:, None] % p
        keep = data.any(axis=1)
        return keys[keep], data[keep]

    def reduced(self, p):
        """engine.Point.reduced with every leaf value a series in t ([n, K+1]: the coefficients of x^0 t^b)."""
        B = self.basis
        fields, gamma, hinv, began = self.geometry(p)
        out = {}
        mixing = self._mixing
        kernel = letters.Kernel(B, self.place)
        conn = kernel.connection(gamma, max(self.N - 1, 0), np.int64)
        tcol = self.tcol

        def walk(node, keys, data, rank, r):
            if node.leaves:
                values = data[:, tcol] % p
                if r >= 2 and mixing:
                    parts = G.expand_slots(keys, rank, r)
                    leaf = (np.concatenate([k for k, _ in parts]), np.concatenate([values if s > 0 else (p - values) % p for _, s in parts]), rank)
                else:
                    leaf = (keys, values.copy(), rank)
                for k in node.leaves:
                    out[k] = leaf
            for op, child in node.children.items():
                if not len(keys):
                    continue
                if op == 'D':
                    k2, d2, _ = kernel.covariant(conn, keys, data, rank, r, child.need + 1, p)
                    walk(child, k2, d2, rank + 1, r)
                elif op[0] == 'X' and op[1] >= rank - r:
                    k2, d2 = E.trace_slot(B, p, keys, data, rank, r, op[1], child.need, hinv)
                    walk(child, k2, d2, rank - 2, r - 1)
                elif op[0] == 'T' and r:
                    continue
                else:
                    i, j = (0, op[1]) if op[0] == 'X' else (op[1], op[2])
                    k2, d2 = E.trace(B, p, keys, data, i, j, child.need, hinv)
                    walk(child, k2, d2, rank - 2, r)

        for label, (comp, n, k) in fields.items():
            root = self.tries.get(label)
            if root is None or not comp:
                continue
            if root.need > n:
                raise ArithmeticError(f'{label}: the series are valid to degree {n}, {root.need} are wanted')
            r = G.RANK[label] if label in ('H', 'F2', 'F4') else 0
            if r:
                comp = {ix: v for ix, v in comp.items() if all(ix[x] < ix[x + 1] for x in range(r - 1))}
            keys = np.array([G.pack(ix) for ix in comp], dtype=np.int64)
            data = np.stack([v[:B.count[root.need]] for v in comp.values()])
            keys, data = G.combine(keys, data, p)
            walk(root, keys, data, G.RANK[label] + k, r)
            self.log(f'  prime {p}: leaves of {label}, {time.process_time() - began:.1f} s')
        return out

    def stored(self, p, root):
        """[(keys, values [n, K+1], rank) or None] in the program's order, in the frame of the tables."""
        if self.cache.get('p') != p:
            self.cache = {'p': p, 'reduced': self.reduced(p)}
        out = [None] * len(self.program.leaves)
        for k, (keys, values, rank) in self.cache['reduced'].items():
            fk, fv = self.frame_series(keys, values, rank, p, root)
            if len(fk):
                out[k] = (fk, fv, rank)
        return out

    def leaves_at(self, stored, tau, p):
        K = self._K
        pw = np.array([pow(int(tau), b, p) for b in range(K + 1)], dtype=np.int64)
        out = []
        for k, item in enumerate(stored):
            if item is None:
                out.append(EMPTY)
                continue
            keys, fv, rank = item
            v = np.zeros(len(fv), np.int64)
            for b in range(K + 1):
                if pw[b]:
                    v = (v + fv[:, b] * pw[b]) % p
            keep = v != 0
            out.append(JP.pack_leaf(keys[keep].astype(np.uint64), v[keep], rank, self.program.leaf_groups[k]) if keep.any() else EMPTY)
        return out


    def leaves_multi(self, stored, taus, p):
        """The leaves at all the values taus at once, values [n, len(taus)] (C7.IIB.multi.run_multi)."""
        K, nv = self._K, len(taus)
        pw = np.array([[pow(int(t), b, p) for t in taus] for b in range(K + 1)], dtype=np.int64)
        out = []
        for k, item in enumerate(stored):
            if item is None:
                out.append((EMPTY[0], EMPTY[1], np.zeros((0, nv), np.int64)))
                continue
            keys, fv, rank = item
            v = np.zeros((len(fv), nv), np.int64)
            for b in range(K + 1):
                v = (v + fv[:, b:b + 1] * pw[b][None, :] % p) % p
            keep = v.any(axis=1)
            out.append(JP.pack_leaf(keys[keep].astype(np.uint64), v[keep], rank, self.program.leaf_groups[k]) if keep.any()
                       else (EMPTY[0], EMPTY[1], np.zeros((0, nv), np.int64)))
        return out


def _gauss(re, im, k):
    """(re + i im) i^k."""
    for _ in range(k % 4):
        re, im = -im, re
    return re, im


def evaluate(bg, point, tables, program, parameter, order, primes=None, min_primes=3, max_primes=60, even=False,
             max_derivatives=None, log=None, threads=None, multi=None):
    """The coefficients t^0 .. t^order of the J8 density at the point, exactly (see the module text)."""
    began = time.process_time()
    log = log or (lambda *a: None)
    P = Point(bg, point, tables, program, parameter, order, max_derivatives, log)
    K = P._K
    live = sorted({j for j, name in enumerate(program.tables) if set(core.parse_sector(tables[name]['sector'])) <= P.present})
    names = [program.tables[j] for j in live]
    W = letter_count(tables, names)
    taus = list(range(K * W // 2 + 1)) + [123457] if even else list(range(K * W + 1))
    log(f'parameter {P._t} to order {K}: series of {P.basis.M} monomials ({len(P.active)} variables, degree {P.N}); '
        f'program at {len(taus)} values (at most {W} letters in a term)')
    primes = list(primes or G.usable_primes(P, max_primes + 10))
    odd_term = np.asarray(program.odd, bool)
    table_of = np.asarray(program.table)
    keyof = {}
    for name in names:
        c = core.parse_sector(tables[name]['sector'])
        keyof[name] = (name.rsplit('.', 1)[1], c.get('F2', 0) - c.get('H', 0), (c.get('H', 0) + c.get('F4', 0)) % 4, sum(c.values()))
    group_keys = sorted(set(keyof.values()))
    gindex = {g: i for i, g in enumerate(group_keys)}
    tab_group = np.full(len(program.tables), -1, np.int64)
    for j, name in zip(live, names):
        tab_group[j] = gindex[keyof[name]]
    res = {(g, b): ([], []) for g in group_keys for b in range(K + 1)}
    mres, rres = {b: [] for b in range(K + 1)}, {b: [] for b in range(K + 1)}
    used, prev, exact = [], {}, {}
    timing = dict(leaves_s=0.0, runs_s=0.0, runs=0)
    from C7.A import sectors as SE
    for p in primes:
        if len(used) >= max_primes:
            break
        root = int(SE.root_of_minus_one(p))
        try:
            both = []
            for r in (root, p - root):
                t0 = time.time()
                stored = P.stored(p, r)
                oddf = P.eps_factor(p) % p
                timing['leaves_s'] += time.time() - t0
                t0 = time.time()
                coef = np.array([c.numerator % p * pow(c.denominator, -1, p) % p for c in program.coefficient], dtype=np.int64)
                T = np.zeros((len(taus), len(group_keys)), np.int64)
                runs = []
                if multi:                                                 # value sets in one run each, at most `multi` wide
                    from ..IIB import multi as MU
                    for lo in range(0, len(taus), multi):
                        chunk = taus[lo:lo + multi]
                        V = MU.run_multi(program, P.leaves_multi(stored, chunk, p), p, threads=threads)
                        runs += [V[:, j] for j in range(len(chunk))]
                else:
                    runs = (JP.run(program, P.leaves_at(stored, tau, p), p, threads=threads) for tau in taus)
                for jt, v in enumerate(runs):
                    v = np.where(odd_term, v * ((p - r) * oddf % p) % p, v)
                    per_table = np.zeros(len(program.tables), np.int64)
                    np.add.at(per_table, table_of, coef * v % p)
                    per_table %= p
                    sel = tab_group >= 0
                    np.add.at(T[jt], tab_group[sel], per_table[sel])
                    timing['runs'] += 1
                T %= p
                timing['runs_s'] += time.time() - t0
                C = np.zeros((K + 1, len(group_keys)), np.int64)
                if even:
                    n = len(taus) - 1
                    Vinv = vandermonde_inverse([x * x % p for x in taus[:n]], p)
                    Q = [sum(T[j] * Vinv[m][j] % p for j in range(n)) % p for m in range(n)]
                    uc = taus[-1] * taus[-1] % p
                    if np.any(sum(Q[m] * pow(uc, m, p) % p for m in range(n)) % p != T[-1]):
                        raise ValueError('even=True, but the density is not even in the parameter')
                    for m in range(min(n, K // 2 + 1)):
                        C[2 * m] = Q[m]
                else:
                    Vinv = vandermonde_inverse(taus, p)
                    for b in range(K + 1):
                        for j in range(len(taus)):
                            C[b] = (C[b] + T[j] * Vinv[b][j]) % p
                both.append(C)
        except ZeroDivisionError as e:
            log(f'prime {p} skipped: {e}')
            continue
        half, inv = pow(2, -1, p), pow(2 * root, -1, p)
        for b in range(K + 1):
            for g, i in gindex.items():
                x, y = int(both[0][b][i]), int(both[1][b][i])
                res[g, b][0].append((x + y) * half % p)
                res[g, b][1].append((x - y) * inv % p)
            mres[b].append(int(P.mratio[b]))
            rres[b].append(int(P.rratio[b]))
        used.append(p)
        log(f'prime {p}: {len(used)} primes, {time.process_time() - began:.1f} CPU s, leaves {timing["leaves_s"]:.1f} s, '
            f'runs {timing["runs_s"]:.1f} s ({timing["runs"]})')
        if len(used) < min_primes:
            continue
        done = True
        items = [(('g',) + k, parts) for k, parts in res.items()] + [(('m', b), (mres[b], [0] * len(used))) for b in range(K + 1)] \
            + [(('r', b), (rres[b], [0] * len(used))) for b in range(K + 1)]
        for key, parts in items:
            now = tuple(core.rational(*core.crt(part, used)) for part in parts)
            if all(v is not None for v in now) and prev.get(key) == now:
                exact[key] = now
            else:
                exact.pop(key, None)
                done = False
            prev[key] = now
        if done:
            break
    else:
        if len(used) < max_primes:
            raise ArithmeticError(f'the values did not settle ({len(used)} primes)')
    missing = [k for k in prev if k not in exact]
    if missing:
        raise ArithmeticError(f'{len(missing)} values did not settle with {len(used)} primes')

    def q(f):
        return sp.Rational(f.numerator, f.denominator)
    sq = sp.sqrt(P.det)
    rr = [q(exact['r', b][0]) for b in range(K + 1)]                     # rho(t)/rho(0)
    mr = [q(exact['m', b][0]) for b in range(K + 1)]                     # measure(t)/measure(0)

    def ser_pow(s, w):                                                  # (series with s[0] = 1)^w, exact
        tt = sp.Symbol('_t')
        e = sp.series(sum(c * tt ** b for b, c in enumerate(s)) ** w, tt, 0, K + 1).removeO()
        return [sp.expand(e).coeff(tt, b) for b in range(K + 1)]

    def conv(a, c):
        return [sp.expand(sum(a[j] * c[b - j] for j in range(b + 1))) for b in range(K + 1)]
    groups, imag = {b: {} for b in range(K + 1)}, [sp.Integer(0)] * (K + 1)
    J8 = [sp.Integer(0)] * (K + 1)
    for g in group_keys:
        parity, w, kf, nl = g
        raw = [q(exact[('g', g, b)][0]) + sp.I * q(exact[('g', g, b)][1]) for b in range(K + 1)]
        rot = []
        for b in range(K + 1):
            a, c = _gauss(exact[('g', g, b)][0], exact[('g', g, b)][1], kf)
            rot.append(q(a) + sp.I * q(c))
        weight = ser_pow(rr, w) if w else [sp.Integer(1)] + [sp.Integer(0)] * K
        scale = P.rho0 ** w / (sq if parity == 'odd' else 1)
        full, full_rot = conv(raw, weight), conv(rot, weight)
        for b in range(K + 1):
            v = sp.expand(full[b] * scale)
            groups[b][g] = v
            J8[b] += v
            imag[b] += full_rot[b] * scale
    integ = conv(J8, mr)
    tidy = lambda v: sp.radsimp(sp.together(v)) if not sp.sympify(v).is_Rational else sp.sympify(v)   # noqa: E731
    return dict(J8={b: tidy(J8[b]) for b in range(K + 1)}, J8_imaginary_forms={b: tidy(imag[b]) for b in range(K + 1)},
                integrand={b: tidy(integ[b] * P.measure0) for b in range(K + 1)}, measure0=P.measure0, measure_ratio=mr,
                rho0=P.rho0, rho_ratio=rr, groups=groups, primes=used, parameter=str(P._t), order=K, values=len(taus),
                letters=W, monomials=P.basis.M, variables=[str(s) for s in P.active], series_degree=P.N,
                leaves_s=round(timing['leaves_s'], 1), runs_s=round(timing['runs_s'], 1), runs=timing['runs'],
                total_cpu_s=round(time.process_time() - began, 2))
