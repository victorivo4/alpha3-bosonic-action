"""Two-derivative type IIB equations in the reference conventions (conventions/CONVENTIONS.md), checked on a background given in coordinates.

Conventions (those of the T-duality computation, conventions/CONVENTIONS.md section 3; the equations below are the
equations of the two-derivative action S0 of section 3.3 there, written in real fields):
  Einstein-frame metric g (mostly plus, time = coordinate 0), dilaton phi, axion chi, tau = chi + i e^{-phi},
  H = dB, F3 = dC2, Ft3 = F3 - chi H, F5 = dC4 + (B ^ F3 - C2 ^ H)/2 = *F5,
  Hodge star: (*A)_J = eps_{I J} A^I (I = complement of J, both sorted), eps_{0..9} = -sqrt(-g).
  P = (dphi + i e^phi dchi)/2,  G = e^{phi/2} Ft3 - i e^{-phi/2} H,  Q = -e^phi dchi/2.
Equations (all must vanish):
  SD    = F5 - *F5
  BI5   = dF5 - H ^ F3
  E_C2  = d(e^phi *Ft3) + H ^ F5
  E_B   = d(e^{-phi} *H - e^phi chi *Ft3) - F3 ^ F5
  E_phi = box phi - e^{2phi}(dchi)^2 - (e^phi Ft3.Ft3 - e^{-phi} H.H)/12
  E_chi = nabla_m(e^{2phi} d^m chi) + e^phi Ft3.H/6
  E_mn  = R_mn - [ dphi dphi/2 + e^{2phi} dchi dchi/2 + (e^{-phi} HH_mn + e^phi FtFt_mn)/4
                   - g_mn (e^{-phi} H.H + e^phi Ft.Ft)/48 + F5F5_mn/96 - g_mn F5.F5/960 ]
  (A.B = full contraction without 1/p!;  XX_mn = X_m.. X_n..;  R_mn > 0 on spheres.)
In the complex letters the Einstein equation reads
  R_mn = P_m Pb_n + Pb_m P_n + (G_m.. Gb_n.. + c.c.)/8 - g_mn G.Gb/48 + F5F5_mn/96.

Method: every input function is differentiated symbolically (sympy) and evaluated with mpmath at a point; all tensor
algebra is then done numerically at `dps` digits with sparse forms.  Nothing is simplified symbolically, so the
check does not depend on sympy's simplifier.  Residuals are reported relative to the largest single term.
"""
import itertools

import mpmath as mp
import sympy as sp


def perm_sign(q):
    s = 1
    q = list(q)
    for a in range(len(q)):
        for b in range(a + 1, len(q)):
            if q[a] > q[b]:
                s = -s
            elif q[a] == q[b]:
                return 0
    return s


def canon(form):
    """{any index order: value} -> {sorted indices: value} (sympy or numbers), zeros dropped."""
    out = {}
    for ix, v in form.items():
        s = perm_sign(ix)
        if s == 0:
            continue
        k = tuple(sorted(ix))
        out[k] = out.get(k, 0) + s * v
    return {k: v for k, v in out.items() if v != 0}


def ext_d(form, X):
    """exterior derivative of a sympy form {sorted: expr}: (dA)_{m I} = d_m A_I - ..."""
    out = {}
    for I, v in form.items():
        for m in range(len(X)):
            if m in I:
                continue
            dv = sp.diff(v, X[m])
            if dv == 0:
                continue
            K = (m,) + I
            k = tuple(sorted(K))
            out[k] = out.get(k, 0) + perm_sign(K) * dv
    return {k: v for k, v in out.items() if v != 0}


def wedge(A, B):
    out = {}
    for I, a in A.items():
        for J, b in B.items():
            if set(I) & set(J):
                continue
            K = I + J
            k = tuple(sorted(K))
            out[k] = out.get(k, 0) + perm_sign(K) * a * b
    return {k: v for k, v in out.items() if v != 0}


def scale(A, c):
    return {k: c * v for k, v in A.items()}


def add(*forms):
    out = {}
    for A in forms:
        for k, v in A.items():
            out[k] = out.get(k, 0) + v
    return out


def ordered(A):
    """{sorted: v} -> {every ordering: signed v}."""
    out = {}
    for I, v in A.items():
        for q in itertools.permutations(range(len(I))):
            out[tuple(I[j] for j in q)] = perm_sign(q) * v
    return out


def transform(T, mats):
    """T: {ordered index tuple: v}; mats[s] = sparse rows {old index: [(new index, coefficient)]} applied to slot s
    (None = slot untouched)."""
    for s, M in enumerate(mats):
        if M is None:
            continue
        new = {}
        for ix, v in T.items():
            for i, c in M.get(ix[s], ()):
                k = ix[:s] + (i,) + ix[s + 1:]
                new[k] = new.get(k, 0) + c * v
        T = new
    return T


def rows(M, n=10):
    """matrix M[i][a] -> {a: [(i, M[i][a])]} (used to raise: A^i = M^{i a} A_a)."""
    out = {}
    for a in range(n):
        for i in range(n):
            if M[i, a] != 0:
                out.setdefault(a, []).append((i, M[i, a]))
    return out


def sorted_part(T):
    return {k: v for k, v in T.items() if all(k[j] < k[j + 1] for j in range(len(k) - 1)) and v != 0}


class Check:
    def __init__(self, X, g, phi=0, chi=0, B=None, C2=None, F5=None, H3=None, F3=None, dps=40):
        """X: ten symbols (time first).  g: sympy 10x10.  B, C2: {(a, b): expr} potentials (or give H3 / F3
        directly as closed forms).  F5: {(a, b, c, d, e): expr}, the complete five-form."""
        self.X = list(X)
        self.g = sp.Matrix(g)
        self.phi, self.chi = sp.sympify(phi), sp.sympify(chi)
        self.H = canon(H3) if H3 is not None else ext_d(canon(B or {}), self.X)
        self.F3 = canon(F3) if F3 is not None else ext_d(canon(C2 or {}), self.X)
        self.F5 = canon(F5 or {})
        self.dps = dps

    # ---------------------------------------------------------------- numeric evaluation of the inputs
    def _num(self, expr, at):
        expr = sp.sympify(expr)
        if expr == 0:
            return mp.mpf(0)
        f = sp.lambdify(self.X, expr, 'mpmath')
        return mp.mpf(f(*at)) if not isinstance(f(*at), mp.mpc) else f(*at)

    def run(self, point, verbose=True):
        """point: {symbol: value}.  Returns {equation: (largest residual, largest single term)}."""
        mp.mp.dps = self.dps
        X = self.X
        at = [mp.mpf(sp.Rational(point.get(s, 0)).p) / mp.mpf(sp.Rational(point.get(s, 0)).q)
              if sp.sympify(point.get(s, 0)).is_Rational else mp.mpf(sp.N(point.get(s, 0), self.dps + 10)) for s in X]
        N = lambda e: self._num(e, at)                                             # noqa: E731
        active = [m for m in range(10) if any(sp.sympify(e).has(X[m]) for e in
                  list(self.g) + [self.phi, self.chi] + list(self.H.values()) + list(self.F3.values()) + list(self.F5.values()))]
        Z = mp.mpf(0)
        g = mp.matrix(10, 10)
        dg = {m: mp.matrix(10, 10) for m in range(10)}
        ddg = {(m, n): mp.matrix(10, 10) for m in range(10) for n in range(10)}
        for a in range(10):
            for b in range(a, 10):
                e = self.g[a, b]
                if e == 0:
                    continue
                g[a, b] = g[b, a] = N(e)
                for m in active:
                    de = sp.diff(e, X[m])
                    if de == 0:
                        continue
                    dg[m][a, b] = dg[m][b, a] = N(de)
                    for n in active:
                        if n < m:
                            continue
                        dde = sp.diff(de, X[n])
                        if dde != 0:
                            v = N(dde)
                            ddg[(m, n)][a, b] = ddg[(m, n)][b, a] = v
                            ddg[(n, m)][a, b] = ddg[(n, m)][b, a] = v
        gi = g ** -1
        for a in range(10):
            for b in range(10):
                if g[a, b] == 0 and abs(gi[a, b]) < mp.mpf(10) ** (-self.dps + 8):
                    pass
        # clean the inverse: exact zeros where the metric block structure forces them
        blocks = self._blocks()
        for a in range(10):
            for b in range(10):
                if blocks[a] != blocks[b]:
                    gi[a, b] = Z
        dgi = {m: -(gi * dg[m] * gi) for m in active}
        for m in active:
            for a in range(10):
                for b in range(10):
                    if blocks[a] != blocks[b]:
                        dgi[m][a, b] = Z
        detg = mp.det(g)
        sq = mp.sqrt(abs(detg))
        dsq = {m: sq * sum(gi[a, b] * dg[m][b, a] for a in range(10) for b in range(10)) / 2 for m in active}
        self.lorentzian = detg < 0

        # ---- Ricci
        def Glow(d, a, b, der=None):                                        # Gamma_{d a b} (or its derivative)
            if der is None:
                return (dg[b][d, a] + dg[a][d, b] - dg[d][a, b]) / 2 if True else 0
            k = der
            return (ddg[(k, b)][d, a] + ddg[(k, a)][d, b] - ddg[(k, d)][a, b]) / 2
        for m in range(10):
            if m not in dg:
                dg[m] = mp.matrix(10, 10)
        zero = mp.matrix(10, 10)
        dgm = [dg[m] if m in active else zero for m in range(10)]
        Gl = [[[(dgm[b][d, a] + dgm[a][d, b] - dgm[d][a, b]) / 2 for b in range(10)] for a in range(10)] for d in range(10)]
        Gu = [[[sum(gi[c, d] * Gl[d][a][b] for d in range(10) if gi[c, d] != 0) for b in range(10)] for a in range(10)] for c in range(10)]
        self.Gu = Gu

        def dGu(k, c, a, b):                                                # d_k Gamma^c_ab
            if k not in active:
                return Z
            t = Z
            for d in range(10):
                if dgi[k][c, d] != 0:
                    t += dgi[k][c, d] * Gl[d][a][b]
                if gi[c, d] != 0:
                    t += gi[c, d] * Glow(d, a, b, k)
            return t
        trG = [sum(Gu[k][k][m] for k in range(10)) for m in range(10)]     # Gamma^k_{k m}
        dtrG = [[sum(dGu(n, k, k, m) for k in range(10)) if n in active else Z for n in range(10)] for m in range(10)]
        Ric = mp.matrix(10, 10)
        for m in range(10):
            for n in range(m, 10):
                t = sum(dGu(k, k, m, n) for k in active) - dtrG[m][n]
                t += sum(trG[l] * Gu[l][m][n] for l in range(10))
                t -= sum(Gu[k][n][l] * Gu[l][m][k] for k in range(10) for l in range(10) if Gu[k][n][l] != 0)
                Ric[m, n] = Ric[n, m] = t
        self.Ric, self.gnum, self.ginv = Ric, g, gi

        # ---- scalars
        def jet(e):
            e = sp.sympify(e)
            v = N(e)
            d1 = [N(sp.diff(e, X[m])) if m in active else Z for m in range(10)]
            d2 = [[N(sp.diff(e, X[m], X[n])) if (m in active and n in active) else Z for n in range(10)] for m in range(10)]
            return v, d1, d2
        ph, dph, ddph = jet(self.phi)
        ch, dch, ddch = jet(self.chi)
        eph = mp.exp(ph)

        def box(d1, d2):
            return sum(gi[m, n] * (d2[m][n] - sum(Gu[k][m][n] * d1[k] for k in range(10))) for m in range(10) for n in range(10) if gi[m, n] != 0)

        def dot1(u, v):
            return sum(gi[m, n] * u[m] * v[n] for m in range(10) for n in range(10) if gi[m, n] != 0)

        # ---- forms
        def numform(A, der=None):
            out = {}
            for k, e in A.items():
                e = sp.diff(e, X[der]) if der is not None else e
                if e != 0:
                    v = N(e)
                    if v != 0:
                        out[k] = v
            return out
        H, F3, F5 = numform(self.H), numform(self.F3), numform(self.F5)
        dH = {m: numform(self.H, m) for m in active}
        dF3 = {m: numform(self.F3, m) for m in active}
        R_gi = rows(gi)
        R_dgi = {m: rows(dgi[m]) for m in active}

        def up(A, q):
            return sorted_part(transform(ordered(A), [R_gi] * q)) if A else {}

        def dup(A, dA, q, m):
            """d_m of the all-upper components."""
            T = {}
            if A:
                oA = ordered(A)
                for s in range(q):
                    mats = [R_gi] * q
                    mats[s] = R_dgi[m]
                    for k, v in transform(oA, mats).items():
                        T[k] = T.get(k, 0) + v
            if dA:
                for k, v in transform(ordered(dA), [R_gi] * q).items():
                    T[k] = T.get(k, 0) + v
            return sorted_part(T)

        sgn_t = -1                                                          # eps_{0..9} = -sqrt|g|

        def star_up(Aup, q, weight):
            """(*A)_J = eps_{IJ} A^I from the upper components."""
            out = {}
            for I, v in Aup.items():
                J = tuple(x for x in range(10) if x not in I)
                out[J] = sgn_t * perm_sign(I + J) * weight * v
            return out

        def full(A, Bup, q):
            return mp.factorial(q) * sum(v * Bup.get(k, 0) for k, v in A.items())

        def stress(A, Bup, q):
            """A_{m J} B^{n J} g_{n k}, as a matrix."""
            M = mp.matrix(10, 10)
            a_by = {}
            for I, v in A.items():
                for j, mu in enumerate(I):
                    a_by.setdefault(I[:j] + I[j + 1:], []).append((mu, (-1) ** j * v))
            b_by = {}
            for I, v in Bup.items():
                for j, mu in enumerate(I):
                    b_by.setdefault(I[:j] + I[j + 1:], []).append((mu, (-1) ** j * v))
            for J, la in a_by.items():
                for mu, va in la:
                    for nu, vb in b_by.get(J, ()):
                        M[mu, nu] += va * vb
            M = M * g                                                       # lower the second index
            return M * mp.factorial(q - 1)

        Ft = {k: F3.get(k, 0) - ch * H.get(k, 0) for k in set(F3) | set(H)}
        dFt = {m: {k: dF3[m].get(k, 0) - ch * dH[m].get(k, 0) - dch[m] * H.get(k, 0) for k in set(F3) | set(H)} for m in active}
        Hup, Ftup, F5up = up(H, 3), up(Ft, 3), up(F5, 5)
        HH, FF, HF = full(H, Hup, 3), full(Ft, Ftup, 3), full(Ft, Hup, 3)
        res = {}

        def rec(name, values, terms):
            values = [abs(v) for v in values] or [Z]
            terms = [abs(v) for v in terms] or [Z]
            res[name] = (max(values), max(terms))

        # self-duality
        st5 = star_up(F5up, 5, sq)
        keys = set(F5) | set(st5)
        rec('SD: F5 - *F5', [F5.get(k, 0) - st5.get(k, 0) for k in keys], list(F5.values()))
        # Bianchi (symbolic derivative, numeric value)
        dF5 = numform(ext_d(self.F5, X))
        HF3 = wedge(H, F3)
        keys = set(dF5) | set(HF3)
        rec('BI5: dF5 - H^F3', [dF5.get(k, 0) - HF3.get(k, 0) for k in keys], list(dF5.values()) + list(HF3.values()))
        nb = lambda form: numform(ext_d(form, X))                                  # noqa: E731
        rec('dH', list(nb(self.H).values()), list(H.values()))
        rec('dF3', list(nb(self.F3).values()), list(F3.values()))

        # three-form equations:  d(w *W) for W = Ft or H with scalar weights
        def dstar(W, dW, Wup, w, dw):
            """d( w * (*W) ) as an 8-form; w scalar value, dw its gradient."""
            out = {}
            for m in active:
                dWup = dup(W, dW[m], 3, m)
                keys = set(Wup) | set(dWup)
                for I in keys:
                    val = (dw[m] * sq + w * dsq[m]) * Wup.get(I, 0) + w * sq * dWup.get(I, 0)   # d_m (w sqrt g W^I)
                    if val == 0 or m not in I:
                        continue                                                            # d_m (*)_J needs m not in J
                    J = tuple(x for x in range(10) if x not in I)
                    c = sgn_t * perm_sign(I + J) * val
                    K = (m,) + J
                    k = tuple(sorted(K))
                    out[k] = out.get(k, 0) + perm_sign(K) * c
            return out
        dW1 = dstar(Ft, dFt, Ftup, eph, [eph * dph[m] for m in range(10)])
        HF5 = wedge(H, F5)
        keys = set(dW1) | set(HF5)
        rec('E_C2: d(e^phi *Ft3) + H^F5', [dW1.get(k, 0) + HF5.get(k, 0) for k in keys], list(dW1.values()) + list(HF5.values()))
        dW2a = dstar(H, dH, Hup, 1 / eph, [-dph[m] / eph for m in range(10)])
        dW2b = dstar(Ft, dFt, Ftup, eph * ch, [eph * (dph[m] * ch + dch[m]) for m in range(10)])
        F3F5 = wedge(F3, F5)
        keys = set(dW2a) | set(dW2b) | set(F3F5)
        rec('E_B: d(e^-phi *H - e^phi chi *Ft3) - F3^F5', [dW2a.get(k, 0) - dW2b.get(k, 0) - F3F5.get(k, 0) for k in keys],
            list(dW2a.values()) + list(dW2b.values()) + list(F3F5.values()))
        # scalars
        t = [box(dph, ddph), -eph ** 2 * dot1(dch, dch), -(eph * FF - HH / eph) / 12]
        rec('E_phi', [sum(t)], t)
        t = [eph ** 2 * (box(dch, ddch) + 2 * dot1(dph, dch)), eph * HF / 6]
        rec('E_chi', [sum(t)], t)
        # Einstein
        HHmn, FFmn, F5mn = stress(H, Hup, 3), stress(Ft, Ftup, 3), stress(F5, F5up, 5)
        F55 = full(F5, F5up, 5)
        vals, terms = [], []
        self.Tmn = mp.matrix(10, 10)
        for m in range(10):
            for n in range(10):
                T = (dph[m] * dph[n] / 2 + eph ** 2 * dch[m] * dch[n] / 2 + (HHmn[m, n] / eph + eph * FFmn[m, n]) / 4
                     - g[m, n] * (HH / eph + eph * FF) / 48 + F5mn[m, n] / 96 - g[m, n] * F55 / 960)
                self.Tmn[m, n] = T
                vals.append(Ric[m, n] - T)
                terms += [Ric[m, n], T]
        rec('E_mn: Einstein', vals, terms)
        rec('F5.F5 (must vanish)', [F55], [mp.factorial(5) * v * F5up.get(k, 0) for k, v in F5.items()])
        # invariants of the letters (frame independent)
        PP = sum(gi[m, n] * (dph[m] + 1j * eph * dch[m]) * (dph[n] - 1j * eph * dch[n]) for m in range(10) for n in range(10)) / 4
        GGb = eph * FF + HH / eph
        GG = eph * FF - HH / eph - 2j * HF
        Rs = sum(gi[m, n] * Ric[m, n] for m in range(10) for n in range(10))
        self.invariants = {'P.Pb': PP, 'G.Gb': GGb, 'G.G': GG, 'Ricci scalar': Rs,
                           'F5F5_mn F5F5^mn': sum((gi * F5mn * gi * F5mn.T)[k, k] for k in range(10)),
                           'e^phi': eph, 'chi': ch, 'sqrt|g|': sq}
        if verbose:
            for k, (r, s) in res.items():
                print(f'  {k:44s} residual {mp.nstr(r, 3):>10s}   largest term {mp.nstr(s, 6)}')
        return res

    def _blocks(self):
        """connected components of the metric's sparsity pattern (so that exact zeros of the inverse stay zero)."""
        comp = list(range(10))

        def find(a):
            while comp[a] != a:
                a = comp[a]
            return a
        for a in range(10):
            for b in range(a + 1, 10):
                if self.g[a, b] != 0:
                    comp[find(a)] = find(b)
        return [find(a) for a in range(10)]


def worst(res, skip=()):
    """largest residual / largest term over all equations (0/0 counted as 0)."""
    w = mp.mpf(0)
    for k, (r, s) in res.items():
        if k in skip:
            continue
        w = max(w, r / s if s != 0 else r)
    return w
