"""The thermal BMN background at quadratic order in the mass (type IIA), following
Santos (arXiv:2610.02305), with g = r_h = 1 and v2 = 0 (the SO(9) 44 that
drops out of the integrated first variation).

Base: the black D0 brane in the h frame (h = exp(-2 phi/3) g_string),
    h = -(u^7 - 1) dt^2 + u^7/(u^7 - 1) du^2 + u^2 [dzeta^2/(1 - zeta^2) + zeta^2 dOmega_2 + (1 - zeta^2) dOmega_5],
    rho = exp(2 phi/3) = u^(-7/2),  C1 = (u^7 - 1) dt (F2 = 7 u^6 du ^ dt).
Order mu (mu = mu-bar of Santos, arXiv:2610.02305):  B2 = mu b W, W = zeta^3 vol(S^2), b = 2 u^-3 Y,  C3 = -mu C dt ^ W,
    F4 = mu [b W ^ F2 - d(C dt ^ W)],   C(u) = int_1^u 2 s^3 Y.
Order mu^2: the h-frame components times exp(mu^2 delta): tt 2a + h2/3, uu 2z + h2/3, zeta zeta h2/3, S^2 -2 h2/3,
    S^5 h2/3;  phi -> phi - mu^2 h2/2;  F2 += mu^2 {[7 u^6 (a + z) + 4 zeta^2 u^3 Y^2] du ^ dt + 2 zeta D dzeta ^ dt},
    h2 = 4 zeta^2 u^-3 Y^2,  D(u) = int_1^u 4 s^3 Y^2.
Y solves [(u^5 - u^-2) Y']' + 3 u^3 Y = 0, regular at the horizon, Y ~ 1/u (source normalisation);
z = K/(u^7 - 1), K = int_1^u [(2/9)(s^7 - 1) s^-2 Y'^2 - (2/3) s^3 Y^2],  a = -z - int_u^inf (4/9) s^-2 Y'^2.

The profiles are special functions; around a point u0 they are given to the evaluator as Taylor polynomials in
(u - u0) of degree DEGREE (exact to that degree; the evaluator needs at most 4 for C10), from the values at u0
(mpmath, 30 digits) and the differential equations.  Floating point only.
"""
import mpmath as mp
import sympy as sp

mp.mp.dps = 30
DEGREE = 6
t, u, zeta = sp.symbols('t u zeta', real=True)
th, ph = sp.symbols('theta phi', real=True)
chi = sp.symbols('chi1:6', real=True)
coordinates = [t, u, zeta, th, ph, *chi]
dilaton = None                                            # see build()

_C = -mp.gamma(mp.mpf(5) / 7) * mp.gamma(mp.mpf(3) / 7) * mp.gamma(mp.mpf(6) / 7) / (
    mp.gamma(mp.mpf(1) / 7) * mp.gamma(mp.mpf(4) / 7) * mp.gamma(mp.mpf(9) / 7))


def Y(x):
    x = mp.mpf(x)
    w = x ** -7
    return x ** -1 * mp.hyp2f1(mp.mpf(1) / 7, mp.mpf(4) / 7, mp.mpf(5) / 7, w) + _C * x ** -3 * mp.hyp2f1(mp.mpf(3) / 7, mp.mpf(6) / 7, mp.mpf(9) / 7, w)


def dY(x):
    return mp.diff(Y, x)


def values(u0):
    """Y, Y', C, D, K, a at u0 (u0 > 1)."""
    u0 = mp.mpf(u0)
    y, y1 = Y(u0), dY(u0)
    C = mp.quad(lambda s: 2 * s ** 3 * Y(s), [1, u0])
    D = mp.quad(lambda s: 4 * s ** 3 * Y(s) ** 2, [1, u0])
    K = mp.quad(lambda s: mp.mpf(2) / 9 * (s ** 7 - 1) * s ** -2 * dY(s) ** 2 - mp.mpf(2) / 3 * s ** 3 * Y(s) ** 2, [1, u0])
    tail = mp.quad(lambda s: mp.mpf(4) / 9 * s ** -2 * dY(s) ** 2, [u0, mp.inf])
    z = K / (u0 ** 7 - 1)
    return dict(Y=y, dY=y1, C=C, D=D, K=K, z=z, a=-z - tail)


class Series:
    """Truncated power series in s = u - u0 with mpmath coefficients."""

    def __init__(self, c):
        self.c = (list(c) + [mp.mpf(0)] * (DEGREE + 3))[:DEGREE + 3]

    def __add__(self, o):
        o = o if isinstance(o, Series) else Series([o])
        return Series([a + b for a, b in zip(self.c, o.c)])

    __radd__ = __add__

    def __neg__(self):
        return Series([-a for a in self.c])

    def __sub__(self, o):
        return self + (-(o if isinstance(o, Series) else Series([o])))

    def __mul__(self, o):
        if not isinstance(o, Series):
            return Series([a * o for a in self.c])
        n = len(self.c)
        return Series([sum(self.c[i] * o.c[k - i] for i in range(k + 1)) for k in range(n)])

    __rmul__ = __mul__

    def inv(self):
        n = len(self.c)
        out = [1 / self.c[0]] + [mp.mpf(0)] * (n - 1)
        for k in range(1, n):
            out[k] = -sum(self.c[i] * out[k - i] for i in range(1, k + 1)) / self.c[0]
        return Series(out)

    def deriv(self):
        return Series([k * self.c[k] for k in range(1, len(self.c))])

    def integ(self, c0):
        return Series([c0] + [self.c[k - 1] / k for k in range(1, len(self.c))])

    def poly(self, var, u0):
        return sum(sp.Float(str(self.c[k]), 30) * (var - u0) ** k for k in range(DEGREE + 1))


def profiles(u0):
    """Taylor polynomials around u0 of Y, C, D, z, a (sympy expressions in u)."""
    v = values(u0)
    u0m = mp.mpf(u0)
    U = Series([u0m, 1])
    Ui = U.inv()

    def pw(n):
        out = Series([1])
        for _ in range(abs(n)):
            out = out * (U if n > 0 else Ui)
        return out
    p = (pw(5) - pw(-2)).c
    dp = (5 * pw(4) + 2 * pw(-3)).c
    u3 = pw(3).c
    ys = [v['Y'], v['dY']]
    for k in range(DEGREE + 1):                                  # p Y'' + p' Y' + 3 u^3 Y = 0, coefficient of s^k
        rest = sum(p[i] * (k - i + 2) * (k - i + 1) * ys[k - i + 2] for i in range(1, k + 1))
        rest += sum(dp[i] * (k - i + 1) * ys[k - i + 1] for i in range(0, k + 1))
        rest += 3 * sum(u3[i] * ys[k - i] for i in range(0, k + 1))
        ys.append(-rest / (p[0] * (k + 2) * (k + 1)))
    Ys = Series(ys)
    dYs = Ys.deriv()
    Cs = (2 * pw(3) * Ys).integ(v['C'])
    Ds = (4 * pw(3) * Ys * Ys).integ(v['D'])
    Ks = (mp.mpf(2) / 9 * (pw(7) - 1) * pw(-2) * dYs * dYs - mp.mpf(2) / 3 * pw(3) * Ys * Ys).integ(v['K'])
    zs = Ks * (pw(7) - 1).inv()
    as_ = (-zs.deriv() + mp.mpf(4) / 9 * pw(-2) * dYs * dYs).integ(v['a'])
    return {name: s.poly(u, sp.Rational(u0)) for name, s in (('Y', Ys), ('C', Cs), ('D', Ds), ('z', zs), ('a', as_))}, v


def _sign(seq):
    s = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


def wedge(A, B):
    out = {}
    for ia, va in A.items():
        for ib, vb in B.items():
            if set(ia) & set(ib):
                continue
            idx = ia + ib
            key = tuple(sorted(idx, key=coordinates.index))
            perm = [coordinates.index(c) for c in idx]
            out[key] = out.get(key, 0) + _sign(perm) * va * vb
    return {k: v for k, v in out.items() if v != 0}


def d(form):
    out = {}
    for idx, v in form.items():
        for s in coordinates:
            dv = sp.diff(v, s)
            if dv == 0 or s in idx:
                continue
            full = (s,) + idx
            key = tuple(sorted(full, key=coordinates.index))
            perm = [coordinates.index(c) for c in full]
            out[key] = out.get(key, 0) + _sign(perm) * dv
    return {k: v for k, v in out.items() if v != 0}


def build(mu, u0, prof=None):
    """(string metric, dilaton, F2, H, F4) at mass mu with the profiles expanded around u0."""
    mu = sp.sympify(mu)
    P, _ = prof if prof is not None else profiles(u0)
    Yp, Cp, Dp, zp, ap = P['Y'], P['C'], P['D'], P['z'], P['a']
    h2 = 4 * zeta ** 2 * u ** -3 * Yp ** 2
    e = lambda x: sp.exp(mu ** 2 * x)                     # noqa: E731
    h = sp.zeros(10, 10)
    h[0, 0] = -(u ** 7 - 1) * e(2 * ap + h2 / 3)
    h[1, 1] = u ** 7 / (u ** 7 - 1) * e(2 * zp + h2 / 3)
    h[2, 2] = u ** 2 / (1 - zeta ** 2) * e(h2 / 3)
    s2 = u ** 2 * zeta ** 2 * e(-2 * h2 / 3)
    h[3, 3] = s2
    h[4, 4] = s2 * sp.sin(th) ** 2
    s5 = u ** 2 * (1 - zeta ** 2) * e(h2 / 3)
    w = 1
    for k in range(5):
        h[5 + k, 5 + k] = s5 * w
        w = w * sp.sin(chi[k]) ** 2
    phi = -sp.Rational(21, 4) * sp.log(u) - mu ** 2 * h2 / 2
    rho = sp.exp(2 * phi / 3)
    g = h * rho
    F20 = {(u, t): 7 * u ** 6}
    F2 = {(u, t): 7 * u ** 6 + mu ** 2 * (7 * u ** 6 * (ap + zp) + 4 * zeta ** 2 * u ** 3 * Yp ** 2), (zeta, t): mu ** 2 * 2 * zeta * Dp}
    F2 = {tuple(sorted(k, key=coordinates.index)): v * _sign([coordinates.index(c) for c in k]) for k, v in F2.items()}
    F20 = {tuple(sorted(k, key=coordinates.index)): v * _sign([coordinates.index(c) for c in k]) for k, v in F20.items()}
    W = {(th, ph): zeta ** 3 * sp.sin(th)}
    b = 2 * u ** -3 * Yp
    B2 = {k: mu * b * v for k, v in W.items()}
    H = d(B2)
    CdtW = wedge({(t,): Cp}, W)
    F4 = {}
    for k, v in wedge({k: b * v for k, v in W.items()}, F20).items():
        F4[k] = F4.get(k, 0) + mu * v
    for k, v in d(CdtW).items():
        F4[k] = F4.get(k, 0) - mu * v
    F4 = {k: v for k, v in F4.items() if v != 0}
    return g, phi, F2, H, F4


def point(u0, zeta0):
    return {u: sp.sympify(u0), zeta: sp.sympify(zeta0), th: sp.pi / 2, **{c: sp.pi / 2 for c in chi}}


metric, dilaton, F2, H, F4 = build(sp.Rational(1, 100), 2)
points = [point(2, sp.Rational(1, 2))]
