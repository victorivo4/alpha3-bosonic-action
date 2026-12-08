"""Lunin-Maldacena beta-deformed AdS5 x S5 (O. Lunin, J. Maldacena, hep-th/0502086, eq. (3.2) for real beta = gamma,
and its SL(2,R) images for complex beta), in the reference conventions (conventions/CONVENTIONS.md) (see iib2d.py), as explicit sympy functions.

Coordinates (time first): t, x1, x2, x3, r (Poincare AdS5: r^2(-dt^2 + dx^2) + dr^2/r^2), al, th (S5 polar angles,
mu1 = cos al, mu2 = sin al cos th, mu3 = sin al sin th, 0 < al, th < pi/2), p1, p2, p3 (the three 2 pi-periodic angles).

Parameters:  L   = AdS radius in the EINSTEIN frame (L^4 = 4 pi N in units alpha' = 1; string-frame R_s^2 = L^2 sqrt(g0))
             g0  = e^{phi_0} (string coupling of the undeformed theory)
             gh  = gamma-hat = R_s^2 gamma of Lunin-Maldacena (real deformation)
Fields (Gf = 1/(1 + gh^2 (mu1^2 mu2^2 + mu2^2 mu3^2 + mu3^2 mu1^2))):
  Einstein metric  ds^2 = L^2 Gf^{-1/4} [ ds^2(AdS5) + d al^2 + sin^2 al d th^2 + Gf sum_i mu_i^2 dp_i^2
                                           + gh^2 Gf mu1^2 mu2^2 mu3^2 (dp1 + dp2 + dp3)^2 ]
  e^phi = g0 sqrt(Gf),  chi = 0
  B  = gh L^2 sqrt(g0) Gf (mu1^2 mu2^2 dp1^dp2 + mu2^2 mu3^2 dp2^dp3 + mu3^2 mu1^2 dp3^dp1)
  C2 = SIGN_C2 * 4 gh L^2 / sqrt(g0) * w1 ^ (dp1 + dp2 + dp3),   w1 = (sin^4 al / 4) sin th cos th d th
  F5 = 4 L^4 ( r^3 dt^dx1^dx2^dx3^dr + SIGN_S5 * Gf * cos al sin^3 al sin th cos th d al^d th^dp1^dp2^dp3 )
The two signs are fixed by the equations in the reference orientation (of the four choices exactly one satisfies them; check: README.md).
"""
import sympy as sp

t, x1, x2, x3, r = sp.symbols('t x1 x2 x3 r', positive=True)
al, th, p1, p2, p3 = sp.symbols('al th p1 p2 p3', positive=True)
X = [t, x1, x2, x3, r, al, th, p1, p2, p3]

SIGN_C2 = -1      # fixed by E_C2 / E_B with the reference orientation (check: README.md)
SIGN_S5 = +1      # fixed by F5 = *F5 with the reference orientation


def fields(L=1, g0=1, gh=sp.Rational(1, 2), sign_c2=None, sign_s5=None):
    """dict with X, metric, phi, chi, B, C2, F3, H3, F5 (forms as {sorted coordinate places: expr})."""
    from .iib2d import ext_d, canon
    sc = SIGN_C2 if sign_c2 is None else sign_c2
    s5 = SIGN_S5 if sign_s5 is None else sign_s5
    L, g0, gh = sp.sympify(L), sp.sympify(g0), sp.sympify(gh)
    m1, m2, m3 = sp.cos(al), sp.sin(al) * sp.cos(th), sp.sin(al) * sp.sin(th)
    Gf = 1 / (1 + gh ** 2 * (m1 ** 2 * m2 ** 2 + m2 ** 2 * m3 ** 2 + m3 ** 2 * m1 ** 2))
    w = L ** 2 * Gf ** sp.Rational(-1, 4)
    g = sp.zeros(10, 10)
    g[0, 0] = -w * r ** 2
    for i in (1, 2, 3):
        g[i, i] = w * r ** 2
    g[4, 4] = w / r ** 2
    g[5, 5] = w
    g[6, 6] = w * sp.sin(al) ** 2
    mu = [m1, m2, m3]
    for i in range(3):
        for j in range(3):
            g[7 + i, 7 + j] = w * Gf * ((mu[i] ** 2 if i == j else 0) + gh ** 2 * m1 ** 2 * m2 ** 2 * m3 ** 2)
    phi = sp.log(g0) + sp.log(Gf) / 2
    cB = gh * L ** 2 * sp.sqrt(g0) * Gf
    B = {(7, 8): cB * m1 ** 2 * m2 ** 2, (8, 9): cB * m2 ** 2 * m3 ** 2, (7, 9): -cB * m3 ** 2 * m1 ** 2}
    w1 = sp.sin(al) ** 4 / 4 * sp.sin(th) * sp.cos(th)
    cC = sc * 4 * gh * L ** 2 / sp.sqrt(g0)
    C2 = {(6, 7): cC * w1, (6, 8): cC * w1, (6, 9): cC * w1}
    volS = sp.cos(al) * sp.sin(al) ** 3 * sp.sin(th) * sp.cos(th)
    F5 = {(0, 1, 2, 3, 4): 4 * L ** 4 * r ** 3, (5, 6, 7, 8, 9): s5 * 4 * L ** 4 * Gf * volS}
    return dict(X=X, metric=g, phi=phi, chi=sp.Integer(0), B=canon(B), C2=canon(C2), H3=ext_d(canon(B), X),
                F3=ext_d(canon(C2), X), F5=F5, Gf=Gf, mu=mu, L=L, g0=g0, gh=gh, name=f'LM(L={L},g0={g0},gh={gh})')


def background(**kw):
    """the same as an iibj.letters.Background."""
    from iibj import letters as LT
    f = fields(**kw)
    return LT.Background(f['X'], f['metric'], phi=f['phi'], chi=f['chi'], F3=f['F3'], H3=f['H3'], F5=f['F5'], name=f['name'])


POINT = {r: sp.Rational(1), al: sp.Rational(7, 10), th: sp.Rational(9, 10)}     # a generic point (no symmetry enhancement)
INTERNAL = [al, th, p1, p2, p3]
RANGES = {al: (0, sp.pi / 2), th: (0, sp.pi / 2), p1: (0, 2 * sp.pi), p2: (0, 2 * sp.pi), p3: (0, 2 * sp.pi)}


def fields_complex(L=1, g0=1, gh=sp.Rational(1, 2), angle=sp.Rational(1, 3)):
    """Complex beta: the SO(2) subgroup of SL(2,R) that fixes tau_0 = i g0^{-1}... is applied to the real solution.
    For g0 = 1 this is the rotation (a, b; c, d) = (cos, sin; -sin, cos)(angle): the undeformed coupling stays tau_0 = i,
    gamma-hat = gh cos(angle), sigma-hat = gh sin(angle) (|beta| fixed; sign convention of sigma not matched to the paper),
    and e^phi = sqrt(Gf) Hf, Hf = 1 + sigma-hat^2 (mu1^2 mu2^2 + ...), chi != 0, as in Lunin-Maldacena eq. (3.24).
    For g0 != 1 the rotation is conjugated with the scaling tau -> tau / g0 so that tau_0 = i/g0 stays fixed."""
    from .sl2 import transform
    f = fields(L=L, g0=g0, gh=gh)
    g0 = sp.sympify(g0)
    c, s = sp.cos(angle), sp.sin(angle)
    # scaling S = diag(g0^{1/2}, g0^{-1/2}) maps i/g0 -> i ; M = S^{-1} Rot S
    return transform(f, c, s / g0, -s * g0, c, name=f"LMcomplex(L={L},g0={g0},gh={gh},angle={angle})")
