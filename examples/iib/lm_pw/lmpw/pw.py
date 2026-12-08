"""Pilch-Warner AdS5 solution (K. Pilch, N. Warner, hep-th/0002192), dual to the Leigh-Strassler N=1 fixed point,
in the reference conventions (conventions/CONVENTIONS.md) (see iib2d.py), as explicit sympy functions.  Dilaton and axion are constant (phi = log g0, chi = 0).

Coordinates (time first): t, x1, x2, x3, r (Poincare AdS5, unit radius: r^2(-dt^2 + dx^2) + dr^2/r^2),
  th in (0, pi/2), then SU(2) Euler angles be in (0, pi), a1 in (0, 2 pi), ps in (0, 4 pi), and ph in (0, 2 pi).
Left-invariant forms (d s1 = s2 ^ s3 and cyclic):
  s1 = -sin ps d be + cos ps sin be d a1,  s2 = cos ps d be + sin ps sin be d a1,  s3 = d ps + cos be d a1.
With c = cos 2 th and L0 = the radius of the undeformed AdS5 x S5 with the same g (five-dimensional coupling):
  ds^2 = (sqrt(3)/4) L0^2 (3 - c)^{1/2} [ (3/2) ds^2(AdS5, unit) + d th^2 + cos^2 th/(3 - c) (s1^2 + s2^2)
                                           + sin^2(2 th)/(3 - c)^2 s3^2 + (2/3) (d ph + 2 cos^2 th/(3 - c) s3)^2 ]
  complex potential A = sqrt(g0) C2 - i B / sqrt(g0) (so G = dA):
  A = KAPPA L0^2 e^{-2 i S_PH ph} cos th [ d th ^ (s1 - i S_CH s2) + LAM sin 2th/(3 - c) (s1 - i S_CH s2) ^ s3 ]
  F5 = F0 L0^4 (r^3 dt^dx1^dx2^dx3^dr + dual)
The constants and the discrete choices are fixed by the equations: KAPPA = 1/4, F0 = 27/8, S_PH = S_CH = +1,
LAM = -i, F5 sign +1 (with the star used for self-duality, conventions/CONVENTIONS.md section 3.2).  So, at constant tau = i/g0 (G = dA):
  A = (L0^2/4) e^{-2 i ph} cos th [ d th ^ (s1 - i s2) - i sin 2th/(3 - c) (s1 - i s2) ^ s3 ],  C2 = Re A / sqrt(g0),  B = -sqrt(g0) Im A
  F5 = (27/8) L0^4 (r^3 dt^dx1^dx2^dx3^dr + (8/27) cos^2 th sin 2th sin be/(3 - c)^2 d th^d be^d a1^d ps^d ph)
Warped product: ds^2 = e^{2A} ds^2(AdS5, unit) + ds^2(M5), e^{2A} = (3/2) w = (3 sqrt3/8) L0^2 (3 - c)^{1/2}, w as below;
5d AdS radius L = (3 / (2 2^{2/3})) L0 (Pilch-Warner (3.11)), and a / a(N=4) = (L/L0)^3 = 27/32 (checked by integration).
"""
import sympy as sp

t, x1, x2, x3, r = sp.symbols('t x1 x2 x3 r', positive=True)
th, be, a1, ps, ph = sp.symbols('th be a1 ps ph', positive=True)
X = [t, x1, x2, x3, r, th, be, a1, ps, ph]
INTERNAL = [th, be, a1, ps, ph]
RANGES = {th: (0, sp.pi / 2), be: (0, sp.pi), a1: (0, 2 * sp.pi), ps: (0, 4 * sp.pi), ph: (0, 2 * sp.pi)}
POINT = {r: sp.Rational(1), th: sp.Rational(7, 10), be: sp.Rational(9, 10), ps: sp.Rational(3, 10), ph: sp.Rational(1, 5)}

# Fixed by the equations: kappa^2 = 1/16 and f0^2 = 729/64 from the Einstein equation (least
# squares over all components, residual 1e-30), and the discrete choices by the full set of equations.
# kappa = 1/4 is the paper's |a_1| = 2^{4/3} L^2 / 9 with L = 3 L0 / (2 2^{2/3}) (its eq. (3.13), printed '22^{1/3}').
DEFAULT = dict(kappa=sp.Rational(1, 4), f0=sp.Rational(27, 8), s_ph=1, s_ch=1, lam=-sp.I, f_sign=1)


def one_forms():
    """s1, s2, s3 as coefficient lists over X."""
    z = [sp.Integer(0)] * 10
    s1, s2, s3 = list(z), list(z), list(z)
    s1[6], s1[7] = -sp.sin(ps), sp.cos(ps) * sp.sin(be)
    s2[6], s2[7] = sp.cos(ps), sp.sin(ps) * sp.sin(be)
    s3[8], s3[7] = sp.Integer(1), sp.cos(be)
    return s1, s2, s3


def w2(u, v):
    out = {}
    for a in range(10):
        for b in range(10):
            if a < b:
                e = u[a] * v[b] - u[b] * v[a]
                if e != 0:
                    out[(a, b)] = e
    return out


def fields(L0=1, g0=1, kappa=None, f0=None, s_ph=None, s_ch=None, lam=None, f_sign=None, phase=0):
    """phase: constant U(1) rotation of the complex two-form (a symmetry at constant tau; C2 and B rotate)."""
    from .iib2d import ext_d, canon
    d = dict(DEFAULT)
    for k, v in dict(kappa=kappa, f0=f0, s_ph=s_ph, s_ch=s_ch, lam=lam, f_sign=f_sign).items():
        if v is not None:
            d[k] = v
    L0, g0 = sp.sympify(L0), sp.sympify(g0)
    c = sp.cos(2 * th)
    s1, s2, s3 = one_forms()
    dth = [sp.Integer(0)] * 10; dth[5] = sp.Integer(1)
    dph = [sp.Integer(0)] * 10; dph[9] = sp.Integer(1)
    w = sp.sqrt(3) / 4 * L0 ** 2 * sp.sqrt(3 - c)
    fib = [dph[i] + 2 * sp.cos(th) ** 2 / (3 - c) * s3[i] for i in range(10)]
    g = sp.zeros(10, 10)
    g[0, 0] = -w * sp.Rational(3, 2) * r ** 2
    for i in (1, 2, 3):
        g[i, i] = w * sp.Rational(3, 2) * r ** 2
    g[4, 4] = w * sp.Rational(3, 2) / r ** 2
    for a in range(5, 10):
        for b in range(5, 10):
            e = (dth[a] * dth[b] + sp.cos(th) ** 2 / (3 - c) * (s1[a] * s1[b] + s2[a] * s2[b])
                 + sp.sin(2 * th) ** 2 / (3 - c) ** 2 * s3[a] * s3[b] + sp.Rational(2, 3) * fib[a] * fib[b])
            g[a, b] = sp.simplify(w * e)
    # complex potential A = C2 * sqrt(g0) - i B / sqrt(g0)   (so that G = dA at constant tau = i/g0)
    chi_form = [s1[i] - sp.I * d['s_ch'] * s2[i] for i in range(10)]
    pref = d['kappa'] * L0 ** 2 * sp.exp(-2 * sp.I * d['s_ph'] * ph) * sp.cos(th) * sp.exp(sp.I * phase)
    A = {}
    for k, e in w2(dth, chi_form).items():
        A[k] = A.get(k, 0) + pref * e
    for k, e in w2(chi_form, s3).items():
        A[k] = A.get(k, 0) + pref * d['lam'] * sp.sin(2 * th) / (3 - c) * e
    A = {k: sp.expand_complex(sp.simplify(e)) for k, e in A.items()}
    C2 = canon({k: sp.simplify(sp.re(e)) / sp.sqrt(g0) for k, e in A.items()})
    B = canon({k: -sp.simplify(sp.im(e)) * sp.sqrt(g0) for k, e in A.items()})
    F5 = {}
    if d['f0'] is not None and d['f0'] != 0:
        f = d['f_sign'] * d['f0'] * L0 ** 4
        # dual of f r^3 dt^dx^dr in the reference orientation: f (3w/2)^{-5/2} sqrt(det g_5) d th^d be^d a1^d ps^d ph
        F5 = {(0, 1, 2, 3, 4): f * r ** 3,
              (5, 6, 7, 8, 9): f * sp.Rational(8, 27) * sp.cos(th) ** 2 * sp.sin(2 * th) * sp.sin(be) / (3 - c) ** 2}
    name = f'PW(L0={L0},g0={g0})'
    return dict(X=X, metric=g, phi=sp.log(g0), chi=sp.Integer(0), B=B, C2=C2, H3=ext_d(B, X), F3=ext_d(C2, X), F5=F5,
                A=A, L0=L0, g0=g0, name=name, par=d)


def background(**kw):
    """the same as an iibj.letters.Background."""
    from iibj import letters as LT
    f = fields(**kw)
    return LT.Background(f['X'], f['metric'], phi=f['phi'], chi=f['chi'], F3=f['F3'], H3=f['H3'], F5=f['F5'], name=f['name'])
