"""Q2 = finite part of int_1^inf R2(u) du and Q0 (same prescription: pure powers of the cut-off dropped), with
R2(u) = sum of the exact zeta-integrated coefficient functions (bmn_shapes.py) times the profiles (mpmath, DPS digits).

* the large-u expansion of R2 exactly in C_Y (the coefficient of u^-3 in Y) and c_K (the constant of K; c_C = 0 since
  C = -(2/3)(u^5 - u^-2) Y'); c_K = -(8/9) C_Y holds to 27 digits and is used;
* the finite part: Gauss-Legendre on [1, U0] (K and the tail of a integrated cumulatively) minus the series' powers at U0,
  for U0 = 20, 30, 40 (they agree to 1e-16 relative).

    DPS=45 python3 -B scripts/bmn_q2.py results/shapes.json OUT.json      (from examples/iia/bmn_thermal)
"""
import json, sys
import mpmath as mp
import sympy as sp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4] / 'tools'))
from C7.J.backgrounds import bmn_thermal as M
mp.mp.dps = 40
S = json.load(open(sys.argv[1]))
u = sp.Symbol('u', positive=True)
F = {k: sp.sympify(v['expr'], locals={'u': u}) for k, v in S.items()}
Fn = {k: sp.lambdify(u, e, 'mpmath') for k, e in F.items()}
CC = M._C


def prof(x):
    v = M.values(x)
    return v


def R2_of(x, v=None):
    v = v or prof(x)
    Y, dY, C, K, a = v['Y'], v['dY'], v['C'], v['K'], v['a']
    f = {k: g(mp.mpf(x)) for k, g in Fn.items()}
    return (f['YY'] * Y ** 2 + f['dd'] * dY ** 2 + f['CC'] * C ** 2 + f['Yd'] * Y * dY + f['YC'] * Y * C + f['dC'] * dY * C
            + f['K'] * K + f['a'] * a + f['D'] * v['D'])


# asymptotic series of the profiles at large u, with the constants cC, cK
U = sp.Symbol('U', positive=True)
Cs, cC, cK = sp.symbols('Cs cC cK')
NMAX = 3
def poch(a, n):
    return sp.prod([a + j for j in range(n)]) if n else sp.Integer(1)
an = [poch(R(1, 7), n) * poch(R(4, 7), n) / (poch(R(5, 7), n) * sp.factorial(n)) for n in range(NMAX + 1)] if False else None
R = sp.Rational
an = [poch(R(1, 7), n) * poch(R(4, 7), n) / (poch(R(5, 7), n) * sp.factorial(n)) for n in range(NMAX + 1)]
bn = [poch(R(3, 7), n) * poch(R(6, 7), n) / (poch(R(9, 7), n) * sp.factorial(n)) for n in range(NMAX + 1)]
Ys = sum(an[n] * U ** (-1 - 7 * n) for n in range(NMAX + 1)) + Cs * sum(bn[n] * U ** (-3 - 7 * n) for n in range(NMAX + 1))
dYs = sp.diff(Ys, U)
s = sp.Symbol('s', positive=True)
def antider(expr):
    expr = sp.expand(expr.subs(U, s))
    out = 0
    for term in sp.Add.make_args(expr):
        c, e = term.as_coeff_exponent(s)
        if e == -1:
            raise ValueError(f'a logarithm in an antiderivative: {term}')
        out += c * U ** (e + 1) / (e + 1)
    return out
Cser = cC + antider(2 * U ** 3 * Ys)
kser = sp.expand(R(2, 9) * (U ** 7 - 1) * U ** -2 * dYs ** 2 - R(2, 3) * U ** 3 * Ys ** 2)
kser = sum(t for t in sp.Add.make_args(kser) if t.as_coeff_exponent(U)[1] >= -30)
Kser = cK + antider(kser)
tail = -antider(sp.expand(R(4, 9) * U ** -2 * dYs ** 2))                  # int_U^inf = -(antiderivative at U)
zser = sp.expand(sp.series(Kser / (U ** 7 - 1), U, sp.oo, 40).removeO())
aser = sp.expand(-zser - tail)
Dser = None


def consts():
    big = mp.mpf(400)
    v = M.values(big)
    cs = {Cs: CC}
    c_C = v['C'] - sp.lambdify(U, Cser.subs({cC: 0, Cs: CC}), 'mpmath')(big)
    c_K = v['K'] - sp.lambdify(U, Kser.subs({cK: 0, Cs: CC}), 'mpmath')(big)
    return c_C, c_K


def main():
    mp.mp.dps = int(__import__('os').environ.get('DPS', '30'))
    c_C, c_K = consts()
    print('c_K + (8/9) C_Y =', mp.nstr(c_K + mp.mpf(8) / 9 * CC, 5), '(c_K = -(8/9) C_Y; the exact value is used)')
    c_K = -mp.mpf(8) / 9 * CC
    print('constants: C_Y =', CC, ' c_C =', mp.nstr(c_C, 5), ' (exactly 0: C = -(2/3)(u^5 - u^-2) Y\') c_K =', c_K)
    # 1. comparison with the floating-point radial profile
    rad = json.load(open(str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'results/bmn_radial.json')))
    for r in rad:
        if r['u'] in ('2', '4', '64'):
            x = mp.mpf(sp.Rational(r['u']))
            print(f"u = {r['u']}: R2 exact-coefficient = {mp.nstr(R2_of(x), 15)}, floating = {r['R2']:.10g} (noise {r['noise_R2']:.2g}); "
                  f"R0 = {mp.nstr(Fn['L0'](x), 15)} vs {r['R0']:.12g}")
    # 2. asymptotic series of R2
    sub = {Cs: sp.Float(str(CC), mp.mp.dps + 5), cC: 0, cK: sp.Float(str(c_K), mp.mp.dps + 5)}
    prof = dict(Y=Ys, dY=dYs, C=Cser, K=Kser, a=aser, D=0)
    lead = sp.Rational(11, 2)
    keep = lambda e: sp.expand(sum(t for t in sp.Add.make_args(sp.expand(e)) if t.as_coeff_exponent(U)[1] >= lead - 22))   # noqa: E731
    Fs = {k: keep(sp.series(e.subs(u, U), U, sp.oo, 30).removeO()) for k, e in F.items()}
    asym = keep(Fs['YY'] * prof['Y'] ** 2 + Fs['dd'] * prof['dY'] ** 2 + Fs['CC'] * prof['C'] ** 2 + Fs['Yd'] * prof['Y'] * prof['dY']
                + Fs['YC'] * prof['Y'] * prof['C'] + Fs['dC'] * prof['dY'] * prof['C'] + Fs['K'] * prof['K'] + Fs['a'] * prof['a'])
    terms = {}
    for t in sp.Add.make_args(asym):
        c, e = t.as_coeff_exponent(U)
        terms[e] = terms.get(e, 0) + c
    print('large-u expansion of R2 (exact in C_Y, c_K):')
    for e in sorted(terms, reverse=True)[:9]:
        print(f'  u^({e}): {sp.factor(terms[e])}  = {sp.N(terms[e].subs(sub), 20)}')
    if any(e == -1 for e in terms):
        print('  WARNING: a 1/u term (logarithm)')
    tn = {e: sp.N(c.subs(sub), mp.mp.dps + 5) for e, c in terms.items()}
    tf = lambda x: mp.fsum(mp.mpf(str(c)) * x ** mp.mpf(str(sp.N(e, mp.mp.dps + 5))) for e, c in tn.items())   # noqa: E731
    for x in (30,):
        print(f'  check u = {x}: R2 = {mp.nstr(R2_of(mp.mpf(x)), 20)}, series = {mp.nstr(tf(mp.mpf(x)), 20)}')
    # 3. finite part
    def kint(x):                                                     # integrand of K
        y, y1 = M.Y(x), M.dY(x)
        return mp.mpf(2) / 9 * (x ** 7 - 1) * x ** -2 * y1 ** 2 - mp.mpf(2) / 3 * x ** 3 * y ** 2
    def tint(x):
        return mp.mpf(4) / 9 * x ** -2 * M.dY(x) ** 2
    aser_f = sp.lambdify(U, (-antider(sp.expand(R(4, 9) * U ** -2 * dYs ** 2))).subs(sub), 'mpmath')     # int_U^inf of tint

    def fp(U0, n=40, cuts=(1, 1.1, 1.3, 1.6, 2, 2.6, 3.5, 5, 7, 10, 14, 20, 30)):
        cuts = [mp.mpf(c) for c in cuts if c < U0] + [mp.mpf(U0)]
        xs, ws = [], []
        gx, gw = mp.gauss_quadrature(n, 'legendre') if hasattr(mp, 'gauss_quadrature') else (None, None)
        if gx is None:
            import numpy as np
            gx, gw = np.polynomial.legendre.leggauss(n)
            gx, gw = [mp.mpf(str(v)) for v in gx], [mp.mpf(str(v)) for v in gw]
        for a, b in zip(cuts, cuts[1:]):
            for xg, wg in zip(gx, gw):
                xs.append((a + b) / 2 + (b - a) / 2 * xg); ws.append((b - a) / 2 * wg)
        # K by cumulative integration, the tail of a from U0 down
        K, prev, acc = [], mp.mpf(1), mp.mpf(0)
        for x in xs:
            acc += mp.quad(kint, [prev, x]); K.append(acc); prev = x
        T, nxt, acc = [None] * len(xs), mp.mpf(U0), aser_f(mp.mpf(U0))
        for i in range(len(xs) - 1, -1, -1):
            acc += mp.quad(tint, [xs[i], nxt]); T[i] = acc; nxt = xs[i]
        body = mp.mpf(0)
        for x, w, k, t in zip(xs, ws, K, T):
            y, y1 = M.Y(x), M.dY(x)
            v = dict(Y=y, dY=y1, C=-mp.mpf(2) / 3 * (x ** 5 - x ** -2) * y1, K=k, a=-k / (x ** 7 - 1) - t, D=0)
            body += w * R2_of(x, v)
        tail = -mp.fsum(mp.mpf(str(c)) * mp.mpf(U0) ** (mp.mpf(str(sp.N(e, mp.mp.dps + 5))) + 1) / (mp.mpf(str(sp.N(e, mp.mp.dps + 5))) + 1) for e, c in tn.items())
        return body + tail
    Q2a, Q2b = fp(20, n=50), fp(30, n=50)
    Q2c = fp(30, n=40)
    Q2d = fp(40, n=50)
    print('cut 20, 30, 40 (n = 50):', mp.nstr(Q2a, 25), mp.nstr(Q2b, 25), mp.nstr(Q2d, 25), ' cut 30 with n = 40:', mp.nstr(Q2c, 25))
    P0 = sp.Poly(sp.sympify(S['L0']['P'], locals={'X': sp.Symbol('X')}), sp.Symbol('X'))
    beta0 = sp.Rational(S['L0']['beta'])
    Q0 = sum(c / (-(beta0 + 7 * j + 1)) for (j,), c in P0.terms())
    print(f'Q2 = {mp.nstr(Q2a, 20)} (cut at u = 20), {mp.nstr(Q2b, 20)} (cut at u = 30)')
    print(f'Q0 = {Q0} = {sp.N(Q0, 20)} (exact)')
    print(f'Q2/Q0 = {mp.nstr(Q2b / mp.mpf(str(sp.N(Q0, 40))), 20)}')
    return dict(c_K=str(c_K), C_Y=str(CC), Q2=str(Q2b), Q2_cut20=str(Q2a), Q0=str(Q0), ratio=str(Q2b / mp.mpf(str(sp.N(Q0, 40)))),
                expansion={str(e): str(sp.factor(terms[e])) for e in sorted(terms, reverse=True)[:9]})


if __name__ == '__main__':
    res = main()
    json.dump(res, open(sys.argv[2], 'w'), indent=1) if len(sys.argv) > 2 else None
