"""Error estimate in extended precision, near the poles of T11: AdS5 black brane x T11 as in precision_t11.py, at
th1 = 1.1, 0.1, 0.01, 0.001 and r = 5 (a = 1/2), with dps = 20, 30, 50.  The exact value is 768*180 a^4/r^16.

Checks, at every point and precision:
 1. |L - exact| <= estimate for the number the user gets: action.total (the sum rounded to doubles) and action.error.
 2. the same before the rounding to doubles: the sum of the pieces in the working precision against the exact value,
    and the estimate without its rounding term 2^-52 |L|.  This is the part of the estimate that depends on the
    precision; where 2^-52 |L| is the larger part, check 1 does not test it.
 3. the estimate of check 2 is at most TIGHT times the error (it follows the error; measured: 290 to 7500 times the
    error, and 3e6 at th1 = 0.01, dps = 20, where the value is more accurate than at the other precisions).
 4. two precisions agree within the sum of their estimates.
Closer to the pole, th1 = 1e-6 at dps = 50: sin^2(th1) = 1e-12, so genuine terms of the letters are 1e-12 of the terms
that make them; the value is right only if the zero tests of the series run at the working precision too.

python3 -B tests_iibj/precision_dps.py          (3 min)"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mpmath
import sympy as sp
from iibj import letters as LT, action as AC, prec as PR

TIGHT = 1e8
t, x1, x2, x3, r = sp.symbols('t x1 x2 x3 r', positive=True)
psi, th1, ph1, th2, ph2 = sp.symbols('psi th1 ph1 th2 ph2', positive=True)
a = sp.Rational(1, 2); f = 1 - a / r ** 4
g = sp.zeros(10, 10); g[0, 0] = -r**2*f
for i in (1, 2, 3): g[i, i] = r**2
g[4, 4] = 1/(r**2*f)
e = [1, 0, sp.cos(th1), 0, sp.cos(th2)]
for i in range(5):
    for j in range(5):
        g[5+i, 5+j] = sp.Rational(1, 9)*e[i]*e[j]
g[6, 6] += sp.Rational(1, 6); g[8, 8] += sp.Rational(1, 6); g[7, 7] += sp.sin(th1)**2/6; g[9, 9] += sp.sin(th2)**2/6
X = [t, x1, x2, x3, r, psi, th1, ph1, th2, ph2]
F5 = LT.selfdual({(5, 6, 7, 8, 9): 4*sp.sin(th1)*sp.sin(th2)/108}, g, X)
bg = LT.Background(X, g, F5=F5)
srcs = AC.sources()
orders = AC.needed_orders(srcs, bg.present())
rv = 5.0
with mpmath.workdps(80):
    exact = mpmath.mpf(768 * 180) / 16 / mpmath.mpf(rv) ** 16
ok = True


def evaluate(thv, dps):
    """-> L rounded to doubles, its estimate, the sum in the working precision, the estimate without the rounding term"""
    P = LT.Point(bg, {r: rv, psi: 0.3, th1: thv, ph1: 0.5, th2: 0.7, ph2: 0.4}, orders, dps=dps)
    res, st = AC.evaluate(P.letters(), srcs, lorentzian=P.lorentzian)
    with PR.working(dps):
        full = sum(v for secs in res.values() for v in secs.values())
    p = st['_point']          # the estimate without its rounding term, from its two parts (error - rounding would cancel)
    return AC.total(res), AC.error(st), full, AC.ERROR_FACTOR * p['unit'] * p['magnitude'] + p['letter_error']


def check(name, good, text):
    global ok
    ok &= bool(good)
    print(f"{'PASS' if good else 'FAIL'} {name}: {text}", flush=True)


ratios = []
for thv in [1.1, 0.1, 0.01, 1e-3]:
    seen = {}
    for dps in [20, 30, 50]:
        tot, est, full, est_full = evaluate(thv, dps)
        with mpmath.workdps(80):
            err = float(abs(mpmath.mpmathify(tot) - exact))
            err_full = float(abs(full - exact))
        ratios.append(est_full / err_full)
        check(f'th1 {thv:g} dps {dps}', err <= est and err_full <= est_full <= TIGHT * err_full,
              f'rounded to doubles: |err| {err:.2e} estimate {est:.2e}; in {dps} digits: |err| {err_full:.2e} estimate '
              f'{est_full:.2e} (estimate/|err| {est_full / err_full:.0f})')
        seen[dps] = (full, est_full)
    for d1, d2 in ((20, 30), (30, 50)):
        with mpmath.workdps(80):
            diff = float(abs(seen[d1][0] - seen[d2][0]))
        check(f'th1 {thv:g} dps {d1} against dps {d2}', diff <= seen[d1][1] + seen[d2][1],
              f'|difference| {diff:.2e} sum of the estimates {seen[d1][1] + seen[d2][1]:.2e}')
ratios.sort()
print(f'estimate/|err| in the working precision: {ratios[0]:.0f} to {ratios[-1]:.0f}, median {ratios[len(ratios) // 2]:.0f}')

tot, est, full, est_full = evaluate(1e-6, 50)
with mpmath.workdps(80):
    err = float(abs(mpmath.mpmathify(tot) - exact))
    err_full = float(abs(full - exact))
check('th1 1e-06 dps 50 (terms of the letters cancel by 1e12)', err <= est and err_full <= est_full <= TIGHT * err_full,
      f'rounded to doubles: |err| {err:.2e} estimate {est:.2e}; in 50 digits: |err| {err_full:.2e} estimate {est_full:.2e}')
print('ALL PASS' if ok else 'SOME FAILED')
