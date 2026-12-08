"""Error estimate near the poles of T11 (problem 1): AdS5 black brane x T11 in the coordinates (psi, th1, ph1, th2, ph2),
where the frame of the non-diagonal metric is badly conditioned as th1 -> 0.  At th1 = 1.1, 0.1, 0.01, 0.001 and
r = 1.3, 5 (a = 1/2), in doubles and at dps = 20: the value against 768*180 a^4/r^16 and the per-point error estimate.
python3 -B tests_iibj/precision_t11.py"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sympy as sp, numpy as np
from iibj import letters as LT, action as AC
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
THS = [1.1, 0.1, 0.01, 1e-3]; DPS = [None, 20]; ok = True
for thv in THS:
  for rv in [1.3, 5.0]:
    for dps in DPS:
        pt = {r: rv, psi: 0.3, th1: thv, ph1: 0.5, th2: 0.7, ph2: 0.4}
        P = LT.Point(bg, pt, orders, dps=dps); L = P.letters()
        res, st = AC.evaluate(L, srcs, lorentzian=P.lorentzian)
        tot = AC.total(res)
        ex = 768*180*float(a)**4/rv**16
        good = abs(tot - ex) <= AC.error(st)
        ok &= good
        print(f"{'PASS' if good else 'FAIL'} th1 {thv:g} r {rv} dps {dps}: L {tot.real:.15e} exact {ex:.15e} |err| {abs(tot-ex):.2e} "
              f"estimate {AC.error(st):.2e} (frame cond {getattr(L, 'cond', 1):.1e})", flush=True)
print('ALL PASS' if ok else 'SOME FAILED')
