"""Black brane x S5 (a = 1/2) at single points r, in doubles and in extended precision: value, exact 768*180 a^4/r^16,
error and estimate.  python3 -B tests_iibj/bb_points.py ["[None, 40]"] ["[1, 3, 10, 30]"]"""
import os
import sys
import time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sympy as sp, numpy as np
from iibj import letters as LT, action as AC
a_val = sp.Rational(1, 2)
t, x1, x2, x3, r = sp.symbols('t x1 x2 x3 r', positive=True)
th = sp.symbols('th1:6', positive=True)
X = [t, x1, x2, x3, r, *th]
f = 1 - a_val / r ** 4
g = sp.zeros(10, 10)
g[0, 0] = -r ** 2 * f
for i in (1, 2, 3):
    g[i, i] = r ** 2
g[4, 4] = 1 / (r ** 2 * f)
w = sp.Integer(1)
for k in range(5):
    g[5 + k, 5 + k] = w
    w = w * sp.sin(th[k]) ** 2
volS = sp.sin(th[0]) ** 4 * sp.sin(th[1]) ** 3 * sp.sin(th[2]) ** 2 * sp.sin(th[3])
F5 = LT.selfdual_diag({(5, 6, 7, 8, 9): 4 * volS}, g, X)
bg = LT.Background(X, g, F5=F5, name='blackbrane')
srcs = AC.sources()
orders = AC.needed_orders(srcs, bg.present())
DPSL = eval(sys.argv[1]) if len(sys.argv) > 1 else [None, 40]
RS = eval(sys.argv[2]) if len(sys.argv) > 2 else [1, 3, 10, 30]
for rv in RS:
  for dps in DPSL:
    t0 = time.time()
    pt = LT.Point(bg, {r: rv, **{s: sp.Rational(11, 10) for s in th}}, orders, dps=dps)
    L = pt.letters()
    t1 = time.time()
    res, stats = AC.evaluate(L, srcs, lorentzian=pt.lorentzian)
    t2 = time.time()
    exact = 768 * 180 * a_val ** 4 / sp.Integer(rv) ** 16
    tot = AC.total(res)
    print(rv, dps, repr(tot), 'err', float(abs(tot - exact)), 'est', AC.error(stats), 'rel', float(abs(tot-exact)/exact), f'letters {t1-t0:.2f}s contract {t2-t1:.2f}s', flush=True)
