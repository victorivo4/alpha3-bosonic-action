"""Tests of letters.selfdual (general metric) and of three earlier failure cases (from tools/: python3 -B tests_iibj/selfdual_f5.py):
1. selfdual == selfdual_diag on the AdS5 black brane x S5 (diagonal metric), component by component (exact, sympy).
2. AdS5 x T^{1,1} and its black brane (NON-diagonal metric): selfdual of 4 vol(T11) equals the hand-written
   F5 = 4 (vol(AdS5 part) + vol(T11)), written out by hand (exact).
3. Point._to_frame with a non-diagonal metric and a letter that vanishes identically (D F5 = 0 on T11): no crash, and
   the full action at one T11 black-brane point equals 768*180 a^4/r^16 within the error estimate.
4. Euclidean input: the black brane with t = -i tau and selfdual(..., lorentzian=False) gives the same density as the
   Lorentzian one (768*180 a^4 = 8640 at r = 1, a = 1/2).
5. action.total is a complex number for one point.
"""
import os
import sys
import time

import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iibj import letters as LT, action as AC     # noqa: E402

t, x1, x2, x3, r, tau = sp.symbols('t x1 x2 x3 r tau', positive=True)
a = sp.Rational(1, 2)
f = 1 - a / r ** 4
ok = True


def check(name, cond, extra=''):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name, extra, flush=True)


def ads_part(euclid=False):
    g = sp.zeros(10, 10)
    g[0, 0] = (r ** 2 * f) if euclid else -r ** 2 * f
    for i in (1, 2, 3):
        g[i, i] = r ** 2
    g[4, 4] = 1 / (r ** 2 * f)
    return g


# 1. S5, diagonal
th = list(sp.symbols('th1:6', positive=True))
gS = ads_part()
w = sp.Integer(1)
for k in range(5):
    gS[5 + k, 5 + k] = w
    w = w * sp.sin(th[k]) ** 2
volS = sp.sin(th[0]) ** 4 * sp.sin(th[1]) ** 3 * sp.sin(th[2]) ** 2 * sp.sin(th[3])
XS = [t, x1, x2, x3, r] + th
d1 = LT.selfdual_diag({(5, 6, 7, 8, 9): 4 * volS}, gS, XS)
d2 = LT.selfdual({(5, 6, 7, 8, 9): 4 * volS}, gS, XS)
same = set(d1) == set(d2) and all(sp.simplify(d1[k] - d2[k]) == 0 for k in d1)
check('1 selfdual = selfdual_diag on the black brane x S5', same, str({k: d2[k] for k in d2}))

# 2. T11, non-diagonal
psi, th1, ph1, th2, ph2 = sp.symbols('psi th1 ph1 th2 ph2', positive=True)
Y = [psi, th1, ph1, th2, ph2]
e = [1, 0, sp.cos(th1), 0, sp.cos(th2)]
gT = ads_part()
for i in range(5):
    for j in range(5):
        gT[5 + i, 5 + j] = sp.Rational(1, 9) * e[i] * e[j]
gT[6, 6] += sp.Rational(1, 6)
gT[8, 8] += sp.Rational(1, 6)
gT[7, 7] += sp.sin(th1) ** 2 / 6
gT[9, 9] += sp.sin(th2) ** 2 / 6
volT = sp.sin(th1) * sp.sin(th2) / 108
XT = [t, x1, x2, x3, r] + Y
t0 = time.time()
FT = LT.selfdual({(5, 6, 7, 8, 9): 4 * volT}, gT, XT)
hand = {(0, 1, 2, 3, 4): 4 * r ** 3, (5, 6, 7, 8, 9): 4 * volT}          # holography driver, backgrounds.py
same = set(FT) == set(hand) and all(sp.simplify(FT[k] - hand[k]) == 0 for k in hand)
check('2 selfdual on AdS5 black brane x T11 = hand-written F5', same, f'{FT}  ({time.time() - t0:.1f} s)')
# the electric half gives the same form
FT2 = LT.selfdual({(0, 1, 2, 3, 4): 4 * r ** 3}, gT, XT)
same = set(FT2) == set(hand) and all(sp.simplify(FT2[k] - hand[k]) == 0 for k in hand)
check('2b selfdual of the electric half = the same F5', same)

# 3. non-diagonal metric with D F5 = 0: no crash; value
srcs = AC.sources()
bgT = LT.Background(XT, gT, F5=FT, name='bb_T11')
orders = AC.needed_orders(srcs, bgT.present())
pt = {r: sp.Rational(13, 10), psi: sp.Rational(1, 3), th1: sp.Rational(11, 10), ph1: sp.Rational(1, 2), th2: sp.Rational(7, 10), ph2: sp.Rational(2, 5)}
P = LT.Point(bgT, pt, orders)
L = P.letters()
check('3 non-diagonal metric, D F5 = 0: letters made', len(L[('F5', 1)][1]) == 0, str({k: len(v[1]) for k, v in L.items()}))
res, st = AC.evaluate(L, srcs, lorentzian=P.lorentzian)
tot = AC.total(res)
exact = 768 * 180 * a ** 4 / sp.Rational(13, 10) ** 16
err = abs(tot - complex(exact))
check('3b T11 black brane value = 768*180 a^4 / r^16 within the error estimate', err <= AC.error(st), f'{tot!r} exact {float(exact)!r} |diff| {err:.2e} estimate {AC.error(st):.2e}')
check('5 total() is a number for one point', isinstance(tot, complex), repr(type(tot)))

# 4. Euclidean
gE = ads_part(euclid=True)
for k in range(5):
    gE[5 + k, 5 + k] = gS[5 + k, 5 + k]
XE = [tau, x1, x2, x3, r] + th
FE = LT.selfdual({(5, 6, 7, 8, 9): 4 * volS}, gE, XE, lorentzian=False)
bgE = LT.Background(XE, gE, F5=FE, name='bb_S5_euclid')
PE = LT.Point(bgE, {r: 1, **{s: sp.Rational(11, 10) for s in th}}, AC.needed_orders(srcs, bgE.present()))
LE = PE.letters()
resE, stE = AC.evaluate(LE, srcs, lorentzian=PE.lorentzian)
totE = AC.total(resE)
check('4 Euclidean black brane x S5 (F5 complex): density = 8640', not PE.lorentzian and abs(totE - 8640) <= AC.error(stE), f'{totE!r} estimate {AC.error(stE):.2e} F5 {FE}')
print('ALL PASS' if ok else 'SOME FAILED')
