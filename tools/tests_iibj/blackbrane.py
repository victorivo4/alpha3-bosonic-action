"""AdS5 black brane x S5 in coordinates (Poincare patch and sphere angles): must give 768*180*a^4 at r = 1."""
import sys, time
import sympy as sp
sys.path.insert(0, __file__.rsplit('/', 2)[0])
from iibj import letters as LT, action as AC

a_val = sp.Rational(sys.argv[1]) if len(sys.argv) > 1 else sp.Rational(1, 2)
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
volS = sp.sqrt(sp.prod([g[5 + k, 5 + k] for k in range(5)]))
volS = sp.sin(th[0]) ** 4 * sp.sin(th[1]) ** 3 * sp.sin(th[2]) ** 2 * sp.sin(th[3])
F5 = LT.selfdual_diag({(5, 6, 7, 8, 9): 4 * volS}, g, X)
F5 = {k: sp.powsimp(sp.simplify(v), force=True) for k, v in F5.items()}
print('F5 components:', F5)
bg = LT.Background(X, g, F5=F5, name='blackbrane')
t0 = time.time()
srcs = AC.sources(extra=[('F5x8', AC.F5X8, 'real_as_is')])
print('sources', len(srcs), round(time.time() - t0, 1), 's')
orders = AC.needed_orders(srcs, bg.present())
print('orders', orders)
t0 = time.time()
pt = LT.Point(bg, {r: 1, **{s: sp.Rational(11, 10) for s in th}}, orders)
L = pt.letters()
print('letters', {k: len(v[1]) for k, v in L.items()}, round(time.time() - t0, 1), 's; series degree', pt.N, 'monomials', pt.B.M)
t0 = time.time()
res, stats = AC.evaluate(L, srcs, lorentzian=pt.lorentzian, log=print)
print('contractions', round(time.time() - t0, 1), 's')
print('by group', AC.by_group(res))
print('TOTAL', AC.total(res), ' expected', float(768 * 180 * a_val ** 4))
