"""Backgrounds typed in as in the papers (Einstein frame, L = 1, constant axio-dilaton phi = chi = 0, G = 0).

AdS5 black brane (Poincare patch, horizon r0, a = r0^4) times an internal Einstein space X5 with R_mn = 4 g_mn:
    ds^2 = r^2 (-f dt^2 + dx_1^2 + dx_2^2 + dx_3^2) + dr^2/(r^2 f) + ds^2(X5),   f = 1 - a/r^4,   T = r0/pi
    F5 = 4 (vol(AdS5 part) + vol(X5))   (self-dual in iibj's orientation; see check_selfdual)
a = 0 is the vacuum AdS5 x X5.
X5 = S5 (round, angles th1..th5) or T11 (Klebanov-Witten T^{1,1}, coordinates psi, th1, ph1, th2, ph2):
    ds^2(T11) = (1/9)(dpsi + cos th1 dph1 + cos th2 dph2)^2 + (1/6) sum_i (dth_i^2 + sin^2 th_i dph_i^2)
"""
import sympy as sp
import holo_integrate as HI

LT = HI.LT

t, x1, x2, x3, r = sp.symbols('t x1 x2 x3 r', positive=True)


def internal(name):
    """-> (symbols, 5x5 metric, sqrt det, volume, coordinate ranges [(sym, lo, hi)])"""
    if name == 'S5':
        th = list(sp.symbols('th1:6', positive=True))
        g = sp.zeros(5, 5)
        w = sp.Integer(1)
        for k in range(5):
            g[k, k] = w
            w = w * sp.sin(th[k]) ** 2
        vol = sp.sin(th[0]) ** 4 * sp.sin(th[1]) ** 3 * sp.sin(th[2]) ** 2 * sp.sin(th[3])
        rng = [(th[k], 0, sp.pi) for k in range(4)] + [(th[4], 0, 2 * sp.pi)]
        return th, g, vol, sp.pi ** 3, rng
    if name == 'T11':
        psi, th1, ph1, th2, ph2 = sp.symbols('psi th1 ph1 th2 ph2', positive=True)
        X = [psi, th1, ph1, th2, ph2]
        e = [1, 0, sp.cos(th1), 0, sp.cos(th2)]       # dpsi + cos th1 dph1 + cos th2 dph2 in (psi, th1, ph1, th2, ph2)
        g = sp.zeros(5, 5)
        for i in range(5):
            for j in range(5):
                g[i, j] = sp.Rational(1, 9) * e[i] * e[j]
        g[1, 1] += sp.Rational(1, 6)
        g[3, 3] += sp.Rational(1, 6)
        g[2, 2] += sp.sin(th1) ** 2 / 6
        g[4, 4] += sp.sin(th2) ** 2 / 6
        vol = sp.sin(th1) * sp.sin(th2) / 108
        assert sp.simplify(g.det() - vol ** 2) == 0
        rng = [(psi, 0, 4 * sp.pi), (th1, 0, sp.pi), (ph1, 0, 2 * sp.pi), (th2, 0, sp.pi), (ph2, 0, 2 * sp.pi)]
        return X, g, vol, 16 * sp.pi ** 3 / 27, rng
    raise ValueError(name)


def black_brane(a, X5='S5'):
    Y, gX, volX, VX, rng = internal(X5)
    X = [t, x1, x2, x3, r] + list(Y)
    f = 1 - a / r ** 4
    g = sp.zeros(10, 10)
    g[0, 0] = -r ** 2 * f
    for i in (1, 2, 3):
        g[i, i] = r ** 2
    g[4, 4] = 1 / (r ** 2 * f)
    for i in range(5):
        for j in range(5):
            g[5 + i, 5 + j] = gX[i, j]
    F5 = {(0, 1, 2, 3, 4): 4 * r ** 3, (5, 6, 7, 8, 9): 4 * volX}
    bg = LT.Background(X, g, F5=F5, name=f'bb_{X5}_a{a}')
    return bg, dict(X=X, Y=Y, volX=volX, VX=VX, rng=rng, f=f)
