"""Self-dual Taub-NUT-AdS4 x CP3: the ABJM background with H^4 replaced by an Einstein filling with Weyl
curvature (Euclidean signature).

    ds^2_4 = (r^2 - n^2)/D dr^2 + (r^2 - n^2)(dtheta^2 + sin^2 theta dphi^2) + 4 n^2 D/(r^2 - n^2) (dpsi + cos theta dphi)^2,
    D = r^2 + n^2 - 2 m r + 4 (r^4 - 6 n^2 r^2 - 3 n^4),  m = n - 16 n^3   (Ric = -12 g, radius 1/2 as ads4_cp3.py),

CP3, F2 and the dilaton as in ads4_cp3.py.  n = 1/4 is H^4 (m = 0).  W^2 = 96 m^2/(r + n)^6 (checked
numerically), and the integral over r >= n of sqrt(g_4)/(sin theta) W^2 is 2 m^2/n^2.

The physical four-form is imaginary in Euclidean signature, F4 = 3 c i vol_4 (the continuation of ads4_cp3.py's
real 3 c vol(AdS4)).  This file gives the REAL F4 = 3 c vol_4: J8 is a polynomial in F4, so a sector with k
four-forms is multiplied afterwards by (-i)^k (physics/graviton_b.py).  build(n) gives the fields for a value of n.
"""
import sympy as sp

c = 2
r, theta, phi, psi = sp.symbols('r theta phi psi')
X = sp.symbols('u1 v1 u2 v2 u3 v3')
coordinates = [r, theta, phi, psi, *X]
L = sp.Rational(1, c)
nX = 1 + sum(a ** 2 for a in X)
JX = [-X[1], X[0], -X[3], X[2], -X[5], X[4]]
fs = sp.Matrix(6, 6, lambda a, b: sp.Rational(4, c * c) * (nX * int(a == b) - X[a] * X[b] - JX[a] * JX[b]) / nX ** 2)
partner, sign = [1, 0, 3, 2, 5, 4], [1, -1, 1, -1, 1, -1]
omega = sp.Matrix(6, 6, lambda a, b: sign[a] * fs[partner[a], b])
F2 = {(4 + a, 4 + b): c * sp.Rational(c * c, 4) * omega[a, b] for a in range(6) for b in range(a + 1, 6)}
dilaton = 0


def build(n):
    n = sp.Rational(n)
    m = n - 16 * n ** 3
    D = r ** 2 + n ** 2 - 2 * m * r + 4 * (r ** 4 - 6 * n ** 2 * r ** 2 - 3 * n ** 4)
    g = sp.zeros(10, 10)
    A = 4 * n ** 2 * D / (r ** 2 - n ** 2)
    g[0, 0] = (r ** 2 - n ** 2) / D
    g[1, 1] = r ** 2 - n ** 2
    g[2, 2] = (r ** 2 - n ** 2) * sp.sin(theta) ** 2 + A * sp.cos(theta) ** 2
    g[3, 3] = A
    g[2, 3] = g[3, 2] = A * sp.cos(theta)
    g[4:, 4:] = fs
    F4 = {(r, theta, phi, psi): 3 * c * 2 * n * (r ** 2 - n ** 2) * sp.sin(theta)}
    return g, F4, m


metric, F4, _ = build(sp.Rational(1, 4))
points = [{r: 1, theta: sp.pi / 2}]
