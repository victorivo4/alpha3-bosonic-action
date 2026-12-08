"""The planar AdS4 black brane x CP3 (ABJM at temperature T), typed as the ABJM background
(abjm_poincare.py) with the AdS4 factor replaced by the black brane, in Poincare-like coordinates:

    ds^2_string = (R^3/(4k)) [ (-f dt^2 + dx^2 + dy^2 + dz^2/f)/z^2 + 4 ds^2_CP3 ],  f = 1 - (z/z0)^3,
    e^{2 phi} = R^3/k^3,  F4 = (3/8) R^3 dt dx dy dz / z^4,  F2 = 2 k J_FS.

Horizon at z = z0 (= 1 here), boundary at z = 0, T = 3/(4 pi z0).  The coordinate order and F4 are those of
abjm_poincare.py, so the orientation is the same.  Parameters R7, k from ABJM_R7, ABJM_K (default 3, 2).
"""
import os
import sympy as sp

R7 = sp.Rational(os.environ.get('ABJM_R7', '3'))
k = sp.Rational(os.environ.get('ABJM_K', '2'))
z0 = 1
t, x, y, z = sp.symbols('t x y z')
X = sp.symbols('u1 v1 u2 v2 u3 v3')
coordinates = [t, x, y, z, *X]

pref = R7 ** 3 / (4 * k)
f = 1 - (z / z0) ** 3
n = 1 + sum(a ** 2 for a in X)
JX = [-X[1], X[0], -X[3], X[2], -X[5], X[4]]
fs = sp.Matrix(6, 6, lambda a, b: (n * int(a == b) - X[a] * X[b] - JX[a] * JX[b]) / n ** 2)
metric = sp.zeros(10, 10)
metric[0, 0] = -pref * f / z ** 2
metric[1, 1] = metric[2, 2] = pref / z ** 2
metric[3, 3] = pref / (z ** 2 * f)
metric[4:, 4:] = 4 * pref * fs
dilaton = sp.Rational(1, 2) * sp.log(R7 ** 3 / k ** 3)
partner, sgn = [1, 0, 3, 2, 5, 4], [1, -1, 1, -1, 1, -1]
JFS = sp.Matrix(6, 6, lambda a, b: sgn[a] * fs[partner[a], b])
F2 = {(4 + a, 4 + b): 2 * k * JFS[a, b] for a in range(6) for b in range(a + 1, 6)}
F4 = {(t, x, y, z): sp.Rational(3, 8) * R7 ** 3 / z ** 4}
points = [{z: sp.Rational(1, 2)}]
