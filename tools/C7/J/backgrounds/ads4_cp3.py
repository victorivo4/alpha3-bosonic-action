"""AdS4 x CP3 (the ABJM background), c = 2: AdS4 of curvature -4 in Poincare coordinates, CP3 with the
Fubini-Study metric in affine coordinates w_i = u_i + i v_i, F2 = c * (Kaehler form), F4 = 3 c * vol(AdS4),
H = 0, constant dilaton (so the string frame is the frame of the tables).

A gate: even +2,123,712, odd -2,566,080 (abjm_expected.json, an independent evaluation).
CP3 with X = (u1, v1, u2, v2, u3, v3), n = 1 + X.X:  ds^2 = (4 / c^2) (n dX.dX - (X.dX)^2 - (JX.dX)^2) / n^2,
J d/du = d/dv, J d/dv = -d/du, Kaehler form omega(A, B) = g(JA, B).
"""
import sympy as sp

c = 2
t, x, y, z = sp.symbols('t x y z')
X = sp.symbols('u1 v1 u2 v2 u3 v3')
coordinates = [t, x, y, z, *X]

L = sp.Rational(1, c)
n = 1 + sum(a ** 2 for a in X)
JX = [-X[1], X[0], -X[3], X[2], -X[5], X[4]]
fs = sp.Matrix(6, 6, lambda a, b: sp.Rational(4, c * c) * (n * int(a == b) - X[a] * X[b] - JX[a] * JX[b]) / n ** 2)
metric = sp.zeros(10, 10)
for a, sign in enumerate((-1, 1, 1, 1)):
    metric[a, a] = sign * L ** 2 / z ** 2
metric[4:, 4:] = fs
dilaton = 0
partner, sign = [1, 0, 3, 2, 5, 4], [1, -1, 1, -1, 1, -1]              # J d/dX_a = sign_a d/dX_partner(a)
omega = sp.Matrix(6, 6, lambda a, b: sign[a] * fs[partner[a], b])
F2 = {(4 + a, 4 + b): c * sp.Rational(c * c, 4) * omega[a, b] for a in range(6) for b in range(a + 1, 6)}
F4 = {(t, x, y, z): 3 * c * (L / z) ** 4}
points = [{z: sp.Rational(1, c)}]
