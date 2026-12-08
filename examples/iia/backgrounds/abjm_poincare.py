"""AdS4 x CP3, the ABJM background, typed from ABJM (arXiv:0806.1218, sec. 4) in the evaluator's units
(alpha' = 1, l_p = 1, M-theory circle z ~ z + 2 pi):

    ds^2_string = (R^3/(4k)) (ds^2_AdS4 + 4 ds^2_CP3),  e^{2 phi} = R^3/k^3,
    F4 = (3/8) R^3 vol(unit AdS4),  F2 = k d(omega) = 2 k J_FS,

R = R7 the radius of S^7/Z_k in Planck units (R^6 = 32 pi^2 k N), ds^2_CP3 the Fubini-Study metric
(Ricci = 8 g, volume pi^3/6) in affine coordinates w_i = u_i + i v_i, J_FS its Kaehler form.
Unit AdS4 in Poincare coordinates, Lorentzian (time first).  Parameters: R7, k (rational values,
so that the exact mode applies).  Set by the environment ABJM_R7, ABJM_K (default 3 and 2).
"""
import os
import sympy as sp

R7 = sp.Rational(os.environ.get('ABJM_R7', '3'))
k = sp.Rational(os.environ.get('ABJM_K', '2'))
t, x, y, z = sp.symbols('t x y z')
X = sp.symbols('u1 v1 u2 v2 u3 v3')
coordinates = [t, x, y, z, *X]

pref = R7 ** 3 / (4 * k)                                   # string-frame prefactor R^3/(4k)
n = 1 + sum(a ** 2 for a in X)
JX = [-X[1], X[0], -X[3], X[2], -X[5], X[4]]
fs = sp.Matrix(6, 6, lambda a, b: (n * int(a == b) - X[a] * X[b] - JX[a] * JX[b]) / n ** 2)
metric = sp.zeros(10, 10)
for a, sign in enumerate((-1, 1, 1, 1)):
    metric[a, a] = sign * pref / z ** 2
metric[4:, 4:] = 4 * pref * fs
dilaton = sp.Rational(1, 2) * sp.log(R7 ** 3 / k ** 3)
partner, sgn = [1, 0, 3, 2, 5, 4], [1, -1, 1, -1, 1, -1]
JFS = sp.Matrix(6, 6, lambda a, b: sgn[a] * fs[partner[a], b])   # Kaehler form J(A, B) = g(JA, B)
F2 = {(4 + a, 4 + b): 2 * k * JFS[a, b] for a in range(6) for b in range(a + 1, 6)}
F4 = {(t, x, y, z): sp.Rational(3, 8) * R7 ** 3 / z ** 4}
points = [{z: 1}]
