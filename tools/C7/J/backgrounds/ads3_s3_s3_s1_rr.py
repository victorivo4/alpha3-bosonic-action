"""AdS3 x S3 x S3 x S1 with Ramond-Ramond flux (type IIA): ads3_s3_s3_s1.py reduced from eleven dimensions
on a circle at angle a in the plane of its S1 and the eleven-dimensional circle.

    H = cos(a) H0,   F4 = -sin(a) H0 ^ dw',   H0 = 2 vol(AdS3) + (2/R1) vol(S3_1) + (2/R2) vol(S3_2),

the same metric (R1 = 5/3, R2 = 5/4), constant dilaton, no F2.  Homogeneous: both actions must give 0.
build(c, s) for cos(a) = c, sin(a) = s; the module's fields are c, s = 3/5, 4/5.
"""
import sympy as sp

t, x, z = sp.symbols('t x z', positive=True)
a1, b1, c1, a2, b2, c2 = sp.symbols('chi1 theta1 psi1 chi2 theta2 psi2', positive=True)
w = sp.Symbol('w')
coordinates = [t, x, z, a1, b1, c1, a2, b2, c2, w]

R1, R2 = sp.Rational(5, 3), sp.Rational(5, 4)
metric = sp.diag(-1 / z ** 2, 1 / z ** 2, 1 / z ** 2,
                 R1 ** 2, R1 ** 2 * sp.sin(a1) ** 2, R1 ** 2 * sp.sin(a1) ** 2 * sp.sin(b1) ** 2,
                 R2 ** 2, R2 ** 2 * sp.sin(a2) ** 2, R2 ** 2 * sp.sin(a2) ** 2 * sp.sin(b2) ** 2, 1)
dilaton = 0
H0 = {(t, x, z): 2 / z ** 3,
      (a1, b1, c1): 2 * R1 ** 2 * sp.sin(a1) ** 2 * sp.sin(b1),
      (a2, b2, c2): 2 * R2 ** 2 * sp.sin(a2) ** 2 * sp.sin(b2)}


def build(c, s):
    c, s = sp.Rational(c), sp.Rational(s)
    H = {k: c * v for k, v in H0.items()} if c else {}
    F4 = {k + (w,): -s * v for k, v in H0.items()} if s else {}
    return H, F4


H, F4 = build(sp.Rational(3, 5), sp.Rational(4, 5))
points = [{z: 1, a1: sp.pi / 2, b1: sp.pi / 2, a2: sp.pi / 2, b2: sp.pi / 2}]
