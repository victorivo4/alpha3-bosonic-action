"""AdS3 x S3 x S3 x S1 with NS-NS flux only (type IIA): an exact string background.

A gate: the alpha'^3 Lagrangian vanishes on it.  AdS3 of radius 1, spheres of radii 5/3 and 5/4
(1/R1^2 + 1/R2^2 = 1), constant dilaton, H = 2 vol(AdS3) + (2/R1) vol(S3_1) + (2/R2) vol(S3_2), no
Ramond-Ramond fields.  Homogeneous: both actions (c7, c10) must give 0 at a point.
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
H = {(t, x, z): 2 / z ** 3,
     (a1, b1, c1): 2 * R1 ** 2 * sp.sin(a1) ** 2 * sp.sin(b1),
     (a2, b2, c2): 2 * R2 ** 2 * sp.sin(a2) ** 2 * sp.sin(b2)}
points = [{z: 1, a1: sp.pi / 2, b1: sp.pi / 2, a2: sp.pi / 2, b2: sp.pi / 2}]
