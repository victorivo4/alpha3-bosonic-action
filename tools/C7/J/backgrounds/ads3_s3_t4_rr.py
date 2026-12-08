"""AdS3 x S3 x T4 with Ramond-Ramond flux (type IIA): the NS-NS background of ads3_s3_t4.py reduced from
eleven dimensions on another circle.

In eleven dimensions ads3_s3_t4.py is AdS3 x S3 x T5 with G = H0 ^ dy, H0 = 2 (vol(AdS3) + vol(S3)) (unit
radii, constant dilaton).  Reducing on the circle at angle a in the (y, w) plane of T5 instead of y gives a
IIA solution with both fluxes:

    H = cos(a) H0,   F4 = -sin(a) H0 ^ dw',   the same metric, constant dilaton, no F2.

sin(a) = 1 is pure Ramond-Ramond flux (the D2-D4 relative of the F1-NS5 system).  Homogeneous: the density at
a point equals the eleven-dimensional J8, which is 0 (the NS-NS case); both actions (c7, c10) must give 0.
build(c, s) gives the fields for cos(a) = c, sin(a) = s; the module's fields are c, s = 3/5, 4/5.
"""
import sympy as sp

t, x, z = sp.symbols('t x z', positive=True)
chi, theta, psi = sp.symbols('chi theta psi', positive=True)
flat = sp.symbols('y6:10')
coordinates = [t, x, z, chi, theta, psi, *flat]
w = flat[0]

metric = sp.diag(-1 / z ** 2, 1 / z ** 2, 1 / z ** 2, 1, sp.sin(chi) ** 2, sp.sin(chi) ** 2 * sp.sin(theta) ** 2, 1, 1, 1, 1)
dilaton = 0
vol_ads = 1 / z ** 3
vol_s = sp.sin(chi) ** 2 * sp.sin(theta)


def build(c, s):
    c, s = sp.Rational(c), sp.Rational(s)
    H = {k: v for k, v in {(t, x, z): 2 * c * vol_ads, (chi, theta, psi): 2 * c * vol_s}.items() if v != 0}
    F4 = {k: v for k, v in {(t, x, z, w): -2 * s * vol_ads, (chi, theta, psi, w): -2 * s * vol_s}.items() if v != 0}
    return H, F4


H, F4 = build(sp.Rational(3, 5), sp.Rational(4, 5))
points = [{z: 1, chi: sp.pi / 2, theta: sp.pi / 2}]
