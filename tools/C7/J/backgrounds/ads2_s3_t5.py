"""AdS2 x S3 x T5 with all three fluxes F2, H, F4 and a constant dilaton rho = 1/2 (type IIA).

ads3_s3_t4.py is, in eleven dimensions, AdS3 x S3 x T5 with G = 2 (vol(AdS3) + vol(S3)) ^ dy.  Write AdS3 of
radius 1 as a line bundle over AdS2,

    ds^2(AdS3) = (1/4) (-cosh(x)^2 dt^2 + dx^2 + (dpsi + sinh(x) dt)^2),

and reduce on psi instead of a flat circle.  With ds^2_11 = h + rho^2 (dpsi + C1)^2 and G = F4 + H ^ (dpsi + C1):

    rho = 1/2 (exp(phi) = rho^(3/2)),  C1 = sinh(x) dt (F2 = cosh(x) dx ^ dt),
    H = (1/4) cosh(x) dt ^ dx ^ dy (up to orientation),  F4 = 2 vol(S3) ^ dy,
    string-frame metric g = rho h,  h = (1/4)(-cosh(x)^2 dt^2 + dx^2) + ds^2(S3, radius 1) + ds^2(T5).

Homogeneous, and the eleven-dimensional J8 is the one of ads3_s3_t4.py, 0: both actions must give 0 at a
point.  It tests the sectors with F2, H and F4 together and the weights rho^(n(F2) - n(H)) with rho != 1.
"""
import sympy as sp

t, x = sp.symbols('t x', real=True)
chi, theta, phi3 = sp.symbols('chi theta phi3', positive=True)
y = sp.Symbol('y')
flat = sp.symbols('w1:5')
coordinates = [t, x, chi, theta, phi3, y, *flat]

rho = sp.Rational(1, 2)
h = sp.diag(-sp.cosh(x) ** 2 / 4, sp.Rational(1, 4), 1, sp.sin(chi) ** 2, sp.sin(chi) ** 2 * sp.sin(theta) ** 2, 1, 1, 1, 1, 1)
metric = rho * h
dilaton = sp.Rational(3, 2) * sp.log(rho)
C1 = {t: sp.sinh(x)}
H = {(t, x, y): sp.cosh(x) / 4}
F4 = {(chi, theta, phi3, y): 2 * sp.sin(chi) ** 2 * sp.sin(theta)}
points = [{x: 0, chi: sp.pi / 2, theta: sp.pi / 2}]
