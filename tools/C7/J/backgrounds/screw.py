"""The screw: flat eleven dimensions divided by K = a d_z + b d_psi, seen from ten dimensions.

A gate: the complete J8 is (2835/2) (b / rho)^8 at every point, rho^2 = a^2 + b^2 r^2.
String frame g = rho h with h = dr^2 + (a r / rho)^2 dtheta^2 + flat; phi = (3/2) log rho; F2 = dC1.
"""
import sympy as sp

r, theta = sp.symbols('r theta', positive=True)
flat = sp.symbols('y2:10')
coordinates = [r, theta, *flat]


def build(a, b):
    a, b = sp.Rational(a), sp.Rational(b)
    rho = sp.sqrt(a ** 2 + b ** 2 * r ** 2)
    h = sp.diag(1, a ** 2 * r ** 2 / rho ** 2, *([1] * 8))
    return dict(coordinates=coordinates, metric=rho * h, dilaton=sp.Rational(3, 2) * sp.log(rho), F2={(r, theta): 2 * a ** 2 * b * r / rho ** 4})


globals().update(build(sp.Rational(3, 5), 1))
points = [{r: sp.Rational(4, 5)}]
