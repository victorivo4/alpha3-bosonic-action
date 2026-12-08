"""The near-horizon black D0 brane in the string frame, units L = g_s = 1:

    ds^2 = -H^(-1/2) f dt^2 + H^(1/2) (dr^2 / f + r^2 dOmega_8^2),  H = r^-7,  f = 1 - x / r^7,
    exp(phi) = H^(3/4),  C1 = -dt / H.

At r = 1 the parameter x is (r0 / r)^7 (x = 0: extremal), rho = 1 and the curvature scale q is 1.  The eight angles are at pi / 2.
"""
import sympy as sp

t, r = sp.symbols('t r', positive=True)
angles = sp.symbols('theta1:9')
coordinates = [t, r, *angles]


def build(x):
    x = sp.Rational(x)
    H = r ** -7
    f = 1 - x / r ** 7
    g = sp.zeros(10, 10)
    g[0, 0] = -f / sp.sqrt(H)
    g[1, 1] = sp.sqrt(H) / f
    w = sp.sqrt(H) * r ** 2
    for k in range(8):
        g[2 + k, 2 + k] = w
        w = w * sp.sin(angles[k]) ** 2
    return dict(coordinates=coordinates, metric=g, dilaton=sp.Rational(3, 4) * sp.log(H), C1={t: -1 / H})


globals().update(build(sp.Rational(7, 16)))
points = [{r: 1, **{s: sp.pi / 2 for s in angles}}]
