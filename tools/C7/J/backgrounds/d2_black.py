"""(Used by tests_fixes.py; orientation +1 fixed.)

The near-horizon near-extremal D2 brane (dual to 3d maximally supersymmetric Yang-Mills at temperature T),
string frame, alpha' = 1 (Itzhaki-Maldacena-Sonnenschein-Yankielowicz):

    ds^2 = H^{-1/2} (-f dt^2 + dx1^2 + dx2^2) + H^{1/2} (dr^2/f + r^2 dOmega_6^2),  H = 6 pi^2 lambda / r^5,
    f = 1 - r0^5/r^5,  e^phi = g_s H^{1/4},  C3 = H^{-1}/g_s dt dx1 dx2,   lambda = g_s N  (= g_YM^2 N), r = U.

Units: 6 pi^2 lambda = 1, g_s = 1 (so N = lambda = 1/(6 pi^2)); every function value is rational at rational
r^(1/6), so the exact mode applies at r = 1/w^6.  Horizon r0 = 1, T = 5/(4 pi) r0^{3/2}/sqrt(6 pi^2 lambda).
The orientation (+1) and the sign of C3 together give D2 or anti-D2.
"""
import sympy as sp
t, x1, x2, r = sp.symbols('t x1 x2 r', positive=True)
angles = sp.symbols('theta1:7')
coordinates = [t, x1, x2, r, *angles]
harmonic = r ** -5
f = 1 - 1 / r ** 5
metric = sp.zeros(10, 10)
metric[0, 0] = -f / sp.sqrt(harmonic)
metric[1, 1] = metric[2, 2] = 1 / sp.sqrt(harmonic)
metric[3, 3] = sp.sqrt(harmonic) / f
w = sp.sqrt(harmonic) * r ** 2
for k in range(6):
    metric[4 + k, 4 + k] = w
    w = w * sp.sin(angles[k]) ** 2
dilaton = sp.Rational(1, 4) * sp.log(harmonic)
C3 = {(t, x1, x2): 1 / harmonic}
orientation = 1
points = [{r: 64, **{s: sp.pi / 2 for s in angles}}]
