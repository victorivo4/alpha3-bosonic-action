"""The near-horizon black D0 brane (dual to BFSS at temperature T), string frame, alpha' = 1:

    ds^2 = -H^{-1/2} f dt^2 + H^{1/2} (dr^2/f + r^2 dOmega_8^2),  H = d0 lambda / r^7,  f = 1 - r0^7/r^7,
    e^phi = g_s H^{3/4},  C1 = -H^{-1}/g_s,           d0 = 240 pi^5,  g_s = 4 pi^2 lambda / N   (r = U)

(Itzhaki-Maldacena-Sonnenschein-Yankielowicz; Wiseman-Withers).  Units: d0 lambda = 1 and g_s = 1, so that
every function value is rational at rational sqrt(r) (the exact mode applies); then lambda = 1/d0 and
N = 4 pi^2 lambda / g_s = 1/(60 pi^3).  Physical results are restored by the N^2 and T scalings (driver d0.py).
Horizon r0 = 1, T = 7/(4 pi) r0^{5/2} / sqrt(d0 lambda) = 7/(4 pi).  The same form as C7/J/backgrounds/d0.py,
with r0 = 1 instead of r0^7 = 7/16.
"""
import sympy as sp
t, r = sp.symbols('t r', positive=True)
angles = sp.symbols('theta1:9')
coordinates = [t, r, *angles]
harmonic = r ** -7
f = 1 - 1 / r ** 7
metric = sp.zeros(10, 10)
metric[0, 0] = -f / sp.sqrt(harmonic)
metric[1, 1] = sp.sqrt(harmonic) / f
w = sp.sqrt(harmonic) * r ** 2
for k in range(8):
    metric[2 + k, 2 + k] = w
    w = w * sp.sin(angles[k]) ** 2
dilaton = sp.Rational(3, 4) * sp.log(harmonic)
C1 = {t: -1 / harmonic}
points = [{r: 4, **{s: sp.pi / 2 for s in angles}}]
