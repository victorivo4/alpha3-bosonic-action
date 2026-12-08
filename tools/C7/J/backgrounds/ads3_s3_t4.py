"""AdS3 x S3 x T4 with NS-NS flux only (type IIA): an exact string background.

A gate: the alpha'^3 Lagrangian vanishes on it.  AdS3 and S3 of radius 1, constant dilaton (the string frame
is the frame of the tables), H = 2 (vol(AdS3) + vol(S3)), no Ramond-Ramond fields.  The space is homogeneous,
so the density is the same at every point and total derivatives do not contribute: both actions (c7, c10)
must give 0 at a point.
"""
import sympy as sp

t, x, z = sp.symbols('t x z', positive=True)
chi, theta, psi = sp.symbols('chi theta psi', positive=True)
flat = sp.symbols('y6:10')
coordinates = [t, x, z, chi, theta, psi, *flat]

metric = sp.diag(-1 / z ** 2, 1 / z ** 2, 1 / z ** 2, 1, sp.sin(chi) ** 2, sp.sin(chi) ** 2 * sp.sin(theta) ** 2, 1, 1, 1, 1)
dilaton = 0
H = {(t, x, z): 2 / z ** 3, (chi, theta, psi): 2 * sp.sin(chi) ** 2 * sp.sin(theta)}
points = [{z: 1, chi: sp.pi / 2, theta: sp.pi / 2}]
