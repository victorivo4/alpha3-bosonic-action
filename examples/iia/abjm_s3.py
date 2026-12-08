"""ABJM free energy on S^3: the alpha'^3 correction from the C7/J evaluator, end to end.

The background is typed from the ABJM paper (backgrounds/abjm_poincare.py, parameters R7, k).  The density
is evaluated at several points (homogeneity is checked, not assumed), then

    delta F = - zeta(3) / (49152 pi^7) * Vol_ren(H^4_1) * Vol(CP3_FS) * [J8 * sqrt|h| rho^-2 at z = 1]

(Euclidean action I_E = -i S_L; the action is zeta(3) alpha'^3/(384 * 2 kappa^2) int sqrt|h| rho^-2 J8 with
2 kappa^2 = (2 pi)^7, alpha' = 1).  In Poincare coordinates at z = 1 the measure is the density per unit
coordinate volume, which equals the density per unit volume of unit AdS4 times CP3_FS.  Vol_ren(H^4) = 4 pi^2/3
(odd-dimensional boundary: local counterterms only remove powers of the cutoff), Vol(CP3_FS) = pi^3/6.

    python3 abjm_s3.py [ACTION R7 K] [--exact] > OUT.json      (default: c10 3 2; C10 switches to exact by itself)
"""
import json
import os
import sys
import time

import mpmath as mp

T0 = time.perf_counter()
action, R7, K = (sys.argv[1:4] + ['c10', '3', '2'][len(sys.argv[1:4]):])[:3] if len(sys.argv) < 4 else sys.argv[1:4]
exact = '--exact' in sys.argv
os.environ['ABJM_R7'], os.environ['ABJM_K'] = R7, K
sys.path.insert(0, os.path.dirname(__file__))
import holo  # noqa: E402
import sympy as sp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
S = holo.Session(action, log=lambda *a: print(*a, file=sys.stderr))
bg, _ = S.load(os.path.join(HERE, 'backgrounds', 'abjm_poincare.py'))
z, u1, v2, u3 = [s for s in bg.x if str(s) in ('z', 'u1', 'v2', 'u3')]
pts = [{z: 1}, {z: sp.Rational(7, 3)}, {z: sp.Rational(1, 2), u1: sp.Rational(1, 3), v2: sp.Rational(-2, 5), u3: sp.Rational(3, 4)}]
recs = []
for p in pts:
    r = S.density(bg, p, exact=exact)
    r['point'] = {str(a): str(b) for a, b in p.items()}
    recs.append(r)
    print(json.dumps(r), file=sys.stderr)
sh = S.onshell(bg, pts[0])
# J8 is a scalar: on a homogeneous background it must be the same at every point
spread = max(abs(r['J8'] - recs[0]['J8']) for r in recs) / abs(recs[0]['J8'])
# the integrand per unit volume of (unit AdS4) x (CP3_FS): J8 * sqrt|h| rho^-2 at z = 1, X = 0
dens = recs[0]['J8'] * recs[0]['measure']
if recs[0]['J8_exact']:
    dens = sp.sympify(recs[0]['J8_exact']) * sp.sympify(recs[0]['measure_exact'])
mp.mp.dps = 30
dF = -mp.zeta(3) / (49152 * mp.pi ** 7) * (4 * mp.pi ** 2 / 3) * (mp.pi ** 3 / 6) * mp.mpf(str(sp.N(dens, 30)))
target = mp.zeta(3) * int(K) ** 2 / (8 * mp.pi ** 2)
out = dict(action=action, R7=R7, k=K, exact=exact, points=recs, onshell=sh, homogeneity_spread=spread,
           integrand_per_unit_volume=str(dens), R7_8_J8=str(sp.N(sp.sympify(R7) ** 8 * recs[0]['J8'] if not recs[0]['J8_exact'] else sp.sympify(R7) ** 8 * sp.sympify(recs[0]['J8_exact']), 15)),
           deltaF=mp.nstr(dF, 20), localization_zeta3_k2_over_8pi2=mp.nstr(target, 20), ratio=mp.nstr(dF / target, 20),
           timing=dict(S.timing, total_s=round(time.perf_counter() - T0, 2), peak_GiB=round(holo.peak_gib(), 3)), machine=holo.machine())
print(json.dumps(out, indent=1))
