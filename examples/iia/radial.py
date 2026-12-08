"""Evaluate J8 and the measure along one coordinate of a background file, at quadrature nodes, saving each
node as one JSON line as it is done (a rerun skips the nodes already in the file).

    python3 radial.py ACTION FILE COORD A B RULE N OUT.jsonl [--fixed name=value,...] [--map EXPR]

--nodes a,b,...: (rat-exact) these rational nodes instead of the rounded Gauss-Legendre ones.
--map EXPR: the nodes are values of a variable s on [A, B] and the coordinate is EXPR(s) (sympy, in s);
            for example --map '1/s**2' for r = 1/w^2 (the Jacobian is applied by the integration step).

RULE: gl-float   Gauss-Legendre nodes on [A, B], floating point (exact only where digits are lost)
      rat-exact  the Gauss-Legendre nodes rounded to rationals of denominator 1000, exact mode
                 (the weights of that rule are computed afterwards, by integrate.py, for the rounded nodes)
"""
import json
import os
import sys
import time
from fractions import Fraction

import mpmath as mp

sys.path.insert(0, os.path.dirname(__file__))
import holo  # noqa: E402
import sympy as sp  # noqa: E402

action, path, coord, A, B, rule, N, out = sys.argv[1:9]
fixed = {}
if '--fixed' in sys.argv:
    fixed = dict(it.split('=') for it in sys.argv[sys.argv.index('--fixed') + 1].split(','))
A, B, N = sp.Rational(A), sp.Rational(B), int(N)
DEN = int(sys.argv[sys.argv.index('--den') + 1]) if '--den' in sys.argv else 1000   # rat-exact: denominator of the rounded nodes
svar = sp.Symbol('s')
cmap = sp.sympify(sys.argv[sys.argv.index('--map') + 1]) if '--map' in sys.argv else svar
mp.mp.dps = 40
xs, ws = mp.gauss_quadrature(N, 'legendre') if hasattr(mp, 'gauss_quadrature') else (None, None)
if xs is None:
    from mpmath.calculus.quadrature import GaussLegendre
    raise SystemExit('mpmath without gauss_quadrature')
nodes = []
for xg, wg in zip(xs, ws):
    s = (mp.mpf(str(sp.N(A, 40))) + mp.mpf(str(sp.N(B, 40)))) / 2 + (mp.mpf(str(sp.N(B - A, 40))) / 2) * xg
    if rule == 'rat-exact':
        nodes.append((sp.Rational(Fraction(str(mp.nstr(s, 30))).limit_denominator(DEN)), None))
    else:
        nodes.append((sp.Float(mp.nstr(s, 30), 30), mp.nstr(wg * mp.mpf(str(sp.N(B - A, 40))) / 2, 30)))
if '--nodes' in sys.argv:                                      # rat-exact at explicit rational nodes (small heights)
    nodes = [(sp.Rational(v), None) for v in sys.argv[sys.argv.index('--nodes') + 1].split(',')]
nodes.sort(key=lambda q: float(q[0]))
done = set()
if os.path.exists(out):
    for line in open(out):
        r = json.loads(line)
        if 'node' in r:
            done.add(r['node'])
t0 = time.perf_counter()
S = holo.Session(action, log=lambda *a: print(*a, file=sys.stderr))
bg, _ = S.load(path)
names = {str(s): s for s in bg.x}
with open(out, 'a') as f:
    if not done:
        f.write(json.dumps(dict(header=True, action=action, file=os.path.basename(path), coord=coord, A=str(A), B=str(B), rule=rule, N=N,
                                fixed=fixed, map=str(cmap), timing=S.timing, machine=holo.machine())) + '\n')
    for s, w in nodes:
        if str(s) in done:
            continue
        p = {names[k]: sp.sympify(v) for k, v in fixed.items()}
        p[names[coord]] = cmap.subs(svar, s)
        r = S.density(bg, p, exact=(rule == 'rat-exact'))
        r.update(node=str(s), weight=w, peak_GiB=round(holo.peak_gib(), 3))
        f.write(json.dumps(r) + '\n')
        f.flush()
    f.write(json.dumps(dict(footer=True, wall_s=round(time.perf_counter() - t0, 2), peak_GiB=round(holo.peak_gib(), 3), load=os.getloadavg())) + '\n')
