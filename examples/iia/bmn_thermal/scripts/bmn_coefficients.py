"""Exact mu^2 coefficient of L = sqrt|h| rho^-2 J8 (C10) on thermal BMN at (u0, zeta0) for test values of the profiles.
One JSON line per (u0, zeta0, vector).

The mu^2 coefficient is a quadratic form in (Y, Y', C) plus a linear form in (D, K, a) (the values of the profiles at u0;
every higher jet follows from them): nine test vectors give its coefficients and a tenth checks them.

    python3 -B scripts/bmn_coefficients.py OUT.jsonl u0,zeta0 ...      (from examples/iia/bmn_thermal)
"""
import sys, time, json
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[4] / 'tools'))
import sympy as sp
from C7.J import background as G, core, program, parameter
from C7.J.backgrounds import bmn_thermal as M
import bmn_jets as BE
NAMES = ('Y', 'dY', 'C', 'D', 'K', 'a')
R = sp.Rational
VECTORS = {'Y': (1, 0, 0, 0, 0, 0), 'dY': (0, 1, 0, 0, 0, 0), 'C': (0, 0, 1, 0, 0, 0), 'Y+dY': (1, 1, 0, 0, 0, 0), 'Y+C': (1, 0, 1, 0, 0, 0),
           'dY+C': (0, 1, 1, 0, 0, 0), 'D': (0, 0, 0, 1, 0, 0), 'K': (0, 0, 0, 0, 1, 0), 'a': (0, 0, 0, 0, 0, 1),
           'check': (R(1, 3), R(-1, 5), R(2, 7), R(1, 11), R(3, 13), R(-1, 17))}
out_path = sys.argv[1]
pts = [tuple(R(v) for v in a.split(',')) for a in sys.argv[2:]]
mu = sp.Symbol('MU')
T = core.load_tables('c10'); Pr = program.cached(T)
done = set()
try:
    for line in open(out_path):
        d = json.loads(line); done.add((d['u'], d['zeta'], d['vector']))
except FileNotFoundError:
    pass
for u0, z0 in pts:
    for name, vec in VECTORS.items():
        if (str(u0), str(z0), name) in done:
            continue
        t0 = time.time()
        P = BE.profiles(u0, dict(zip(NAMES, vec)))
        g, phi, F2, H, F4 = M.build(mu, u0, (P, None))
        bg = G.Background(M.coordinates, g, dilaton=phi, F2=F2, H=H or None, F4=F4 or None, name='bmn')
        rep = parameter.evaluate(bg, M.point(u0, z0), T, Pr, mu, 2, even=True, multi=10)
        d = dict(u=str(u0), zeta=str(z0), vector=name, values=[str(x) for x in vec], L0=str(rep['integrand'][0]), L2=str(rep['integrand'][2]),
                 J8_0=str(rep['J8'][0]), J8_2=str(rep['J8'][2]), primes=len(rep['primes']), wall_s=round(time.time() - t0, 1))
        with open(out_path, 'a') as fh:
            fh.write(json.dumps(d) + '\n')
        print('DONE', u0, z0, name, d['wall_s'], flush=True)
