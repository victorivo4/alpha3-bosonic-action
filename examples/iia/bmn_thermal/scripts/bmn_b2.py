"""The BMN thermal mass: the order-mu^2 part of the C10 Lagrangian density on the thermal BMN background
(backgrounds/bmn_thermal.py), integrated over zeta at fixed u.

    python3 -B scripts/bmn_b2.py OUT.json u1 u2 ...      (from examples/iia/bmn_thermal)

For each u: R0(u) = int_0^1 dzeta L(mu = 0) and R2(u) = int_0^1 dzeta [L]_{mu^2}, L = sqrt|h| rho^-2 J8 at the
point with every angle at pi/2 (the S^2 and S^5 volumes, 4 pi and pi^3, are common factors).  [L]_{mu^2} is fitted
from mu = MUS (L is even in mu: the fluxes are odd, the metric even) as c2 mu^2 + c4 mu^4 + c6 mu^6, which
averages the floating-point noise of C10 on this background (about 6.5 digits).
The background omits v2 (the SO(9) 44): it is a solution only after the angular integral, which is enough for
C10 (its difference from C7 is equation-of-motion terms, whose 44 part integrates to zero against the singlet D0).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / 'tools'))
from C7.J import background as G, core, floating, gates_c10, program     # noqa: E402

MUS = (sp.Rational(1, 20), sp.Rational(3, 40), sp.Rational(1, 10), sp.Rational(1, 8), sp.Rational(3, 20))
ZN = 8


def run(us, out, log=print):
    T = core.load_tables('c10')
    P = program.cached(T)
    m = gates_c10.example('bmn_thermal')
    zx, zw = np.polynomial.legendre.leggauss(ZN)
    zx, zw = (zx + 1) / 2, zw / 2
    rows = []
    for u0 in us:
        t0 = time.time()
        u0 = sp.Rational(u0)
        prof = m.profiles(u0)
        R0, R2, noise = 0.0, 0.0, 0.0
        cache = {}
        for mu in (0,) + MUS:
            g, phi, F2, H, F4 = m.build(mu, u0, prof)
            cache[mu] = G.Background(m.coordinates, g, dilaton=phi, F2=F2, H=H or None, F4=F4 or None, name='bmn')
        for zv, wv in zip(zx, zw):
            pt = m.point(u0, sp.Float(zv, 20))
            L = {}
            err = 0.0
            for mu, bg in cache.items():
                r = floating.evaluate(bg, pt, T, P)
                L[mu] = r['J8'].real * r['measure']
                err = max(err, r['error'] * r['measure'])
            x = np.array([float(mu) ** 2 for mu in MUS])
            yv = np.array([L[mu] - L[0] for mu in MUS])
            A = np.stack([x, x ** 2, x ** 3], 1)
            coef, *_ = np.linalg.lstsq(A, yv, rcond=None)
            R0 += wv * L[0]
            R2 += wv * coef[0]
            noise += wv * err / float(MUS[0]) ** 2
        rows.append(dict(u=str(u0), R0=R0, R2=R2, noise_R2=noise, seconds=round(time.time() - t0, 1)))
        log(f'u = {u0}: R0 = {R0:.12g}, R2 = {R2:.10g} (noise about {noise:.2g}), {time.time() - t0:.0f} s')
        Path(out).write_text(json.dumps(rows, indent=1) + '\n')
    return rows


if __name__ == '__main__':
    run(sys.argv[2:], sys.argv[1])
