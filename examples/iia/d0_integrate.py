"""BFSS / black D0: the alpha'^3 correction to the free energy and energy from the radial runs of radial.py on
d0_black.py (nodes w in (0, 1), r = 1/w^2, horizon r0 = 1, all angles pi/2).

  delta F = - zeta(3)/(49152 pi^7) * Omega_8 * int_1^inf dr [J8 sqrt|h| rho^-2](r, angles = pi/2)
          = - zeta(3)/(49152 pi^7) * Omega_8 * int_0^1 dw (2/w^3) [J8 * measure](r = 1/w^2)

(static: F = T I_E = -int d^9x L; the angular density at angles pi/2 is 1, and the measure integrates to Omega_8
= 32 pi^4/105).  Units of d0_black.py: d0 lambda = 1, g_s = 1, so N = 1/(60 pi^3), lambda = 1/d0, d0 = 240 pi^5,
T = 7/(4 pi).  Tree level scales as N^2 at fixed lambda, T; delta F/N^2 = a_F t^{23/5}, t = T/lambda^{1/3},
and the energy E = F - T dF/dT gives a_1 = (1 - 23/5) a_F.

    python3 d0_integrate.py RUN.jsonl [...]
"""
import json
import sys

import mpmath as mp
import sympy as sp

sys.path.insert(0, __file__.rsplit('/', 1)[0])
from bb_integrate import interp_weights  # noqa: E402

mp.mp.dps = 50
c = mp.zeta(3) / (49152 * mp.pi ** 7)
Om8 = 32 * mp.pi ** 4 / 105
d0 = 240 * mp.pi ** 5
N = 1 / (60 * mp.pi ** 3)
T = 7 / (4 * mp.pi)
t = T * d0 ** (mp.mpf(1) / 3)
lam13 = d0 ** (-mp.mpf(1) / 3)


def report(path, rule, n, integral, extra):
    dF = -c * Om8 * integral
    aF = dF / N ** 2 / lam13 / t ** (mp.mpf(23) / 5)            # energies in units of lambda^(1/3)
    a1 = (1 - mp.mpf(23) / 5) * aF
    out = dict(run=path, rule=rule, n=n, radial_integral=mp.nstr(integral, 20), aF=mp.nstr(aF, 15), a1_energy=mp.nstr(a1, 15),
               dS_over_N2_coef=mp.nstr(-(mp.mpf(23) / 5) * aF, 15), **extra)
    print(json.dumps(out))


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    head, pts = rows[0], [r for r in rows if 'node' in r]
    rule = head['rule']
    if rule == 'rat-exact':
        w = [sp.Rational(r['node']) for r in pts]
        val = [sp.Rational(r['J8_exact']) * sp.sympify(r['measure_exact']) * 2 / wi ** 3 for r, wi in zip(pts, w)]
        W = sp.Symbol('w')
        hold = [0, len(w) // 2]
        use = [i for i in range(len(w)) if i not in hold]
        # the integrand as a function of w: try a polynomial (it is one if J8 * measure is a polynomial in w)
        poly = sp.expand(sp.interpolate([(w[i], val[i]) for i in use], W))
        ok = all(sp.simplify(poly.subs(W, w[i]) - val[i]) == 0 for i in hold)
        extra = dict(polynomial_in_w=ok)
        if ok:
            exact = sp.integrate(poly, (W, 0, 1))
            extra.update(integrand=str(poly), integral_exact=str(exact))
        # a single power?  m from the first two nodes, then every node checked exactly
        import math
        m = round(math.log(abs(float(val[0] / val[1]))) / math.log(float(w[0] / w[1])))
        cvals = {v / wi ** m for v, wi in zip(val, w)}
        extra['single_power'] = (len(cvals) == 1)
        if len(cvals) == 1:
            C = cvals.pop()
            extra.update(power=m, coefficient=str(C), integral_exact=str(C / (m + 1)))
            integral_exact = C / (m + 1)
        ws = interp_weights([mp.mpf(x.p) / x.q for x in w])
        integral = mp.fsum(wi * mp.mpf(str(sp.N(v, 50))) for wi, v in zip(ws, val))
        if extra.get('single_power'):
            integral = mp.mpf(str(sp.N(integral_exact, 50)))
        report(path, rule, len(w), integral, extra)
    else:
        integral = mp.fsum(mp.mpf(r['weight']) * mp.mpf(r['J8']) * mp.mpf(r['measure']) * 2 / mp.mpf(r['node']) ** 3 for r in pts)
        report(path, rule, len(pts), integral, dict(min_digits=min(r['digits'] if r['digits'] is not None else 99 for r in pts),
                                                    modes=sorted(set(r['mode'][:40] for r in pts))))
