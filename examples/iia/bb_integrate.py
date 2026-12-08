"""Thermal free energy of ABJM from the radial runs of radial.py on abjm_black_brane.py (R7 = 3, k = 2, z0 = 1).

Euclidean action, background subtraction (thermal AdS4 x CP3 with the same proper period at the cut-off z = e):

  I_1/beta = -c Vol(CP3) V2 [ int_e^1 dz m(z) J8(z) - sqrt(f(e)) int_e^inf dz m(z) J8_0 ],   c = zeta(3)/(49152 pi^7)
           = -c Vol(CP3) V2 m1 [ int_0^1 ds s^-4 (J8(s) - J8_0) - J8_0/6 ] + O(e^3),

m(z) = sqrt|h| rho^-2 = m1 z^-4 (z0 = 1; f cancels), J8_0 the AdS4 x CP3 value.  The limit e -> 0 exists
because J8 - J8_0 = O(s^6) (checked from the data).  delta f = I_1/(beta V2) at T = 3/(4 pi); delta f ~ T^3.

    python3 bb_integrate.py RUN.jsonl [RUN.jsonl ...]
"""
import json
import sys

import mpmath as mp
import sympy as sp

mp.mp.dps = 50
J80 = sp.Rational(-16384, 243)                  # the evaluator on abjm_poincare.py, R7 = 3, k = 2 (exact mode)
K = 2
c = mp.zeta(3) / (49152 * mp.pi ** 7)
volcp3 = mp.pi ** 3 / 6
T = 3 / (4 * mp.pi)


def interp_weights(xs):
    """Weights of the interpolatory rule on [0, 1] with these nodes (exact for polynomials of degree < n)."""
    n = len(xs)
    # Legendre basis on [0, 1] for conditioning
    P = mp.matrix(n, n)
    for i in range(n):
        for j, x in enumerate(xs):
            P[i, j] = mp.legendre(i, 2 * x - 1)
    mom = mp.matrix([1] + [0] * (n - 1))
    return mp.lu_solve(P, mom)


def finish(name, rule, n, dI, m1, extra):
    dIf = m1 * (dI - mp.mpf(J80.p) / J80.q / 6)
    df = -c * volcp3 * dIf
    coef = df / (mp.zeta(3) * K ** 2 * T ** 3)       # delta f = coef * zeta(3) k^2 T^3
    ratioW = dI / (-(mp.mpf(J80.p) / J80.q) / 6)     # the Weyl part relative to the J8_0 (renormalized-volume) part
    out = dict(run=name, rule=rule, n=n, int_s4_dJ8=mp.nstr(dI, 20), delta_f_at_T=mp.nstr(df, 20),
               coef_zeta3_k2_T3=mp.nstr(coef, 20), coef_times_27pi=mp.nstr(coef * 27 * mp.pi, 20),
               weyl_over_volume_part=mp.nstr(ratioW, 20), **extra)
    print(json.dumps(out))
    return out


def main():
    for path in sys.argv[1:]:
        rows = [json.loads(l) for l in open(path)]
        head = rows[0]
        pts = [r for r in rows if 'node' in r]
        rule = head['rule']
        s = [mp.mpf(sp.Rational(r['node']).p) / sp.Rational(r['node']).q if rule == 'rat-exact' else mp.mpf(r['node']) for r in pts]
        m = [mp.mpf(r['measure_exact'] and str(sp.N(sp.Rational(r['measure_exact']), 50)) or r['measure']) for r in pts]
        # measure per unit s: times |d coordinate / ds| (map r = 1/s in the r-coordinate file)
        sv = sp.Symbol('s')
        jac = sp.lambdify(sv, sp.Abs(sp.diff(sp.sympify(head.get('map', 's')), sv)), 'mpmath')
        m = [mi * jac(si) for mi, si in zip(m, s)]
        m1s = [mi * si ** 4 for mi, si in zip(m, s)]
        m1 = m1s[0]
        spread = max(abs(x - m1) for x in m1s) / m1
        if rule == 'rat-exact':
            J = [sp.Rational(r['J8_exact']) for r in pts]
            dJ = [mp.mpf((j - J80).p) / (j - J80).q for j in J]
            w = interp_weights(s)
            dI = mp.fsum(wi * di / si ** 4 for wi, di, si in zip(w, dJ, s))
            # exact: is J8 a polynomial in s?  interpolate on all but two nodes, test the two
            S = sp.Symbol('s')
            sr = [sp.Rational(r['node']) for r in pts]
            hold = [0, len(sr) // 2]
            use = [i for i in range(len(sr)) if i not in hold]
            poly = sp.expand(sp.interpolate([(sr[i], J[i]) for i in use], S))
            ok = all(poly.subs(S, sr[i]) == J[i] for i in hold)
            extra = dict(measure_spread=float(spread), polynomial_in_s=ok, degree=int(sp.degree(poly, S)) if ok else None)
            if ok:
                dpoly = sp.Poly(sp.expand(poly - J80), S)
                low = min(mon[0] for mon in dpoly.monoms())
                exact_int = sum(cf / (e - 3) for (e,), cf in zip(dpoly.monoms(), dpoly.coeffs()))   # int_0^1 s^(e-4) ds
                extra.update(lowest_power_of_dJ8=int(low), polynomial=str(poly), int_exact=str(exact_int),
                             int_exact_float=str(sp.N(exact_int, 25)))
            finish(path, rule, len(s), dI, m1, extra)
        else:
            dJ = [mp.mpf(r['J8']) - mp.mpf(J80.p) / J80.q for r in pts]
            w = [mp.mpf(r['weight']) for r in pts]
            dI = mp.fsum(wi * di / si ** 4 for wi, di, si in zip(w, dJ, s))
            finish(path, rule, len(s), dI, m1, dict(measure_spread=float(spread), min_digits=min(r['digits'] or 99 for r in pts),
                                                 modes=sorted(set(r['mode'][:12] for r in pts))))


if __name__ == '__main__':
    main()
