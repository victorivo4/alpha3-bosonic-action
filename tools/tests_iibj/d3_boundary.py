"""Precision test: D3 black brane x S5, the first-order
alpha'^3 free-energy coefficient c from an integral out to the AdS boundary, with NO cut and NO fitted tail.

    c = J_red / (6144 vol(S5) r0^4),   J_red = int_{r0}^{infinity} dr sqrt|g| L at one S5 point x vol(S5)/sqrt(g_S5)
    (the reduction over S5 uses homogeneity, checked to 1e-9 tonight; GKT / Pawelczyk-Theisen: c = 15/8)

Radial rule: Gauss-Legendre in y = 1 - r0/r on [0, 1] (the integrand is a polynomial of degree 11 in y, so 6 nodes are
exact; the largest node is at r = 30 r0 for 6 nodes, 1170 r0 for 40).  Modes: doubles at every node (the old
behaviour: noise of 1e-8 per node, amplified by r^5 near the boundary), dps='auto' (doubles where the error estimate
allows, 40 digits elsewhere), dps=40 everywhere.
Checks (after review, 30 Nov):
- every run: |c - c_rule| <= the integrator's bound J_error, where c_rule is the SAME rule (same double nodes, weights
  and measures) applied to the exact density 768*180 a^4/r^16 in 50-digit arithmetic.  J_error covers the evaluation
  and the integrator's double sums, not the quadrature rule; c_rule - 15/8 (the rule's own error, from the rounding of
  the Gauss nodes and weights) is printed separately.  Extended-precision runs must also give |c - 15/8| <= 1e-9.
- per point: |L - 768*180 a^4/r^16| <= the error estimate, in doubles, and at dps = 20 compared in 20-digit
  arithmetic before any rounding to doubles.

usage: python3 -B tests_iibj/d3_boundary.py [n_r list, default 6,10] [out.json]
"""
import json
import os
import sys
import time

import mpmath
import numpy as np
import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iibj import letters as LT, action as AC, integrate as IG, prec as PR     # noqa: E402

NR = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '6,10').split(',')]
OUT = sys.argv[2] if len(sys.argv) > 2 else None
a = sp.Rational(1, 2)
r0 = float(a) ** 0.25
t, x1, x2, x3, r, y = sp.symbols('t x1 x2 x3 r y', positive=True)
th = list(sp.symbols('th1:6', positive=True))
f = 1 - a / r ** 4
g = sp.zeros(10, 10)
g[0, 0] = -r ** 2 * f
for i in (1, 2, 3):
    g[i, i] = r ** 2
g[4, 4] = 1 / (r ** 2 * f)
w = sp.Integer(1)
for k in range(5):
    g[5 + k, 5 + k] = w
    w = w * sp.sin(th[k]) ** 2
volS = sp.sin(th[0]) ** 4 * sp.sin(th[1]) ** 3 * sp.sin(th[2]) ** 2 * sp.sin(th[3])
X = [t, x1, x2, x3, r] + th
bg = LT.Background(X, g, F5=LT.selfdual({(5, 6, 7, 8, 9): 4 * volS}, g, X), name='D3 black brane x S5')
T0 = time.time()
srcs = AC.sources()
t_load = time.time() - T0
fixed = {s: sp.Rational(11, 10) for s in th}
fixed.update({t: 0, x1: 0, x2: 0, x3: 0})
trivial = float(sp.N(sp.pi ** 3 / volS.subs(fixed), 30))
norm = 6144 * float(sp.N(sp.pi ** 3)) * r0 ** 4
exact_L = lambda rv: 768 * 180 * float(a) ** 4 / rv ** 16       # noqa: E731
report = dict(t_load=t_load, runs=[], bracket=[])
ok = True

for n in NR:
    for mode in (None, 'auto', 40):
        t1 = time.time()
        I = IG.Integrator(bg, [(r, (y, r0 / (1 - y)), 0, 1, n)], fixed=fixed, srcs=srcs, batch=n, dps=mode,
                          log=lambda m: None)
        st = I.run()
        c = complex(*st['J']).real * trivial / norm
        bound = st['J_error'] * trivial / norm
        dev = c - 15 / 8
        with mpmath.workdps(50):
            Jr = mpmath.fsum(mpmath.mpf(p['measure'][0]) * 768 * 180 * mpmath.mpf(1) / 16 / mpmath.mpf(p['x']['r']) ** 16
                             for p in st['points'])
            c_rule = float(Jr * mpmath.mpf(trivial) / mpmath.mpf(norm))
        rule_err = c_rule - 15 / 8
        good = abs(c - c_rule) <= bound and (mode is None or abs(dev) <= 1e-9)
        ok &= good
        row = dict(n_r=n, dps=mode, c=c, c_minus_15_8=dev, c_minus_c_rule=c - c_rule, rule_error=rule_err,
                   error_bound=bound, n_extended=st['n_extended'], n_over_tolerance=st['n_over_tolerance'],
                   wall=time.time() - t1, r_max=max(p['x']['r'] for p in st['points']))
        report['runs'].append(row)
        print(f"{'PASS' if good else 'FAIL'} n_r {n:3d} dps {str(mode):5s}: c - 15/8 = {dev:+.3e}; evaluation error "
              f"c - c_rule = {c - c_rule:+.1e} <= bound {bound:.1e}; rule's own error {rule_err:+.1e}; nodes in extended "
              f"precision {st['n_extended'] if mode == 'auto' else (n if mode else 0)}/{n} (over tolerance "
              f"{st['n_over_tolerance']}), largest node r = {row['r_max'] / r0:.0f} r0, {row['wall']:.1f} s", flush=True)
        if mode is None:                       # per-point bracket in doubles
            for p in st['points']:
                rv = p['x']['r']
                e = abs(p['L'][0] - exact_L(rv))
                report['bracket'].append(dict(r=rv, dps=None, L=p['L'][0], exact=exact_L(rv), err=e, estimate=p['error']))

# per-point bracket at dps = 20, compared in 20-digit arithmetic (no rounding to doubles; estimate without its rounding term)
orders = AC.needed_orders(srcs, bg.present())
for rv in (1.0, 1.7, 3.0, 6.0, 12.0, 30.0):
    P = LT.Point(bg, {**fixed, r: rv}, orders, dps=20)
    res, stt = AC.evaluate(P.letters(), srcs, lorentzian=P.lorentzian)
    with PR.working(20):
        vm = sum(v for secs in res.values() for v in secs.values())
        ex = mpmath.mpf(768 * 180) / 16 / mpmath.mpf(rv) ** 16
        e = float(abs(vm - ex))
    report['bracket'].append(dict(r=rv, dps=20, L=float(mpmath.re(vm)), exact=float(ex), err=e,
                                  estimate=stt['_point']['error'] - stt['_point']['rounding']))
nb = sum(1 for b in report['bracket'] if b['err'] <= b['estimate'])
worst = max(b['err'] / b['estimate'] for b in report['bracket'])
tight = sorted(b['estimate'] / max(b['err'], 1e-300) for b in report['bracket'] if b['err'] > 0)
ok &= nb == len(report['bracket'])
print(f"{'PASS' if nb == len(report['bracket']) else 'FAIL'} per-point error estimate brackets the true error at "
      f"{nb}/{len(report['bracket'])} nodes (max err/estimate {worst:.2f}; estimate/err median "
      f"{tight[len(tight) // 2] if tight else float('nan'):.1f})")
for b in report['bracket']:
    print(f"   r {b['r']:9.3f} dps {str(b['dps']):4s} L {b['L']:+.6e} exact {b['exact']:.6e} |err| {b['err']:.1e} estimate {b['estimate']:.1e}")
report['ok'] = bool(ok)
if OUT:
    json.dump(report, open(OUT, 'w'), indent=1)
print('ALL PASS' if ok else 'SOME FAILED')
