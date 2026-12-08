"""Pilch-Warner: recompute the charge-0 alpha'^3 Lagrangian at one node of the 12-point Gauss rule in th and compare it
with the stored value (examples/iib/lm_pw/expected_pw_nodes_n12.json, from an independent contraction code).

    python3 pw_one_point.py [NODE]        default node 5 (th = 0.687...); about 3 minutes on 2 cores, 0.7 GB

Same quantity as the stored run pwA (lm_pw_run_summary.txt; pwA: 12 Gauss nodes in th, charge-0 terms only, P = Pb = 0 here); it uses the stored action of this
repository (tools/iibj, action/iib), the background lmpw/pw.py, numpy's Gauss nodes.
The integral over th of sqrt|g| e^{-3 phi/2} L (times 32 pi^3 / sin(be)) is I_0 of lm_pw_run_summary.txt, which
vanishes to 1.5e-9 of the sum of its pieces (README.md).
"""
import json
import os
import sys
import time

import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', 'tools'))
sys.path.insert(1, HERE)
from iibj import letters as LT, action as AC   # noqa: E402
from lmpw import pw                            # noqa: E402

q = int(sys.argv[1]) if len(sys.argv) > 1 else 5
n = 12
FIXED = {pw.be: sp.Rational(9, 10), pw.a1: sp.Rational(1, 3), pw.ps: sp.Rational(3, 10), pw.ph: sp.Rational(1, 5)}
t0 = time.time()
x, w = np.polynomial.legendre.leggauss(n)
th = (x[q] + 1) * np.pi / 4
srcs = AC.sources()
charge = lambda fs: sum(1 for f, _, _ in fs if f == 'G') - sum(1 for f, _, _ in fs if f == 'Gb')   # noqa: E731
srcs = [(a, b, [t for t in terms if not any(f in ('P', 'Pb') for f, _, _ in t[1]) and charge(t[1]) == 0]) for a, b, terms in srcs]
srcs = [s for s in srcs if s[2]]
bg = pw.background(L0=1, g0=1)
orders = AC.needed_orders(srcs, bg.present())
print(f'action: {len(srcs)} sources with charge-0 terms, {sum(len(s[2]) for s in srcs)} terms ({time.time() - t0:.1f} s); orders {orders}', flush=True)
t1 = time.time()
P = LT.Point(bg, {pw.r: 1, pw.th: sp.Float(th, 30), **FIXED}, orders)
L = P.letters()
t2 = time.time()
res, stats = AC.evaluate(L, srcs, lorentzian=True)
t3 = time.time()
groups = {k: complex(v).real for k, v in AC.by_group(res).items()}
tot = complex(AC.total(res))
want = json.load(open(os.path.join(HERE, 'expected_pw_nodes_n12.json')))['nodes'][q]
print(f'node {q} of {n}: th = {th:.15f} (stored {want["th"]:.15f})')
print(f'  L = {tot.real:.12e} {tot.imag:+.1e}i   stored {want["L"]:.12e}   relative difference {abs(tot.real - want["L"]) / abs(want["L"]):.1e}')
print(f'  error estimate of the evaluator: {AC.error(stats):.1e};  sum of |pieces| {sum(abs(v) for v in groups.values()):.3e}')
for k in sorted(set(groups) | set(want['L_by_group'])):
    a, b = groups.get(k, 0.0), want['L_by_group'].get(k, 0.0)
    print(f'  {k:10s} {a:+.12e}   stored {b:+.12e}')
print(f'  sqrt|g| = {complex(P.sqrtg).real:.12e} (stored {want["sqrtg"]:.12e}); letters {t2 - t1:.1f} s, contractions {t3 - t2:.1f} s, total {time.time() - t0:.0f} s')
