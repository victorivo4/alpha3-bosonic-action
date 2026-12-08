"""First-order alpha'^3 correction to the free energy of the AdS5 black brane x X5 (X5 = S5 or T11), end to end:
background in coordinates -> iibj letters at every quadrature node -> full action -> integral over r and X5.

usage: python3 run_free_energy.py X5 a n_r n_ang batch OUT.json [rc=4]
    X5    S5 | T11
    a     r0^4 (a rational, e.g. 1/2); a = 0 gives the vacuum AdS5 x X5 (then J per unit r-range is printed instead)
    n_r   Gauss-Legendre points in y = 1 - r0/r (the inverse radius, standard in holography) on [0, 1 - 1/rc], i.e.
          r in [r0, rc*r0]; beyond rc*r0 the density is below double-precision roundoff
          of its own pieces (scheme U: O(1e7) pieces cancel to 768 W ~ r^-16), so the tail is added from a power
          law A r^-p fitted at r = rc*r0/1.6 and rc*r0/1.25 (both well above roundoff); README discusses this
    n_ang Gauss-Legendre points in each internal angle the background depends on (0 = one point, times vol(X5)
          divided by sqrt(g_X5) there: uses homogeneity of X5, the 'reduced' run)
Observable (derivation in README.md):
    delta F / F_0 = c * zeta(3) (alpha'/L^2)^3,   c = J_red / (6144 vol(X5) r0^4),
    J_red = int dr d^5y sqrt|g| L  (per unit t and x-volume),   GKT / Pawelczyk-Theisen: c = 15/8 for S5.
"""
import json
import os
import sys
import time

import numpy as np
import sympy as sp

import holo_integrate as HI
import backgrounds as BG

X5, a, n_r, n_ang, batch, out = sys.argv[1], sp.Rational(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
rc = sp.Rational(sys.argv[7]) if len(sys.argv) > 7 else sp.Integer(4)
T0 = time.time()
srcs, t_load = HI.load_action()
print(f'action loaded: {len(srcs)} sources, {sum(len(s[2]) for s in srcs)} terms, {t_load:.1f} s', flush=True)
bg, info = BG.black_brane(a, X5)
t_bg = time.time()
r0 = a ** sp.Rational(1, 4)
y = sp.Symbol('y')
# internal coordinates the background depends on
used = set().union(*(sp.sympify(e).free_symbols for e in list(bg.g) + list(bg.F5.values())))
fixed = {s: sp.Rational(11, 10) for s in info['Y']}
rule, trivial = [], sp.Integer(1)
for s, lo, hi in info['rng']:
    if s in used and n_ang > 0:
        if os.environ.get('ANGMAP') == 'cos' and hi == sp.pi and lo == 0:   # polar angle: nodes uniform in cos(theta)
            rule.append((s, (y, sp.acos(1 - 2 * y)), 0, 1, n_ang))
        else:
            rule.append((s, (y, lo + (hi - lo) * y), 0, 1, n_ang))
    else:
        trivial *= (hi - lo)
if n_ang == 0:
    trivial = info['VX'] / info['volX'].subs(fixed)
if a != 0:
    rule = [(BG.r, (y, r0 / (1 - y)), 0, float(1 - 1 / rc), n_r)] + rule
else:
    fixed[BG.r] = sp.Rational(13, 10)
fixed.update({BG.t: 0, BG.x1: 0, BG.x2: 0, BG.x3: 0})
I = HI.Integrator(bg, fixed, rule, srcs, batch=batch, out=out, macro8=True if os.environ.get('MACRO8', 'true') == 'true' else 'auto')
if os.environ.get('PART'):          # PART=k/m: this process does nodes k, k+m, k+2m, ... (combine J_red of the parts, add one tail)
    k_, m_ = map(int, os.environ['PART'].split('/'))
    I.nodes = I.nodes[k_::m_]
    I.state['n_points'] = len(I.nodes)
print(f'background {bg.name}: {len(I.nodes)} nodes, orders {I.orders}, trivial factor {sp.N(trivial, 12)}', flush=True)
t_setup = time.time() - t_bg
st = I.run(keep_points=os.environ.get('KEEP', '1') == '1')   # KEEP=0: no per-node records (large runs)
J = complex(st['J']) * float(sp.N(trivial, 30))
VX = float(sp.N(info['VX'], 30))
res = dict(X5=X5, a=str(a), rc=str(rc), n_r=n_r, n_ang=n_ang, nodes=len(I.nodes), J_red=[J.real, J.imag],
           groups={k: (complex(v) * float(sp.N(trivial, 30))).real for k, v in st['groups'].items()},
           Jabs=st['Jabs'] * float(sp.N(trivial, 30)),
           t_load=t_load, t_setup=t_setup, t_letters=st['t_letters'], t_contract=st['t_contract'],
           wall=time.time() - T0, peak_mb=HI.peak_mb())
if a != 0:
    # tail beyond rc*r0 from a power law fitted at two radii (one point each, internal point = the fixed point)
    tail_pts = []
    for fac in (sp.Rational(10, 16), sp.Rational(8, 10)):
        fx = dict(fixed)
        fx[BG.r] = rc * r0 * fac
        Ip = HI.Integrator(bg, fx, [], srcs, batch=1, out=None, log=lambda *a, **k: None)
        sp_ = Ip.run(keep_points=True)
        tail_pts.append((float(sp.N(fx[BG.r], 30)), complex(Ip.state['per_point'][0][2][0]).real))
    (ra, La), (rb, Lb) = tail_pts
    p = -np.log(Lb / La) / np.log(rb / ra)
    A = Lb * rb ** p
    R = float(sp.N(rc * r0, 30))
    sqrtX = float(sp.N(info['volX'].subs(fixed), 30))
    # sqrt|g| = r^3 sqrt(g_X5); per unit X5 volume:  int_R^inf r^3 A r^-p dr = A R^(4-p)/(p-4)
    tail = A * R ** (4 - p) / (p - 4) * VX
    res.update(tail_fit=dict(points=tail_pts, p=p, A=A), tail=tail)
    J = J + tail
    res['J_red_with_tail'] = J.real
    res['c'] = J.real / (6144 * VX * float(sp.N(r0, 30)) ** 4)
    res['c_minus_15/8'] = res['c'] - 15 / 8
st.update(res)
I.state = st
I._save()
print(json.dumps({k: v for k, v in res.items()}, indent=1))
