"""iibj.integrate: restart after an interruption gives the same sums as one uninterrupted run (doubles and
dps='auto'), and the measure is sqrt|g| e^{-3 phi/2}.  D3 black brane x S5, one internal point, 6 radial nodes in
batches of 2.  After review (30 Nov): a rerun with any other setting on the same record is refused, and nodes still
above the tolerance after recomputation are counted and flagged.
python3 -B tests_iibj/integrate_restart.py"""
import os
import sys
import tempfile

import sympy as sp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from iibj import letters as LT, action as AC, integrate as IG     # noqa: E402

a = sp.Rational(1, 2)
r0 = float(a) ** 0.25
t, x1, x2, x3, r, y = sp.symbols('t x1 x2 x3 r y', positive=True)
th = list(sp.symbols('th1:6', positive=True))
g = sp.zeros(10, 10)
f = 1 - a / r ** 4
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
bg = LT.Background(X, g, F5=LT.selfdual({(5, 6, 7, 8, 9): 4 * volS}, g, X))
srcs = AC.sources()
fixed = {s: sp.Rational(11, 10) for s in th}
rule = [(r, (y, r0 / (1 - y)), 0, sp.Rational(3, 4), 6)]


class Stop(Exception):
    pass


with tempfile.TemporaryDirectory() as tmp:
    ref = IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps=None, log=lambda m: None).run()
    out = os.path.join(tmp, 'run.json')
    calls = []

    def stop_after_first(m):
        calls.append(m)
        if len(calls) == 1:
            raise Stop()
    try:
        IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps=None, out=out, log=stop_after_first).run()
    except Stop:
        pass
    msgs = []
    st = IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps=None, out=out, log=msgs.append).run()
    restarted = msgs[0].startswith('restart: 2 of 6')
    same = st['J'] == ref['J'] and st['J_error'] == ref['J_error'] and len(st['points']) == 6
    p = st['points'][0]
    rv = p['x']['r']
    meas_ok = abs(p['measure'][0] / p['w'] - rv ** 3 * float(volS.subs(fixed))) < 1e-12 * rv ** 3
    print(('PASS' if restarted and same else 'FAIL') + f' restart: {msgs[0]!r}; J {st["J"]} vs uninterrupted {ref["J"]}')
    print(('PASS' if meas_ok else 'FAIL') + f' measure at r = {rv:.4f}: {p["measure"][0] / p["w"]:.12g} = r^3 sqrt(g_S5)')
    ok = restarted and same and meas_ok
    # dps='auto': same restart test
    ref2 = IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps='auto', log=lambda m: None).run()
    out2 = os.path.join(tmp, 'run2.json')
    calls.clear()
    try:
        IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps='auto', out=out2, log=stop_after_first).run()
    except Stop:
        pass
    st2 = IG.Integrator(bg, rule, fixed=fixed, srcs=srcs, batch=2, dps='auto', out=out2, log=lambda m: None).run()
    same2 = st2['J'] == ref2['J'] and st2['J_error'] == ref2['J_error'] and st2['n_extended'] == ref2['n_extended'] > 0
    print(('PASS' if same2 else 'FAIL') + f" restart with dps='auto': J {st2['J']} vs uninterrupted {ref2['J']}, "
          f"nodes in extended precision {st2['n_extended']} / {ref2['n_extended']}")
    ok &= same2
    # every setting that changes values is checked on restart
    refused = []
    for name, kw in (('fixed', dict(fixed={**fixed, th[0]: sp.Rational(12, 10)})), ('dps', dict(dps=None)),
                     ('auto_dps', dict(auto_dps=30)), ('measure', dict(measure=1)), ('sources', dict(srcs=srcs[:-1])),
                     ('rule', dict(rule=[(r, (y, r0 / (1 - y)), 0, sp.Rational(3, 4), 5)]))):
        args = dict(bg=bg, rule=rule, fixed=fixed, srcs=srcs, batch=2, dps='auto', out=out2, log=lambda m: None)
        args.update(kw)
        try:
            IG.Integrator(**args)
            refused.append((name, False))
        except ValueError:
            refused.append((name, True))
    good = all(v for _, v in refused)
    print(('PASS' if good else 'FAIL') + f' a different setting on the same record is refused: {refused}')
    ok &= good
    # a node still over the tolerance after recomputation is counted and flagged (tolerance below any reachable error)
    one = [(r, (y, r0 / (1 - y)), 0, sp.Rational(3, 4), 1)]
    st3 = IG.Integrator(bg, one, fixed=fixed, srcs=srcs, dps='auto', auto_dps=20, auto_retry=False, auto_rtol=1e-15,
                        log=lambda m: None).run()
    try:
        IG.Integrator(bg, one, fixed=fixed, srcs=srcs, dps='auto', auto_rtol=1e-17, log=lambda m: None)
        good0 = False
    except ValueError:
        good0 = True
    print(('PASS' if good0 else 'FAIL') + ' auto_rtol below 2^-52 is refused')
    ok &= good0
    good = st3['n_over_tolerance'] == 1 and st3['points'][0]['over_tolerance'] and st3['points'][0]['dps'] == 20
    print(('PASS' if good else 'FAIL') + f" node over tolerance after recomputation flagged: n_over_tolerance "
          f"{st3['n_over_tolerance']}, point flag {st3['points'][0]['over_tolerance']}, dps {st3['points'][0]['dps']}")
    ok &= good
    print('ALL PASS' if ok else 'SOME FAILED')
