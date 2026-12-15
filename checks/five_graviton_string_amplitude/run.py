#!/usr/bin/env python3
"""Five-graviton check of the eps10 eps10 R^4 coefficient against the tree-level string amplitude.

At a random real five-graviton kinematic point (momenta and polarizations drawn from a seed):
  string side: the order-zeta(3) term of the tree-level closed-string amplitude (KLT double copy of the open-string
               amplitudes with the single-valued alpha'^3 disk matrix), code/closed_amps.py and code/klt.py;
  action side: the eight-derivative action K(R^4) = t8t8 R^4 - 1/4 Delta8 R^4 (= t8t8 R^4 - 1/8 eps10 eps10 R^4 with
               Euclidean eps10; Delta8 the generalized Kronecker delta contraction) evaluated on the two-derivative
               classical solution (plane waves plus two-particle currents, so the exchange diagrams are included),
               code/l8quartic.py.
Printed per point (one JSON line):
  sugra_ratio      string supergravity amplitude / (-128 x action supergravity amplitude): checks the leg normalization;
  ratio_action     [zeta(3) string amplitude / (-2/3)] / action, with the action's coefficient -1/4 of Delta8;
  ratio_t8t8_only  the same with the Delta8 term removed (control: the eps10 eps10 term is needed).
The constant -2/3 is fixed by the four-point normalization (-1/6) and the supergravity leg factor (-128 / -32); it is not
fitted to five-point data.
Usage: python3 run.py SEED NPOINTS        (about 90 s per point on one core; Python 3 and NumPy only)"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'code'))
import numpy as np, sym
from closed_amps import closed_amp
from fj import build, geometry
from currents import config, sugra_amp
from l8quartic import quartic_top

PRED, SUGRA = -2 / 3, -128
seed, npts = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
for i in range(npts):
    t = time.time()
    ks = sym.momenta(rng, 5)
    legs = [('h', sym.null_pol(rng, k)) for k in ks]
    F = geometry(build(5, config(ks, legs)))
    s = closed_amp(ks, legs, False) / (SUGRA * sugra_amp(ks, legs))
    k = closed_amp(ks, legs, True) / PRED
    r = {c: k / quartic_top(F, eps_coeff=c) for c in (-0.25, 0.0)}
    print(json.dumps(dict(seed=seed, point=i, sugra_ratio=[s.real, s.imag],
                          ratio_action=[r[-0.25].real, r[-0.25].imag],
                          ratio_t8t8_only=[r[0.0].real, r[0.0].imag], seconds=round(time.time() - t, 1))), flush=True)
