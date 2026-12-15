"""The five-graviton string amplitude of checks/five_graviton_string_amplitude/ recomputed with amplitudes/.

    python3 -B validation/five_graviton.py      (from amplitudes/; 2 s)

At the 11 kinematic points of results.jsonl (the random streams of that folder's run.py: complex momenta, null
polarisations e, h = e e), compares the zeta(3) amplitude of amplitude.py with the one of that folder's own code
(code/closed_amps.py), which enters the stored ratios to the action.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FG = os.path.join(HERE, '..', '..', 'checks', 'five_graviton_string_amplitude')
sys.path.insert(0, os.path.join(FG, 'code'))
import sym                              # noqa: E402  (that folder's kinematics)
from closed_amps import closed_amp      # noqa: E402
sys.path.insert(0, os.path.join(HERE, '..'))
import amplitude as AM                  # noqa: E402
import states as ST                     # noqa: E402

res = [json.loads(line) for line in open(os.path.join(FG, 'results.jsonl'))]
worst = 0
for seed in sorted(set(r['seed'] for r in res)):
    rng = np.random.default_rng(seed)
    for i in range(sum(r['seed'] == seed for r in res)):
        ks = sym.momenta(rng, 5)
        legs = [('h', sym.null_pol(rng, k)) for k in ks]
        theirs = closed_amp(ks, legs, True)
        sts = [ST.State('IIB', 'graviton', AM.ETA @ k, None, {'h': np.outer(AM.ETA @ e, AM.ETA @ e)})
               for k, (_, e) in zip(ks, legs)]
        mine = AM.amplitude(sts)
        d = abs(mine - theirs) / abs(theirs)
        worst = max(worst, d)
        print(f'seed {seed} point {i}: {mine:.12e}  folder code {theirs:.12e}  rel. diff {d:.1e}')
print('PASS' if worst < 1e-11 else 'FAIL', f'(largest {worst:.1e})')
