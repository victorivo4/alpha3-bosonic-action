"""ABJM at temperature T (planar AdS4 black brane x CP3): the alpha'^3 correction to the free energy density.

    python3 abjm_black_brane.py [ACTION] [NODES]        default: c10 16  (about 1 to 3 minutes on 2 cores)

Runs radial.py (exact mode at NODES rational nodes s = z/z0 in (0, 1), R7 = 3, k = 2) and then bb_integrate.py,
which finds J8 as an exact polynomial in s (checked on two held-out nodes), integrates it exactly and converts:
    delta f = +11 zeta(3) k^2 T^3 / (324 pi), i.e. coef_zeta3_k2_T3 = 11/(324 pi) = 0.01080681712...
The same with ACTION c7 (C7 and C10 differ by total derivatives; their integrals agree).
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
action = sys.argv[1] if len(sys.argv) > 1 else 'c10'
nodes = sys.argv[2] if len(sys.argv) > 2 else '16'
out = os.path.join(tempfile.mkdtemp(prefix='abjm_bb_'), f'bb_{action}_{nodes}.jsonl')
subprocess.run([sys.executable, '-B', os.path.join(HERE, 'radial.py'), action, os.path.join(HERE, 'backgrounds', 'abjm_black_brane.py'),
                'z', '0', '1', 'rat-exact', nodes, out], check=True, stderr=subprocess.DEVNULL)
subprocess.run([sys.executable, '-B', os.path.join(HERE, 'bb_integrate.py'), out], check=True)
print('per-node records:', out)
