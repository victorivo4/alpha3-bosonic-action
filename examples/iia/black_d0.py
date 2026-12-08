"""Black D0 brane (BFSS at temperature T): the coefficient a1 in E/N^2 = 7.41 t^(14/5) + a1 t^(23/5).

    python3 black_d0.py [NODES]        default: 6 exact nodes with the C7 action (about 6 minutes on 2 cores)

Runs radial.py on backgrounds/d0_black.py (nodes w in (0, 1), r = 1/w^2, angles pi/2, rational nodes of
denominator 20) and then d0_integrate.py: the radial integrand is exactly -(1633622445/256) w^32 at every node,
so the radial integral is 2Q/33 = -544540815/2816, and a1 = -12.3753811156665 (aF = 3.43760586546291).
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
nodes = sys.argv[1] if len(sys.argv) > 1 else '6'
ang = ','.join(f'theta{i}=pi/2' for i in range(1, 9))
out = os.path.join(tempfile.mkdtemp(prefix='d0_'), f'd0_c7_{nodes}.jsonl')
subprocess.run([sys.executable, '-B', os.path.join(HERE, 'radial.py'), 'c7', os.path.join(HERE, 'backgrounds', 'd0_black.py'),
                'r', '0', '1', 'rat-exact', nodes, out, '--map', '1/s**2', '--fixed', ang, '--den', '20'], check=True, stderr=subprocess.DEVNULL)
subprocess.run([sys.executable, '-B', os.path.join(HERE, 'd0_integrate.py'), out], check=True)
print('per-node records:', out)
