"""Check 1 of conventions/CONVENTIONS.md (sections 2.5-2.6): the floating-point Lorentzian path of the C7/J
evaluator gives the same epsilon (odd) terms, with the same sign, as the exact path.

AdS4 x CP3 (tools/C7/J/backgrounds/ads4_cp3.py, Lorentzian, time first, real fields) at z = 1/2, C7 tables, both
orientations.  The floating-point run uses real arithmetic (leaves x with value x (-i)^n, epsilon stored as 1,
program.run multiplies odd terms by i, floating._totals then by -i * orientation); the exact run uses
core.wick's (-i)^n per time index modulo primes and multiplies odd terms by -i * orientation.

Run from tools/:   python3 -B ../conventions/checks/item1_lorentzian_eps.py      (about 2.5 min on 2 cores)
"""
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
import sympy as sp                                                     # noqa: E402
from C7.J import alpha3, background as G, engine, floating           # noqa: E402

T, P = alpha3.tables('c7')
path = Path(__file__).resolve().parents[2] / 'tools/C7/J/backgrounds/ads4_cp3.py'
worst = 0.0
for orientation in (1, -1):
    bg, points = G.load(path)
    bg.orientation = orientation
    point = points[0]
    fl = floating.evaluate(bg, point, T, P)
    ex = engine.evaluate(bg, point, T, P)
    print(f'orientation {orientation:+d}: float arithmetic = {fl.get("arithmetic")}, digits {fl["digits"]:.1f}')
    for key in ('even', 'odd', 'J8'):
        e = ex[key]
        e = complex(e[0], e[1]) if isinstance(e, tuple) else complex(sp.N(sp.sympify(str(e)))) if not isinstance(e, (int, float, complex, Fraction)) else complex(e)
        f = complex(fl[key])
        print(f'  {key:4s} float {f.real:+.10f}{f.imag:+.1e}i   exact {e}')
    for name in sorted(ex['sectors']):
        if not name.endswith('.odd'):
            continue
        e = ex['sectors'][name]
        e = complex(e[0], e[1]) if isinstance(e, tuple) else complex(e)
        f = complex(fl['sectors'][name])
        rel = abs(f - e) / max(abs(e), 1e-300)
        worst = max(worst, rel)
        print(f'  {name:22s} float {f.real:+.6f}{f.imag:+.1e}i   exact {e.real:+.0f}   rel. diff {rel:.1e}')
print(f'largest relative difference on the odd sectors: {worst:.1e}')
print('PASS' if worst < 1e-8 else 'FAIL')
