"""Thin driver around the IIA evaluator C7/J of this repository (tools/C7/J), used as an outside user would:
background.load, core.load_tables, program.cached, floating.evaluate (and engine.evaluate where the floating value
has fewer than 6 digits, as run.py does).  No contraction code of its own.

Changes from the original driver: the
evaluator is found from this file (../../tools); the two workarounds of that version are gone, because the evaluator
here has the 30 Nov fixes (exact mode with an empty leaf and a frame that is not diagonal; primes added until the
exact value settles, engine.evaluate max_primes, default 200).
"""
import os
import resource
import sys
import time

ROOT = os.environ.get('C7J_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
sys.path.insert(0, ROOT)
from C7.J import background, core, engine, floating, onshell, program  # noqa: E402

import sympy as sp  # noqa: E402
import numpy as np  # noqa: E402


def peak_gib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20


class Session:
    """The action tables and their compiled program, loaded once (timed)."""

    def __init__(self, action='c7', log=print):
        t0 = time.perf_counter()
        self.tables = core.load_tables(action)
        t1 = time.perf_counter()
        self.prog = program.cached(self.tables, log=log)
        t2 = time.perf_counter()
        self.action = action
        self.timing = dict(tables_s=round(t1 - t0, 2), program_s=round(t2 - t1, 2))

    def load(self, path):
        t0 = time.perf_counter()
        bg, points = background.load(path)
        self.timing['background_s'] = round(time.perf_counter() - t0, 2)
        return bg, points

    def density(self, bg, point, exact=False, min_digits=floating.MIN_DIGITS, threads=None):
        """J8 and measure sqrt|h| rho^-2 at a point; floating point first, exact if digits are lost and possible."""
        t0, c0 = time.perf_counter(), time.process_time()
        mode = 'float'
        if not exact:
            rep = floating.evaluate(bg, point, self.tables, self.prog, threads=threads)
            digits = rep['digits']
            if digits < min_digits:
                if all(sp.sympify(v).is_Rational for v in point.values() if not sp.sympify(v).has(sp.pi)) and not any(isinstance(sp.sympify(v), sp.Float) for v in point.values()):
                    try:
                        rep = self.exact(bg, point)
                        mode = 'exact(auto)'
                    except (background.NotExact, ArithmeticError) as why:
                        mode = f'float(LOW DIGITS {digits:.1f}; exact impossible: {str(why)[:80]})'
                else:
                    mode = f'float(LOW DIGITS {digits:.1f}; decimal point, exact not tried)'
        else:
            rep = self.exact(bg, point)
            mode, digits = 'exact', float('inf')
        J8, meas = rep['J8'], rep['measure']
        if mode.startswith('exact'):
            J8x, measx = sp.sympify(J8), sp.sympify(meas)   # not nsimplify: it replaces a rational of large height by a nearby simple one
            J8f, measf = complex(sp.N(J8, 30)), float(sp.N(meas, 30))
        else:
            J8x = measx = None
            J8f, measf = complex(J8), float(meas)
        return dict(J8=J8f.real, J8_imag=J8f.imag, measure=measf, J8_exact=str(J8x) if J8x is not None else None,
                    measure_exact=str(measx) if measx is not None else None, digits=digits if mode == 'float' else None,
                    mode=mode, wall_s=round(time.perf_counter() - t0, 3), cpu_s=round(time.process_time() - c0, 3),
                    even=complex(sp.N(rep['even'])).real, odd=complex(sp.N(rep['odd'])).real)

    def exact(self, bg, point):
        """engine.evaluate: exact, modulo primes; primes are added until the values settle."""
        return engine.evaluate(bg, point, self.tables, self.prog)

    def onshell(self, bg, point):
        t0 = time.perf_counter()
        s = onshell.residuals(bg, point)
        return dict(solves=s['solves'], worst=s['worst'], wall_s=round(time.perf_counter() - t0, 2))


def machine():
    import platform
    model = ''
    try:
        for line in open('/proc/cpuinfo'):
            if line.startswith('model name'):
                model = line.split(':', 1)[1].strip()
                break
    except OSError:
        pass
    return dict(nproc=os.cpu_count(), cpu=model, load=os.getloadavg(), python=platform.python_version())
