"""The alpha'^3 correction of a type IIA background: one entry point.

    from C7.J import alpha3
    result = alpha3.correction(background, point, integrate=None, action='auto', exact='auto')
    print(result.report())

or from the shell

    python3 -B -m C7.J.alpha3 BACKGROUND.py [--point r=1,...] [--integrate r=1:2:16 ...] [--action auto|c7|c10]
                                            [--exact | --float] [--json OUT.json] [--jobs N]

**Background**: a `background.Background`, the path of a background file (README, "Writing a background"),
or a dict with the same names (coordinates, metric, dilaton, H/F2/F4 or B/C1/C3, parameters, orientation).

**What comes out** (`Result`):
* `J8`, and `lagrangian` = sqrt|h| rho^-2 J8: the alpha'^3 Lagrangian density in the coordinates given, in
  units of zeta(3) alpha'^3 / (384 * 2 kappa^2) (the action is the integral of `lagrangian` d^10x times that);
* `by_sector`, `by_field_count`, `even`, `odd` (pieces of J8);
* with `integrate`: the integral of `lagrangian` over the chosen directions (Gauss-Legendre, nodes per
  direction given), the other coordinates at the point;
* `solves_equations`: whether the background solves the two-derivative equations at the point
  (`onshell.py`), `action`: which tables were used, `exact` and `digits`;
* `invariance`: which of these numbers do not depend on field redefinitions (see below).

**Which action** (`action='auto'`): the minimal on-shell action C10 when the background solves the equations
at the point (it is 7 to 20 times faster), the off-shell C7 tables otherwise.  On a solution the two give the
same integrated action; their densities at a point differ by total derivatives (README, "C10 against C7").

**Redefinition invariance.**  On a solution, the action integrated over the whole space (with the boundary
terms of the problem) is invariant: free energies, entropies at fixed charge, central charges follow from it.
The density at a point is not, except where every total derivative vanishes (a homogeneous space).  An
integral over some directions only is invariant when the other directions are directions of symmetry (the
density is then constant in them) and the boundary terms of the integrated directions vanish.  Off a solution
only the C7 density means anything, and it is the off-shell J8 of the tables, not an observable.

**Exact or floating** (`exact='auto'`): floating point first; when it keeps fewer than 6 digits (large pieces
cancel), the exact mode at the same point (a point given by rational numbers; a decimal, such as a quadrature
node, is taken as the fraction it writes, background.exact_decimal; another irrational value by the nearest rational
within 1e-12).  If the exact mode does not settle within its primes, the floating value is kept with a warning.  `exact=True` always exact, `exact=False` never (with a warning when digits are lost).
"""
import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import sympy as sp

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from C7.J import background as G, core, engine, floating, onshell, program     # noqa: E402

_CACHE = {}


def tables(action):
    """(tables, program) of an action, loaded once per process."""
    if action not in _CACHE:
        t = core.load_tables(action)
        _CACHE[action] = (t, program.cached(t))
    return _CACHE[action]


def as_background(background):
    """(Background, the points of its file or None)."""
    if isinstance(background, G.Background):
        return background, None
    if isinstance(background, (str, Path)):
        return G.load(background)
    if isinstance(background, dict):
        names = ('coordinates', 'metric', 'dilaton', 'H', 'F2', 'F4', 'B', 'C1', 'C3', 'parameters', 'orientation', 'name')
        return G.Background(**{k: background[k] for k in names if k in background}), background.get('points')
    raise TypeError('the background is a Background, the path of a background file, or a dict of its fields')


def _point(bg, point):
    names = {str(s): s for s in bg.x}
    return {names[str(k)] if not isinstance(k, sp.Symbol) else k: sp.sympify(v) for k, v in (point or {}).items()}


def _rational(point):
    """The point with every value a rational number, or None if a value is not real: a decimal is the fraction it
    writes (background.exact_decimal, the rule of run.py and engine.evaluate), any other number the nearest rational
    within 1e-12."""
    out = {}
    for k, v in point.items():
        v = G.exact_decimal(v)
        if v.is_Rational:
            out[k] = v
            continue
        x = complex(sp.N(v, 30))
        if abs(x.imag) > 0:
            return None
        out[k] = sp.Rational(Fraction(x.real).limit_denominator(10 ** 12))
    return out


class Result(dict):
    """The numbers of one evaluation (a dict), with report() for a readable summary."""

    def report(self):
        how = 'exact' if self['exact'] else f"floating point, {self['digits']:.1f} digits"
        lines = [f"{self['background']} at {self['point_text']}, action {self['action']} ({how})"]
        lines.append(f"  J8 = {self['J8']}   lagrangian sqrt|h| rho^-2 J8 = {self['lagrangian']}   (units zeta(3) alpha'^3 / (384 2 kappa^2))")
        lines.append('  by field count: ' + ', '.join(f'{n}: {v}' for n, v in self['by_field_count'].items()))
        if 'integral' in self:
            lines.append(f"  integral over {', '.join(self['integrated'])}: {self['integral']} +- {self['integral_error']} (rounding; {self['nodes']} points, "
                         f"{self['nodes_exact']} exact; the quadrature error is not included)")
        lines.append(f"  {self['equations']}")
        lines.append(f"  invariance: {self['invariance']}")
        for w in self.get('warnings', []):
            lines.append(f'  WARNING: {w}')
        return '\n'.join(lines)


def _evaluate(bg, point, action, exact):
    """One point: (report of engine/floating, exact used, warnings)."""
    T, P = tables(action)
    warnings = []
    if exact is True:
        return engine.evaluate(bg, point, T, P), True, warnings
    rep = floating.evaluate(bg, point, T, P)
    if rep['digits'] >= floating.MIN_DIGITS or exact is False:
        if rep['warning']:
            warnings.append(rep['warning'])
        return rep, False, warnings
    tries = [point] if not any(isinstance(v, sp.Float) for v in point.values()) else []     # as given (pi/2 can give rational coefficients)
    rational = _rational(point)
    if rational is not None and rational != point:
        tries.append(rational)                                                              # then the nearest rationals
    why = 'the point is not real'
    for q in tries:
        try:
            return engine.evaluate(bg, q, T, P), True, warnings
        except G.NotExact as e:
            why = str(e)
        except ArithmeticError as e:                                   # 'add primes': the values did not settle (as run.py)
            why = f'it did not finish: {e}'
            break
    warnings.append(rep['warning'] + f' The exact mode is not possible at this point ({why}).')
    return rep, False, warnings


def correction(background, point=None, integrate=None, action='auto', exact='auto', jobs=1):
    """The alpha'^3 correction at a point, and optionally its integral over some directions (module text).
    `integrate`: {coordinate: (lower, upper, nodes)}; `action`: 'auto', 'c7' or 'c10'; `exact`: 'auto', True
    or False; `jobs`: quadrature points evaluated at the same time."""
    began = time.time()
    bg, file_points = as_background(background)
    if point is None and file_points:
        point = file_points[0]
    point = _point(bg, point)
    shell = onshell.residuals(bg, point)
    if action == 'auto':
        action = 'c10' if shell['solves'] else 'c7'
    elif action == 'c10' and not shell['solves']:
        pass                                                         # allowed, with a warning below
    rep, was_exact, warnings = _evaluate(bg, point, action, exact)
    if action == 'c10' and not shell['solves']:
        warnings.append('the background does not solve the two-derivative equations at the point: the c10 tables are not the alpha^3 action here (use action c7)')
    fmt = (lambda v: str(sp.nsimplify(v)) if isinstance(v, sp.Basic) else str(v)) if was_exact else (lambda v: f'{complex(v).real:.15g}')   # noqa: E731
    measure = sp.sympify(rep['measure']) if was_exact else rep['measure']
    lagr = rep['J8'] * measure
    res = Result(background=bg.name, point={str(k): str(v) for k, v in point.items()},
                 point_text=', '.join(f'{k} = {v}' for k, v in point.items()) or 'the origin', action=action, exact=was_exact,
                 digits=None if was_exact else rep['digits'], J8=fmt(rep['J8']), lagrangian=fmt(sp.simplify(lagr) if was_exact else lagr),
                 even=fmt(rep['even']), odd=fmt(rep['odd']), by_field_count={str(n): fmt(v) for n, v in rep['fields'].items()},
                 by_sector={k: fmt(v) for k, v in rep['sectors'].items() if v != 0}, rho=str(rep['rho']), measure=str(rep['measure']),
                 solves_equations=shell['solves'], equations=onshell.describe(shell), warnings=warnings)
    if integrate:
        names = {str(s): s for s in bg.x}
        axes = []
        for k, (lo, hi, n) in integrate.items():
            x, w = np.polynomial.legendre.leggauss(int(n))
            lo, hi = float(sp.N(sp.sympify(lo))), float(sp.N(sp.sympify(hi)))
            axes.append((names[str(k)] if not isinstance(k, sp.Symbol) else k, lo + (hi - lo) * (x + 1) / 2, w * (hi - lo) / 2))
        grid = [dict()]
        weights = [1.0]
        for s, xs, ws in axes:
            grid = [{**g, s: sp.Float(x, 17)} for g in grid for x in xs]
            weights = [a * b for a in weights for b in ws]
        nodes = [{**point, **g} for g in grid]
        values = _map(lambda q: _node(bg, q, action, exact), nodes, jobs)
        total = sum(w * v for w, (v, _, _, _) in zip(weights, values))
        error = sum(abs(w) * er for w, (_, _, _, er) in zip(weights, values))
        lost = [m for _, _, m, _ in values if m]
        res.update(integral=f'{total.real:.15g}', integral_error=f'{error:.2g}', integrated=[str(s) for s, _, _ in axes], nodes=len(nodes),
                   nodes_exact=sum(1 for _, e, _, _ in values if e))
        if lost:
            res['warnings'].append(f'{len(lost)} of {len(nodes)} quadrature points kept fewer than {floating.MIN_DIGITS} digits: ' + lost[0])
    homogeneous_hint = 'the density at a point is not field-redefinition invariant (C10 and C7 differ there by total derivatives), unless the space is homogeneous'
    if not shell['solves']:
        inv = 'none: the background is not a solution, so no number here is an observable; the C7 density is the off-shell J8 of the tables'
    elif integrate:
        inv = ('the integral is invariant if the directions not integrated are directions of symmetry and the boundary terms of the integrated '
               'directions vanish (or are added in the same scheme); ' + homogeneous_hint)
    else:
        inv = homogeneous_hint + '; the action integrated over the whole space (with its boundary terms) is invariant'
    res['invariance'] = inv
    res['seconds'] = round(time.time() - began, 2)
    return res


def _node(bg, q, action, exact):
    """(lagrangian at the node, exact, warning, rounding error of the lagrangian)"""
    rep, was_exact, warnings = _evaluate(bg, q, action, exact)
    measure = complex(sp.N(sp.sympify(rep['measure']))) if was_exact else rep['measure']
    value = complex(sp.N(rep['J8'])) * measure if was_exact else rep['J8'] * measure
    return value, was_exact, (warnings[0] if warnings else None), (0.0 if was_exact else rep['error'] * abs(measure))


_JOB = {}


def _job(i):
    f, items = _JOB['f'], _JOB['items']
    return f(items[i])


def _map(f, items, jobs):
    if jobs <= 1 or len(items) < 2:
        return [f(x) for x in items]
    import multiprocessing
    import os
    os.environ.setdefault('C7J_THREADS', '1')
    _JOB.update(f=f, items=items)
    with multiprocessing.get_context('fork').Pool(min(jobs, len(items))) as pool:
        return pool.map(_job, range(len(items)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('background')
    ap.add_argument('--point', help='name=value,... (default: the first point of the file)')
    ap.add_argument('--integrate', action='append', default=[], help='name=lower:upper:nodes (repeat for several directions)')
    ap.add_argument('--action', default='auto', choices=['auto', 'c7', 'c10'])
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--exact', dest='exact', action='store_const', const=True, default='auto')
    g.add_argument('--float', dest='exact', action='store_const', const=False)
    ap.add_argument('--sectors', action='store_true')
    ap.add_argument('--json', type=Path)
    ap.add_argument('--jobs', type=int, default=1)
    a = ap.parse_args(argv)
    point = dict(item.split('=') for item in a.point.split(',')) if a.point else None
    integrate = {}
    for item in a.integrate:
        name, rng = item.split('=')
        lo, hi, n = rng.split(':')
        integrate[name] = (lo, hi, int(n))
    res = correction(a.background, point, integrate or None, a.action, a.exact, a.jobs)
    print(res.report())
    if a.sectors:
        for k, v in sorted(res['by_sector'].items()):
            print(f'    {k:28s} {v}')
    if a.json:
        a.json.write_text(json.dumps(res, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
