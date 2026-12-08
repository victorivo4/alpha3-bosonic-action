"""The J8 density of a background file at its points.

    python3 -B -m C7.J.run BACKGROUND.py --tables C7/E/tables [--point r=4/5,theta=pi/2] [--exact]
                                         [--sectors] [--json OUT.json] [--jobs N] [--threads T] [--max-derivatives K]
                                         [--max-primes N] [--no-precision-check]

BACKGROUND.py: see C7/J/background.py (coordinates, metric, dilaton, H/F2/F4 or B/C1/C3, parameters,
orientation, points).  --point replaces the file's points (names of coordinates and their values).

Without --exact the work is done in floating point: any point, a few digits lost where large sectors cancel
or where large terms cancel inside the letters (near a horizon); the line `good to about` says how many.  It
is done twice, the second time in other units of the coordinates (the precision guard; --no-precision-check
skips it and halves the time, and then digits lost inside the letters are not seen).  Below --min-digits
reliable digits the point is done again in the exact mode, if it can be.  With --exact it is done modulo
primes and the answer is an exact number; the point must then be one where every Taylor coefficient is
rational (decimals such as 0.97 are taken as the exact fractions they write).  Primes are added until the
values settle, up to --max-primes (default 200; one pass each).

--jobs N evaluates N points at the same time (one process and one core each; the output keeps the order of
the points).  One point alone uses all cores for its contractions; --threads T sets that number.

The first run compiles the tables into a contraction program (about a minute) and keeps it in the
temporary folder.  --max-derivatives K keeps at most K derivatives on a letter: a test switch, the
answer is then not J8 unless the higher derivative letters vanish.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import sympy as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from C7.J import background, core, engine, floating, onshell, program  # noqa: E402


_STATE = {}


def _show(result):
    text, record = result
    print(text, flush=True)
    return record


def _one(k):
    """Point number k: (the printed lines, the record for --json)."""
    bg, tables, prog, a = _STATE['bg'], _STATE['tables'], _STATE['prog'], _STATE['a']
    point = _STATE['points'][k]
    began = time.time()
    shown = ', '.join(f'{k} = {v}' for k, v in point.items()) or 'the origin'
    lines = [f'{bg.name} at {shown}']
    exact, switched, precision = a.exact, None, None
    if not exact:
        rep = floating.evaluate(bg, point, tables, prog, max_derivatives=a.max_derivatives, threads=_STATE['threads'], check=a.precision_check)
        if rep['digits'] < a.min_digits:                              # the floating-point value cannot be trusted
            precision = rep['warning'] or f"only about {max(rep['digits'], 0):.1f} digits are reliable (--min-digits {a.min_digits:g})."
            if a.auto_exact:
                try:
                    flo = rep
                    rep = engine.evaluate(bg, point, tables, prog, max_derivatives=a.max_derivatives, max_primes=a.max_primes)
                    exact, switched = True, flo
                except background.NotExact as why:
                    precision += f' The exact mode is not possible at this point ({why}).'
                except ArithmeticError as why:                         # the values did not settle with --max-primes primes
                    precision += f' The exact mode did not finish at this point ({why}).'
    if exact:
        if not switched:
            rep = engine.evaluate(bg, point, tables, prog, max_derivatives=a.max_derivatives, max_primes=a.max_primes)     # decimals: background.exact_decimal
        show = str
        extra = f"{len(rep['primes']) + 1} primes"
        integrand = sp.simplify(rep['J8'] * rep['measure'])
    else:
        show = lambda v: f'{v.real:.15g}' + (f' {v.imag:+.3g}i' if abs(v.imag) > 1e-12 * max(abs(v), rep['size']) else '')   # noqa: E731
        extra = (f"good to about {rep['error']:.1g} ({max(rep['digits'], 0):.1f} digits"
                 + ('' if rep.get('error_letters') is not None else '; letters not checked') + f"); leaves {rep['leaves_s']} s, contractions {rep['contraction_s']} s"
                 + (f", check {rep['check_s']} s" if rep.get('error_letters') is not None else ''))
        integrand = rep['J8'] * rep['measure']
    if switched:
        lines.append(f"  the floating-point pass kept only {max(switched['digits'], 0):.1f} digits (error about {switched['error']:.1e} "
                     f"for {abs(switched['J8']):.3e}): switched to the exact mode (--no-auto-exact to keep the floating-point value)")
    elif precision:
        lines.append('  ' + '!' * 100)
        lines.append(f'  WARNING: {precision}')
        lines.append('  ' + '!' * 100)
        print(f'WARNING ({bg.name} at {shown}): {precision}', file=sys.stderr, flush=True)
    shell = onshell.residuals(bg, point)
    lines.append(f"  J8 = {show(rep['J8'])}   (even {show(rep['even'])}, odd {show(rep['odd'])})")
    lines.append('  by field count: ' + ', '.join(f'{n}: {show(v)}' for n, v in rep['fields'].items()))
    lines.append(f"  rho = {show(rep['rho']) if not exact else rep['rho']}, measure sqrt|h| rho^-2 = {rep['measure']}, integrand J8 * measure = {show(integrand)}")
    lines.append(f"  series in {len(rep['variables'])} variables to degree {rep['series_degree']} ({rep['monomials']} monomials); {extra}; {time.time() - began:.1f} s")
    lines.append('  ' + onshell.describe(shell))
    if a.action == 'c10' and not shell['solves']:
        lines.append('  WARNING: the c10 action is the alpha^3 action only on solutions; this number is not it (use --action c7)')
    if a.sectors:
        for name, v in sorted(rep['sectors'].items()):
            if v != 0:
                lines.append(f'    {name:28s} {show(v)}')
    record = dict(point={str(k): str(v) for k, v in point.items()}, exact=exact, switched_to_exact=bool(switched), precision_warning=None if switched else precision,
                  digits=None if exact else rep['digits'], error=None if exact else rep['error'], J8=show(rep['J8']), even=show(rep['even']), odd=show(rep['odd']),
                  fields={str(n): show(v) for n, v in rep['fields'].items()}, sectors={k: show(v) for k, v in rep['sectors'].items() if v != 0},
                  rho=str(rep['rho']), measure=str(rep['measure']), variables=rep['variables'], series_degree=rep['series_degree'],
                  monomials=rep['monomials'], seconds=round(time.time() - began, 2), action=a.action or ('c7' if not a.tables else None), solves_equations=shell['solves'],
                  equation_residual=shell['worst'])
    return '\n'.join(lines), record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('file')
    ap.add_argument('--tables', nargs='+', help='folders or archives of tables (instead of --action)')
    ap.add_argument('--action', choices=sorted(core.ACTIONS), help='c7: the off-shell J8 tables (default); c10: the minimal on-shell action, the alpha^3 action on solutions only')
    ap.add_argument('--point', action='append', help='name=value,... (repeat for several points)')
    ap.add_argument('--exact', action='store_true', help='exact numbers, modulo primes (rational points)')
    ap.add_argument('--max-derivatives', type=int)
    ap.add_argument('--min-digits', type=float, default=floating.MIN_DIGITS, help='fewer reliable digits in floating point: the exact mode instead, or a warning')
    ap.add_argument('--no-auto-exact', dest='auto_exact', action='store_false', help='keep a floating-point value that lost its digits (with a warning)')
    ap.add_argument('--no-precision-check', dest='precision_check', action='store_false',
                    help='floating point: skip the second pass of the precision guard (half the time; digits lost inside the letters are then not seen)')
    ap.add_argument('--max-primes', type=int, default=engine.MAX_PRIMES, help='exact mode: at most this many primes (one pass each; only those needed are used)')
    ap.add_argument('--sectors', action='store_true', help='print every nonzero sector')
    ap.add_argument('--json', type=Path)
    ap.add_argument('--jobs', type=int, default=1, help='points evaluated at the same time, one process each')
    ap.add_argument('--threads', type=int, help='cores inside one point (default: all of them; 1 with --jobs)')
    a = ap.parse_args(argv)
    bg, points = background.load(a.file)
    if a.point:
        names = {str(s): s for s in bg.x}
        points = [{names[k.strip()]: sp.sympify(v) for k, v in (item.split('=') for item in text.split(','))} for text in a.point]
    if not points:
        ap.error('no point: give --point or `points` in the file')
    if a.tables and a.action:
        ap.error('give --tables or --action, not both')
    tables = core.load_tables(*(a.tables or [a.action or 'c7']))
    prog = program.cached(tables, log=print)
    jobs = max(1, min(a.jobs, len(points)))
    threads = a.threads or (1 if jobs > 1 else None)
    if threads:
        os.environ['C7J_THREADS'] = str(threads)                      # the exact engine reads it
    _STATE.update(bg=bg, points=points, tables=tables, prog=prog, a=a, threads=threads)
    if jobs > 1:                                                       # the points are independent: one process each, sharing what is loaded
        import multiprocessing
        program._executor(prog, 'modp' if a.exact else 'real')
        with multiprocessing.get_context('fork').Pool(jobs) as pool:
            results = pool.imap(_one, range(len(points)))
            out = [_show(r) for r in results]
    else:
        out = [_show(_one(k)) for k in range(len(points))]
    if a.json:
        a.json.write_text(json.dumps(dict(background=bg.name, results=out), indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
