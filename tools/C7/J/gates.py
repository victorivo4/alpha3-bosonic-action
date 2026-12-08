"""Tests of the evaluator with known answers, each exact and in floating point.

    python3 -B -m C7.J.gates C7/E/tables [--black-d0] [--json OUT.json]

* screw (C7/J/backgrounds/screw.py: flat space with a circle that turns while it advances): J8 = 2835/2 where
  rho = 1;
* AdS4 x CP3 from Poincare and Fubini-Study coordinates: even 2,123,712, odd -2,566,080, total -442,368, and
  in the exact run every sector equal to abjm_expected.json (stored values from an independent evaluation);
* the extremal D0 background: J8 = 0, the pieces by number of fields cancel;
* two backgrounds without symmetry (C7/J/backgrounds/synthetic.py: warped(1, 'geo') and warped(1, 'all'), one
  coordinate, the second with all five fields).  They do not solve the equations of motion.  Their exact
  values are recorded here, and so are the numbers that an independent code gives for them:
  iia/evaluate.py with method="normal" (heat-kernel traces in normal coordinates; 575 s and 1181 s,
  C7/J/results/cost-plan).  The two routes agree to 13-15 digits;
* --black-d0: the black D0 of arXiv:2611.25022 at r = 1, x = 7/16: J8 = -1633622445/512 x^4.

A floating-point run passes when it is within 1e-12 of the sum of the absolute values of the terms.
Exit status 0 when every test passes.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from C7.J import background as G, core, engine, floating, program     # noqa: E402


def example(name):
    spec = importlib.util.spec_from_file_location(f'c7_j_{name}', str(HERE / 'backgrounds' / f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# what iia/evaluate.py, method="normal", gave for the backgrounds without symmetry (results/cost-plan/numbers.txt)
OTHER_ROUTE = {'no symmetry: metric, dilaton, C1': 63.3117747569809, 'no symmetry: all five fields': 65.34290963716322}


def cases(black):
    m = example('synthetic')
    for name, kind, want in (('no symmetry: metric, dilaton, C1', 'geo', sp.Rational(1258748730967104127189, 19881747681197429070)),
                             ('no symmetry: all five fields', 'all', sp.Rational(15733423347975000856, 240782411363982705))):
        d = m.warped(1, kind)
        yield name, G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], B=d.get('B'), C1=d['C1'], C3=d.get('C3'), name=name), {}, want
    m = example('screw')
    d = m.build(sp.Rational(3, 5), 1)
    yield 'screw', G.Background(d['coordinates'], d['metric'], dilaton=d.get('dilaton', 0), F2=d.get('F2'), name='screw'), {m.r: sp.Rational(4, 5)}, sp.Rational(2835, 2)
    m = example('ads4_cp3')
    yield 'AdS4 x CP3', G.Background(m.coordinates, m.metric, dilaton=m.dilaton, F2=m.F2, F4=m.F4, name='ads4_cp3'), m.points[0], sp.Integer(-442368)
    m = example('d0')
    for x in ([0, sp.Rational(7, 16)] if black else [0]):
        d = m.build(sp.sympify(x))
        yield ('extremal D0' if x == 0 else 'black D0, x = 7/16'), G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], C1=d['C1'], name='d0'), m.points[0], \
            sp.Rational(-1633622445, 512) * sp.sympify(x) ** 4


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    tables = core.load_tables(argv[0])
    prog = program.cached(tables, log=print)
    expected = json.loads((HERE / 'abjm_expected.json').read_text())
    ok, out = True, []
    for name, bg, point, want in cases('--black-d0' in argv):
        t0 = time.time()
        exact = engine.evaluate(bg, point, tables, prog)
        t1 = time.time()
        approx = floating.evaluate(bg, point, tables, prog)
        t2 = time.time()
        good = sp.simplify(exact['J8'] - want) == 0
        note = ''
        if name == 'AdS4 x CP3':
            wrong = [k for k in set(exact['sectors']) | set(expected['sectors']) if exact['sectors'].get(k, 0) != sp.Rational(expected['sectors'].get(k, 0))]
            good = good and not wrong and exact['even'] == sp.Rational(expected['even']) and exact['odd'] == sp.Rational(expected['odd'])
            note = f"; even {exact['even']}, odd {exact['odd']}, {sum(1 for v in exact['sectors'].values() if v != 0)} nonzero sectors, {len(wrong)} different from the independent evaluation"
        error = abs(approx['J8'] - complex(want))
        close = error <= 1e-12 * max(approx['size'], 1e-300)
        ok = ok and good and close
        print(f"{name}: exact J8 = {exact['J8']} (expected {want}): {'pass' if good else 'FAIL'}, {t1 - t0:.1f} s{note}")
        print(f"{' ' * len(name)}  floating point {approx['J8'].real:.12g}, off by {error:.1e} with terms of total size {approx['size']:.1e}: {'pass' if close else 'FAIL'}, {t2 - t1:.1f} s")
        if 'D0' in name:
            print(f"{' ' * len(name)}  by number of fields: " + ', '.join(f'{n}: {v}' for n, v in exact['fields'].items()))
        if name in OTHER_ROUTE:
            apart = abs(float(want) - OTHER_ROUTE[name])
            same = apart <= 1e-12 * abs(float(want))
            ok = ok and same
            print(f"{' ' * len(name)}  iia/evaluate.py (normal) gave {OTHER_ROUTE[name]!r}: {apart:.1e} from the exact {float(want)!r}: {'pass' if same else 'FAIL'}")
        out.append(dict(test=name, expected=str(want), exact=str(exact['J8']), exact_pass=bool(good), exact_s=round(t1 - t0, 1), floating=[approx['J8'].real, approx['J8'].imag],
                        floating_error=error, size=approx['size'], floating_pass=bool(close), floating_s=round(t2 - t1, 1),
                        fields={str(n): str(v) for n, v in exact['fields'].items()}))
    print('ALL PASS' if ok else 'FAILURES')
    if '--json' in argv:
        Path(argv[argv.index('--json') + 1]).write_text(json.dumps(out, indent=1) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
