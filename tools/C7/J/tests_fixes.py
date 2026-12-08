"""Tests of the precision guard and of difficult points (far from the local scale, horizons, empty leaves, primes).

    python3 -B -m C7.J.tests_fixes [--quick] [--json OUT.json]

1. Floating point at points far from the local scale of the coordinates (it dropped letters and the precision
   guard still reported many digits): AdS4 x CP3 at small z (every sector against abjm_expected.json), the ABJM black brane near the boundary and the
   horizon, the black D0 near the horizon and at large r, the black D2 at large r.  Every floating value must
   agree with the exact value to within the error the guard reports (`error`), and where it says 6 digits or
   more it must have them.  The exact values: AdS4 x CP3 is homogeneous (-442368, C7/J gates); the black brane
   J8(s) is the polynomial found from the exact mode at 32 nodes (interpolation checked on held-out nodes),
   checked again here at s = 97/100 without --quick; the D0 J8 = Q x^4 r^-36 (the C7/J gates); the D2 values are the exact mode at r = 4096 and 729
   (computed once with the exact mode).
2. Exact mode with an empty leaf and a frame that is not diagonal (AdS4 x CP3 at a generic point of CP3): it
   stopped with "need at least one array to concatenate".  C10, exact: -442368.
3. Exact mode needing more than 12 primes (black D0 at r = 400): engine.evaluate with max_primes=12 stops with
   'add primes', the default adds primes until the value settles; the value is r^-8 p_C10(x / r^7) (README).
   run.py: the automatic switch to the exact mode uses them too, and with --max-primes 12 warns instead of
   stopping with a traceback.
4. A background file that uses the name H for a function: a clear error.
5. primes=[], one decimal reader, alpha3 with too few primes, the check pass in threads.
6. Only where the IIB port C7/IIB is present (it is not part of this repository): C7/IIB at AdS5 x S5, r = 1e4 and 1e9, and the black brane with r0 = 1e-3 at r = 1.01e-3.
Exit status 0 when every test passes.
"""
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from C7.J import background as G, core, engine, floating, program      # noqa: E402

Q = sp.Rational(-1633622445, 512)
X = sp.Rational(7, 16)
BB = [sp.Rational(-16384, 243), 0, 0, 0, 0, 0, sp.Rational(134144, 3645), 0, 0, sp.Rational(-759808, 3645), 0, 0, sp.Rational(2048, 243)]
D2 = {4096: 0.090724298002946892949, 729: 0.90621972167676778601}
C10_D0 = [sp.Rational(121092386947, 256), sp.Rational(-1522764621, 16), sp.Rational(3975659835, 32), sp.Rational(-18333774291, 64), sp.Rational(2091120885, 512)]

_tables = {}


def session(action):
    if action not in _tables:
        t = core.load_tables(action)
        _tables[action] = (t, program.cached(t))
    return _tables[action]


def example(name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(f'c7_j_fix_{name}', str(HERE / 'backgrounds' / f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def bb(s):
    return sum(c * s ** k for k, c in enumerate(BB))


def generic_cp3(names):
    return {names['u1']: sp.Rational(1, 3), names['v1']: sp.Rational(1, 5), names['u2']: sp.Rational(2, 7), names['v2']: sp.Rational(-1, 4),
            names['u3']: sp.Rational(1, 2), names['v3']: sp.Rational(1, 7)}


def floating_cases():
    """(name, background, point, exact J8 as a float, extra test or None)."""
    m = example('ads4_cp3')
    bg = G.Background(m.coordinates, m.metric, dilaton=m.dilaton, F2=m.F2, F4=m.F4, name='ads4_cp3')
    names = {str(s): s for s in bg.x}
    for zz in (sp.Rational(1, 2), sp.Rational(1, 200), sp.Rational(1, 20000)):
        yield f'AdS4 x CP3, z = {zz}', bg, {m.z: zz}, -442368.0, 'F4'
    yield 'AdS4 x CP3, z = 1/200, generic CP3 point', bg, {m.z: sp.Rational(1, 200), **generic_cp3(names)}, -442368.0, 'F4'
    bg, pts = G.load(HERE / 'backgrounds' / 'abjm_black_brane.py')
    z = {str(s): s for s in bg.x}['z']
    for s in ('0.00001', '0.5', '0.96', '0.97', '0.99', '0.999'):
        yield f'ABJM black brane, s = z/z0 = {s}', bg, {z: sp.Float(s, 20)}, float(bb(sp.Rational(s))), 'few' if s == '0.999' else None
    d0 = example('d0')
    d = d0.build(X)
    bg = G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], C1=d['C1'], name='d0')
    r0 = float(X) ** (1 / 7)
    for f in (1.001, 1.01, 1.2, 4.0):
        r = sp.Float(repr(r0 * f), 20)
        yield f'black D0, x = 7/16, r = {f} r0', bg, {**d0.points[0], d0.r: r}, float(Q * X ** 4 * r ** -36), None
    bg, pts = G.load(HERE / 'backgrounds' / 'd2_black.py')
    rr = {str(s): s for s in bg.x}['r']
    for r, want in D2.items():
        yield f'black D2, r = {r}', bg, {**pts[0], rr: sp.Integer(r)}, want, 'good'


def test_floating(quick):
    tables, prog = session('c7')
    out, ok = [], True
    for name, bg, point, want, extra in floating_cases():
        t0 = time.time()
        try:
            rep = floating.evaluate(bg, point, tables, prog)
        except Exception as why:                                     # noqa: BLE001  (the code before the fixes stopped here)
            ok = False
            print(f'{name}: {type(why).__name__}: {why}: FAIL', flush=True)
            out.append(dict(test=name, error_raised=f'{type(why).__name__}: {why}', passed=False))
            continue
        J = rep['J8'].real
        off = abs(J - want)
        true_digits = math.log10(abs(want) / off) if off else 99.0
        good = off <= rep['error']                                   # the guard is honest
        if rep['digits'] >= floating.MIN_DIGITS:
            good = good and true_digits >= floating.MIN_DIGITS
        note = ''
        if extra == 'F4':                                            # every sector as in the exact run (abjm_expected.json)
            expected = json.loads((HERE / 'abjm_expected.json').read_text())['sectors']
            worst = max(abs(rep['sectors'].get(k, 0) - float(sp.Rational(expected.get(k, 0)))) for k in set(rep['sectors']) | set(expected))
            missing = [k for k in expected if sp.Rational(expected[k]) != 0 and k not in rep['sectors']]
            good = good and worst <= rep['error'] and not missing
            note = f', every sector within {worst:.1e} of the exact one ({sum(1 for k in expected if "F4" in k and sp.Rational(expected[k]) != 0)} with F4)'
        if extra == 'few':
            good = good and rep['warning'] is not None
            note = ', the guard warns'
        if extra == 'good':
            good = good and rep['digits'] >= floating.MIN_DIGITS
        ok = ok and good
        print(f'{name}: J8 = {J:.12g}, exact {want:.12g}, off by {off:.1e}; guard: error {rep["error"]:.1e} ({rep["digits"]:.1f} digits), '
              f'true digits {true_digits:.1f}{note}: {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
        out.append(dict(test=name, J8=J, exact=want, off=off, error=rep['error'], digits=rep['digits'], error_letters=rep.get('error_letters'),
                        error_contraction=rep.get('error_contraction'), true_digits=true_digits, passed=bool(good), seconds=round(time.time() - t0, 2)))
    if not quick:                                                  # the black-brane polynomial, once more from the exact mode
        bg, pts = G.load(HERE / 'backgrounds' / 'abjm_black_brane.py')
        z = {str(s): s for s in bg.x}['z']
        t0 = time.time()
        rep = engine.evaluate(bg, {z: sp.Rational(97, 100)}, tables, prog)
        good = sp.simplify(rep['J8'] - bb(sp.Rational(97, 100))) == 0
        ok = ok and good
        print(f'ABJM black brane, exact at s = 97/100: {rep["J8"]} (polynomial: {bb(sp.Rational(97, 100))}): {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
        out.append(dict(test='black brane exact at 97/100', exact=str(rep['J8']), passed=bool(good), seconds=round(time.time() - t0, 2)))
    return ok, out


def test_empty_leaf():
    tables, prog = session('c10')
    m = example('ads4_cp3')
    bg = G.Background(m.coordinates, m.metric, dilaton=m.dilaton, F2=m.F2, F4=m.F4, name='ads4_cp3')
    names = {str(s): s for s in bg.x}
    t0 = time.time()
    try:
        rep = engine.evaluate(bg, {m.z: sp.Rational(1, 2), **generic_cp3(names)}, tables, prog)
        good, text = rep['J8'] == -442368, str(rep['J8'])
    except ValueError as why:
        good, text = False, f'ValueError: {why}'
    print(f'exact, C10, AdS4 x CP3 at a generic point of CP3 (frame not diagonal, empty leaves): J8 = {text} (expected -442368): '
          f'{"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
    return good, [dict(test='empty leaf, frame not diagonal', J8=text, passed=bool(good), seconds=round(time.time() - t0, 2))]


def test_primes():
    tables, prog = session('c10')
    d0 = example('d0')
    d = d0.build(X)
    bg = G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], C1=d['C1'], name='d0')
    R = sp.Integer(400)
    point = {**d0.points[0], d0.r: R}
    u = X / R ** 7
    want = R ** -8 * sum(c * u ** k for k, c in enumerate(C10_D0))
    out, ok = [], True
    t0 = time.time()
    try:
        engine.evaluate(bg, point, tables, prog, max_primes=12)
        good, text = False, 'settled with 12 primes (the test needs a point that does not)'
    except ArithmeticError as why:
        good, text = 'add primes' in str(why), f'ArithmeticError: {str(why)[:70]}...'
    ok = ok and good
    print(f'exact, C10, black D0 at r = 400, max_primes=12: {text}: {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
    out.append(dict(test='12 primes are not enough', result=text, passed=bool(good)))
    t0 = time.time()
    rep = engine.evaluate(bg, point, tables, prog)
    good = sp.simplify(rep['J8'] - want) == 0
    ok = ok and good
    print(f'exact, C10, black D0 at r = 400, default: {len(rep["primes"]) + 1} primes, J8 = r^-8 p(x/r^7): {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
    out.append(dict(test='primes added as needed', primes=len(rep['primes']) + 1, passed=bool(good), seconds=round(time.time() - t0, 2)))
    angles = ','.join(f'theta{k}=pi/2' for k in range(1, 9))
    for extra, expect in (([], 'switched to the exact mode'), (['--max-primes', '12'], 'The exact mode did not finish')):
        t0 = time.time()
        run = subprocess.run([sys.executable, '-B', '-m', 'C7.J.run', str(HERE / 'backgrounds' / 'd0.py'), '--action', 'c10', '--point', f'r=400,{angles}',
                              '--min-digits', '99', *extra], cwd=ROOT, capture_output=True, text=True)
        good = run.returncode == 0 and expect in run.stdout + run.stderr
        if not extra:
            good = good and f'J8 = {want}' in run.stdout
        ok = ok and good
        print(f'run.py, black D0 at r = 400, --min-digits 99 {" ".join(extra)}: exit {run.returncode}, "{expect}" '
              f'{"found" if expect in run.stdout + run.stderr else "missing"}: {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
        if not good:
            print(run.stdout[-2000:], run.stderr[-2000:])
        out.append(dict(test=f'run.py auto exact {" ".join(extra)}', returncode=run.returncode, passed=bool(good), seconds=round(time.time() - t0, 2)))
    return ok, out


def test_field_names():
    text = ('import sympy as sp\nt, r = sp.symbols("t r", positive=True)\nangles = sp.symbols("theta1:9")\ncoordinates = [t, r, *angles]\n'
            'H = r ** -5\nmetric = sp.diag(-1, *([1] * 9))\npoints = [{r: 2}]\n')
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / 'uses_H.py'
        path.write_text(text)
        try:
            G.load(path)
            good, why = False, 'loaded'
        except ValueError as e:
            why = str(e)
            good = 'the name H is read as the field H' in why and 'Rename' in why
        except Exception as e:                                      # noqa: BLE001
            good, why = False, f'{type(e).__name__}: {e}'
    print(f'a background file that calls a function H: {why[:110]}...: {"pass" if good else "FAIL"}', flush=True)
    return good, [dict(test='H used as a function', message=why, passed=bool(good))]


def test_review_items():
    """primes=[] is the default; one decimal reader; alpha3 keeps the floating value with a warning when the exact
    mode does not settle; the check pass of two evaluations in threads of one process does not mix."""
    import threading
    from C7.J import alpha3
    out, ok = [], True
    tables, prog = session('c10')
    d0 = example('d0')
    d = d0.build(X)
    bg = G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], C1=d['C1'], name='d0')
    point = {**d0.points[0], d0.r: sp.Integer(2)}
    t0 = time.time()
    a, b = engine.evaluate(bg, point, tables, prog, primes=[]), engine.evaluate(bg, point, tables, prog)
    good = a['J8'] == b['J8']
    print(f'engine.evaluate(primes=[]) = the default: {good}: {"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
    out.append(dict(test='primes=[]', passed=bool(good)))
    ok = ok and good
    reads = [G.exact_decimal(sp.Float('0.97')), G.exact_decimal(0.97), G.exact_decimal(sp.sympify('0.970')), G.exact_decimal(sp.Rational(1, 3)),
             alpha3._rational({d0.r: sp.Float('0.97')})[d0.r], G.exact_point({d0.r: sp.Float('0.97')})[d0.r]]
    good = reads[:3] == [sp.Rational(97, 100)] * 3 and reads[3] == sp.Rational(1, 3) and reads[4] == reads[5] == sp.Rational(97, 100)
    print(f'one decimal reader (run.py, engine.evaluate, alpha3): {reads}: {"pass" if good else "FAIL"}', flush=True)
    out.append(dict(test='decimal reader', passed=bool(good)))
    ok = ok and good
    t0 = time.time()
    old = (floating.MIN_DIGITS, engine.MAX_PRIMES)
    floating.MIN_DIGITS, engine.MAX_PRIMES = 99, 12                    # force the switch, with too few primes for r = 400
    try:
        rep, used_exact, warnings = alpha3._evaluate(bg, {**d0.points[0], d0.r: sp.Integer(400)}, 'c10', 'auto')
    finally:
        floating.MIN_DIGITS, engine.MAX_PRIMES = old
    good = not used_exact and any('did not finish' in w for w in warnings)
    print(f'alpha3, exact mode without enough primes: floating value kept with a warning ({str(warnings)[:90]}...): {"pass" if good else "FAIL"}, '
          f'{time.time() - t0:.1f} s', flush=True)
    out.append(dict(test='alpha3 add primes', passed=bool(good)))
    ok = ok and good
    tables, prog = session('c7')
    bb, pts = G.load(HERE / 'backgrounds' / 'abjm_black_brane.py')
    z = {str(s): s for s in bb.x}['z']
    pts = [{z: sp.Rational(97, 100)}, {z: sp.Rational(1, 2)}]
    alone = [floating.evaluate(bb, q, tables, prog, threads=1) for q in pts]
    both = [None, None]

    def one(k):
        both[k] = floating.evaluate(bb, pts[k], tables, prog, threads=1)
    t0 = time.time()
    threads = [threading.Thread(target=one, args=(k,)) for k in range(2)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    good = all(x['J8'] == y['J8'] and x['J8_check'] == y['J8_check'] for x, y in zip(alone, both))
    print(f'two evaluations with the check pass in threads of one process: the same J8 and J8_check as alone: {"pass" if good else "FAIL"}, '
          f'{time.time() - t0:.1f} s', flush=True)
    out.append(dict(test='check pass in threads', passed=bool(good)))
    ok = ok and good
    return ok, out


def test_iib_scales():
    """C7/IIB floating point far from the unit scale: before the
    unit-free zero tests of the inverse metric and the frame, AdS5 x S5 at r = 1e4 gave L = 4.75e6 (exact 0) and the
    black brane with r0 = 1e-3 at r = 1.01e-3 gave 1.16e11 (exact 768 x 180 x^4 r^-16 = 117894.011), claiming 13 to 14
    digits.  Exact pieces of AdS5 x S5 (unit radii, IIB gates): low4 -215040, low5 1105920, low6 -5713920, extra 4823040."""
    import importlib.util
    from C7.IIB import background as IB, floating as IF, interface as II
    spec = importlib.util.spec_from_file_location('c7_fix_iib_bb', str(ROOT / 'C7' / 'IIB' / 'backgrounds' / 'blackbrane.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    act = II.action()
    angles = {s: sp.Rational(11, 10) for s in m.th}
    pieces = {'low4': -215040, 'low5': 1105920, 'low6': -5713920, 'extra': 4823040}
    out, ok = [], True
    for name, xv, rv, want in (('AdS5 x S5, r = 1e4', 0, sp.Integer(10) ** 4, 0.0), ('AdS5 x S5, r = 1e9', 0, sp.Integer(10) ** 9, 0.0),
                               ('black brane r0 = 1e-3, r = 1.01e-3', sp.Rational(1, 10 ** 12), sp.Rational(101, 100000), None)):
        bg = IB.Background(m.coordinates, m.metric, F5=m.F5, parameters={m.x: xv}, name='blackbrane')
        if want is None:
            want = float(768 * 180 * xv ** 4 * rv ** -16)
        t0 = time.time()
        rep = IF.evaluate_action(bg, {m.r: rv, **angles}, act)
        L = complex(rep['L']).real
        off = abs(L - want)
        good = off <= rep['error']
        note = ''
        if xv == 0:
            worst = max(abs(complex(rep['groups'].get(k, 0)) - v) for k, v in pieces.items())
            good = good and worst <= rep['error']
            note = f', pieces within {worst:.1e} of the exact ones'
        ok = ok and good
        print(f'IIB {name}: L = {L:.10g}, exact {want:.10g}, off by {off:.1e}; error {rep["error"]:.1e} ({rep["digits"]:.1f} digits){note}: '
              f'{"pass" if good else "FAIL"}, {time.time() - t0:.1f} s', flush=True)
        out.append(dict(test=f'IIB {name}', L=L, exact=want, off=off, error=rep['error'], passed=bool(good)))
    return ok, out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    quick = '--quick' in argv
    ok, out = True, []
    tests = [lambda: test_floating(quick), test_empty_leaf, test_primes, test_field_names, test_review_items]
    if (ROOT / 'C7' / 'IIB').exists():         # the C7/IIB port is not part of the companion repository
        tests.append(test_iib_scales)
    for test in tests:
        good, part = test()
        ok = ok and good
        out += part
    print('ALL PASS' if ok else 'FAILURES')
    if '--json' in argv:
        Path(argv[argv.index('--json') + 1]).write_text(json.dumps(out, indent=1) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
