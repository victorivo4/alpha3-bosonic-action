"""The C10 action (minimal on-shell basis) against the C7 action (off shell), on the gate backgrounds.

    python3 -B -m C7.J.gates_c10 [--json OUT.json] [--quick]

C10 is the J8 action reduced with the two-derivative equations and by partial integration.  On a solution it
differs from C7 by a total derivative, so:

* **a density at a point is not comparable in general.**  It is comparable on a homogeneous solution, where
  every invariant vector vanishes and a total derivative is zero at every point:
  AdS4 x CP3 (known: even 2,123,712, odd -2,566,080), AdS3 x S3 x T4 and AdS3 x S3 x S3 x S1 with NS-NS flux,
  with H and F4, and with F4 only, and AdS2 x S3 x T5 with F2, H and F4 (known: 0; the last five are the
  NS-NS ones reduced from eleven dimensions on other circles, so their eleven-dimensional J8 is that 0).  There the two actions must give the same exact number.
* **an integrated action is comparable** when the boundary terms vanish or are dropped by the same rule:
  - the screw (flat eleven dimensions / K): J8 = (b/rho)^8 P(w), w = a^2/rho^2, P a polynomial; the integral
    over the plane of sqrt(h) rho^-2 J8 is (pi b^6 / a^8) * 2 sum_k P_k / (9 + 2k) and converges.  Known:
    sum_k P_k / (9 + 2k) = 315/2.
  - the black D0: J8 = r^-8 p(u), u = x / r^7 = (r0/r)^7, p a polynomial, and sqrt(h) rho^-2 is r^(37/2) (both
    are verified at r = 4); the radial integral from the horizon outwards of r^(21/2) u^k is
    r0^(23/2) / (7k - 23/2) after dropping the pure powers of the cut-off (they occur for k = 0, 1; no
    exponent 23/2 - 7k is zero, so nothing finite is dropped; for k >= 2 the integral converges).  The number
    that enters the free energy is A = sum_k p_k / (7k - 23/2).  Known (arXiv:2611.25022): p = Q u^4,
    Q = -1633622445/512, A = 2Q/33.  The extremal D0 is u = 0.  That the two actions give the same A says
    that their difference is d/dr of r^(23/2) q(u) with q = 0 at the horizon, as a total derivative of a
    regular vector must be.
  The polynomials are found exactly: the exact engine at points where the fields are rational, then
  interpolation; more points than coefficients are used and the extra ones must agree.
* **on a background that does not solve the equations C10 is not the action**, and no agreement is expected:
  the test backgrounds without symmetry (backgrounds/synthetic.py).
  They are listed with both values and flagged; they pass or fail nothing.

Every background is first tested with C7/J/onshell.py (does it solve the equations at the point?).
Exit status 0 when every comparison on a solution passes.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import sympy as sp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from C7.J import background as G, core, engine, floating, onshell, program    # noqa: E402

Q = sp.Rational(-1633622445, 512)


def example(name):
    spec = importlib.util.spec_from_file_location(name, HERE / 'backgrounds' / f'{name}.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class Actions:
    def __init__(self):
        self.tables = {a: core.load_tables(a) for a in ('c7', 'c10')}
        self.program = {a: program.cached(self.tables[a], log=print) for a in self.tables}
        self.seconds = {}

    def exact(self, a, bg, point, label=None):
        t = time.time()
        r = engine.evaluate(bg, point, self.tables[a], self.program[a])
        if label:
            self.seconds.setdefault(label, {})[f'{a} exact'] = round(time.time() - t, 2)
        return r

    def floating(self, a, bg, point, label=None):
        t = time.time()
        r = floating.evaluate(bg, point, self.tables[a], self.program[a])
        if label:
            self.seconds.setdefault(label, {})[f'{a} floating'] = round(time.time() - t, 2)
        return r


def polynomial(pairs, spare):
    """The polynomial through the points, exactly; the last `spare` points are not used and must lie on it.
    Returns (coefficients from the constant term up, True if the spare points agree)."""
    u = sp.Symbol('u')
    used, rest = pairs[:len(pairs) - spare], pairs[len(pairs) - spare:]
    poly = sp.Poly(sp.interpolate(used, u), u) if any(v != 0 for _, v in used) else sp.Poly(0, u)
    good = all(sp.simplify(poly.eval(x) - v) == 0 for x, v in rest)
    return [poly.coeff_monomial(u ** k) for k in range(poly.degree() + 1 if poly.degree() >= 0 else 1)], good


def screw(act, a, quick):
    """sum_k P_k / (9 + 2k) for the action a (known: 315/2), the polynomial P, and whether the extra points agree."""
    m = example('screw')
    d = m.build(sp.Rational(3, 5), 1)
    bg = G.Background(d['coordinates'], d['metric'], dilaton=d.get('dilaton', 0), F2=d.get('F2'), name='screw')
    pairs = []
    for r in [sp.Rational(*q) for q in ((4, 5), (9, 20), (1, 4), (8, 25), (36, 25), (9, 8), (63, 100), (72, 35))][:6 if quick and a == 'c7' else 8]:
        rho2 = sp.Rational(9, 25) + r ** 2
        J = act.exact(a, bg, {m.r: r}, 'screw' if r == sp.Rational(4, 5) else None)['J8']
        pairs.append((sp.Rational(9, 25) / rho2, J * rho2 ** 4))
    P, good = polynomial(pairs, 2)
    return sum(c / (9 + 2 * k) for k, c in enumerate(P)), P, good, bg, {m.r: sp.Rational(4, 5)}


def d0(act, a, quick):
    """A = sum_k p_k / (7k - 23/2) for the action a (known: 2Q/33), the polynomial p, whether the extra points
    agree and whether J8 = r^-8 p(x / r^7) and the measure r^(37/2) hold at r = 4."""
    m = example('d0')

    def make(x):
        d = m.build(x)
        return G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], C1=d['C1'], name='d0')

    point = m.points[0]
    pairs, first = [], None
    count = 7 if quick and a == 'c7' else 11
    for j in range(1, count + 1):
        x = sp.Rational(j, count + 1)
        rep = act.exact(a, make(x), point, 'black D0' if j == 1 else None)
        pairs.append((x, rep['J8']))
        if x == sp.Rational(1, 2):
            first = rep
    p, good = polynomial(pairs, 2)
    far = act.exact(a, make(sp.Rational(4 ** 7, 2)), {**point, m.r: 4})            # u = 1/2 at r = 4
    half = sum(c * sp.Rational(1, 2) ** k for k, c in enumerate(p))
    scaling = sp.simplify(far['J8'] - half / 4 ** 8) == 0 and (first is None or sp.simplify(sp.sympify(far['measure']) / sp.sympify(first['measure']) - 2 ** 37) == 0)
    return sum(c / (7 * k - sp.Rational(23, 2)) for k, c in enumerate(p)), p, good, scaling, make, point


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    quick = '--quick' in argv
    act = Actions()
    ok, out = True, {}

    def line(text):
        print(text, flush=True)

    def solution(name, bg, point):
        rep = onshell.residuals(bg, point)
        line(f'{name}: {onshell.describe(rep)}')
        return rep['solves']

    # 1. homogeneous solutions: the density at a point
    line('== homogeneous solutions: the exact density at a point, C10 against C7 and the known value')
    m = example('ads4_cp3')
    cases = [('AdS4 x CP3', G.Background(m.coordinates, m.metric, dilaton=m.dilaton, F2=m.F2, F4=m.F4, name='ads4_cp3'), m.points[0], (-442368, 2123712, -2566080))]
    for name, file in (('AdS3 x S3 x T4, NS-NS flux', 'ads3_s3_t4'), ('AdS3 x S3 x S3 x S1, NS-NS flux', 'ads3_s3_s3_s1')):
        m = example(file)
        cases.append((name, G.Background(m.coordinates, m.metric, dilaton=m.dilaton, H=m.H, name=file), m.points[0], (0, 0, 0)))
    for name, file in (('AdS3 x S3 x T4', 'ads3_s3_t4_rr'), ('AdS3 x S3 x S3 x S1', 'ads3_s3_s3_s1_rr')):
        m = example(file)
        for label, c, s in (('H and F4 (cos a = 3/5)', '3/5', '4/5'), ('F4 only', '0', '1')):
            H, F4 = m.build(c, s)
            cases.append((f'{name}, {label}', G.Background(m.coordinates, m.metric, dilaton=m.dilaton, H=H or None, F4=F4, name=file), m.points[0], (0, 0, 0)))
    m = example('ads2_s3_t5')
    cases.append(('AdS2 x S3 x T5, F2, H and F4, rho = 1/2', G.Background(m.coordinates, m.metric, dilaton=m.dilaton, C1=m.C1, H=m.H, F4=m.F4, name='ads2_s3_t5'),
                  m.points[0], (0, 0, 0)))
    for name, bg, point, want in cases:
        solves = solution(name, bg, point)
        e7, e10 = act.exact('c7', bg, point, name), act.exact('c10', bg, point, name)
        f10 = act.floating('c10', bg, point, name)
        act.floating('c7', bg, point, name)
        got = lambda e: (e['J8'], e['even'], e['odd'])                              # noqa: E731
        good = solves and all(sp.simplify(x - y) == 0 for x, y in zip(got(e10), got(e7))) and all(sp.simplify(x - w) == 0 for x, w in zip(got(e10), want))
        error = abs(f10['J8'] - complex(e10['J8']))
        close = error <= 1e-12 * max(f10['size'], 1e-300)
        ok = ok and good and close
        line(f"{' ' * len(name)}  C10 exact: J8 {e10['J8']}, even {e10['even']}, odd {e10['odd']};  C7 exact: J8 {e7['J8']}, even {e7['even']}, odd {e7['odd']};  known {want}: {'pass' if good else 'FAIL'}")
        digits = '' if e10['J8'] == 0 or error == 0 else f" (only {max(0.0, -float(sp.log(error / abs(complex(e10['J8'])), 10))):.1f} digits of the value: its pieces are that large and cancel)"
        line(f"{' ' * len(name)}  C10 floating point {f10['J8'].real:.12g}, off by {error:.1e} with terms of total size {f10['size']:.1e}: {'pass' if close else 'FAIL'}{digits}")
        out[name] = dict(solves=solves, c10=[str(v) for v in got(e10)], c7=[str(v) for v in got(e7)], known=list(want), c10_floating=f10['J8'].real, c10_size=f10['size'], passed=bool(good and close))

    # 2. integrated actions
    line('== solutions that are not homogeneous: the integrated action (the density at a point differs by a total derivative)')
    values = {}
    for a in ('c7', 'c10'):
        I, P, good, bg, point = screw(act, a, quick)
        values[a] = (I, P, good)
        if a == 'c7':
            solves = solution('screw', bg, point)
        act.floating(a, bg, point, 'screw')
    good = solves and all(v[2] for v in values.values()) and values['c10'][0] == values['c7'][0] == sp.Rational(315, 2)
    ok = ok and good
    for a in ('c7', 'c10'):
        line(f"       {a}: J8 rho^8 / b^8 = {' + '.join(f'({c}) w^{k}' for k, c in enumerate(values[a][1]) if c != 0) or '0'};  sum_k P_k / (9 + 2k) = {values[a][0]}; extra points on the polynomial: {values[a][2]}")
    line(f"       integrated: C10 {values['c10'][0]}, C7 {values['c7'][0]}, known 315/2: {'pass' if good else 'FAIL'}")
    out['screw'] = dict(solves=solves, **{a: dict(integral=str(values[a][0]), polynomial=[str(c) for c in values[a][1]], extra_points_agree=values[a][2]) for a in values}, known='315/2', passed=bool(good))
    values = {}
    for a in ('c7', 'c10'):
        A, p, good, scaling, make, point = d0(act, a, quick)
        values[a] = (A, p, good, scaling)
        if a == 'c7':
            solves = solution('black D0, x = 1/2', make(sp.Rational(1, 2)), point) and solution('extremal D0', make(0), point)
        act.floating(a, make(sp.Rational(7, 16)), point, 'black D0')
    good = solves and all(v[2] and v[3] for v in values.values()) and values['c10'][0] == values['c7'][0] == 2 * Q / 33
    ok = ok and good
    for a in ('c7', 'c10'):
        line(f"          {a}: J8 r^8 = {' + '.join(f'({c}) u^{k}' for k, c in enumerate(values[a][1]) if c != 0) or '0'}")
        line(f"          {a}: A = sum_k p_k / (7k - 23/2) = {values[a][0]}; extra points on the polynomial: {values[a][2]}; J8 = r^-8 p(x/r^7) and measure r^(37/2) at r = 4: {values[a][3]}")
    line(f"          integrated: C10 {values['c10'][0]}, C7 {values['c7'][0]}, known 2Q/33 = {2 * Q / 33}: {'pass' if good else 'FAIL'}")
    line(f"          extremal D0 (u = 0), density at a point: C7 {values['c7'][1][0]}, C10 {values['c10'][1][0]} (a total derivative; its integral is a pure power of the cut-off)")
    out['D0'] = dict(solves=solves, **{a: dict(A=str(values[a][0]), polynomial=[str(c) for c in values[a][1]], extra_points_agree=values[a][2], scaling=bool(values[a][3])) for a in values}, known=str(2 * Q / 33), passed=bool(good))

    # 3. backgrounds that are not solutions: no agreement expected
    line('== not solutions: C10 is not the action there; the two values are listed and nothing is tested')
    m = example('synthetic')
    for name, kind in (('no symmetry: metric, dilaton, C1', 'geo'), ('no symmetry: all five fields', 'all')):
        d = m.warped(1, kind)
        bg = G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], B=d.get('B'), C1=d['C1'], C3=d.get('C3'), name=name)
        solves = solution(name, bg, {})
        f7, f10 = act.floating('c7', bg, {}, name), act.floating('c10', bg, {}, name)
        line(f"{' ' * len(name)}  C7 {f7['J8'].real:.12g}, C10 {f10['J8'].real:.12g} (floating point)")
        out[name] = dict(solves=solves, c7_floating=f7['J8'].real, c10_floating=f10['J8'].real)
        ok = ok and not solves                                                     # the flag itself is tested: these must be recognized

    line('== seconds per point (this machine), C7 against C10')
    for name, s in act.seconds.items():
        line(f"{name:34s} " + ', '.join(f'{k} {v}' for k, v in sorted(s.items())))
    out['seconds'] = act.seconds
    line('ALL PASS' if ok else 'SOME FAILED')
    if '--json' in argv:
        Path(argv[argv.index('--json') + 1]).write_text(json.dumps(out, indent=1) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    raise SystemExit(main())
