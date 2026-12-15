"""Recompute a handful of the stored IIA string amplitudes (checks/iia_string_amplitudes/comparisons.tsv) from
(states, seed) alone and print PASS.   python3 -B verify.py     (about 1 min on 2 cores)

 1. The order of operations of the original computation (mode 'full') reproduces stored 4- and 5-point values.
 2. The default evaluation (mode 'reduced') reproduces stored values at 4, 5 and 6 points.  Lines 1 and 2 use
    configurations whose stored value is itself accurate (it agrees with s_n x the exact action to 1e-13), and require
    a relative difference of at most 1e-12.
 3. Seven points: every stored seven-point value carries a rounding error of 1e-12 or more (its deviation from
    s_7 x the exact action).  The recomputed value must agree with s_7 x action to 1e-10, and with the stored value
    to within the sum of the two deviations from the exact value.
"""
import os
import sys
import time
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import amplitude as AM      # noqa: E402
import validate as V        # noqa: E402

PART1 = [('dilaton,dilaton,C3,C3', 1), ('graviton,graviton,C1,C1', 1), ('dilaton,dilaton,dilaton,dilaton,dilaton', 1)]
PART2 = [('B,B,C1,C3', 1), ('dilaton,B,C1,C3', 2), ('dilaton,dilaton,dilaton,dilaton,dilaton', 1),
         ('graviton,B,C3,C3,C3,C3', 1), ('graviton,graviton,C1,C1,C1,C1', 1)]
PART3 = [('B,B,B,B,B,C1,C1', 2), ('B,B,B,B,B,B,dilaton', 1)]

if __name__ == '__main__':
    stored = {(r['states'], int(r['seed'])): r for r in V.read_lines()}
    ok = True

    def get(states, seed, mode):
        r = stored[(states, seed)]
        t = time.time()
        a = complex(AM.from_seed('IIA', states.split(','), seed, mode=mode))
        s = complex(float(r['string_re']), float(r['string_im']))
        exact = AM.scale(int(r['n'])) * float(Fraction(r['action_even']) + Fraction(r['action_odd']))
        return a, s, exact, time.time() - t

    for title, lines, mode in (('1. original order of operations (mode full)', PART1, 'full'),
                               ('2. default evaluation (mode reduced)', PART2, 'reduced')):
        print(title)
        for states, seed in lines:
            a, s, exact, dt = get(states, seed, mode)
            d = abs(a - s) / abs(s)
            good = d <= 1e-12
            ok &= good
            print(f'   {states:42s} seed {seed}: string {a.real:.15e}  stored {s.real:.15e}  rel. diff {d:.1e}'
                  f'  ({dt:.1f} s){"" if good else "  FAIL"}')
    print('3. seven points (mode reduced)')
    for states, seed in PART3:
        a, s, exact, dt = get(states, seed, 'reduced')
        dev_new, dev_stored = abs(a / exact - 1), abs(s / exact - 1)
        d = abs(a - s) / abs(s)
        good = dev_new <= 1e-10 and d <= 1.01 * (dev_new + dev_stored)
        ok &= good
        print(f'   {states:42s} seed {seed}: |string/(s_7 action) - 1| = {dev_new:.1e} (stored value: {dev_stored:.1e});'
              f' rel. diff from stored {d:.1e}  ({dt:.1f} s){"" if good else "  FAIL"}')
    print('PASS' if ok else 'FAIL')
