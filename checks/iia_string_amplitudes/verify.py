#!/usr/bin/env python3
"""Recompute the comparison of the IIA action (C10) with the IIA string amplitudes from comparisons.tsv.

    python3 -B verify.py

For every line: ratio = string / (s_n x action), s_n = 16 A4 (KN3/NH2)^(n-4) = 16 x (-1/6) x 4^(n-4), from the exact
action (action_even + action_odd) and the string amplitude (A2 orientation).  Prints, per number of points n, the
number of lines and of state combinations, the largest deviation |ratio - 1|, and the lines where the action is zero.
Checks that the stored ratio columns are reproduced and that every deviation is below 1e-4.
"""
import os
import statistics
from collections import defaultdict
from fractions import Fraction as F

HERE = os.path.dirname(os.path.abspath(__file__))
S = {n: F(16) * F(-1, 6) * F(4) ** (n - 4) for n in range(4, 9)}

lines = [l.rstrip('\n').split('\t') for l in open(os.path.join(HERE, 'comparisons.tsv')) if not l.startswith('#')]
head, rows = lines[0], [dict(zip(lines[0], l)) for l in lines[1:]]
by = defaultdict(list)
ok = True
for r in rows:
    n = int(r['n'])
    act = F(r['action_even']) + F(r['action_odd'])
    st = complex(float(r['string_re']), float(r['string_im']))
    r['act'], r['st'] = act, st
    if act != 0:
        q = st / float(S[n] * act)
        r['dev'] = abs(q - 1)
        if r['deviation'] == '' or abs(float(r['ratio_re']) - q.real) > 1e-15 or abs(float(r['ratio_im']) - q.imag) > 1e-15:
            ok = False
            print('ratio column not reproduced:', r['n'], r['states'], r['seed'])
    else:
        r['dev'] = None
        ok &= r['deviation'] == ''
    by[n].append(r)

print('scale s_n = 16 A4 (KN3/NH2)^(n-4):', ', '.join('n=%d: %s' % (n, S[n]) for n in sorted(S)))
print()
print('%2s %6s %8s %14s %9s   %s' % ('n', 'lines', 'states', 'action != 0', 'worst', 'at'))
worst_all = 0
for n in sorted(by):
    L = by[n]
    nz = [r for r in L if r['dev'] is not None]
    w = max(nz, key=lambda r: r['dev'])
    worst_all = max(worst_all, w['dev'])
    print('%2d %6d %8d %8d (%3d) %9.1e   %s, seed %s' % (n, len(L), len({r['states'] for r in L}), len(nz),
                                                     len({r['states'] for r in nz}), w['dev'], w['states'], w['seed']))
print()
print('lines with action = 0: |string| / median |s_n action| of the lines with action != 0 at the same n')
for n in sorted(by):
    ref = statistics.median(abs(float(S[n] * r['act'])) for r in by[n] if r['dev'] is not None)
    z = sorted(((abs(r['st']) / ref, r['states'], r['seed']) for r in by[n] if r['dev'] is None), reverse=True)
    if z:
        print('  n=%d: %3d lines, median %.1e, largest %.1e (%s, seed %s)' % (n, len(z), z[len(z) // 2][0], z[0][0], z[0][1], z[0][2]))
print()
print(('PASS' if ok and worst_all < 1e-4 else 'FAIL') + ': %d lines; largest deviation %.1e' % (len(rows), worst_all))
