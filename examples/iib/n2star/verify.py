#!/usr/bin/env python3
"""Check the numerical evaluation of the N=2* bulk integral against the exact value 55296 pi, from the stored results.

    python3 -B verify.py

Reads results/k6.json, results/term_counts.tsv, results/evaluation_costs.tsv; if the IIB action files are present
(../../../action/iib/sectors), the term counts are also checked against them.  Needs mpmath.
"""
import gzip
import json
import os
import statistics
from collections import Counter, defaultdict

import mpmath as mp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)


k6 = json.load(open(os.path.join(HERE, 'results', 'k6.json')))
A, B = (mp.mpf(k6[r]['total'][0]) for r in ('runA', 'runB'))
print('run A (u1 = %s): Ktilde_6 = %s' % (k6['runA']['plan_params']['u1'], mp.nstr(A, 16)))
print('run B (u1 = %s): Ktilde_6 = %s' % (k6['runB']['plan_params']['u1'], mp.nstr(B, 16)))
unc = abs(A - B)
check('numerical Ktilde_6 = 173,717.529 +- 0.107 (runs A and B)',
      mp.nstr(A, 9) == '173717.529' and mp.nstr(B, 9) == '173717.422' and mp.nstr(unc, 3) == '0.107'
      and A == mp.mpf(k6['value']) and abs(unc - mp.mpf(k6['uncertainty'])) < mp.mpf('1e-25'))
cands = [mp.mpf(v) for v in k6['uncertainty_candidates'].values()]
check('the uncertainty |A - B| is the largest of the three candidates', abs(unc - max(cands)) < mp.mpf('1e-25'))

X6, dX6 = -5 * A / (128 * mp.pi), 5 * unc / (128 * mp.pi)
print('X6 = -5 Ktilde_6/(128 pi) = %s +- %s, relative %s' % (mp.nstr(X6, 12), mp.nstr(dX6, 3), mp.nstr(dX6 / abs(X6), 2)))
check('numerical X6 = -2160.0003 +- 0.0013, relative uncertainty 6e-7',
      mp.nstr(X6, 8) == '-2160.0003' and mp.nstr(dX6, 2) == '0.0013' and mp.nstr(dX6 / abs(X6), 1) == '6.0e-7')
check('consistent with the localization value -2160 (difference %s, below the uncertainty)' % mp.nstr(X6 + 2160, 2),
      abs(X6 + 2160) < dX6)

K6 = 55296 * mp.pi
print('exact Ktilde_6 = 55296 pi = %s (paper eq. N2star-K6-result; exact/check_j6.py)' % mp.nstr(K6, 16))
check('the numerical value agrees with 55296 pi (difference %s, below the uncertainty)' % mp.nstr(A - K6, 3), abs(A - K6) < unc)

per = defaultdict(lambda: mp.mpf(0))
for g, v in k6['groups_runA'].items():
    per[v['fields']] += mp.mpf(v['total'][0])
tot = sum(per.values())
paper = {4: '-1.899e+7', 5: '1.315e+9', 6: '-3.918e+14', 7: '1.0507e+16', 8: '-1.0115e+16'}
for n in sorted(per):
    print('  %d fields: %s' % (n, mp.nstr(per[n], 14)))
check('contributions per number of fields: about 1e16 with 7 and 8 fields, opposite signs (paper section N2star)',
      all(mp.nstr(per[n], 5 if n in (7, 8) else 4) == paper[n] for n in paper))
check('the contributions add up to the run-A total (to 1e-20 of the largest)',
      abs(tot - A) < mp.mpf('1e-20') * max(abs(x) for x in per.values()))
check('total 1.737e+5', mp.nstr(tot, 4) == '1.737e+5')

terms, terms6 = Counter(), Counter()
rows = [l.rstrip('\n').split('\t') for l in open(os.path.join(HERE, 'results', 'term_counts.tsv')) if not l.startswith(('#', 'file'))]
for f, n, t, t6 in rows:
    terms[int(n)] += int(t)
    terms6[int(n)] += int(t6)
print('terms per number of fields:', dict(sorted(terms.items())), 'total', sum(terms.values()))
print('of which can contribute at order m^6:', dict(sorted(terms6.items())), 'total', sum(terms6.values()))
check('796, 9,784, 69,886, 124,341, 61,494 terms; 266,301 in all (the monomials of the repository, paper section 1)',
      [terms[n] for n in range(4, 9)] == [796, 9784, 69886, 124341, 61494] and sum(terms.values()) == 266301)
root = os.path.join(HERE, '..', '..', '..')
if os.path.isdir(os.path.join(root, 'action', 'iib', 'sectors')):
    bad = 0
    for f, n, t, t6 in rows:
        with gzip.open(os.path.join(root, f), 'rt') as fh:
            m = sum(1 for l in fh if l.strip() and not l.startswith('#')) - 1        # minus the column header
        bad += m != int(t)
    check('term counts equal the files of action/iib/sectors (%d files)' % len(rows), bad == 0)
else:
    print('(action/iib/sectors not present: file counts not checked)')

ev = {r: k6[r]['evaluations_computed'] + k6[r]['evaluations_reused'] for r in ('runA', 'runB')}
check('2144 pointwise evaluations (run A %d, run B %d)' % (ev['runA'], ev['runB']), sum(ev.values()) == 2144)
cost = [l.split('\t') for l in open(os.path.join(HERE, 'results', 'evaluation_costs.tsv')) if not l.startswith(('#', 'run'))]
wall = [float(c[3]) for c in cost]
rss = [float(c[4]) for c in cost]
print('cost per evaluation: median %.1f s on one core, peak memory median %.0f MB, max %.0f MB (%d evaluations computed)'
      % (statistics.median(wall), statistics.median(rss), max(rss), len(cost)))
check('about half a minute and about one gigabyte per evaluation', 20 < statistics.median(wall) < 45 and 900 < max(rss) < 1100)
print('ALL PASS' if ok else 'SOME CHECKS FAILED')
