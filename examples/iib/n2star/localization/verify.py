#!/usr/bin/env python3
"""Check the statements of the appendix "Localization computation" against the stored table and fits.

    python3 -B verify.py            # reruns both fits in a temporary copy (about 15 s) and checks the stored files
    python3 -B verify.py --stored   # checks the stored files only, without rerunning the fits

The fit scripts write their output into data/; verify.py runs them in a temporary copy of this folder, so the stored
files are never overwritten.  Needs mpmath, numpy and sympy.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import mpmath as mp

mp.mp.dps = 60
HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)


def read(path):
    with open(os.path.join(HERE, path)) as f:
        return f.read()


# The table: 36 values of lambda between 10^2 and 10^6, with f_2, f_4, f_6 and f_8.
rows = [line.split() for line in read('data/f2k_table.txt').splitlines() if line.strip() and not line.startswith('#')]
lams = [int(r[0]) for r in rows]
check('data/f2k_table.txt has 36 values of lambda between 10^2 and 10^6 (%d to %d)' % (min(lams), max(lams)),
      len(rows) == 36 and len(set(lams)) == 36 and min(lams) == 100 and max(lams) == 10**6
      and all(len(r) == 5 for r in rows))
check('the fits use the %d values with lambda above 2500' % sum(l > 2500 for l in lams),
      sum(l > 2500 for l in lams) == 25)

# More than 30 digits for the sixth derivative.
f6 = {int(r[0]): abs(mp.mpf(r[3])) for r in rows}
conv = [line.split() for line in read('data/convergence_check.txt').splitlines() if line.strip() and not line.startswith('#')]
worst_conv = max(mp.mpf(c[7]) / f6[int(c[0])] for c in conv)
print('refined discretization: largest relative change of f_6 = %s (lambda = %s)'
      % (mp.nstr(worst_conv, 3), ', '.join(c[0] for c in conv)))
indep = re.findall(r'^f6=\S+; minus_table=([^;\s]+)', read('data/independent_spot_mp.txt'), re.M)
worst_indep = max(abs(mp.mpf(d)) for d in indep) / f6[100]
print('independent solution at lambda = 100: largest relative difference of f_6 = %s' % mp.nstr(worst_indep, 3))
check('f_6 is accurate to more than 30 digits (both relative differences below 1e-31)',
      len(conv) == 4 and len(indep) == 4 and worst_conv < mp.mpf('1e-31') and worst_indep < mp.mpf('1e-31'))

# The fits: 70 per derivative, 5 ranges, J from 10 to 16, weight lambda^(3/2) or 1, with and without the log.
flc = read('data/fit_log_check.txt')


def headline(label, target):
    dev = re.search(r'^Maximum polynomial deviation from %s: (\S+); relative (\S+);' % re.escape(target), flc, re.M)
    log = re.search(r'^Maximum log-induced absolute change: (\S+); relative to %s (\S+);' % re.escape(target.lstrip('-')),
                    flc[dev.end():], re.M)
    return [mp.mpf(x) for x in dev.groups() + log.groups()]


section_f6 = flc.split('\nf4\n')[0]
table_rows = [line for line in section_f6.splitlines() if line.startswith('| [')]
windows = sorted({line.split('|')[1].strip() for line in table_rows})
Js = sorted({int(line.split('|')[3]) for line in table_rows})
print('f6 fits: %d, ranges %s, J = %s' % (len(table_rows), ', '.join(windows), Js))
check('70 fits of f_6 over the five ranges with J from 10 to 16',
      len(table_rows) == 70 and len(windows) == 5 and Js == list(range(10, 17)))

d6, r6, l6, lr6 = headline('f6', '-2160')
print('f_6: largest |c_3/zeta(3) + 2160| = %s (relative %s); largest change from the log = %s (relative %s)'
      % (mp.nstr(d6, 6), mp.nstr(r6, 3), mp.nstr(l6, 6), mp.nstr(lr6, 3)))
check('X6: every fit agrees with -2160 to better than one part in 10^9', r6 < mp.mpf('1e-9'))
check('X6: a free lambda^(-3/2) log(lambda) term changes the ratio by less than one part in 10^7', lr6 < mp.mpf('1e-7'))

d4, r4, l4, lr4 = headline('f4', '96')
print('f_4: largest |c_3/zeta(3) - 96| = %s (relative %s)' % (mp.nstr(d4, 6), mp.nstr(r4, 3)))
check('the same fit at order m^4 gives 96 (relative deviation below 1e-9)', r4 < mp.mpf('1e-9'))

# Rerun both fits in a temporary copy and compare with the stored outputs.
if '--stored' not in sys.argv:
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, 'localization')
        shutil.copytree(HERE, work, ignore=shutil.ignore_patterns('__pycache__'))
        for script, out in (('fit_strong_coupling.py', 'fit_results.txt'), ('fit_log_check.py', 'fit_log_check.txt')):
            subprocess.run([sys.executable, '-B', os.path.join('scripts', script)], cwd=work, env=env, check=True,
                           stdout=subprocess.DEVNULL)
            with open(os.path.join(work, 'data', out)) as f:
                new = f.read()
            check('rerun of scripts/%s reproduces data/%s exactly' % (script, out), new == read('data/' + out))

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
