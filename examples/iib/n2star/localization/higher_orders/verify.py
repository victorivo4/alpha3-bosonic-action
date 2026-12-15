#!/usr/bin/env python3
"""Check the numerical values of X8 and X10 in the footnote of Appendix D.1 (localization computation).

    python3 -B verify.py            # reruns the fits on the stored derivatives (about 1 s): ALL PASS
    python3 -B verify.py --rebuild  # also recompiles saddle.cpp and envelope.cpp (needs a C++17 compiler, c++)

Python 3 standard library only.  The rebuilt derivatives agree with the stored ones to rounding (relative 1e-14);
the check of the rebuild is numerical, since other compilers and math libraries change the last digits.
"""
import os
import shutil
import subprocess
import sys
import tempfile
from decimal import Decimal as D

HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)


def rows(path):
    with open(path) as f:
        return [[D(x) for x in line.split()] for line in f if line.strip() and not line.startswith('#')]


def run_fit(work, nodes):
    out = subprocess.run([sys.executable, '-B', 'fit.py', nodes, os.path.join(HERE, 'tbasis_results.txt')],
                         cwd=work, check=True, capture_output=True, text=True).stdout
    quoted = next(line.split() for line in out.splitlines() if line.startswith('1 1000 33 10 '))
    return out, D(quoted[6]), D(quoted[7])


nodes = rows(os.path.join(HERE, 'nodes.txt'))
refined = [r for r in nodes if r[1] == 1]
check('nodes.txt: 33 values of lambda from 1000 to 100000, two resolutions, f2..f10',
      len(nodes) == 66 and len(refined) == 33 and refined[0][0] == 1000 and refined[-1][0] == 100000)

# The solver against the independent 34-digit table of ../data/f2k_table.txt at the shared values of lambda.
table = {r[0]: r[1:5] for r in rows(os.path.join(HERE, '..', 'data', 'f2k_table.txt'))}
worst = max(abs(r[5 + k] / table[r[0]][k] - 1) for r in refined if r[0] in table for k in range(4))
shared = sorted(int(r[0]) for r in refined if r[0] in table)
print('f2..f8 against ../data/f2k_table.txt at lambda = %s: largest relative difference %.1e' % (shared, worst))
check('the solver agrees with the independent table to double precision (below 1e-13)', len(shared) == 2 and worst < D('1e-13'))

with tempfile.TemporaryDirectory() as tmp:
    for f in ('fit.py', 'nodes.txt', 'envelope.txt'):
        shutil.copy(os.path.join(HERE, f), tmp)
    out, x8, x10 = run_fit(tmp, 'nodes.txt')
    with open(os.path.join(HERE, 'fits.txt')) as f:
        check('rerun of fit.py reproduces fits.txt exactly', out == f.read())
    r8, r10 = abs(x8 / 100800 - 1), abs(x10 / -7938000 - 1)
    print('J = 10, all 33 points: X8 = %.4f (relative %.1e), X10 = %.3f (relative %.1e)' % (x8, r8, x10, r10))
    check('X8 = 100799.96 and X10 = -7937990 to the quoted digits',
          round(x8, 2) == D('100799.96') and round(x10, 0) == D('-7937990'))
    check('both within two parts in 10^6 of 100800 and -7938000', r8 < D('2e-6') and r10 < D('2e-6'))

    if '--rebuild' in sys.argv:
        for f in ('saddle.cpp', 'envelope.cpp'):
            shutil.copy(os.path.join(HERE, f), tmp)
        for prog in ('saddle', 'envelope'):
            subprocess.run(['c++', '-std=c++17', '-O3', '-ffp-contract=off', prog + '.cpp', '-o', prog],
                           cwd=tmp, check=True)
            with open(os.path.join(tmp, prog + '.txt' if prog == 'envelope' else 'nodes.txt'), 'w') as f:
                subprocess.run(['./' + prog], cwd=tmp, check=True, stdout=f)
        for name, cols in (('nodes.txt', range(5, 10)), ('envelope.txt', range(1, 6))):
            a, b = rows(os.path.join(HERE, name)), rows(os.path.join(tmp, name))
            d = max(abs(x[c] / y[c] - 1) for x, y in zip(a, b) for c in cols)
            check('rebuilt %s agrees with the stored one (largest relative difference %.1e)' % (name, d),
                  len(a) == len(b) and d < D('1e-12'))
        _, y8, y10 = run_fit(tmp, 'nodes.txt')
        print('rebuilt: X8 = %.4f, X10 = %.3f' % (y8, y10))
        check('rebuilt values within two parts in 10^6', abs(y8 / 100800 - 1) < D('2e-6') and abs(y10 / -7938000 - 1) < D('2e-6'))

print('ALL PASS' if ok else 'SOME CHECKS FAILED')
sys.exit(0 if ok else 1)
