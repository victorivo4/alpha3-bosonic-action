"""Recompute the stored IIA string amplitudes of checks/iia_string_amplitudes/comparisons.tsv from (states, seed).

    python3 -B validate.py OUT.tsv [--n 4,5,6] [--every K] [--max-full-rank K] [--mode reduced|full] [--jobs 2]

For every selected line it writes the recomputed value (orientation A2, the one stored as string_re, string_im),
its relative difference from the stored value, and, where the exact action is nonzero, the deviations
|string / (s_n x action) - 1| of the stored and of the recomputed value.  --every K keeps every K-th line of each n.
"""
import argparse
import os
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TSV = os.path.join(HERE, '..', 'checks', 'iia_string_amplitudes', 'comparisons.tsv')


def read_lines(path=TSV):
    out = []
    head = None
    for line in open(path):
        if line.startswith('#'):
            continue
        f = line.rstrip('\n').split('\t')
        if head is None:
            head = f
            continue
        out.append(dict(zip(head, f)))
    return out


def exact_action(r):
    return Fraction(r['action_even']) + Fraction(r['action_odd'])


def run_one(args):
    r, mode = args
    import amplitude as AM
    n, kinds, seed = int(r['n']), r['states'].split(','), int(r['seed'])
    t = time.time()
    a = AM.from_seed('IIA', kinds, seed, mode=mode)
    dt = time.time() - t
    stored = complex(float(r['string_re']), float(r['string_im']))
    act = exact_action(r)
    rel = float(abs(a - stored) / abs(stored)) if stored != 0 else float('nan')
    if act != 0:
        ref = AM.scale(n, 'IIA') * float(act)
        dev_stored, dev_new = float(abs(stored / ref - 1)), float(abs(a / ref - 1))
    else:
        dev_stored = dev_new = None
    a = complex(a)
    return dict(n=n, states=r['states'], seed=seed, string_re=a.real, string_im=a.imag, stored_re=stored.real,
                stored_im=stored.imag, rel_diff=rel, dev_stored=dev_stored, dev_new=dev_new, seconds=dt)


def fmt(x):
    if x is None:
        return ''
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return repr(x) if x == x else 'nan'
    return str(x)


COLS = ['n', 'states', 'seed', 'string_re', 'string_im', 'stored_re', 'stored_im', 'rel_diff', 'dev_stored',
        'dev_new', 'seconds']

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--n', default='4,5')
    ap.add_argument('--every', type=int, default=1)
    ap.add_argument('--mode', default='reduced')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--max-full-rank', type=int, default=None,
                    help='keep lines with at most this many legs whose state matrix has rank 8 (dilaton, C1, C3); '
                         'the cost grows by a factor of about 4 per such leg')
    a = ap.parse_args()
    ns = [int(x) for x in a.n.split(',')]
    sel = []
    for n in ns:
        rows = [r for r in read_lines() if int(r['n']) == n]
        if a.max_full_rank is not None:
            rows = [r for r in rows if sum(k not in ('graviton', 'B') for k in r['states'].split(',')) <= a.max_full_rank]
        sel += rows[::a.every]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            f = line.split('\t')
            if f[0] != 'n':
                done.add((f[1], f[2]))
    todo = [r for r in sel if (r['states'], r['seed']) not in done]
    new = not os.path.exists(a.out)
    with open(a.out, 'a') as fo, Pool(a.jobs) as pool:
        if new:
            fo.write('\t'.join(COLS) + '\n')
        for res in pool.imap(run_one, [(r, a.mode) for r in todo]):
            fo.write('\t'.join(fmt(res[c]) for c in COLS) + '\n')
            fo.flush()
            print(res['n'], res['states'], res['seed'], f"{res['rel_diff']:.1e}", fmt(res['dev_stored'])[:8],
                  fmt(res['dev_new'])[:8], f"{res['seconds']:.1f}s", flush=True)
