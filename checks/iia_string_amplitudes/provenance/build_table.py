#!/usr/bin/env python3
"""Build comparisons.tsv (IIA action against the IIA string amplitudes) from the consolidated records.

    python3 -B build_table.py ALL678.tsv N4.jsonl N5.jsonl OUT_DIR

ALL678.tsv: output of consolidate.py on the 6-, 7- and 8-point record folders.  N4/N5.jsonl: cmp6.py records of the
4- and 5-point comparisons.  Writes OUT_DIR/comparisons.tsv and OUT_DIR/excluded.tsv.
"""
import json
import sys
from fractions import Fraction as F

SCALE = {n: F(16) * F(-1, 6) * F(4) ** (n - 4) for n in range(4, 9)}      # 16 A4 (KN3/NH2)^(n-4)
SUPERSEDED = {'torch_iia6', 'torch_iia6b'}                                  # before the RR fix of 1 Dec


def rows678(path):
    for line in open(path):
        if line.startswith('#'):
            continue
        n, st, seed, run, ev, od, are, aim, a2re, a2im = line.rstrip('\n').split('\t')
        yield dict(n=int(n), states=st, seed=int(seed), source=run, even=F(ev), odd=F(od),
                   A=complex(float(are), float(aim)), A2=complex(float(a2re), float(a2im)))


def rows45(path, label):
    for line in open(path):
        r = json.loads(line)
        if r.get('even') is None or r.get('odd') is None:
            continue
        yield dict(n=len(r['kinds']), states=','.join(r['kinds']), seed=int(r['seed']), source=label,
                   even=F(r['even']), odd=F(r['odd']), A=complex(*r['string']['A']), A2=complex(*r['string']['A2']))


def main():
    all678, n4, n5, out = sys.argv[1:5]
    rows, excluded = [], []
    for r in rows678(all678):
        st = r['states'].split(',')
        if r['source'] in SUPERSEDED and ('C3' in st or ('C1' in st and 'B' in st)):
            excluded.append((r, 'computed before the fix of 1 Dec 2026 (states with C3, or with C1 and B, whose F4 is nonzero)'))
        else:
            rows.append(r)
    rows += list(rows45(n4, 'rerun_4pt')) + list(rows45(n5, 'rerun_5pt'))
    seen = set()
    for r in rows:
        k = (tuple(sorted(r['states'].split(','))), r['seed'])
        assert k not in seen, k
        seen.add(k)
    rows.sort(key=lambda r: (r['n'], r['states'], r['seed']))
    with open(out + '/comparisons.tsv', 'w') as fo:
        fo.write('# IIA action against the IIA tree-level string amplitude, one line per (states, seed).\n'
                 '# action = action_even + action_odd (exact), scale s_n = 16 x (-1/6) x 4^(n-4); string = A2 orientation.\n'
                 '# ratio = string / (s_n action); deviation = |ratio - 1|; for action = 0, deviation is blank.\n')
        fo.write('\t'.join(['n', 'states', 'seed', 'source', 'action_even', 'action_odd', 'string_re', 'string_im',
                            'other_orientation_re', 'other_orientation_im', 'ratio_re', 'ratio_im', 'deviation']) + '\n')
        for r in rows:
            e = r['even'] + r['odd']
            if e != 0:
                q = r['A2'] / float(SCALE[r['n']] * e)
                rat = [repr(q.real), repr(q.imag), '%.3e' % abs(q - 1)]
            else:
                rat = ['', '', '']
            fo.write('\t'.join(map(str, [r['n'], r['states'], r['seed'], r['source'], r['even'], r['odd'],
                                         repr(r['A2'].real), repr(r['A2'].imag), repr(r['A'].real), repr(r['A'].imag)] + rat)) + '\n')
    with open(out + '/excluded.tsv', 'w') as fo:
        fo.write('n\tstates\tseed\tsource\treason\n')
        for r, why in excluded:
            fo.write('%d\t%s\t%d\t%s\t%s\n' % (r['n'], r['states'], r['seed'], r['source'], why))
    print(len(rows), 'rows,', len(excluded), 'excluded')


if __name__ == '__main__':
    main()
