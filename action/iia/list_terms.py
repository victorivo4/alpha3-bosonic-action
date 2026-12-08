"""Print IIA action tables in readable form.

    python3 list_terms.py c10 Rx4.even          # one table: every basis term, c * monomial (zeros included)
    python3 list_terms.py c7 --counts           # every table: number of basis terms, number with nonzero coefficient

Notation: R_{abcd} (Riemann of h), P_a = d_a phi-type letter (P with k derivatives is nabla^k phi), H, F2, F4 the
forms; nabla_e X is a derivative (outermost first); repeated labels are contracted with the frame metric;
eps_{...} is the ten-dimensional epsilon (odd tables). The format is described in FORMAT.md.
Standard library only.
"""
import gzip
import json
import string
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = list(string.ascii_lowercase) + [c + "'" for c in string.ascii_lowercase]


def tables(action):
    out = {}
    for f in sorted((HERE / action / 'tables').iterdir()):
        name = f.name.replace('.json.gz', '').replace('.json', '')
        out[name] = f
    return out


def load(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.name.endswith('.gz') else raw)


def monomial(m, eps):
    parts = []
    for letter, ders, idx in m:
        d = ''.join('nabla_{%s} ' % LAB[x] for x in ders)
        if letter == 'P':
            parts.append('nabla_{%s} phi' % ''.join(LAB[x] for x in ders) if ders else 'phi')
            continue
        parts.append('%s%s_{%s}' % (d, letter, ''.join(LAB[x] for x in idx)))
    if eps:
        parts.append('eps_{%s}' % ''.join(LAB[x] for x in eps))
    return ' '.join(parts)


def main():
    action = sys.argv[1]
    T = tables(action)
    if '--counts' in sys.argv:
        print('table\tterms\tnonzero')
        for name, path in T.items():
            terms = load(path)['terms']
            print(f'{name}\t{len(terms)}\t{sum(x["c"][0] != 0 for x in terms)}')
        return
    t = load(T[sys.argv[2]])
    nz = sum(x['c'][0] != 0 for x in t['terms'])
    head = f'{len(t["terms"])} basis terms, {nz} with nonzero coefficient'
    print(f'# {action} {t["sector"]} {t["parity"]}: {head}')
    for x in t['terms']:
        c = Fraction(*x['c'])
        print(f'{str(c):>14}  {monomial(x["m"], x.get("eps"))}')


if __name__ == '__main__':
    main()
