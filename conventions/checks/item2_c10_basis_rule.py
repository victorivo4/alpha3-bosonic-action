"""Check 2 of conventions/CONVENTIONS.md (section 2.7): a consistency check of C10's basis rule on the
published tables.  C10's construction kept, in every joint solve, the earliest independent columns in the order of
C7.C.bridge_basis.preference (at 5-8 fields with no declared chart; at 4 fields after a declared chart of monomials).
Criterion (i) of that order puts every column with a field-equation target or a contracted derivative pair on one letter
last ("bad"), so no such column should survive in the basis.  This script recomputes criterion (i) with the same code
(copied from bridge_basis.preference) and counts derivatives on the basis monomials of action/iia/c10/tables.

Run from the repository root: python3 -B conventions/checks/item2_c10_basis_rule.py   (a few seconds)
"""
import glob
import gzip
import json
from collections import Counter


def bad(m):
    """Criterion (i) of the preference order of the reduction code (C7/C/bridge_basis.py, not part of this repository)."""
    for t, ds, ix in m:
        if (len(set(ds)) < len(ds) or (t == "R" and set(ix[:2]).intersection(ix[2:]))
                or (t in ("H", "F2", "F4") and ds and ds[-1] in ix)):
            return True
    return False


tables = sorted(glob.glob('action/iia/c10/tables/*.json.gz'))
basis = bad_basis = terms = bad_terms = 0
most, on_r = Counter(), Counter()
for f in tables:
    t = json.load(gzip.open(f))
    for c in t['basis']:
        basis += 1
        bad_basis += bad(c['m'])
        most[max(len(ds) for _, ds, _ in c['m'])] += 1
        on_r[max([len(ds) for letter, ds, _ in c['m'] if letter == 'R'] or [0])] += 1
    for x in t['terms']:                    # every basis term with its coefficient, zeros included
        terms += x['c'][0] != 0
        bad_terms += bad(x['m'])
print(f'{len(tables)} tables, {basis} basis columns, {terms} with nonzero coefficient')
print(f'basis columns with criterion (i) = 1: {bad_basis};  terms with criterion (i) = 1: {bad_terms}')
print('largest number of derivatives on one letter, over the basis columns:', dict(sorted(most.items())))
print('largest number of derivatives on an R letter:', dict(sorted(on_r.items())))
print('PASS' if bad_basis == 0 and bad_terms == 0 and max(most) <= 2 and max(on_r) <= 1 else 'FAIL')
