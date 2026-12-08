"""Sector, atom and split bookkeeping (conventions/CONVENTIONS.md, section 4.1).

A sector key is a table key ("Hx2_F2x2_F4x4"); an atom is "<letter>.<k>" (letter with k ordered
derivatives, P needs k >= 1); a split is the multiset of atoms of a monomial, e.g.
"H.0x2_F2.0_F2.1_F4.0x3".  Weight: R = 2, H = F2 = F4 = 1 (plus k), P.k = k; total 8.
"""
from collections import Counter
from itertools import combinations_with_replacement
import json
import re
from pathlib import Path

LETTERS = ('R', 'H', 'F2', 'F4', 'P')            # key order of the tables
RANK = {'R': 4, 'H': 3, 'F2': 2, 'F4': 4, 'P': 0}
BASE = {'R': 2, 'H': 1, 'F2': 1, 'F4': 1, 'P': 0}  # weight of the letter without derivatives
WEIGHT = 8


def parse(key):
    """'Hx2_F2x2_F4x4' -> Counter({'H': 2, 'F2': 2, 'F4': 4})."""
    out = Counter()
    for part in key.split('_'):
        m = re.fullmatch(r'(R|H|F2|F4|P)(?:x([1-9][0-9]*))?', part)
        if not m or m.group(1) in out:
            raise ValueError(f'bad sector key {key!r}')
        out[m.group(1)] = int(m.group(2) or 1)
    if key != make_key(out):
        raise ValueError(f'sector key {key!r} is not in the key order of the tables (expected {make_key(out)!r})')
    return out


def make_key(letters):
    c = Counter(letters)
    return '_'.join(L if c[L] == 1 else f'{L}x{c[L]}' for L in LETTERS if c[L])


def n_fields(key):
    return sum(parse(key).values())


def atom_parts(atom):
    m = re.fullmatch(r'(R|H|F2|F4|P)\.(0|[1-9][0-9]*)', atom)
    if not m or (m.group(1) == 'P' and m.group(2) == '0'):
        raise ValueError(f'bad atom {atom!r}')
    return m.group(1), int(m.group(2))


def atom_weight(atom):
    L, k = atom_parts(atom)
    return BASE[L] + k


def atom_shape(atom):
    L, k = atom_parts(atom)
    return (10,) * (k + RANK[L])


def _atom_order(atom):
    L, k = atom_parts(atom)
    return (LETTERS.index(L), k)


def make_split(atoms):
    """Counter or iterable of atoms -> canonical split key."""
    c = Counter(atoms)
    return '_'.join(a if c[a] == 1 else f'{a}x{c[a]}' for a in sorted(c, key=_atom_order))


def atoms(split):
    """'H.0x2_F2.0' -> Counter({'H.0': 2, 'F2.0': 1})."""
    out = Counter()
    for part in split.split('_'):
        m = re.fullmatch(r'((?:R|H|F2|F4|P)\.[0-9]+)(?:x([1-9][0-9]*))?', part)
        if not m or m.group(1) in out:
            raise ValueError(f'bad split {split!r}')
        atom_parts(m.group(1))
        out[m.group(1)] = int(m.group(2) or 1)
    return out


def split_sector(split):
    c = Counter()
    for a, m in atoms(split).items():
        c[atom_parts(a)[0]] += m
    return make_key(c)


def split_weight(split):
    return sum(atom_weight(a) * m for a, m in atoms(split).items())


def splits(key, weight=WEIGHT):
    """All splits of a sector: ways to put the spare derivatives on its letters."""
    letters = parse(key)
    spare = weight - sum(BASE[L] * m for L, m in letters.items())
    if spare < letters['P']:
        return []
    items = [(L, letters[L]) for L in LETTERS if letters[L]]
    out = []

    def rec(i, left, acc):
        if i == len(items):
            if left == 0:
                out.append(make_split(acc))
            return
        L, m = items[i]
        lo = 1 if L == 'P' else 0
        for ks in combinations_with_replacement(range(lo, left + 1), m):
            if sum(ks) <= left:
                rec(i + 1, left - sum(ks), acc + [f'{L}.{k}' for k in ks])
    rec(0, spare, [])
    return out


def monomial_split(m):
    """Split key of a v1 monomial [[letter, derivs, slots], ...]."""
    return make_split(f'{L}.{len(ds)}' for L, ds, _ in m)


def monomial_sector(m):
    return make_key(L for L, _, _ in m)


def all_sectors(n, weight=WEIGHT):
    """All sector keys with n letters that admit at least one split at the given weight."""
    out = []
    for combo in combinations_with_replacement(LETTERS, n):
        key = make_key(combo)
        if splits(key, weight):
            out.append(key)
    return out


def index_pairs(split, parity='even'):
    """Number of contracted index pairs of a monomial in this split (epsilon adds 5)."""
    slots = sum((atom_parts(a)[1] + RANK[atom_parts(a)[0]]) * m for a, m in atoms(split).items())
    slots += 10 if parity == 'odd' else 0
    return slots / 2


def j8_parity(key):
    """The parity in which J8 can be nonzero for this content, or None if neither.

    Slot count must be even (even) or even after ten epsilon slots (the same condition), so
    index counting alone does not decide.  Two exact selection rules do:
      * RR parity: n(F2) + n(F4) must be even (11d three-form reversal with circle reflection);
      * the eleven-dimensional parity that reflects the circle: epsilon_10 appears iff
        n(H) + n(F2) is odd, since H and F2 carry one circle leg and epsilon_11 one.
    """
    c = parse(key)
    slots = sum(RANK[L] * m for L, m in c.items()) + (WEIGHT - sum(BASE[L] * m for L, m in c.items()))
    if slots % 2:
        return None
    if (c['F2'] + c['F4']) % 2:
        return None
    return 'odd' if (c['H'] + c['F2']) % 2 else 'even'


def header(sector, parity, split=None):
    return {'sector': sector, 'parity': parity, 'split': split, 'weight': WEIGHT}


def load_primes():
    return json.loads((Path(__file__).with_name('primes.json')).read_text())['primes']


def root_of_minus_one(p):
    for e in load_primes():
        if e['p'] == p:
            return e['i']
    for g in range(2, 10000):
        if pow(g, (p - 1) // 2, p) == p - 1:
            r = pow(g, (p - 1) // 4, p)
            return min(r, p - r)
    raise ValueError('no root of -1 found')
