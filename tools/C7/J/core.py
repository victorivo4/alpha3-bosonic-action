"""All C7 tables on one jet: which sectors can contribute, their exact values, and the breakdown.

A jet here is the set of table letters of a background at one point, in the frame of
conventions/CONVENTIONS.md section 2.5: an oriented orthonormal Euclidean h-frame, all indices down, rho = 1
at the point.  It is exact:

    jet = {'R.0': {(0, 1, 0, 1): Z, ...}, 'F2.0': {...}, 'P.1': {...}, ...}

with one entry per nonzero component, the derivative indices first (outermost first), then the
slots of the letter, and Z a number q * i^k given as `Fraction` (k = 0) or as the pair (q, k).
A background of Lorentzian signature enters through a Wick rule (`wick` below): with the time
direction as direction 0 of the frame, a component with n indices equal to 0 is (-i)^n times the
real Lorentzian component with lower indices.  A pair of contracted time indices then gives the
-1 of the inverse metric, and an epsilon term, which carries the factor -i of the stored tables, gets
(-i)(-i) = -1: the value of the Lorentzian row with epsilon_{0...9} = +1 (lower indices) and every
index raised by the inverse metric.  That is the convention of conventions/CONVENTIONS.md (section 2.6), and
the AdS4 x CP3 gate fixes it: with (+i)^n the even tables are the same and the odd ones change
sign.  The other orientation of space is `wick(components, orientation=-1)`.

evaluate(jet, tables) reduces the jet modulo primes p = 1 mod 4 at both roots of -1, runs
C7.A.moneval (the one definition of a monomial's value, C kernel `dp`) on the terms that can be
nonzero, and reconstructs every table's value as an exact Gaussian rational a + b i.  A table is
skipped when one of its letters has no nonzero atom of any order in the jet; a term is skipped
when one of its atoms is zero.
"""
import gzip
import json
import re
import tarfile
import time
from fractions import Fraction
from math import isqrt
from pathlib import Path

import numpy as np

RANK = {'R': 4, 'H': 3, 'F2': 2, 'F4': 4, 'P': 0}
PRIMES = (2147483629, 2147483549, 2147483497, 2147483489, 2147483477, 2147483353, 2147483269, 2147483249, 2147483237, 2147483137,
          2147483077, 2147483069)        # the twelve largest primes 1 mod 4 below 2^31


def parse_sector(key):
    """'Hx2_F2_F4x3' -> {'H': 2, 'F2': 1, 'F4': 3}."""
    out = {}
    for token in key.split('_'):
        m = re.fullmatch(r'(R|H|F2|F4|P)(?:x(\d+))?', token)
        if not m:
            raise ValueError(f'not a sector key: {key}')
        out[m.group(1)] = int(m.group(2) or 1)
    return out


ACTIONS = {'c7': ('c7', 'tables'), 'c10': ('c10', 'tables')}     # companion repository: action/iia/<name>/tables/


def action_path(name):
    """Where the tables of an action are: 'c7' (the off-shell J8 tables, 382 tables, 450,567 basis terms, 422,771 with nonzero coefficient) or 'c10'
    (the same action in the minimal on-shell basis C10: 790 tables, 108,855 basis terms, 105,559 with nonzero coefficient; equal to c7 only on
    solutions of the two-derivative equations and up to total derivatives; see action/iia/README.md)."""
    if name not in ACTIONS:
        raise ValueError(f'no action named {name}: {sorted(ACTIONS)}')
    return Path(__file__).resolve().parents[3].joinpath('action', 'iia', *ACTIONS[name])


def load_tables(*sources):
    """Every <sector>.<parity>.json[.gz] of the folders or .tar[.gz] archives: {name: table}, name =
    'sector.parity'.  A source may also be the name of an action ('c7', 'c10')."""
    tables = {}

    def add(filename, opener):
        m = re.fullmatch(r'(.+)\.(even|odd)\.json(\.gz)?', filename)
        if not m:
            return
        raw = opener()
        t = json.loads(gzip.decompress(raw) if m.group(3) else raw)
        name = f'{m.group(1)}.{m.group(2)}'
        t['terms'] = [x for x in t['terms'] if x['c'][0] != 0]     # the tables list every basis term; zeros add nothing
        if name in tables:                                         # the same table twice (.json and .json.gz, or two sources)
            if [(x['m'], x['c'], x.get('eps')) for x in t['terms']] != [(x['m'], x['c'], x.get('eps')) for x in tables[name]['terms']]:
                raise ValueError(f'two different tables named {name}')
            return
        tables[name] = t

    for source in sources:
        source = action_path(source) if str(source) in ACTIONS else Path(source)
        if source.is_dir():
            for f in sorted(source.iterdir()):
                add(f.name, f.read_bytes)
        else:
            with tarfile.open(source) as tar:
                for member in sorted(tar.getmembers(), key=lambda x: x.name):
                    if member.isfile():
                        add(Path(member.name).name, lambda member=member: tar.extractfile(member).read())
    return tables


def atom_of(letter, ders):
    return f'{letter}.{len(ders)}'


def normal(z):
    """(Fraction, power of i) of an entry given as a number or as (number, power)."""
    q, k = z if isinstance(z, tuple) else (z, 0)
    return Fraction(q), int(k) % 4


def wick(components, orientation=1):
    """Real Lorentzian components {index: value} (lower indices, orthonormal frame, time = direction 0)
    -> entries of the Euclidean frame of the tables.  orientation = -1 reverses epsilon_{0...9}."""
    k = 3 if orientation == 1 else 1
    return {ix: (Fraction(v), k * sum(1 for a in ix if a == 0) % 4) for ix, v in components.items() if v}


def present(jet):
    """The atoms of the jet that have a nonzero entry, and the letters among them."""
    atoms = {a for a, entries in jet.items() if any(normal(z)[0] for z in entries.values())}
    return atoms, {a.split('.')[0] for a in atoms}


def reduce_jet(jet, p, root):
    """The jet modulo p with i -> root, as C7.A.sparse.Sparse atoms of one point (what moneval takes)."""
    from C7.A.sparse import Sparse
    powers = [1, root % p, root * root % p, pow(root, 3, p)]
    out = {}
    for atom, entries in jet.items():
        letter, order = atom.split('.')
        rank = RANK[letter] + int(order)
        index, value = [], []
        for ix, z in entries.items():
            q, k = normal(z)
            if q.denominator % p == 0:
                raise ZeroDivisionError(f'the prime {p} divides a denominator of the jet')
            v = q.numerator % p * pow(q.denominator, -1, p) % p * powers[k] % p
            if v:
                if len(ix) != rank or min(ix, default=0) < 0 or max(ix, default=0) > 9:
                    raise ValueError(f'{atom}: index {ix}')
                index.append(ix)
                value.append(v)
        if value:
            out[atom] = Sparse.from_entries(1, rank, np.zeros(len(value), dtype=np.int64), np.asarray(index, dtype=np.uint64).reshape(len(value), rank), value)
    return out


def rational(residue, modulus):
    """The fraction n/d with |n|, d < sqrt(modulus / 2) that is `residue` modulo `modulus`, or None."""
    bound = isqrt(modulus // 2)
    r0, r1, s0, s1 = modulus, residue % modulus, 0, 1
    while r1 > bound:
        q = r0 // r1
        r0, r1, s0, s1 = r1, r0 - q * r1, s1, s0 - q * s1
    if s1 == 0 or abs(s1) > bound:
        return None
    return Fraction(r1, s1) if s1 > 0 else Fraction(-r1, -s1)


def crt(residues, primes):
    x, m = 0, 1
    for r, p in zip(residues, primes):
        x += m * ((r - x) * pow(m, -1, p) % p)
        m *= p
    return x % m, m


def select_atoms(atoms, tables):
    """(tables that can contribute with their usable terms, tables skipped with the reason), given the nonzero atoms."""
    letters = {a.split('.')[0] for a in atoms}
    use, skip = {}, {}
    for name, t in tables.items():
        missing = sorted(set(parse_sector(t['sector'])) - letters)
        if missing:
            skip[name] = 'no ' + ', '.join(missing) + ' in the background'
            continue
        terms = [x for x in t['terms'] if all(atom_of(l, ds) in atoms for l, ds, _ in x['m'])]
        if terms:
            use[name] = terms
        else:
            skip[name] = 'every term has a letter whose atom vanishes at the point'
    return use, skip


def evaluate(jet, tables, primes=PRIMES, start=3, log=None):
    """Exact values of every table that can contribute to an exact jet.  Returns a report (dict)."""
    return evaluate_with(lambda p, root: reduce_jet(jet, p, root), present(jet)[0], tables, primes, start, log)


def evaluate_with(provider, atoms, tables, primes=PRIMES, start=3, log=None, eps_factor=None, program=None):
    """As `evaluate`, for a jet known through its residues: provider(p, root) gives the atoms modulo p with
    i -> root as C7.A.sparse.Sparse (one point), or raises ZeroDivisionError when p cannot be used;
    `atoms` are the atoms that are not zero.  eps_factor(p), if given, multiplies the value of every
    epsilon term modulo p (the caller divides the odd tables by the same number at the end).

    The values are reconstructed from `start` primes and confirmed with one more; primes are added
    until two reconstructions in a row agree for every table.

    program: a C7.J.program.Program of the same tables.  The terms are then valued by the contraction program
    (shared partial products, letters traced first) instead of C7.A.moneval; the provider may return, for an
    atom, a Sparse or (packed keys, values, rank)."""
    from C7.A import moneval, sectors
    began = time.process_time()
    use, skip = select_atoms(set(atoms), tables)
    names = sorted(use)
    columns, owner, coefficient = [], [], []
    for place, name in enumerate(names):
        for x in use[name]:
            columns.append((tuple((l, tuple(ds), tuple(ix)) for l, ds, ix in x['m']), tuple(x['eps']) if x.get('eps') else None))
            owner.append(place)
            coefficient.append(Fraction(*x['c']))
    residues = {name: ([], []) for name in names}                  # real and imaginary parts, one residue per prime
    used, unusable = [], []
    answer = None
    for p in primes:
        root = int(sectors.root_of_minus_one(p))
        both = []
        try:
            for r in (root, p - root):
                J = dict(provider(p, r))
                odd = eps_factor(p) % p if eps_factor else 1
                if program is not None:
                    from . import program as runner
                    values = runner.run(program, J['leaves'] if 'leaves' in J else runner.leaves_of(program, J, p), p)
                    values = np.where(np.asarray(program.odd), values * ((p - r) * odd % p) % p, values)      # -i of an epsilon term
                    by_table = runner.table_values(program, values, p)
                    both.append([by_table[name] for name in names])
                    continue
                J['meta'] = dict(p=p, i=r)
                values = np.asarray(moneval.evaluate(columns, J, p, i=r), dtype=np.int64).reshape(-1) if columns else np.zeros(0, dtype=np.int64)
                total = [0] * len(names)
                for t, (v, c) in enumerate(zip(values, coefficient)):
                    v = int(v) * odd % p if columns[t][1] is not None else int(v)
                    total[owner[t]] = (total[owner[t]] + v * (c.numerator % p) % p * pow(c.denominator, -1, p)) % p
                both.append(total)
        except ZeroDivisionError as e:
            unusable.append((p, str(e)))
            continue
        half, inv = pow(2, -1, p), pow(2 * root, -1, p)
        for j, name in enumerate(names):
            residues[name][0].append((both[0][j] + both[1][j]) * half % p)
            residues[name][1].append((both[0][j] - both[1][j]) * inv % p)
        used.append(p)
        if log:
            log(f'prime {p}: {len(columns)} terms of {len(names)} tables, {time.process_time() - began:.1f} CPU s so far')
        if len(used) < start:
            continue
        now = {name: tuple(rational(*crt(part, used)) for part in residues[name]) for name in names}
        if answer is not None and now == answer and all(v is not None for pair in now.values() for v in pair):
            break
        answer = now
    else:
        raise ArithmeticError(f'the values did not settle with the primes given ({len(used)} usable, {len(unusable)} not): add primes '
                              f'(engine.evaluate(..., max_primes=N), run.py --max-primes N)')
    values = {name: answer[name] for name in names}
    by_fields, parity = {}, {'even': [Fraction(0), Fraction(0)], 'odd': [Fraction(0), Fraction(0)]}
    for name, (a, b) in values.items():
        n = sum(parse_sector(tables[name]['sector']).values())
        by_fields.setdefault(n, [Fraction(0), Fraction(0)])
        for acc in (by_fields[n], parity[name.rsplit('.', 1)[1]]):
            acc[0] += a
            acc[1] += b
    return dict(values=values, skipped=skip, terms={name: len(use[name]) for name in names}, primes=used[:-1], confirmed_with=used[-1],
                by_fields={n: tuple(v) for n, v in sorted(by_fields.items())}, parity={k: tuple(v) for k, v in parity.items()},
                total=(sum(a for a, _ in values.values()), sum(b for _, b in values.values())), cpu_s=round(time.process_time() - began, 2),
                atoms=sorted(atoms), primes_not_usable=unusable)


def show(report, tables=None, log=print):
    """A short text of a report: total, parity, field counts, the tables with a nonzero value."""
    def z(pair):
        a, b = pair
        return f'{a}' + (f' + ({b}) i' if b else '')
    log(f"J8 density at the point (rho = 1): {z(report['total'])}")
    log(f"  even tables {z(report['parity']['even'])}   odd tables {z(report['parity']['odd'])}")
    for n, v in report['by_fields'].items():
        log(f'  {n} fields: {z(v)}')
    nonzero = {k: v for k, v in report['values'].items() if v[0] or v[1]}
    log(f"  tables: {len(report['values'])} evaluated ({sum(report['terms'].values())} terms), {len(nonzero)} nonzero, {len(report['skipped'])} skipped; "
        f"atoms {', '.join(report['atoms'])}; primes {len(report['primes'])} + 1; {report['cpu_s']} CPU s")
    for name in sorted(nonzero, key=lambda k: (-abs(nonzero[k][0]), k)):
        log(f'    {name:28s} {z(nonzero[name])}')
