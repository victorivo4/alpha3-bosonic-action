"""The contraction program against C7.A.moneval, term by term, on random jets.

    python3 -B -m C7.J.check_program C7/E/tables [--program FILE.npz] [--quick] [--only CASE]

A random jet has the symmetries of a real one (forms antisymmetric in their slots, curvature letters with
the pair symmetries) and otherwise random components modulo p.  Three kinds: dense on five index values (most
even terms are then nonzero), sparse on all ten values, and blocks chosen so that many epsilon terms are
nonzero.  Every term must have the same value in both codes (moneval's odd values carry the factor -i).
The complex version of the executor is checked on the same jets against the values modulo p of small
integers.  Exit status 0 when everything agrees.
"""
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.getcwd())
from C7.A import moneval, sectors                      # noqa: E402
from C7.A.sparse import Sparse                         # noqa: E402
from C7.J import core, program                         # noqa: E402

RANK = program.RANK


def perm_sign(seq):
    return -1 if sum(seq[a] > seq[b] for a in range(len(seq)) for b in range(a + 1, len(seq))) & 1 else 1


def random_jet(rng, atoms, base, span, small=None):
    """{atom: {index tuple: integer}} with the symmetries of a jet.  `small`: values in [-small, small]."""
    jet = {}
    for atom in sorted(atoms):
        letter, nd = atom.split('.')
        nd = int(nd)
        comp = {}
        slots = RANK[letter]
        for _ in range(base):
            d = tuple(int(x) for x in rng.choice(span, nd)) if letter != 'P' else ()
            v = int(rng.integers(1, small + 1)) * int(rng.choice((-1, 1))) if small else int(rng.integers(1, 2 ** 31 - 1))
            if letter == 'P':
                comp[tuple(int(x) for x in rng.choice(span, nd))] = v
            elif letter == 'R':
                if len(span) < 2:
                    continue
                a, b = sorted(int(x) for x in rng.choice(span, 2, replace=False))
                c, e = sorted(int(x) for x in rng.choice(span, 2, replace=False))
                for (w, x), s1 in (((a, b), 1), ((b, a), -1)):
                    for (y, z), s2 in (((c, e), 1), ((e, c), -1)):
                        comp[d + (w, x, y, z)] = s1 * s2 * v
                        comp[d + (y, z, w, x)] = s1 * s2 * v
            else:
                if len(span) < slots:
                    continue
                ix = sorted(int(x) for x in rng.choice(span, slots, replace=False))
                for perm in itertools.permutations(range(slots)):
                    comp[d + tuple(ix[j] for j in perm)] = perm_sign(perm) * v
        jet[atom] = comp
    return jet


def block_jet(rng, atoms, base, small=None):
    """Forms on fixed disjoint blocks of directions and the rest random on all ten: many epsilon terms survive."""
    jet = random_jet(rng, atoms, base, list(range(10)), small)
    blocks = {'F4': [(0, 1, 2, 3), (4, 5, 6, 7), (2, 3, 8, 9), (0, 1, 8, 9), (4, 5, 8, 9)], 'H': [(4, 5, 6), (7, 8, 9), (0, 1, 2), (3, 4, 5), (1, 2, 3)],
              'F2': [(8, 9), (0, 1), (2, 3), (4, 5), (6, 7)]}
    for atom in sorted(atoms):
        letter, nd = atom.split('.')
        nd = int(nd)
        if letter not in blocks:
            continue
        slots = RANK[letter]
        for ix in blocks[letter]:
            for _ in range(3 if nd else 1):
                d = tuple(int(x) for x in rng.integers(0, 10, nd))
                v = int(rng.integers(1, small + 1)) if small else int(rng.integers(1, 2 ** 31 - 1))
                for perm in itertools.permutations(range(slots)):
                    jet[atom][d + tuple(ix[j] for j in perm)] = perm_sign(perm) * v
    return jet


def as_sparse(jet, p):
    out = {}
    for atom, comp in jet.items():
        letter, nd = atom.split('.')
        rank = int(nd) + RANK[letter]
        keys = [k for k, v in comp.items() if v % p]
        out[atom] = Sparse.from_entries(1, rank, np.zeros(len(keys), np.int64), np.array(keys, np.uint64).reshape(len(keys), rank),
                                        np.array([comp[k] % p for k in keys], np.int64))
    return out


def columns_of(tables):
    """The terms as moneval's columns, table by table (one call of moneval takes at most 32 kinds of atoms)."""
    return [[(tuple((l, tuple(ds), tuple(ix)) for l, ds, ix in x['m']), tuple(x['eps']) if x.get('eps') else None) for x in table['terms']]
            for table in tables.values()]


def reference(columns, J, p, root):
    parts = [np.asarray(moneval.evaluate(cols, J, p, i=root), dtype=np.int64).reshape(-1) for cols in columns if cols]
    return np.concatenate(parts)


def main():
    folder = sys.argv[1]
    quick = '--quick' in sys.argv
    tables = core.load_tables(folder)
    began = time.time()
    if '--program' in sys.argv and os.path.exists(sys.argv[sys.argv.index('--program') + 1]):
        P = program.Program.load(sys.argv[sys.argv.index('--program') + 1])
    else:
        P = program.compile_tables(tables)
        if '--program' in sys.argv:
            P.save(sys.argv[sys.argv.index('--program') + 1])
    print(f'{len(P.root)} terms, {len(P.leaves)} leaves, {len(P.A)} products ({time.time() - began:.0f} s)', flush=True)
    columns = columns_of(tables)
    odd = np.asarray(P.odd)
    atoms = {a for a, _, _ in P.leaves}
    p = core.PRIMES[0]
    root = int(sectors.root_of_minus_one(p))
    f = moneval.eps_factor(p, root)
    rng = np.random.default_rng(20261125)
    ok = True
    cases = [('four values', lambda small: random_jet(rng, atoms, 12, [1, 3, 6, 8], small)),
             ('sparse on ten values', lambda small: random_jet(rng, atoms, 8, list(range(10)), small)),
             ('blocks', lambda small: block_jet(rng, atoms, 6, small))]
    if not quick:
        cases += [('blocks, second jet', lambda small: block_jet(rng, atoms, 15, small)),
                  ('five values', lambda small: random_jet(rng, atoms, 40, [0, 2, 5, 7, 9], small))]
    if '--only' in sys.argv:
        cases = [cases[int(sys.argv[sys.argv.index('--only') + 1])]]
    for name, make in cases:
        jet = make(None)
        J = as_sparse(jet, p)
        t0 = time.time()
        stats = {}
        mine = program.run(P, program.leaves_of(P, J, p), p, stats)
        t1 = time.time()
        J['meta'] = dict(p=p, i=root)
        ref = reference(columns, J, p, root)
        t2 = time.time()
        mine_f = np.where(odd, mine * f % p, mine)
        same = bool(np.array_equal(mine_f, ref))
        ok &= same
        print(f'{name}: nonzero even {int(((ref != 0) & ~odd).sum())} of {int((~odd).sum())}, odd {int(((ref != 0) & odd).sum())} of {int(odd.sum())}; '
              f'equal to moneval: {same}; program {t1 - t0:.1f} s ({stats["matches"]} matches), moneval {t2 - t1:.1f} s', flush=True)
        if not same:
            bad = np.flatnonzero(mine_f != ref)
            print('   first differences (term, mine, moneval):', [(int(b), int(mine_f[b]), int(ref[b])) for b in bad[:5]], 'count', len(bad))
        # complex doubles on a jet of small integers: the values are integers, compare modulo p
        jet = make(3)
        Jc = {atom: (np.array([sum(int(x) << (4 * j) for j, x in enumerate(k)) for k in comp], np.uint64),
                     np.array(list(comp.values()), np.complex128), int(atom.split('.')[1]) + RANK[atom.split('.')[0]])
              for atom, comp in jet.items()}
        vc = program.run(P, program.leaves_of(P, Jc), None)
        vm = program.run(P, program.leaves_of(P, as_sparse(jet, p), p), p)
        exact = np.abs(vc) < 2 ** 50                                   # doubles hold these integers exactly
        vi = np.rint(vc.real).astype(np.int64) % p
        samec = bool(np.array_equal(vi[exact], vm[exact])) and float(np.abs(vc.imag).max()) == 0.0
        ok &= samec
        print(f'   complex doubles on small integers: {int(exact.sum())} terms below 2^50, nonzero {int((vm != 0).sum())}, equal modulo p: {samec}', flush=True)
    print('ALL EQUAL' if ok else 'DIFFERENCES')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
