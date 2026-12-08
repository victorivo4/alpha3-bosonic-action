"""The J8 density of a background at a point without ever forming a whole letter of high rank.

The first engine (background.py) made every letter with all its components: six derivatives of the curvature
are a tensor with ten indices, and on a background without symmetry that is tens of millions of numbers.
The tables never need it.  A letter enters a term with some of its indices traced among themselves, and the
contraction program (program.py) asks only for these traced letters, its leaves.  Here a leaf is computed
directly: the derivatives are applied innermost first and a trace is taken as soon as both of its indices
exist, so the largest object ever held for six derivatives of the curvature has three indices.  Leaves with
a common beginning share the work.

    program = C7.J.program.compile_tables(tables)          # once (or Program.load)
    report = evaluate(bg, point, tables, program)           # as background.evaluate, same report

The series (metric, connection, curvature, forms) are those of background.Point.geometry.
"""
import itertools
import time

import numpy as np
import sympy as sp

from . import background as G
from . import core, letters
from . import program as runner

RANK = G.RANK


def operations(letter, nd, pairs):
    """The chain of a leaf: ('T', i, j) trace two indices of the field itself, 'D' one more covariant
    derivative (its index goes in front), ('X', s) trace the index in front with the one at place s."""
    base = 1 if letter == 'P' else RANK[letter]               # for P the innermost derivative is the field's index
    nder = nd - 1 if letter == 'P' else nd
    partner = {}
    for a, b in pairs:
        partner[a], partner[b] = b, a
    held = list(range(nder, nder + base))
    ops = []
    for a, b in sorted(pairs):
        if a >= nder and b >= nder:
            ops.append(('T', held.index(a), held.index(b)))
            held.remove(a); held.remove(b)
    for q in range(nder - 1, -1, -1):
        ops.append('D')
        if partner.get(q, -1) > q:                             # its partner is there already (further in)
            ops.append(('X', held.index(partner[q]) + 1))
            held.remove(partner[q])
        else:
            held.insert(0, q)
    return ops


def trace(B, p, keys, data, i, j, n, hinv):
    """Sum over a, b of hinv[a, b] T[.. a at place i .. b at place j ..], i < j; valid to degree n."""
    if not len(keys):
        return keys, data[:, :B.count[n]]
    data = data[:, :B.count[n]]
    ia, ib = (keys >> np.int64(4 * i)) & 15, (keys >> np.int64(4 * j)) & 15
    low = keys & np.int64((1 << (4 * i)) - 1)
    mid = (keys >> np.int64(4 * (i + 1))) & np.int64((1 << (4 * (j - i - 1))) - 1)
    high = keys >> np.int64(4 * (j + 1))
    rest = low | (mid << np.int64(4 * i)) | (high << np.int64(4 * (j - 1)))
    out_keys, out_data = [], []
    for (a, b), g in hinv.items():
        rows = np.flatnonzero((ia == a) & (ib == b))
        for lo in range(0, len(rows), 20000):
            sel = rows[lo:lo + 20000]
            out_keys.append(rest[sel])
            out_data.append(G.bmul(B, p, data[sel], g, n))
    if not out_keys:
        return np.zeros(0, dtype=np.int64), np.zeros((0, B.count[n]), dtype=np.int64)
    return G.combine(np.concatenate(out_keys), np.concatenate(out_data), p)


def trace_slot(B, p, keys, data, rank, r, s, n, hinv):
    """The trace of the first index with the form slot at place s (the last r indices are sorted form slots)."""
    data = data[:, :B.count[n]]
    out_keys, out_data = [], []
    for series, rows, new, sign in G.group_trace_rows(keys, rank, r, s, hinv):
        for lo in range(0, len(rows), 20000):
            block = G.bmul(B, p, data[rows[lo:lo + 20000]], series, n)
            out_keys.append(new[lo:lo + 20000])
            out_data.append(block if sign > 0 else (p - block) % p)
    if not out_keys:
        return np.zeros(0, dtype=np.int64), np.zeros((0, B.count[n]), dtype=np.int64)
    return G.combine(np.concatenate(out_keys), np.concatenate(out_data), p)


class Node:
    __slots__ = ('children', 'leaves', 'need')

    def __init__(self):
        self.children, self.leaves, self.need = {}, [], 0


class Point(G.Point):
    """background.Point with the leaves of a contraction program instead of whole letters."""

    def __init__(self, bg, point, tables, program, max_derivatives=None, log=None, exact=True):
        present = G.present_letters(bg)
        live = {j for j, name in enumerate(program.tables) if set(core.parse_sector(tables[name]['sector'])) <= present}
        orders = {}                                             # the highest derivative of every letter in the live tables
        for k, j in program.leaf_tables:
            if j in live:
                letter, nd = program.leaves[k - 1][0].split('.')
                orders[letter] = max(orders.get(letter, 0), int(nd))
        super().__init__(bg, point, tables, max_derivatives, log, exact, orders)
        self.program = program
        self.tries = {}
        self.wanted = []
        for k, (atom, pairs, opened) in enumerate(program.leaves):
            letter, nd = atom.split('.')
            nd = int(nd)
            if letter not in self.present or nd > self.orders.get(letter, 0):
                continue
            if not any((k + 1, j) in program.leaf_tables for j in live):
                continue
            node = self.tries.setdefault(letter, Node())
            for op in operations(letter, nd, pairs):
                node = node.children.setdefault(op, Node())
            node.leaves.append(k)
            self.wanted.append(k)
        for root in self.tries.values():
            self._need(root)

    def _need(self, node):
        node.need = max([0] + [self._need(child) + (1 if op == 'D' else 0) for op, child in node.children.items()])
        return node.need

    def reduced(self, p):
        """{leaf: (keys, values, rank)}: the leaves at the point, coordinate components with lower indices."""
        B = self.basis
        fields, gamma, hinv, began = self.geometry(p)
        out = {}
        count = [0, 0]
        mixing = any(self.L[i][j] != 0 for i in range(10) for j in range(i))
        kernel = letters.Kernel(B, self.place)
        conn = kernel.connection(gamma, max(self.N - 1, 0), np.int64)

        def walk(node, keys, data, rank, r):
            """r: the last r indices are form slots, kept with one entry for every set of values."""
            if node.leaves:
                if r >= 2 and mixing:                               # the frame mixes directions: every order of the form slots
                    values = data[:, 0]
                    parts = G.expand_slots(keys, rank, r)
                    leaf = (np.concatenate([k for k, _ in parts]), np.concatenate([values if s > 0 else (p - values) % p for _, s in parts]), rank)
                else:
                    leaf = (keys, data[:, 0].copy(), rank)
                for k in node.leaves:
                    out[k] = leaf
            count[0] += 1
            count[1] = max(count[1], data.size)
            for op, child in node.children.items():
                if not len(keys):
                    continue
                if op == 'D':
                    m = child.need + 1
                    k2, d2, _ = kernel.covariant(conn, keys, data, rank, r, m, p)
                    walk(child, k2, d2, rank + 1, r)
                elif op[0] == 'X' and op[1] >= rank - r:            # the new index with a form slot
                    k2, d2 = trace_slot(B, p, keys, data, rank, r, op[1], child.need, hinv)
                    walk(child, k2, d2, rank - 2, r - 1)
                elif op[0] == 'T' and r:                            # two slots of a form: zero
                    continue
                else:
                    i, j = (0, op[1]) if op[0] == 'X' else (op[1], op[2])
                    k2, d2 = trace(B, p, keys, data, i, j, child.need, hinv)
                    walk(child, k2, d2, rank - 2, r)

        for label, (comp, n, k) in fields.items():
            root = self.tries.get(label)
            if root is None or not comp:
                continue
            if root.need > n:
                raise ArithmeticError(f'{label}: the series are valid to degree {n}, {root.need} derivatives are wanted')
            r = RANK[label] if label in ('H', 'F2', 'F4') else 0
            if r:                                                   # a form: one entry for every set of slot values
                comp = {ix: v for ix, v in comp.items() if all(ix[x] < ix[x + 1] for x in range(r - 1))}
            keys = np.array([G.pack(ix) for ix in comp], dtype=np.int64)
            data = np.stack([v[:B.count[root.need]] for v in comp.values()])
            keys, data = G.combine(keys, data, p)
            walk(root, keys, data, RANK[label] + k, r)
            self.log(f'  prime {p}: leaves of {label}, {time.process_time() - began:.1f} s')
        self.log(f'  prime {p}: {count[0]} objects, the largest of {count[1]} numbers')
        return out

    def leaves(self, p, root):
        """The leaves in the Euclidean frame of the tables, in the program's order: [(keys, values)]."""
        if self.cache.get('p') != p:
            self.cache = {'p': p, 'reduced': self.reduced(p)}
        reduced = self.cache['reduced']
        table = np.array([pow(s, -1, p) for s in self.roots(p)], dtype=np.int64)
        powers = np.array([pow((p - root) % p, k, p) for k in range(4)], dtype=np.int64)
        empty = (np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.int64))
        out = [empty] * len(self.program.leaves)
        for k, (keys, values, rank) in reduced.items():
            keys, values = self.frame(keys, values, rank, p, table, powers)
            if len(keys):
                out[k] = runner.pack_leaf(keys.astype(np.uint64), values, rank, self.program.leaf_groups[k])
        return out

    def provider(self, p, root):
        return {'leaves': self.leaves(p, root)}


MAX_PRIMES = 200          # the exact mode adds primes until the values settle, up to this many (one pass each)


def evaluate(bg, point, tables, program, primes=None, max_derivatives=None, log=None, max_primes=None):
    """As background.evaluate (same report), with the leaves made directly and the terms valued by the program.

    The values are rebuilt from more and more primes until two reconstructions in a row agree (core.evaluate_with),
    so a point whose exact numbers are large (a rational of large height) only costs more passes.  primes: the
    primes to use (a list), or None: the usable primes from 2^31 down, made as they are needed, at most
    `max_primes` of them (default MAX_PRIMES = 200; until 30 Nov the default was a fixed 12, enough for small
    heights; the first 12 are the same primes, so a value that settled with them is unchanged).  When even these
    do not settle the values, ArithmeticError ('add primes'): give a larger max_primes."""
    began = time.process_time()
    P = Point(bg, G.exact_point(point), tables, program, max_derivatives, log)     # decimals as the fractions they write
    if not primes:                                                          # None or empty: the default primes, as before 30 Nov
        primes = G.prime_stream(P, max_primes or MAX_PRIMES)
    primes = iter(primes)
    head = next(primes)
    primes = itertools.chain([head], primes)
    first = P.leaves(head, 1)
    atoms = {program.leaves[k][0] for k, leaf in enumerate(first) if len(leaf[0])}
    report = core.evaluate_with(P.provider, atoms, tables, primes, log=log, eps_factor=P.eps_factor, program=program)
    return G.finish(report, P, tables, began)
