"""The tables as one contraction program, and its execution on sparse letters.

A table term is a product of letters with every index label used twice, sometimes with one epsilon.  The
first engine valued each term on its own, with whole letters.  Here the tables are compiled once:

* a **leaf** is a letter with the traces inside it already taken (label twice in one letter): the atom, the
  pairs of traced positions, and the positions left open, in order;
* every term is contracted two partial products at a time, in the cheapest dense order (terms_cost.c tries
  all orders); a partial product that occurs in several terms is one **node**, computed once;
* a term is then (root node, sign).

**Antisymmetric groups.**  The open form slots of a form letter, each of the two antisymmetric pairs of a
curvature letter, and the indices of the epsilon are groups: a tensor is antisymmetric in them, so it is kept
with one entry for every *set* of values of a group (exec.c), not one for every order.  When two nodes are
joined, the labels of a group are first put in a standard order (joined ones first), and the sign of that
goes to the term; a join of two groups over c labels is c! times a sum over common sets.  What is left of a
group after a join stays a group, or becomes an ordinary index when one index is left.  So the program
assumes what every jet of a background has: forms antisymmetric in their slots, curvature letters
antisymmetric in each pair and symmetric under the exchange of the pairs.

Node identity is literal: the same two children joined in the same way.

    program = cached(tables)                           # compiled once (a minute), kept in the temporary folder
    values = run(program, leaves_of(program, atoms, p), p=p)          # one value per term, modulo p
    values = run(program, leaves_of(program, atoms), p=None)          # complex doubles

`atoms` are the letters of a jet as C7.A.sparse.Sparse (one point) or as (packed keys, values, rank).  An odd
term's value does not include the factor -i of the stored epsilon terms; `Program.odd` says which terms are odd.
"""
import collections
import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
import time
from fractions import Fraction

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RANK = {'R': 4, 'H': 3, 'F2': 2, 'F4': 4, 'P': 0}
EPS = 0                                                    # node 0 is the epsilon
MAXG = 6                                                   # groups of a node (exec.c)
VERSION = 2


def _build(source, name, flags=()):
    """Compile a C file of this folder into a shared library (kept in the temporary folder by content)."""
    path = os.path.join(HERE, source)
    with open(path, 'rb') as f:                                  # one library per source, flags and machine (built for its processor)
        tag = hashlib.sha256(f.read() + ' '.join(flags).encode() + platform.node().encode()).hexdigest()[:16]
    so = os.path.join(tempfile.gettempdir(), f'c7j-{name}-{tag}.so')
    if not os.path.exists(so):
        tmp = f'{so}.{os.getpid()}'
        base = ['gcc', '-O2', '-shared', '-fPIC', *flags, '-o', tmp, path, '-lm']
        if subprocess.run(base[:2] + ['-march=native'] + base[2:], capture_output=True).returncode:      # this machine's instructions if gcc knows them
            subprocess.run(base, check=True)
        os.replace(tmp, so)
    return ctypes.CDLL(so)


def _ptr(a, ty):
    return a.ctypes.data_as(ctypes.POINTER(ty))


def cheapest_trees(masks, counts, eps):
    """terms_cost.c on all terms: the merges of the cheapest tree, as (set, part) bit masks."""
    lib = _build('terms_cost.c', 'cost')
    T = len(counts)
    cost = np.zeros(T); peak = np.zeros(T); tree = np.zeros((T, 16), np.int16); mcost = np.zeros((T, 8))
    lib.best(T, _ptr(counts, ctypes.c_int32), _ptr(masks, ctypes.c_uint32), _ptr(eps, ctypes.c_int32), _ptr(cost, ctypes.c_double),
             _ptr(peak, ctypes.c_double), _ptr(tree, ctypes.c_int16), _ptr(mcost, ctypes.c_double))
    return tree, cost


def _parity(old, new):
    """Sign of the permutation that takes the list `old` to the list `new` (the same labels)."""
    place = {l: j for j, l in enumerate(old)}
    order = [place[l] for l in new]
    sign = 1
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            if order[a] > order[b]:
                sign = -sign
    return sign


class Program:
    """leaves[k] = (atom, traced pairs, open positions) is node k + 1, leaf_groups[k] its groups (places in
    the open positions); node 0 is the epsilon.  Nodes after the leaves are products of A and B, described
    for exec.c in `desc` (offsets `desc_off`).  shape[node] = (sizes of the groups, ordinary indices)."""

    def __init__(self):
        self.leaves, self.leaf_groups, self.leaf_riemann = [], [], []
        self.A, self.B, self.desc_off, self.desc = [], [], [0], []
        self.shape = [((10,), 0)]
        self.table, self.coefficient, self.root, self.sign, self.odd = [], [], [], [], []
        self.tables = []
        self.leaf_tables = set()                               # (leaf number, table number) for every use
        self.dense_cost = 0.0

    @property
    def first(self):
        return len(self.leaves) + 1

    def arrays(self):
        if not hasattr(self, '_arrays'):
            A = np.asarray(self.A, np.int32); B = np.asarray(self.B, np.int32)
            n = self.first + len(A)
            last = np.arange(n, dtype=np.int32)                    # the last product that reads a node
            idx = np.arange(self.first, n, dtype=np.int32)
            np.maximum.at(last, A, idx); np.maximum.at(last, B, idx)
            shape = np.zeros((n, MAXG + 2), np.int8)
            for k, (sizes, r) in enumerate(self.shape):
                shape[k, 0] = len(sizes); shape[k, 1:1 + len(sizes)] = sizes; shape[k, MAXG + 1] = r
            self._arrays = (A, B, np.asarray(self.desc_off, np.int64), np.asarray(self.desc, np.int16), shape, last)
        return self._arrays

    def save(self, path):
        A, B, off, desc, shape, _ = self.arrays()
        np.savez_compressed(path, version=VERSION, A=A, B=B, off=off, desc=desc, shape=shape, table=np.asarray(self.table, np.int32),
                            root=np.asarray(self.root, np.int32), sign=np.asarray(self.sign, np.int8), odd=np.asarray(self.odd, bool),
                            num=np.asarray([str(c.numerator) for c in self.coefficient]), den=np.asarray([str(c.denominator) for c in self.coefficient]),
                            tables=np.asarray(self.tables), leaves=np.asarray([repr(x) for x in self.leaves]),
                            leaf_groups=np.asarray([repr(x) for x in self.leaf_groups]), dense_cost=self.dense_cost,
                            leaf_tables=np.asarray(sorted(self.leaf_tables), np.int32).reshape(-1, 2))

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        if 'version' not in z or int(z['version']) != VERSION:
            raise ValueError('a program file of another version')
        P = cls()
        P.leaves = [eval(x, {'__builtins__': {}}) for x in z['leaves']]       # tuples of text and numbers written by save()
        P.leaf_groups = [eval(x, {'__builtins__': {}}) for x in z['leaf_groups']]
        shape = z['shape']
        P._arrays = (z['A'], z['B'], z['off'], z['desc'], shape, None)
        P.A, P.B = z['A'], z['B']
        n = len(shape)
        last = np.arange(n, dtype=np.int32)
        idx = np.arange(P.first, n, dtype=np.int32)
        np.maximum.at(last, P.A, idx); np.maximum.at(last, P.B, idx)
        P._arrays = P._arrays[:5] + (last,)
        P.shape = [(tuple(int(x) for x in row[1:1 + row[0]]), int(row[MAXG + 1])) for row in shape]
        P.table, P.root, P.sign, P.odd = z['table'], z['root'], z['sign'], z['odd']
        P.coefficient = [Fraction(int(a), int(b)) for a, b in zip(z['num'], z['den'])]
        P.tables = [str(x) for x in z['tables']]
        P.dense_cost = float(z['dense_cost'])
        P.leaf_tables = {(int(a), int(b)) for a, b in z['leaf_tables']}
        return P


def compile_tables(tables, log=None):
    """{name: table} (core.load_tables) -> Program.  Terms keep the order of the tables and of their terms."""
    began = time.time()
    P = Program()
    P.tables = list(tables)
    terms = []
    for ti, (name, table) in enumerate(tables.items()):
        for term in table['terms']:
            nodes = tuple((letter, len(ds), tuple(ds) + tuple(ix)) for letter, ds, ix in term['m'])
            terms.append((ti, Fraction(*term['c']), tuple(term['eps']) if term.get('eps') else None, nodes))
    T = len(terms)
    counts = np.zeros(T, np.int32); masks = np.zeros((T, 9), np.uint32); eps = np.full(T, -1, np.int32)
    for t, (_, _, e, nodes) in enumerate(terms):
        labels, k = {}, 0
        for _, _, ls in list(nodes) + ([(None, 0, e)] if e else []):
            m = 0
            for l in ls:
                m ^= 1 << labels.setdefault(l, len(labels))
            masks[t, k] = m
            k += 1
        if e:
            eps[t] = k - 1
        counts[t] = k
    tree, cost = cheapest_trees(masks, counts, eps)
    P.dense_cost = float(cost.sum())
    leaf_id, node_id = {}, {}
    shape = P.shape

    def leaf(letter, nd, ls):
        """A use of a leaf: [node, sign, groups of labels, ordinary labels]."""
        count = collections.Counter(ls)
        seen, pairs = {}, []
        for q, l in enumerate(ls):
            if count[l] == 2:
                if l in seen:
                    pairs.append((seen[l], q))
                else:
                    seen[l] = q
        opened = tuple(q for q, l in enumerate(ls) if count[l] == 1)
        key = (f'{letter}.{nd}', tuple(sorted(pairs)), opened)
        k = leaf_id.get(key)
        if k is None:
            k = leaf_id[key] = len(P.leaves) + 1
            P.leaves.append(key)
            place = {q: j for j, q in enumerate(opened)}
            if letter == 'R':
                groups = tuple((place[nd + a], place[nd + a + 1]) for a in (0, 2) if nd + a in place and nd + a + 1 in place)
            elif letter == 'P':
                groups = ()
            else:
                slots = tuple(j for j, q in enumerate(opened) if q >= nd)
                groups = (slots,) if len(slots) >= 2 else ()
            P.leaf_groups.append(groups)
            P.leaf_riemann.append(letter == 'R' and len(groups) == 2)
            shape.append((tuple(len(g) for g in groups), len(opened) - sum(len(g) for g in groups)))
        groups = P.leaf_groups[k - 1]
        inside = {j for g in groups for j in g}
        return [k, 1, [[ls[opened[j]] for j in g] for g in groups], [ls[q] for j, q in enumerate(opened) if j not in inside]]

    def where(use):
        loc = {}
        for i, g in enumerate(use[2]):
            for l in g:
                loc[l] = (1, i)
        for pos, l in enumerate(use[3]):
            loc[l] = (0, pos)
        return loc

    def exchange(use, other):
        """A curvature leaf with both pairs open: the pair that is joined 'first' comes first (R_abcd = R_cdab)."""
        if 0 < use[0] < P.first and P.leaf_riemann[use[0] - 1]:
            sig = [tuple(sorted(other.get(l, (2, 0)) for l in g)) for g in use[2]]
            if sig[1] < sig[0]:
                use[2].reverse()

    def arrange(use, other):
        """Every group: the labels joined with ordinary indices of the other node first (in the order of those),
        then the ones joined with its groups (group by group, labels in ascending order), then the rest.
        Returns for every group (ordinary places of the other, {group of the other: number}, rest)."""
        out = []
        for i, g in enumerate(use[2]):
            to_ord = sorted((other[l][1], l) for l in g if l in other and other[l][0] == 0)
            to_grp = collections.defaultdict(list)
            for l in g:
                if l in other and other[l][0] == 1:
                    to_grp[other[l][1]].append(l)
            rest = [l for l in g if l not in other]
            new = [l for _, l in to_ord]
            for j in sorted(to_grp):
                new += sorted(to_grp[j])
            new += rest
            if new != g:
                use[1] *= _parity(g, new)
                use[2][i] = new
            out.append((tuple(pos for pos, _ in to_ord), {j: len(v) for j, v in to_grp.items()}, rest))
        return out

    most_groups = most_ordinary = 0
    for _, _, _, nodes in terms:                                 # all leaves first: their numbers come before the products
        for node in nodes:
            leaf(*node)
    for t, (ti, c, e, nodes) in enumerate(terms):
        part = {1 << q: leaf(*nodes[q]) for q in range(len(nodes))}
        P.leaf_tables.update((use[0], ti) for use in part.values())
        if e:
            part[1 << len(nodes)] = [EPS, 1, [list(e)], []]
        merges = [(int(tree[t, 2 * m]), int(tree[t, 2 * m + 1])) for m in range(8) if tree[t, 2 * m]]
        top = (1 << counts[t]) - 1
        for S, a in reversed(merges):                              # children before parents
            ua, ub = part.pop(a), part.pop(S ^ a)
            if ub[0] < ua[0]:
                ua, ub = ub, ua
            exchange(ua, where(ub))
            exchange(ub, where(ua))
            la, lb = where(ua), where(ub)
            ga, gb = arrange(ua, lb), arrange(ub, la)
            oo = sorted((pos, lb[l][1]) for pos, l in enumerate(ua[3]) if l in lb and lb[l][0] == 0)
            gg = sorted((i, j, n) for i, (_, to_grp, _) in enumerate(ga) for j, n in to_grp.items())
            key = (ua[0], ub[0], tuple(oo), tuple(x[0] for x in ga), tuple(x[0] for x in gb), tuple(gg))
            node = node_id.get(key)
            groups = [x[2] for x in ga if len(x[2]) >= 2] + [x[2] for x in gb if len(x[2]) >= 2]
            ordinary = ([l for l in ua[3] if l not in lb] + [x[2][0] for x in ga if len(x[2]) == 1]
                        + [l for l in ub[3] if l not in la] + [x[2][0] for x in gb if len(x[2]) == 1])
            if node is None:
                node = node_id[key] = P.first + len(P.A)
                P.A.append(ua[0]); P.B.append(ub[0])
                d = [len(oo)] + [x for pair in oo for x in pair]
                for x in ga:
                    d += [len(x[0]), *x[0]]
                for x in gb:
                    d += [len(x[0]), *x[0]]
                d += [len(gg)] + [x for triple in gg for x in triple]
                P.desc.extend(d); P.desc_off.append(len(P.desc))
                shape.append((tuple(len(g) for g in groups), len(ordinary)))
                most_groups, most_ordinary = max(most_groups, len(groups)), max(most_ordinary, len(ordinary))
            part[S] = [node, ua[1] * ub[1], groups, ordinary]
        node, sign, groups, ordinary = part[top]
        if groups or ordinary:
            raise ValueError('a term with an index left open')
        P.table.append(ti); P.coefficient.append(c); P.root.append(node); P.sign.append(sign); P.odd.append(e is not None)
        if log and t % 100000 == 0:
            log(f'{t} terms, {len(P.A)} products, {time.time() - began:.0f} s')
    if most_groups > MAXG or most_ordinary > 16:
        raise ValueError(f'a product with {most_groups} groups or {most_ordinary} ordinary indices: more than exec.c holds')
    if log:
        log(f'{T} terms: {len(P.leaves)} leaves, {len(P.A)} products (at most {most_groups} groups and {most_ordinary} ordinary indices), {time.time() - began:.0f} s')
    return P


def cached(tables, log=None):
    """The program of these tables: compiled once (about a minute) and kept in the temporary folder."""
    import json
    h = hashlib.sha256(f'version {VERSION} '.encode())
    for name, t in tables.items():
        h.update(f'{name} {len(t["terms"])} '.encode())
        if t['terms']:
            h.update(json.dumps([t['terms'][0], t['terms'][-1]], sort_keys=True).encode())
    path = os.path.join(tempfile.gettempdir(), f'c7j-program-{h.hexdigest()[:16]}.npz')
    if os.path.exists(path):
        return Program.load(path)
    if log:
        log('compiling the tables into a contraction program (once, about a minute)')
    P = compile_tables(tables, log)
    tmp = f'{path}.{os.getpid()}.npz'
    P.save(tmp)
    os.replace(tmp, path)
    return P


def reduce_letter(keys, values, rank, pairs, opened, p=None):
    """A letter (packed keys, 4 bits an index, index j at bits 4j) with the given pairs of positions traced:
    (keys over the open positions, values), equal keys summed, zeros dropped."""
    keys = np.asarray(keys, np.uint64)
    values = np.asarray(values)
    if len(pairs):
        keep = np.ones(len(keys), bool)
        for a, b in pairs:
            keep &= ((keys >> np.uint64(4 * a)) & np.uint64(15)) == ((keys >> np.uint64(4 * b)) & np.uint64(15))
        keys, values = keys[keep], values[keep]
    if len(opened) != rank:
        new = np.zeros(len(keys), np.uint64)
        for j, q in enumerate(opened):
            new |= ((keys >> np.uint64(4 * q)) & np.uint64(15)) << np.uint64(4 * j)
        keys = new
    if len(keys) > 1:
        uniq, inverse = np.unique(keys, return_inverse=True)
        if len(uniq) < len(keys):
            total = np.zeros(len(uniq), values.dtype)
            np.add.at(total, inverse, values)
            keys, values = uniq, total
    if p is not None:
        values = values % p
    keep = values != 0
    return keys[keep], values[keep]


def pack_leaf(keys, values, rank, groups):
    """A traced letter over its open positions (index j at bits 4j of the key) -> what exec.c reads: the
    entries whose groups have ascending values, as (ordinary key, group key, values)."""
    keys = np.asarray(keys, np.uint64)
    values = np.asarray(values)
    digit = lambda j: (keys >> np.uint64(4 * j)) & np.uint64(15)             # noqa: E731
    keep = np.ones(len(keys), bool)
    for g in groups:
        for a, b in zip(g, g[1:]):
            keep &= digit(a) < digit(b)
    inside = {j for g in groups for j in g}
    ordinary = np.zeros(len(keys), np.uint64)
    for place, j in enumerate(j for j in range(rank) if j not in inside):
        ordinary |= digit(j) << np.uint64(4 * place)
    group = np.zeros(len(keys), np.uint64)
    for i, g in enumerate(groups):
        for j in g:
            group |= np.uint64(1) << (digit(j) + np.uint64(10 * i))
    return ordinary[keep], group[keep], values[keep]


def leaves_of(program, atoms, p=None):
    """The leaves of the program from whole letters: {atom: Sparse (one point) or (keys, values, rank)}."""
    out = []
    for (atom, pairs, opened), groups in zip(program.leaves, program.leaf_groups):
        s = atoms.get(atom)
        if s is None:
            out.append((np.zeros(0, np.uint64), np.zeros(0, np.uint64), np.zeros(0, np.int64 if p else np.complex128)))
            continue
        keys, values, rank = (s.idx, s.val, s.rank) if hasattr(s, 'idx') else s
        out.append(pack_leaf(*reduce_letter(keys, values, rank, pairs, opened, p), len(opened), groups))
    return out


def threads_default():
    """Cores to use inside one point: C7J_THREADS, or the cores this process may run on."""
    if os.environ.get('C7J_THREADS'):
        return max(1, int(os.environ['C7J_THREADS']))
    return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)


def _executor(program, kind):
    """(library, prepared program) of exec.c for 'modp', 'real' or 'complex'; the program is prepared once."""
    lib = _build('exec.c', f'exec-{kind}', {'modp': ('-pthread',), 'real': ('-pthread', '-DREAL'), 'complex': ('-pthread', '-DCOMPLEX')}[kind])
    handles = program.__dict__.setdefault('_handles', {})
    if kind not in handles:
        A, B, off, desc, shape, last = program.arrays()
        lib.c7j_prepare.restype = ctypes.c_void_p
        err = ctypes.c_int32(0)
        h = lib.c7j_prepare(ctypes.c_int64(program.first - 1), ctypes.c_int64(len(A)), _ptr(np.ascontiguousarray(A, np.int32), ctypes.c_int32),
                            _ptr(np.ascontiguousarray(B, np.int32), ctypes.c_int32), _ptr(np.ascontiguousarray(off, np.int64), ctypes.c_int64),
                            _ptr(np.ascontiguousarray(desc, np.int16), ctypes.c_int16), _ptr(np.ascontiguousarray(shape, np.int8), ctypes.c_int8),
                            _ptr(np.ascontiguousarray(last, np.int32), ctypes.c_int32), ctypes.byref(err))
        if not h:
            raise RuntimeError(f'the contraction program could not be prepared (error {err.value})')
        handles[kind] = h
    return lib, handles[kind]


def run(program, leaves, p=None, stats=None, threads=None, wick=False):
    """One value per term, modulo p (int64) or in complex doubles (p None), without the factor -i of an odd
    term.  `leaves`: (ordinary keys, group keys, values) per leaf, in the program's order (pack_leaf).
    `threads`: cores used inside the run (default threads_default()); the values do not depend on it.

    In floating point the leaves of a real background with a time direction are real numbers times
    (-i)^(indices equal to 0) (the Wick rule of core.py); the run is then done in real numbers (exec.c, REAL).
    `wick`: the values given are already those real numbers.  Other leaves run in complex."""
    shape = program.arrays()[4]
    L = len(leaves)
    sizes = np.array([len(x[0]) for x in leaves], np.int64)
    start = np.zeros(L + 1, np.int64); start[1:] = np.cumsum(sizes)
    dtype = np.int64 if p else (np.float64 if wick else np.complex128)
    cat = lambda j, ty: np.concatenate([np.asarray(x[j], ty) for x in leaves]) if L else np.zeros(0, ty)      # noqa: E731
    ordinary, group, vals = cat(0, np.uint64), cat(1, np.uint64), cat(2, dtype)
    rank = np.repeat(shape[1:L + 1, MAXG + 1].astype(np.uint64), sizes)                   # ordinary indices of every entry's leaf
    key = ordinary | (group << (np.uint64(4) * rank))
    kind = 'modp' if p else ('real' if wick else 'complex')
    if kind == 'complex' and len(vals):
        zeros = np.zeros(len(vals), np.int64)                                            # indices equal to 0 (time)
        for j in range(int(shape[1:L + 1, MAXG + 1].max(initial=0))):
            zeros += (((ordinary >> np.uint64(4 * j)) & np.uint64(15)) == 0) & (rank > j)
        for i in range(int(shape[1:L + 1, 0].max(initial=0))):
            zeros += ((group >> np.uint64(10 * i)) & np.uint64(1)).astype(np.int64)
        turned = vals * np.array([1, 1j, -1, -1j])[zeros & 3]
        if np.abs(turned.imag).max(initial=0.0) <= 1e-13 * np.abs(vals).max(initial=0.0):
            kind, vals = 'real', np.ascontiguousarray(turned.real)
    if len(vals) == 0:
        key, vals = np.zeros(1, np.uint64), np.zeros(1, np.float64 if kind == 'real' else dtype)
    vals = np.ascontiguousarray(vals)
    lib, handle = _executor(program, kind)
    n = L + 1 + len(program.A)
    out = np.zeros(n, vals.dtype)
    info = np.zeros(16, np.int64)
    err = lib.c7j_run(ctypes.c_void_p(handle), _ptr(start, ctypes.c_int64), _ptr(np.ascontiguousarray(key), ctypes.c_uint64),
                      vals.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(p or 0), out.ctypes.data_as(ctypes.c_void_p), _ptr(info, ctypes.c_int64),
                      ctypes.c_int32(threads or threads_default()), ctypes.c_double(0.0))
    if err:
        raise RuntimeError({1: 'the contraction program ran out of memory', 7: 'the contraction program met a tensor too large to list',
                            8: 'the contraction program met a tensor of more than 2^31 entries'}.get(err, f'the contraction program stopped with error {err}'))
    if stats is not None:
        stats.update(matches=int(info[0]), entries=int(info[1]), largest=int(info[2]), most_alive=int(info[3]), read=int(info[4]), tried=int(info[5]),
                     looked_up=int(info[6]), listed=int(info[7]), lists=int(info[8]), arithmetic=kind)
    root = np.asarray(program.root)
    sign = np.asarray(program.sign)
    values = out[root]
    if p:
        return np.where(sign < 0, (p - values) % p, values)
    values = (values * sign).astype(np.complex128)
    if kind == 'real':                                                                   # the epsilon was stored as 1: an odd term came out divided by i
        values[np.asarray(program.odd, bool)] *= 1j
    return values


def table_values(program, values, p=None):
    """Sum of coefficient times value over the terms of every table: {table: value}; modulo p or complex.
    Odd tables are returned without the factor -i of their epsilon."""
    table = np.asarray(program.table)
    if p:
        coef = np.array([c.numerator % p * pow(c.denominator, -1, p) % p for c in program.coefficient], dtype=np.int64)
        prod = coef * values % p
        total = np.zeros(len(program.tables), np.int64)
        np.add.at(total, table, prod)
        return dict(zip(program.tables, (int(v) for v in total % p)))
    coef = np.array([c.numerator / c.denominator for c in program.coefficient])
    total = np.zeros(len(program.tables), np.complex128)
    np.add.at(total, table, coef * values)
    return dict(zip(program.tables, total))
