"""Exact number of nonvanishing canonical monomials (the reducer's "key space") of a P17 sector.

A monomial = product of letters, each with an ordered derivative list, all indices contracted in
pairs (formal dimension; no Schouten identities). Letters: R (Riemann, pair-antisymmetric and pair
exchange), H, F2, F4 (antisymmetric blocks), P (= derivatives of phi only, at least one), and an
optional single epsilon (10 antisymmetric slots). Ordered derivative slots carry no symmetry.
Contractions inside one antisymmetric block vanish; monomials with an odd automorphism vanish.

Method: sign-weighted Burnside count. For G = product over letter species of (slot group of one
letter) wr S_n,  #nonvanishing orbits = (1/|G|) sum_g sign(g) * #(perfect matchings fixed by g).
The sign is the tensor sign of g (product of the internal slot-permutation signs); a matching with a
self-contraction in an antisymmetric block has an odd stabilizer element and cancels automatically.

usage: python keyspace.py SECTOR [--eps]    e.g. Hx3_F2_F4x3  or  R_Hx2_F4x4  (CONVENTIONS keys)
"""
from collections import Counter, defaultdict
from fractions import Fraction
from functools import lru_cache
from itertools import permutations, product
from math import comb, factorial
import sys

RANK = {'R': 4, 'H': 3, 'F2': 2, 'F4': 4, 'P': 0}
WEIGHT = {'R': 2, 'H': 1, 'F2': 1, 'F4': 1, 'P': 1}


def partitions(n, m=None):
    m = n if m is None else m
    if n == 0:
        yield ()
        return
    for k in range(min(n, m), 0, -1):
        for rest in partitions(n - k, k):
            yield (k,) + rest


def z(lam):
    c = Counter(lam)
    out = 1
    for k, m in c.items():
        out *= k ** m * factorial(m)
    return out


def tmul(a, b):  # cycle types as sorted tuples of cycle lengths
    return tuple(sorted(a + b))


def pmul(p, q):
    out = defaultdict(int)
    for a, x in p.items():
        for b, y in q.items():
            out[tmul(a, b)] += x * y
    return {k: v for k, v in out.items() if v}


@lru_cache(None)
def signed_sym(k):  # sum_{h in S_k} sgn(h) x^{type(h)}
    out = {}
    for lam in partitions(k):
        sgn = (-1) ** (k - len(lam))
        out[tuple(sorted(lam))] = sgn * factorial(k) // z(lam)
    return out


@lru_cache(None)
def riemann():  # slots a b c d: (ab) odd, (cd) odd, (ac)(bd) even
    gens = [((1, 0, 2, 3), -1), ((0, 1, 3, 2), -1), ((2, 3, 0, 1), 1)]
    elems = {(0, 1, 2, 3): 1}
    frontier = list(elems.items())
    while frontier:
        new = []
        for p, s in frontier:
            for g, t in gens:
                q = tuple(p[g[i]] for i in range(4))
                if q not in elems:
                    elems[q] = s * t
                    new.append((q, s * t))
        frontier = new
    out = defaultdict(int)
    for p, s in elems.items():
        seen, lens = set(), []
        for i in range(4):
            if i in seen:
                continue
            j, n = i, 0
            while j not in seen:
                seen.add(j); j = p[j]; n += 1
            lens.append(n)
        out[tuple(sorted(lens))] += s
    assert len(elems) == 8
    return dict(out), 8


def letter_group(letter, nder):
    """Signed cycle sum and order of the slot group of one letter with nder ordered derivatives."""
    if letter == 'R':
        body, order = riemann()
    elif letter == 'P':
        body, order = {(): 1}, 1
    elif letter == 'eps':
        body, order = signed_sym(10), factorial(10)
    else:
        k = RANK[letter]
        body, order = signed_sym(k), factorial(k)
    der = {(1,) * nder: 1} if nder else {(): 1}
    return pmul(der, body), order


def wreath(inner, order, n):
    """sum over H wr S_n of sign * x^type, and |H wr S_n|."""
    scaled = {}
    for m in range(1, n + 1):
        d = defaultdict(int)
        for t, c in inner.items():
            d[tuple(sorted(l * m for l in t))] += c * order ** (m - 1)
        scaled[m] = dict(d)
    total = defaultdict(int)
    for mu in partitions(n):
        poly = {(): factorial(n) // z(mu)}
        for m in mu:
            poly = pmul(poly, scaled[m])
        for t, c in poly.items():
            total[t] += c
    return {k: v for k, v in total.items() if v}, order ** n * factorial(n)


def double_fact(n):
    out = 1
    while n > 1:
        out *= n; n -= 2
    return out


def fixed_matchings(t):
    c = Counter(t)
    out = 1
    for k, m in c.items():
        s = 0
        for j in range(m // 2 + 1):
            rest = m - 2 * j
            if rest and k % 2:
                continue
            s += comb(m, 2 * j) * double_fact(2 * j - 1) * k ** j
        out *= s
    return out


def count_species(species):
    """species: Counter of (letter, nder) -> multiplicity. Returns exact nonvanishing orbit count."""
    poly, order = {(): 1}, 1
    nslots = 0
    for (letter, nder), n in species.items():
        inner, o = letter_group(letter, nder)
        w, wo = wreath(inner, o, n)
        poly = pmul(poly, w)
        order *= wo
        nslots += n * (nder + (10 if letter == 'eps' else RANK[letter]))
    if nslots % 2:
        return 0
    tot = sum(c * fixed_matchings(t) for t, c in poly.items())
    q = Fraction(tot, order)
    assert q.denominator == 1, (species, q)
    return int(q)


def parse(sector):
    letters = Counter()
    for part in sector.split('_'):
        name, _, k = part.partition('x')
        letters[name] += int(k) if k else 1
    return letters


def derivative_splits(letters, extra):
    """All ways to put `extra` ordered derivatives on the letters (identical letters unordered).
    P letters need at least one derivative of their own (P = d phi)."""
    items = sorted(letters.items())

    def multisets(n, k, minimum):  # nondecreasing tuples of length n of derivative counts summing to k
        def rec(n, k, lo):
            if n == 0:
                if k == 0:
                    yield ()
                return
            for a in range(lo, k + 1):
                for rest in rec(n - 1, k - a, a):
                    yield (a,) + rest
        yield from rec(n, k, minimum)

    def rec(i, left):
        if i == len(items):
            if left == 0:
                yield Counter()
            return
        name, n = items[i]
        lo = 1 if name == 'P' else 0
        for k in range(lo * n, left + 1):
            for ms in multisets(n, k, lo):
                for rest in rec(i + 1, left - k):
                    s = Counter(rest)
                    for d in ms:
                        s[(name, d)] += 1
                    yield s
    yield from rec(0, extra)


def keyspace(sector, eps=False, detail=False):
    letters = parse(sector)
    weight = sum(WEIGHT[l] * n for l, n in letters.items())
    extra = 8 - weight  # derivatives beyond the letters' own (P's own derivative counted in weight)
    if extra < 0:
        return 0
    total = 0
    rows = []
    # P letters: weight 1 already = their first derivative; derivative_splits enforces >= 1 on P,
    # so add the P count to the derivatives being distributed.
    nP = letters.get('P', 0)
    for split in derivative_splits(letters, extra + nP):
        sp = Counter(split)
        if eps:
            sp[('eps', 0)] = 1
        c = count_species(sp)
        rows.append((dict(split), c))
        total += c
    return (total, rows) if detail else total


if __name__ == '__main__':
    eps = '--eps' in sys.argv
    for s in [a for a in sys.argv[1:] if not a.startswith('--')]:
        print(s, 'eps' if eps else 'even', keyspace(s, eps))
