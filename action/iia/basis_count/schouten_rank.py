"""Exact dimension of the single-epsilon image and Schouten kernel before dynamical identities."""
import argparse
from collections import Counter
from functools import lru_cache
import json
from math import comb
from pathlib import Path

from gram_rank import COSTING, character, keyspace


@lru_cache(None)
def single_epsilon_character(cycles, d=10):
    """Character on the allowed diagrams: partitions 2*lambda+(1^d)."""
    m = sum(cycles)
    if m < d or (m - d) % 2:
        return 0
    value = 0
    for half in keyspace.partitions((m - d) // 2):
        if len(half) > d:
            continue
        shape = tuple(1 + 2*x for x in half) + (1,) * (d - len(half))
        # Use conjugation to shorten the beta set when shape is tall.
        if d > shape[0]:
            mu = tuple(sum(v >= j for v in shape) for j in range(1, shape[0] + 1))
            sign = (-1) ** (m - len(cycles))
        else:
            mu, sign = shape, 1
        beta = tuple(sorted(x + len(mu) - 1 - i for i, x in enumerate(mu)))
        value += sign * character(beta, cycles)
    return value


@lru_cache(None)
def formal_character(cycles, dimension):
    """Trace on diagrams: choose permutation-stable volume slots, then pair the rest."""
    counts = tuple(sorted(Counter(cycles).items()))

    def choose(i, left, rest):
        if i == len(counts):
            return keyspace.fixed_matchings(rest) if left == 0 else 0
        length, number = counts[i]
        total = 0
        for take in range(min(number, left // length) + 1):
            sign = (-1) ** ((length - 1)*take)
            total += (sign * comb(number, take)
                      * choose(i + 1, left - length*take, rest + (length,)*(number-take)))
        return total

    return choose(0, dimension, ())


@lru_cache(None)
def dimensions(shape, dimension=10):
    """Return exact (formal, realized) dimensions in the field-symmetry projection."""
    polynomial, order = {(): 1}, 1
    for (kind, nd), n in Counter(shape).items():
        one, h = keyspace.letter_group(kind, nd)
        factor, size = keyspace.wreath(one, h, n)
        polynomial = keyspace.pmul(polynomial, factor)
        order *= size
    values = []
    for trace in (formal_character, single_epsilon_character):
        num = sum(c * trace(cycles, dimension) for cycles, c in polynomial.items())
        q, rem = divmod(num, order)
        if rem or q < 0:
            raise ArithmeticError((shape, num, order))
        values.append(q)
    if values[1] > values[0]:
        raise ArithmeticError((shape, values))
    return tuple(values)


def image_dimension(shape, dimension=10):
    return dimensions(tuple(shape), dimension)[1]


def schouten_rank(shape, dimension=10):
    formal, image = dimensions(tuple(shape), dimension)
    return formal - image


def run():
    result = []
    for sector in json.loads((COSTING / "keyspaces.json").read_text()):
        if not sector["eps"]:
            continue
        counts = keyspace.parse(sector["sector"])
        nd = 8 - sum(keyspace.WEIGHT[k]*n for k, n in counts.items()) + counts["P"]
        splits = []
        for s in keyspace.derivative_splits(counts, nd):
            shape = tuple(sorted(s.elements()))
            formal, image = dimensions(shape)
            splits.append(dict(shape=shape, formal_columns=formal, dimension_ten_columns=image,
                               schouten_rank=formal-image))
        raw = sum(s["formal_columns"] for s in splits)
        image = sum(s["dimension_ten_columns"] for s in splits)
        if raw != sector["keyspace"]:
            raise ArithmeticError((sector["sector"], raw, sector["keyspace"]))
        result.append(dict(sector=sector["sector"], formal_columns=raw, schouten_rank=raw-image,
                           dimension_ten_columns=image, splits=splits))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    raw = json.dumps(run(), separators=(",", ":")) + "\n"
    if args.output:
        args.output.write_text(raw)
    else:
        print(raw, end="")
