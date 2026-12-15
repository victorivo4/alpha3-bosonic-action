"""Exact pure Gram rank for a derivative split in the ordered metric column space."""
import argparse
from collections import Counter
from functools import lru_cache
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COSTING = HERE
spec = importlib.util.spec_from_file_location("c7_keyspace", COSTING / "keyspace.py")
keyspace = importlib.util.module_from_spec(spec)
spec.loader.exec_module(keyspace)


@lru_cache(maxsize=500000)
def character(beta, cycles):
    """Murnaghan–Nakayama in beta numbers, visiting the longest cycle first."""
    if not cycles:
        return 1
    k = cycles[-1]
    value = 0
    for i, b in enumerate(beta):
        target = b-k
        if target < 0 or target in beta:
            continue
        leg = sum(target < c < b for c in beta)
        moved = tuple(sorted(beta[:i] + beta[i+1:] + (target,)))
        value += (-1)**leg * character(moved, cycles[:-1])
    return value


@lru_cache(None)
def lost_character(pairs, cycles, dimension):
    """Character of the kernel of metric diagrams in the unsymmetrized space."""
    total = 0
    for half in keyspace.partitions(pairs):
        if len(half) <= dimension:
            continue
        # lambda = twice each row of half. For these tall partitions transpose
        # lambda to save work, restoring the sign character below.
        transposed = tuple(sum(2*x > j for x in half) for j in range(2*half[0]))
        height = len(transposed)
        beta = tuple(sorted(x + height - i - 1 for i, x in enumerate(transposed)))
        total += character(beta, cycles)
    return (-1)**(2*pairs-len(cycles)) * total


@lru_cache(None)
def gram_rank(shape, dimension=10):
    """Return the exact rank over Q, before the Riemann cyclic identity or EOM."""
    counts = Counter(shape)
    slots = sum(n + keyspace.RANK[k] for k, n in shape)
    if slots % 2 or slots <= 2*dimension:
        return 0
    polynomial, order = {(): 1}, 1
    for (k, nd), m in counts.items():
        single, h = keyspace.letter_group(k, nd)
        symmetrized, size = keyspace.wreath(single, h, m)
        polynomial = keyspace.pmul(polynomial, symmetrized)
        order *= size
    numerator = sum(c * lost_character(slots//2, cycles, dimension)
                    for cycles, c in polynomial.items())
    quotient, rem = divmod(numerator, order)
    if rem or quotient < 0:
        raise ArithmeticError(f"non-integral signed group average for {shape}")
    return quotient


def census():
    out = []
    for sector in json.loads((COSTING / "keyspaces.json").read_text()):
        if sector["eps"] or sector["pairs"] <= 10:
            continue
        counts = keyspace.parse(sector["sector"])
        nd = 8 - sum(keyspace.WEIGHT[k]*n for k,n in counts.items()) + counts["P"]
        splits = []
        for species in keyspace.derivative_splits(counts, nd):
            shape = tuple(sorted(species.elements()))
            splits.append(dict(shape=shape, gram_rank=gram_rank(shape)))
        out.append(dict(sector=sector["sector"], pairs=sector["pairs"],
                        formal_columns=sector["keyspace"],
                        gram_rank=sum(s["gram_rank"] for s in splits), splits=splits))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = census()
    raw = json.dumps(data, separators=(",", ":")) + "\n"
    if args.output:
        args.output.write_text(raw)
    else:
        print(raw, end="")
