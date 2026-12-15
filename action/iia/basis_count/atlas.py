"""Select J8 sectors from the P17 census and C7 costing tables.

The census enumerates syntactic field contents; the costing atlas is its
nonzero-character subset with exact raw key counts. A character target is
never used to remove columns or to stop an identity calculation.
"""
import argparse
import csv
import hashlib
import gzip
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
COSTING = HERE / "keyspaces.json"
CENSUS = HERE / "sectors.csv"
FIELDS = ("R", "H", "F2", "F4", "P")
BODY = {"R": 4, "H": 3, "F2": 2, "F4": 4, "P": 0}


def sector_key(counts):
    return "_".join(t if counts[t] == 1 else f"{t}x{counts[t]}"
                    for t in FIELDS if counts[t])


def parse_sector(key):
    counts = Counter()
    for token in key.split("_"):
        m = re.fullmatch(r"(R|H|F2|F4|P)(?:x([2-9][0-9]*))?", token)
        if not m:
            raise ValueError(f"invalid sector token {token!r}")
        counts[m[1]] += int(m[2] or 1)
    if sector_key(counts) != key:
        raise ValueError(f"noncanonical sector {key!r}; use {sector_key(counts)}")
    return counts


def census_key(name):
    counts = Counter()
    for token in name.split():
        field, _, n = token.partition("^")
        counts["P" if field == "dphi" else field] += int(n or 1)
    if counts.keys() - set(FIELDS):
        raise ValueError(f"unknown field in {name}")
    return sector_key(counts)


def inventory(scope="costed", parity="j8"):
    raw = json.loads(COSTING.read_text())
    costed = {(x["sector"], x["eps"]): x for x in raw}
    seen = set()
    with CENSUS.open() as file:
        for row in csv.DictReader(file):
            key = census_key(row["sector"])
            counts = parse_sector(key)
            n = int(row["n_fields"])
            extra = int(row["extra_derivatives"])
            assert n == sum(counts.values()) and n + extra + counts["R"] == 8
            slots = sum(BODY[t] * counts[t] for t in FIELDS) + extra + counts["P"]
            # A scalar requires an even number of slots in either orientation.
            j8_eps = bool((counts["H"] + counts["F2"]) % 2)
            orientations = [False, True] if parity == "both" else [
                j8_eps if parity == "j8" else parity == "epsilon"]
            for eps in orientations:
                c = costed.get((key, eps))
                if scope == "costed" and (key, j8_eps) not in costed:
                    continue
                item = dict(sector=key, n=n, eps=eps, extra_derivatives=extra,
                            slots=slots, pairable=(slots % 2 == 0 and (not eps or slots >= 10)),
                            needs_metric_gram=(not eps and slots % 2 == 0 and slots > 20),
                            raw_keys=c["keyspace"] if c else None,
                            character_target=c["basis"] if c else None)
                if c:
                    assert c["pairs"] * 2 == slots + 10 * eps
                    seen.add((key, eps))
                yield item
    if parity in {"both", "j8"} and seen != set(costed):
        raise ValueError("census and costing inputs disagree on sector names/orientations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=["costed", "census"], default="costed")
    parser.add_argument("--parity", choices=["j8", "both", "metric", "epsilon"], default="j8")
    parser.add_argument("--wave", type=int, choices=range(1, 9), action="append")
    parser.add_argument("--gram", action="store_true", help="metric sectors with >10 index pairs")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--columns", type=Path, metavar="DIR",
                        help="write formal ordered columns under DIR, grouped by sector and parity")
    parser.add_argument("--verify", type=Path, metavar="DIR",
                        help="compare existing banks with their signed-orbit receipts")
    args = parser.parse_args()
    if args.verify and (args.columns or args.summary):
        parser.error("--verify takes existing column files")
    if args.verify:
        receipt = json.loads((HERE / "atlas_certificate.json").read_text())
        bank_rows = receipt["banks"]
        if args.parity != "j8":
            with gzip.open(HERE / "atlas_opposite_certificate.json.gz", "rt") as f:
                bank_rows += json.load(f)["banks"]
        expected = {(s["sector"], s["eps"]): s for s in bank_rows}
    selected = [s for s in inventory(args.scope, args.parity)
                if (not args.wave or s["n"] in args.wave)
                and (not args.gram or s["needs_metric_gram"])]
    if args.summary:
        for n in sorted({s["n"] for s in selected}):
            wave = [s for s in selected if s["n"] == n]
            print(json.dumps({"wave": n, "tasks": len(wave),
                              "pairable": sum(s["pairable"] for s in wave),
                              "metric_gram": sum(s["needs_metric_gram"] for s in wave),
                              "with_formal_count": sum(s["raw_keys"] is not None for s in wave)}))
        return
    for s in selected:
        orientation = "epsilon" if s["eps"] else "metric"
        if args.verify:
            path = args.verify / f"{s['sector']}.{orientation}.jsonl.gz"
            receipt = expected[s["sector"],s["eps"]]
            if hashlib.sha256(path.read_bytes()).hexdigest() != receipt["sha256"]:
                # A different zlib release can encode the same JSONL with a
                # different valid DEFLATE stream. Verify its literal payload.
                digest = hashlib.sha256()
                with gzip.open(path,"rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        digest.update(chunk)
                if digest.hexdigest() != receipt.get("lines_sha256"):
                    raise ValueError(f"column file digest mismatch: {path}")
        if args.columns:
            from atlas_columns import save_columns
            path = args.columns / f"{s['sector']}.{orientation}.jsonl.gz"
            expected = s["raw_keys"]
            if expected is None and s["pairable"]:
                from gram_rank import keyspace
                expected = keyspace.keyspace(s["sector"], s["eps"])
            count = save_columns(s["sector"], s["eps"], path, expected or 0)
            s.update(columns=str(path), generated=count)
        print(json.dumps(s, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
