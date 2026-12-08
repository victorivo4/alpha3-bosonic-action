"""The IIB action as this repository stores it (action/iib/), in the form iibj.action.evaluate takes.

    srcs = repo_action.sources()       # [(source name, label, terms)], terms = [((re, im), factors, eps)]
    macros = repo_action.w5_macros()   # the W(C,T) macros of degree 4 (the F5^8 part of W(C,T) uses the AAAA rows)

action/iib/sectors/<n>-fields/<sector>.tsv.gz hold every term once, with the name of the source it came from and
its place k in that source; sources.json gives the order of the sources and their term counts. The list rebuilt
here is the list iibj.action.sources() gave in the build tree, term
for term and in the same order (compared when the files were written; see action/iib/README.md). Coefficients are exact: pairs of
Fractions (re, im), accepted by iibj.prec.coefficient in doubles and in extended precision.

The folder is found from this file (../../action/iib) or from the environment variable IIBJ_ACTION_DIR.
"""
import gzip
import json
import os
from fractions import Fraction
from pathlib import Path


def folder():
    env = os.environ.get('IIBJ_ACTION_DIR')
    return Path(env) if env else Path(__file__).resolve().parents[2] / 'action' / 'iib'


def parse_monomial(text):
    """'P[1](1) Gb[2](2,3,4)' -> (('P', (1,), (1,)), ('Gb', (2,), (2, 3, 4)))"""
    out = []
    for tok in text.split():
        name, rest = tok.split('[', 1)
        ders, rest = rest.split('](', 1)
        idx = rest[:-1]
        out.append((name, tuple(int(x) for x in ders.split(',') if x), tuple(int(x) for x in idx.split(',') if x)))
    return tuple(out)


def read_sector(path):
    """rows (source, k, (re, im), factors, eps) of one sector file"""
    rows = []
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('#') or line.startswith('source\t'):
                continue
            src, k, re, im, mono, eps = line.rstrip('\n').split('\t')
            rows.append((src, int(k), (Fraction(re), Fraction(im)), parse_monomial(mono),
                         None if eps == '-' else tuple(int(x) for x in eps.split(','))))
    return rows


_SRCS = None


def sources():
    global _SRCS
    if _SRCS is None:
        base = folder()
        index = json.loads((base / 'sources.json').read_text())
        terms = {e['source']: [None] * e['terms'] for e in index}
        for path in sorted((base / 'sectors').glob('*-fields/*.tsv.gz')):
            for src, k, c, fs, eps in read_sector(path):
                if terms[src][k] is not None:
                    raise ValueError(f'{path.name}: term {k} of {src} appears twice')
                terms[src][k] = (c, fs, eps)
        for e in index:
            if any(t is None for t in terms[e['source']]):
                raise ValueError(f"{e['source']}: terms missing from action/iib/sectors")
        _SRCS = [(e['source'], e.get('origin', ''), terms[e['source']]) for e in index]
    return list(_SRCS)


def w5_macros():
    return [(d, w, [(k, I) for k, I in m]) for d, w, m in json.loads((folder() / 'F5x8_WCT_macros_degree4.json').read_text())]
