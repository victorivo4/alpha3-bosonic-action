#!/usr/bin/env python3
"""Assemble the records of the IIA action vs IIA string-amplitude comparisons (6, 7 and 8 points) into one table.

Inputs: the per-task records of the comparison runs (one JSON object per line or per file):
  * full records: one (states, seed) with the exact action value (even and odd parts: rationals reconstructed from
    10 primes) and the string amplitude in the two worldsheet orientations (A, A2; complex, double precision);
  * prime-split parts (key 'part'): the same, for a subset of the primes; merged here over primes;
  * field shards and string blocks (keys 'mode' = 'field' / 'string'): the action value split into contiguous blocks
    of terms (residues add mod p) and the string amplitude split into blocks of its KLT double sum (values add).
    Different splittings of the same quantity are combined by tiling: any set of disjoint pieces that covers the
    whole range gives the total; pieces computed more than once must agree (checked).
Output: TSV with one line per (states, seed): n, states, seed, source run(s), action_even, action_odd, string (A, A2).
Printed: the (states, seed) whose records are incomplete or whose action value could not be reconstructed.
usage: R4KIT=<kit>/code5 consolidate.py OUT.tsv RECORD_DIR...   (records are searched recursively; recon.py of the kit)
"""
import sys, os, json, glob, collections, math
from fractions import Fraction as F
sys.path.insert(0, os.environ['R4KIT'])
from recon import reconstruct

def scale(n):
    return F(16) * F(-1, 6) * 4 ** (n - 4)

def records(d):
    for f in glob.glob(os.path.join(d, '**', '*.json'), recursive=True):
        txt = open(f).read().strip()
        try:
            r = json.loads(txt)
            if isinstance(r, dict):
                yield f, r
            continue
        except Exception:
            pass
        for line in txt.split('\n'):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if isinstance(r, dict):
                    yield f, r

def cover_1d(pieces):
    """pieces: dict (a, b) -> value (a, b Fractions in [0,1]). Return a list of keys tiling [0,1), or None."""
    by_start = collections.defaultdict(list)
    for a, b in pieces:
        by_start[a].append(b)
    best = {F(0): []}
    frontier = [F(0)]
    while frontier:
        a = min(frontier); frontier.remove(a)
        for b in sorted(by_start.get(a, []), reverse=True):
            if b not in best:
                best[b] = best[a] + [(a, b)]
                frontier.append(b)
    return best.get(F(1))

def cover_2d(blocks, rect=(F(0), F(1), F(0), F(1))):
    """blocks: dict rect -> value. Tile rect with available blocks (coarsest first, else split by finer ones)."""
    if rect in blocks:
        return [rect]
    r0, r1, c0, c1 = rect
    finer = sorted({(r[1] - r[0]) for r in blocks if r[0] >= r0 and r[1] <= r1 and r[2] >= c0 and r[3] <= c1
                    and (r[1] - r[0]) < (r1 - r0)}, reverse=True)
    for h in finer:
        k = (r1 - r0) / h
        if k.denominator != 1:
            continue
        k = int(k); out = []
        for i in range(k):
            for j in range(k):
                sub = (r0 + i * h, r0 + (i + 1) * h, c0 + j * (c1 - c0) / k, c0 + (j + 1) * (c1 - c0) / k)
                t = cover_2d(blocks, sub)
                if t is None:
                    break
                out += t
            else:
                continue
            break
        else:
            return out
    return None

def main():
    out_path, dirs = sys.argv[1], sys.argv[2:]
    full = {}                                   # (kinds, seed) -> list of (source, record)
    parts = collections.defaultdict(list)       # (kinds, seed, npr) -> part records
    field = collections.defaultdict(list)       # (kinds, seed, npr) -> field shard records
    strings = collections.defaultdict(list)     # (kinds, seed) -> string block records
    for d in dirs:
        run = os.path.basename(os.path.normpath(d))
        for f, r in records(d):
            if 'kinds' not in r:
                continue
            k = (tuple(r['kinds']), r['seed'])
            r['_run'] = run
            if r.get('mode') == 'field':
                field[k + (r['npr'],)].append(r)
            elif r.get('mode') == 'string':
                strings[k].append(r)
            elif 'part' in r:
                parts[k + (r['part'][2],)].append((run, r))
            elif 'even' in r:
                full.setdefault(k, []).append((run, r))
    rows, notes = [], []
    # merge prime-split parts (6 points)
    for key, rs in parts.items():
        ev, od, st, run = {}, {}, None, rs[0][0]
        for run_, r in rs:
            for p, e, o in zip(r['primes'], r['even_res'], r['odd_res']):
                if p in ev and (ev[p], od[p]) != (e, o):
                    notes.append(f'CONFLICT parts {key} prime {p}')
                ev[p], od[p] = e, o
            if r['part'][0] == 0 and r.get('string'):
                st = r['string']
        pa = rs[0][1]['primes_all']
        if any(p not in ev for p in pa) or st is None:
            notes.append(f'INCOMPLETE parts {key}: primes {sum(p in ev for p in pa)}/{len(pa)}, string {st is not None}')
            continue
        fe, oke = reconstruct([ev[p] for p in pa], pa, spare=2); fo, oko = reconstruct([od[p] for p in pa], pa, spare=2)
        full.setdefault(key[:2], []).append((run, dict(kinds=list(key[0]), seed=key[1], even=None if fe is None else str(fe),
                                                       odd=None if fo is None else str(fo), ok=[oke, oko], string=st)))
    # merge field shards (7, 8 points): per prime, tile the term range
    fieldval = {}
    for key, rs in field.items():
        pa = rs[0]['primes_all']
        ev, od = {}, {}
        for p in pa:
            pieces = {}
            for r in rs:
                if p not in r['primes']:
                    continue
                i = r['primes'].index(p); si, sk = r['shard']
                iv = (F(si, sk), F(si + 1, sk))
                val = (r['even_res'][i], r['odd_res'][i])
                if iv in pieces and pieces[iv] != val:
                    notes.append(f'CONFLICT field {key} prime {p} shard {si}/{sk}')
                pieces[iv] = val
            t = cover_1d(pieces)
            if t:
                ev[p] = sum(pieces[iv][0] for iv in t) % p; od[p] = sum(pieces[iv][1] for iv in t) % p
        got = [p for p in pa if p in ev]
        if len(got) < 4:
            notes.append(f'INCOMPLETE field {key}: complete primes {len(got)}/{len(pa)}')
            continue
        fe, oke = reconstruct([ev[p] for p in got], got, spare=2); fo, oko = reconstruct([od[p] for p in got], got, spare=2)
        prev = fieldval.get(key[:2])
        if prev is None or len(got) > prev[3]:
            fieldval[key[:2]] = (fe, fo, (oke, oko), len(got), {r['_run'] for r in rs})
    for key, (fe, fo, ok, npr, fruns) in fieldval.items():
        bl, brun = {}, {}
        for r in strings.get(key, []):
            bi, bj, nb = r.get('block', [0, 0, 1])
            rect = (F(bi, nb), F(bi + 1, nb), F(bj, nb), F(bj + 1, nb))
            val = (complex(*r['string']['A']), complex(*r['string']['A2']))
            if rect in bl:
                d = max(abs(val[c] - bl[rect][c]) / max(abs(bl[rect][c]), 1e-300) for c in (0, 1))
                if d > 1e-6:
                    notes.append(f'STRING DUPLICATE DIFFERS {key} block {bi}:{bj}:{nb} rel {d:.1e}')
                continue
            bl[rect] = val
            brun[rect] = r['_run']
        t = cover_2d(bl) if bl else None
        if t is None:
            notes.append(f'INCOMPLETE string {key}: {len(bl)} blocks, no tiling')
            continue
        A = sum(bl[r][0] for r in t); A2 = sum(bl[r][1] for r in t)
        runs = '+'.join(sorted(fruns | {brun[r] for r in t}))
        full.setdefault(key, []).append((runs, dict(kinds=list(key[0]), seed=key[1], even=None if fe is None else str(fe),
                                                          odd=None if fo is None else str(fo), ok=list(ok), primes_used=npr,
                                                          string={'A': [A.real, A.imag], 'A2': [A2.real, A2.imag]})))
    for key, lst in sorted(full.items()):
        for run, r in lst:
            rows.append((run, r))
    with open(out_path, 'w') as fo:
        fo.write('# n\tstates\tseed\trun\taction_even\taction_odd\tstring_A_re\tstring_A_im\tstring_A2_re\tstring_A2_im\n')
        for run, r in rows:
            if r.get('even') is None or r.get('odd') is None:
                notes.append(f'RECON FAILED {r["kinds"]} {r["seed"]} {run} primes_used {r.get("primes_used")}')
                continue
            s = r['string']
            fo.write('\t'.join(map(str, [len(r['kinds']), ','.join(r['kinds']), r['seed'], run, r['even'], r['odd'],
                                         repr(s['A'][0]), repr(s['A'][1]), repr(s['A2'][0]), repr(s['A2'][1])])) + '\n')
    for n_ in notes:
        print(n_)
    print('rows', len(rows))

if __name__ == '__main__':
    main()
