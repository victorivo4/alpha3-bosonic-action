"""Write checking-kit/data/<SECTOR>.npz from the stored exact rows of one eight-field IIB sector.

    python3 make_kit.py SECTOR_TARBALL SECTOR FEEDER_COEF_DIR OUT.npz

This script documents how the kit was made; it cannot be rerun from this repository, because its input, the
computation's record of exact rows, is not part of it. SECTOR_TARBALL: the sector's tarball of exact rows in that
record. FEEDER_COEF_DIR holds <S>.coefficients.txt for every seven-field feeder S of the sector (the seven-field
coefficients of action/iib).

The stored rows are exact over Q. For row i (one set of momenta and polarisations; seed s_i):
    num_i . x  =  L_i * ( b0_i - sum_S sum_k r_{S,k} V_{i,S,k} )
num_i: integer numerators of the sector's basis columns evaluated on the states (one per column), L_i their common
denominator, b0_i the amplitude target before the seven-field feeders, V_{i,S,k} the feeder terms (column k of the
seven-field sector S) and r_{S,k} the seven-field coefficients. This is the system the production solve used.
The exact rows (and V) take several hundred MB for 2798 columns, so the kit keeps, modulo the prime P below:
    M[i, k] = num_i[k] mod P,   rhs[i] = L_i * (b0_i - sum_S f_{i,S}) mod P,   f_{i,S} = sum_k r_{S,k} V_{i,S,k} mod P
and the sha256 of every member of the record read, so each number can be traced back to the record.
"""
import hashlib
import io
import json
import sys
import tarfile
from fractions import Fraction

import numpy as np

P = 2147483629


def fmod(q, p=P):
    q = Fraction(q)
    return q.numerator % p * pow(q.denominator % p, -1, p) % p


def coefs(path):
    return [Fraction(l.strip()) for l in open(path) if l.strip() and not l.startswith('#')]


def main():
    tb, sector, cdir, out = sys.argv[1:5]
    rows, V, members = {}, {}, []
    with tarfile.open(tb, 'r:gz') as tf:
        for mem in tf:
            nm = mem.name
            if f'{sector}/runs/B/out/' not in nm or '_p0.' not in nm:
                continue
            raw = tf.extractfile(mem).read()
            members.append((nm, hashlib.sha256(raw).hexdigest()))
            if nm.endswith('.V.json'):
                q = json.loads(raw)
                for sd, v in zip(q['seeds'], q['V']):
                    V[int(sd)] = v
            elif nm.endswith('.json'):
                q = json.loads(raw)
                for r, bb, sd in zip(q['M'], q['b'], q['seeds']):
                    rows[int(sd)] = (r['num'], int(r['den']), bb)
            elif nm.endswith('.npz'):
                q = np.load(io.BytesIO(raw), allow_pickle=False)
                for i, sd in enumerate(q['seeds']):
                    rows[int(sd)] = (list(q['N'][i]), int(str(q['den'][i])), str(q['b'][i]))
    seeds = sorted(rows)
    assert all(sd in V for sd in seeds), 'a row without its V record'
    feeders = sorted({S for v in V.values() for S in v})
    cp = {S: [fmod(c) for c in coefs(f'{cdir}/{S}.coefficients.txt')] for S in feeders}
    M = np.array([[int(t) % P for t in rows[sd][0]] for sd in seeds], dtype=np.uint32)
    f = np.zeros((len(seeds), len(feeders)), dtype=np.int64)
    rhs = np.zeros(len(seeds), dtype=np.int64)
    for i, sd in enumerate(seeds):
        for j, S in enumerate(feeders):
            assert len(V[sd][S]) == len(cp[S]), (S, len(V[sd][S]), len(cp[S]))
            f[i, j] = sum(a * fmod(c) for a, c in zip(cp[S], V[sd][S]) if c != '0') % P
        rhs[i] = rows[sd][1] % P * ((fmod(rows[sd][2]) - int(f[i].sum())) % P) % P
    members.sort()
    np.savez_compressed(out, M=M, rhs=rhs.astype(np.uint32), feeder_terms=f.astype(np.uint32), seeds=np.array(seeds, dtype=np.int64),
                        prime=np.array([P], dtype=np.int64), feeders=np.array(feeders), sector=np.array([sector]),
                        members=np.array([m for m, _ in members]), members_sha256=np.array([h for _, h in members]))
    print(f'{sector}: {len(seeds)} rows ({sum(sd >= 900000000 for sd in seeds)} hold-out), {M.shape[1]} columns, feeders {feeders}, '
          f'{len(members)} archive members read; written {out}')


if __name__ == '__main__':
    main()
