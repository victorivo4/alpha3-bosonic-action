#!/usr/bin/env python3
"""Five-graviton T-duality rows (sector hhhhh) for the Lovelock coefficient of hhhh (8 Dec 2026).

hhhhh has no wave-5 unknowns.  For each seed s and prime p (the four primes of the 4-6 field ladder) this computes,
with the ladder's own row code (numeric-iib-lower/lower/code-0b6719ec/lowerrun.py, row_modp, md5 15fa49b8; package
5fc6b38f; scheme-U lower objects lam 'U'):
  c16   = 16 C10_5(s)                      (IIA side of the T-dual states)
  low   = L_<5(s)                          (ALL lower objects of wave < 5 on the 5 legs: the 5-point part of
                                            every 4-field term, hhhh's K(R^4) included)
  b'    = c16 - low                        (must be 0 on every row: no 5-field unknowns)
  M5_j  = column j of hhhh (its 33 written words, nonlinear Riemann R of the IIB solution) on the 5 legs
  lowh  = the K(R^4) object alone on the 5 legs (check: = M5 . r_R4)
Then, per prime, with the stored 4-point hhhh rows (lower/out/hhhh/rows): rank M4, rank [M4; M5], and the 5-point
values of the directions that the 4-point rows do not see (null space of M4).  usage: lovelock5.py OUTDIR SEEDS NPROC"""
import importlib.util, json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
LOW = Path(os.environ['NUMIIB_LOWER'])   # the 4-6 field ladder root (lower/)
spec = importlib.util.spec_from_file_location('lowerrun', LOW / 'code-0b6719ec' / 'lowerrun.py')
lr = importlib.util.module_from_spec(spec); spec.loader.exec_module(lr)
import flint
from gates import gate, lower
from core import pipeline
from core.iia import C10Provider
from data import contact
TEXTS = LOW / 'texts'
DUMMY = Path(__file__).resolve().parent / 'texts' / 'w5' / 'hhhhh_terms.txt'
P = lr.PRIMES
idx, terms, r4r = lr.columns(TEXTS, 'hhhh')
_KR4 = None

def kr4_terms():
    global _KR4
    if _KR4 is None:
        objs = [o for o in lower.objects('U', 4) if o['wave'] == 4 and ('h', 'h', 'h', 'h') in o['sectors']]
        _KR4 = ([o['name'] for o in objs], [t for o in objs for t in o['terms']])
    return _KR4

def row(args):
    seed, p = args
    t0 = time.process_time()
    try:
        M, b, low, _ = lr.row_modp(seed, p, 'hhhhh', idx, terms, DUMMY)
        legs = contact.legs(seed, str(DUMMY), lr.DIMS[seed % len(lr.DIMS)])
        sol, fa, fb = pipeline.from_iib_states(legs, p, smax=max(1, len(legs) - 3))
        evb = gate.make_ev(gate.GProvider(fb), 'R4')
        sup = pipeline.support_masks(fb, 'B'); sup['C'] = sup['R']
        names, kt = kr4_terms()
        ft = pipeline.feasible_filter(fb, kt, 'B', support=sup)
        lowh = sum(evb.values(ft)) % p if ft else 0
        return seed, p, dict(M=M, b=b, low=low, lowh=int(lowh), c16=(b + low) % p, sec=time.process_time() - t0), None
    except Exception as e:
        return seed, p, None, repr(e)

def rank(A, p):
    A = np.asarray(A, dtype=np.int64) % p
    return 0 if A.size == 0 else flint.nmod_mat(A.shape[0], A.shape[1], [int(v) for v in A.ravel()], p).rank()

def nullspace(A, p):
    A = np.asarray(A, dtype=np.int64) % p
    X, nul = flint.nmod_mat(A.shape[0], A.shape[1], [int(v) for v in A.ravel()], p).nullspace()
    return np.array([[int(X[i, j]) for j in range(nul)] for i in range(A.shape[1])], dtype=object)

def main():
    out, seeds, nproc = Path(sys.argv[1]), [int(s) for s in sys.argv[2].split(',')], int(sys.argv[3])
    (out / 'hhhhh' / 'rows').mkdir(parents=True, exist_ok=True)
    with Pool(nproc) as pool:
        res = pool.map(row, [(s, p) for s in seeds for p in P], chunksize=1)
    R = {(s, p): r for s, p, r, e in res if r}
    err = {f'{s}:{p}': e for s, p, r, e in res if e}
    ok = [s for s in seeds if all((s, p) in R for p in P)]
    z = dict(primes=np.array(P), ncols=np.array(len(terms)), seeds=np.array(ok), tried=np.array(len(seeds)),
             failed=np.array(len(seeds) - len(ok)))
    for p in P:
        z[f'M_{p}'] = np.array([R[s, p]['M'] for s in ok], dtype=np.uint32).reshape(len(ok), len(terms))
        for k in ('b', 'low', 'lowh', 'c16'):
            z[f'{k}_{p}'] = np.array([R[s, p][k] for s in ok], dtype=np.int64)
    np.savez(out / 'hhhhh' / 'rows' / f'b{seeds[0]}.npz', **z)
    rep = dict(sector='hhhhh', columns='hhhh (33 written words, lower/texts/w4/hhhh_terms.txt)', seeds=ok, errors=err,
               kr4_objects=kr4_terms()[0], row_cpu_s_median=float(np.median([r['sec'] for r in R.values()])), per_prime={})
    ext = '.n' + 'pz'
    for p in P:
        M4 = np.concatenate([np.load(f)[f'M_{p}'].astype(np.int64) for f in sorted((LOW / 'out' / 'hhhh' / 'rows').glob('b*' + ext))])
        M5 = z[f'M_{p}'].astype(np.int64)
        r4 = np.array([int(x.numerator) * pow(int(x.denominator), -1, p) % p for x in r4r], dtype=np.int64)
        N = nullspace(M4, p)                                       # 33 x nullity: directions the 4-point rows miss
        M5N = np.array([[sum(int(M5[i, k]) * int(N[k, j]) for k in range(len(terms))) % p for j in range(N.shape[1])]
                        for i in range(len(ok))], dtype=np.int64)
        rk_new = rank(M5N, p)
        # the one new direction (if rk_new == 1): v = N w with w = first column of N where M5 N is not all zero
        jn = next((j for j in range(N.shape[1]) if any(M5N[:, j])), None)
        lov = [int(M5N[i, jn]) for i in range(len(ok))] if jn is not None else []
        rep['per_prime'][str(p)] = dict(
            rows4=int(M4.shape[0]), rows5=len(ok), rank_M4=rank(M4, p), rank_M5=rank(M5, p),
            rank_M4_M5=rank(np.concatenate([M4, M5]), p), nullity_M4=int(N.shape[1]), rank_M5_on_null_M4=rk_new,
            residual_nonzero_rows=int(sum(1 for v in z[f'b_{p}'] if v % p)), residual=[int(v) for v in z[f'b_{p}']],
            c16_nonzero_rows=int(sum(1 for v in z[f'c16_{p}'] if v % p)),
            kr4_equals_M5_r4=bool(all((sum(int(M5[i, j]) * int(r4[j]) for j in range(len(terms))) - int(z[f'lowh_{p}'][i])) % p == 0 for i in range(len(ok)))),   # exact ints (numpy int64 overflowed, 8 Dec)
            low_minus_kr4_nonzero_rows=int(sum(1 for i in range(len(ok)) if (z[f'low_{p}'][i] - z[f'lowh_{p}'][i]) % p)),
            lovelock_dir_nonzero_rows=int(sum(1 for v in lov if v)), lovelock_dir_values=lov)
    (out / 'hhhhh' / 'result.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps({p: {k: v for k, v in d.items() if not isinstance(v, list)} for p, d in rep['per_prime'].items()}, indent=1))
    print('errors', err)

if __name__ == '__main__':
    main()
