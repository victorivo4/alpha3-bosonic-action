"""Value of table monomials on point jets (conventions/CONVENTIONS.md, sections 2.4-2.5): the one definition.

value(m, eps; J) = sum over labels of prod_letters J[letter.k][derivs..., slots...],
                   times eps_{labels} (Euclidean, eps_{0..9} = +1) and EPS_FACTOR = -i if eps.

`evaluate` is exact mod p < 2^31 and meant for sparse jets (sums of blades): cost grows with the
number of nonzero index assignments.  `evaluate_dense` contracts dense arrays pairwise and is
the slow independent reference (also used for dense fresh points on small sectors).
"""
import ctypes as ct
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .sectors import RANK, root_of_minus_one
from .sparse import Sparse

HERE = Path(__file__).resolve().parent
_LIBS = {}
KERNELS = {'dp': 'moneval_dp.cpp', 'dfs': 'moneval_kernel.cpp'}


def eps_factor(p, i=None):
    """Wick factor multiplying every epsilon column: -i (see conventions/CONVENTIONS.md, section 2.5)."""
    i = root_of_minus_one(p) if i is None else int(i)
    if i * i % p != p - 1:
        raise ValueError('i is not a square root of -1 mod p')
    return (p - i) % p


def _lib(kernel='dp'):
    """Compiled kernel: 'dp' (boundary-state sums, the default) or 'dfs' (depth-first reference)."""
    if kernel not in _LIBS:
        src = HERE / KERNELS[kernel]
        tag = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
        cache = Path(os.environ.get('C7_CACHE', Path(tempfile.gettempdir()) / 'c7_cache'))
        cache.mkdir(parents=True, exist_ok=True)
        so = cache / f'moneval_{kernel}_{tag}.so'
        if not so.exists():
            tmp = so.with_suffix(f'.{os.getpid()}.tmp')
            subprocess.run(['c++', '-std=c++17', '-O3', '-shared', '-fPIC', str(src), '-o', str(tmp)], check=True)
            os.replace(tmp, so)
        lib = ct.CDLL(str(so))
        lib.c7_moneval.restype = ct.c_int
        lib.c7_moneval.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p,
                                   ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_uint32, ct.c_void_p]
        _LIBS[kernel] = lib
    return _LIBS[kernel]


def _as_pair(col):
    if isinstance(col, dict):
        return col['m'], col.get('eps')
    return col[0], (col[1] if len(col) > 1 else None)


def _atom(letter, ds):
    return f'{letter}.{len(ds)}'


def encode_columns(columns):
    """-> (atom names, ranks, offsets, byte stream, eps flags)."""
    names, ranks = [], []
    type_of = {}
    stream = bytearray()
    offsets = [0]
    flags = []
    for col in columns:
        m, eps = _as_pair(col)
        labels = {}
        count = {}
        rec = bytearray([len(m)])
        for letter, ds, ix in m:
            a = _atom(letter, ds)
            if a not in type_of:
                type_of[a] = len(names)
                names.append(a)
                ranks.append(len(ds) + RANK[letter])
            if len(ix) != RANK[letter]:
                raise ValueError(f'wrong number of slots on {letter}')
            rec.append(type_of[a])
            for lab in list(ds) + list(ix):
                rec.append(labels.setdefault(lab, len(labels)))
                count[lab] = count.get(lab, 0) + 1
        if eps is None:
            rec.append(0)
        else:
            if len(eps) != 10:
                raise ValueError('epsilon needs ten labels')
            rec.append(1)
            for lab in eps:
                rec.append(labels.setdefault(lab, len(labels)))
                count[lab] = count.get(lab, 0) + 1
        if any(v != 2 for v in count.values()):
            raise ValueError('every label must occur exactly twice')
        if len(labels) > 64:
            raise ValueError('too many labels')
        stream += rec
        offsets.append(len(stream))
        flags.append(eps is not None)
    return names, ranks, np.asarray(offsets, dtype=np.int64), bytes(stream), np.asarray(flags, dtype=bool)


def _sparse_points(J, names, ranks, lo, hi, p):
    """CSR-like nonzeros of points lo..hi: offsets [(n*T)+1], packed idx, values."""
    n, T = hi - lo, len(names)
    counts = np.zeros((n, T), dtype=np.int64)
    parts = []
    for t, (name, rank) in enumerate(zip(names, ranks)):
        if name not in J:
            parts.append((np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.uint32)))
            continue
        if isinstance(J[name], Sparse):
            v = J[name]
            if v.rank != rank:
                raise ValueError(f'atom {name}: expected rank {rank}, got {v.rank}')
            keep = np.flatnonzero((v.row >= lo) & (v.row < hi) & (v.val % p != 0))
            keep = keep[np.argsort(v.row[keep], kind='stable')]
            pts = v.row[keep] - lo
            counts[:, t] = np.bincount(pts, minlength=n)
            parts.append((pts, v.idx[keep], (v.val[keep] % p).astype(np.uint32)))
            continue
        arr = np.asarray(J[name][lo:hi]) % p
        if arr.ndim != rank + 1 or any(s != 10 for s in arr.shape[1:]):
            raise ValueError(f'atom {name}: expected shape (N,' + '10,' * rank + f') got {arr.shape}')
        nz = np.nonzero(arr)
        packed = np.zeros(len(nz[0]), dtype=np.uint64)
        for j in range(rank):
            packed |= nz[1 + j].astype(np.uint64) << np.uint64(4 * j)
        counts[:, t] = np.bincount(nz[0], minlength=n)
        parts.append((nz[0], packed, arr[nz].astype(np.uint32)))
    offsets = np.zeros(n * T + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(counts.reshape(-1))
    total = int(offsets[-1])
    idx = np.zeros(total, dtype=np.uint64)
    val = np.zeros(total, dtype=np.uint32)
    for t, (pts, packed, values) in enumerate(parts):
        if not len(pts):
            continue
        start_in_type = np.concatenate(([0], np.cumsum(counts[:, t])))[:-1]
        pos = offsets[pts * T + t] + (np.arange(len(pts)) - start_in_type[pts])
        idx[pos] = packed
        val[pos] = values
    return offsets, idx, val


def evaluate(columns, J, p, i=None, chunk=256, kernel='dp'):
    """uint32 [N, n_cols]: exact values mod p (odd columns include the factor -i)."""
    p = int(p)
    if not 2 < p < 2**31:
        raise ValueError('moneval needs an odd prime below 2^31')
    names, ranks, col_off, stream, flags = encode_columns(columns)
    present = [k for k in J if k != 'meta']
    N = len(J[present[0]])
    ncols = len(col_off) - 1
    out = np.zeros((N, ncols), dtype=np.uint32)
    lib = _lib(kernel)
    rank_arr = np.asarray(ranks, dtype=np.int32)
    buf = (ct.c_uint8 * len(stream)).from_buffer_copy(stream)
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        offsets, idx, val = _sparse_points(J, names, ranks, lo, hi, p)
        block = np.zeros((hi - lo, ncols), dtype=np.uint32)
        err = lib.c7_moneval(hi - lo, len(names), rank_arr.ctypes.data, offsets.ctypes.data,
                             idx.ctypes.data, val.ctypes.data, ncols, col_off.ctypes.data,
                             ct.addressof(buf), ct.c_uint32(p), block.ctypes.data)
        if err:
            raise RuntimeError(f'moneval kernel error {err}')
        out[lo:hi] = block
    if flags.any():
        if i is None and isinstance(J.get('meta'), dict):
            i = J['meta'].get('i')
        f = eps_factor(p, i)
        out[:, flags] = (out[:, flags].astype(np.uint64) * f % p).astype(np.uint32)
    return out


# ---------------------------------------------------------------------------------------------
# Independent dense reference (pairwise contraction with exact reduction).

def _mulsum(a, b, sub, p):
    """einsum(sub, a, b) mod p for residues < 2^31, exact via a 16-bit split of `a`."""
    hi, lo = a >> 16, a & 0xFFFF
    x = np.einsum(sub, hi, b) % p
    y = np.einsum(sub, lo, b) % p
    return (x * 65536 + y) % p


def _epsilon_sum(tensor, labels, eps, p):
    """Contract a tensor (axes named `labels`) with eps on the ten eps labels, by permutations
    of the ten values through a recursive Laplace expansion over axes."""
    from itertools import permutations
    axes = [labels.index(lab) for lab in eps]
    t = np.moveaxis(tensor, axes, list(range(1, 11)))  # batch first
    total = np.zeros(t.shape[0], dtype=object)
    for perm in permutations(range(10)):
        inv = sum(perm[a] > perm[b] for a in range(10) for b in range(a + 1, 10))
        v = t[(slice(None),) + perm]
        total = total + (-v if inv & 1 else v)
    return np.asarray(total % p, dtype=np.int64)


def evaluate_dense(columns, J, p, i=None):
    """Slow exact reference: pairwise einsum contraction, any density.  Epsilon columns are
    supported only when the product tensor on the epsilon labels fits in memory."""
    p = int(p)
    present = [k for k in J if k != 'meta']
    N = len(J[present[0]])
    out = np.zeros((N, len(columns)), dtype=np.uint32)
    letters = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for c, col in enumerate(columns):
        m, eps = _as_pair(col)
        name = {}
        ops = []
        for letter, ds, ix in m:
            a = _atom(letter, ds)
            if a not in J:
                ops = None
                break
            sub = ''.join(name.setdefault(lab, letters[len(name)]) for lab in list(ds) + list(ix))
            ops.append((np.asarray(J[a]) % p, sub))
        if ops is None:
            continue
        keep = set(name[lab] for lab in eps) if eps is not None else set()
        # self-contractions first
        work = []
        for arr, sub in ops:
            uniq = ''.join(dict.fromkeys(ch for ch in sub if sub.count(ch) == 1 or ch in keep))
            if uniq != sub:
                arr = np.einsum('Z' + sub + '->Z' + uniq, arr) % p
            work.append((arr, uniq))
        while len(work) > 1:
            # contract the pair sharing most labels (smallest result as tie-break)
            best = None
            for x in range(len(work)):
                for y in range(x + 1, len(work)):
                    sx, sy = work[x][1], work[y][1]
                    shared = [ch for ch in sx if ch in sy and ch not in keep]
                    res = len(sx) + len(sy) - 2 * len(shared)
                    key = (-len(shared), res)
                    if best is None or key < best[0]:
                        best = (key, x, y, shared)
            _, x, y, shared = best
            (ax, sx), (ay, sy) = work[x], work[y]
            res = ''.join(ch for ch in sx + sy if ch not in shared)
            arr = _mulsum(ax, ay, f'Z{sx},Z{sy}->Z{res}', p)
            work = [w for k, w in enumerate(work) if k not in (x, y)] + [(arr, res)]
        arr, sub = work[0]
        if eps is None:
            out[:, c] = arr.reshape(N) % p
        else:
            val = _epsilon_sum(arr, list(sub), [name[lab] for lab in eps], p)
            out[:, c] = val * eps_factor(p, i if i is not None else (J.get('meta') or {}).get('i')) % p
    return out


def python_reference(col, point, p):
    """Tiny independent check: brute-force sum over label assignments on one sparse point
    ({atom: {index tuple: value}}); no epsilon factor applied except the sign."""
    m, eps = _as_pair(col)
    labels = []
    for letter, ds, ix in m:
        for lab in list(ds) + list(ix):
            if lab not in labels:
                labels.append(lab)

    def rec(k, env, weight):
        if k == len(m):
            if eps is not None:
                vals = [env[lab] for lab in eps]
                if len(set(vals)) < 10:
                    return 0
                inv = sum(vals[a] > vals[b] for a in range(10) for b in range(a + 1, 10))
                return -weight if inv & 1 else weight
            return weight
        letter, ds, ix = m[k]
        labs = list(ds) + list(ix)
        total = 0
        for index, v in point.get(_atom(letter, ds), {}).items():
            e = dict(env)
            if all(e.setdefault(lab, x) == x for lab, x in zip(labs, index)):
                total += rec(k + 1, e, weight * v)
        return total
    return rec(0, {}, 1) % p
