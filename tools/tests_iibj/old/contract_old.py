"""(complex-double version of backgrounds/sparse10.py; LORENTZIAN switches the sign of time contractions)
Exact contraction of monomials on constant ten-dimensional tensors given as sparse integer arrays
(orthonormal frame, all indices down, eta = diag(-1, +1 x 9)).  Used for backgrounds whose tensors do not
factorise over blocks (F5 = three-form ^ two-form on T4)."""
import itertools
import numpy as np

D = 10
LORENTZIAN = True
TOL = 1e-13


class T:
    """sparse tensor: idx (N, k) small ints, val (N,) int64"""

    def __init__(self, idx, val):
        idx = np.asarray(idx, dtype=np.int64)
        self.idx = idx if idx.ndim == 2 else idx.reshape(len(val), -1 if len(val) else 0)
        self.val = np.asarray(val, dtype=np.complex128)
        if self.val.ndim == 1:
            self.val = self.val[:, None]

    @classmethod
    def from_dense(cls, a):
        nz = np.argwhere(a != 0)
        return cls(nz, np.array([int(a[tuple(i)]) for i in nz], dtype=np.int64) if a.dtype == object else a[a != 0].astype(np.complex128))

    @classmethod
    def from_dict(cls, d, k):
        if not d:
            return cls(np.zeros((0, k)), np.zeros(0))
        return cls(np.array(list(d.keys())), np.array(list(d.values())))


def _key(idx):
    k = np.zeros(len(idx), dtype=np.int64)
    for j in range(idx.shape[1]):
        k = k * D + idx[:, j]
    return k


def _dedupe(idx, val):
    if len(val) == 0:
        return idx, val
    if idx.shape[1] == 0:
        tot = val.sum(axis=0)
        return (idx[:1], tot[None, :]) if (np.abs(tot) > TOL * np.abs(val).sum(axis=0)).any() else (idx[:0], val[:0])
    k = _key(idx)
    o = np.argsort(k, kind='stable')
    k, idx, val = k[o], idx[o], val[o]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    v = np.add.reduceat(val, start, axis=0)
    size = np.add.reduceat(np.abs(val), start, axis=0)
    keep = (np.abs(v) > TOL * size).any(axis=1)
    return idx[start][keep], v[keep]


def self_trace(t, labels):
    labels = list(labels)
    idx, val = t.idx, t.val
    while True:
        rep = next(((i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)) if labels[i] == labels[j]), None)
        if rep is None:
            break
        i, j = rep
        m = idx[:, i] == idx[:, j]
        sg = np.where((idx[m, i] == 0) & LORENTZIAN, -1, 1)
        keep = [c for c in range(len(labels)) if c not in (i, j)]
        idx, val = idx[m][:, keep], val[m] * sg[:, None]
        labels = [labels[c] for c in keep]
        idx, val = _dedupe(idx, val)
    return T(idx, val), labels


def join(a, la, b, lb):
    sh = [x for x in la if x in lb]
    pa = [la.index(x) for x in sh]
    pb = [lb.index(x) for x in sh]
    ra = [c for c in range(len(la)) if c not in pa]
    rb = [c for c in range(len(lb)) if c not in pb]
    if not sh:
        na, nb = len(a.val), len(b.val)
        ia = np.repeat(np.arange(na), nb)
        ib = np.tile(np.arange(nb), na)
    else:
        ka, kb = _key(a.idx[:, pa]), _key(b.idx[:, pb])
        o = np.argsort(kb, kind='stable')
        kbs = kb[o]
        lo = np.searchsorted(kbs, ka, 'left')
        hi = np.searchsorted(kbs, ka, 'right')
        cnt = hi - lo
        ia = np.repeat(np.arange(len(ka)), cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ib = o[np.repeat(lo, cnt) + off]
    val = a.val[ia] * b.val[ib]
    if sh:
        nz = (a.idx[ia][:, pa] == 0).sum(axis=1)
        val = val * np.where((nz % 2 == 1) & LORENTZIAN, -1.0, 1.0)[:, None]
    idx = np.concatenate([a.idx[ia][:, ra], b.idx[ib][:, rb]], axis=1)
    idx, val = _dedupe(idx, val)
    return T(idx, val), [la[c] for c in ra] + [lb[c] for c in rb]


def perm_sign_rows(idx):
    """sign of each row as a permutation of 0..9 (0 if not a permutation)."""
    s = np.ones(len(idx), dtype=np.int64)
    ok = (np.sort(idx, axis=1) == np.arange(idx.shape[1])).all(axis=1)
    inv = np.zeros(len(idx), dtype=np.int64)
    for i in range(idx.shape[1]):
        for j in range(i + 1, idx.shape[1]):
            inv += idx[:, i] > idx[:, j]
    return np.where(ok, np.where(inv % 2 == 1, -1, 1), 0)


def contract(factors, eps=None):
    """factors: list of (T, labels); every label twice overall (counting eps, a tuple of 10 labels, the Levi-Civita
    tensor with LOWER eps_{0..9} = +1).  Returns an array [K] (one value per column of the tensors' values), or 0."""
    items = []
    for t, l in factors:
        t2, l2 = self_trace(t, l)
        items.append((t2, l2))
    total = 1
    open_parts = []
    while items:
        cur, lc = items.pop(min(range(len(items)), key=lambda i: len(items[i][0].val)))
        while True:
            cand = [(len(set(lc) & set(l)), -len(t.val), i) for i, (t, l) in enumerate(items) if set(lc) & set(l)]
            if not cand:
                break
            _, _, i = max(cand)
            t, l = items.pop(i)
            cur, lc = join(cur, lc, t, l)
            if len(cur.val) == 0:
                return 0
        if lc:
            open_parts.append((cur, lc))
        else:
            if len(cur.val) == 0:
                return 0
            total = total * cur.val.sum(axis=0)
    if eps is None:
        assert not open_parts
        return total
    cur, lc = open_parts[0]
    for t, l in open_parts[1:]:
        cur, lc = join(cur, lc, t, l)
    assert sorted(lc) == sorted(eps), (lc, eps)
    order = [lc.index(x) for x in eps]
    sg = perm_sign_rows(cur.idx[:, order])
    # eps_{a..} T^{a..}: T upper = lower * (-1)^{#time indices} = -lower (each value once)
    return (-total if LORENTZIAN else total) * (cur.val * sg[:, None]).sum(axis=0)


def levi_dict(vals):
    """{perm of vals: sign} (first ordering = +1)"""
    out = {}
    n = len(vals)
    for p in itertools.permutations(range(n)):
        inv = sum(1 for i in range(n) for j in range(i + 1, n) if p[i] > p[j])
        out[tuple(vals[i] for i in p)] = -1 if inv % 2 else 1
    return out


def antisym_from(components, k):
    """components: {sorted index tuple: value} -> full antisymmetric dict"""
    out = {}
    for I, v in components.items():
        for p, s in levi_dict(list(I)).items():
            out[p] = out.get(p, 0) + s * v
    return {k_: v for k_, v in out.items() if v}
