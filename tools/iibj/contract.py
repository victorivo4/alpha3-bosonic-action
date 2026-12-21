"""(complex-double version of backgrounds/sparse10.py; LORENTZIAN switches the sign of time contractions)
Exact contraction of monomials on constant ten-dimensional tensors given as sparse integer arrays
(orthonormal frame, all indices down, eta = diag(-1, +1 x 9)).  Used for backgrounds whose tensors do not
factorise over blocks (F5 = three-form ^ two-form on T4)."""
import itertools
import numpy as np

D = 10
LORENTZIAN = True
TOL = 1e-13
# every value carries a magnitude (sum of |products| that went into it, starting from |leaf| + LEAF_NOISE * max|leaf|);
# a value below ZERO_TOL * magnitude is a cancellation to roundoff level and is set to exactly zero, per column
LEAF_NOISE = 1e-14
ZERO_TOL = 1e-10
# How the error magnitude T.emag is carried (prec.working sets EXCESS in extended precision):
#   EXCESS False (doubles): emag = the magnitude with every leaf replaced by |leaf| + its error allowance; the effect
#       of the leaves' errors is emag - mag.
#   EXCESS True (extended precision): emag = that difference itself, carried apart from mag.  There the allowance is
#       far below the spacing of the doubles that hold mag, so mag + allowance would round back to mag and the
#       difference would be lost.
EXCESS = False


class T:
    """sparse tensor: idx (N, k) small ints, val (N,) int64"""

    def __init__(self, idx, val, mag=None, emag=None):
        idx = np.asarray(idx, dtype=np.int64)
        self.idx = idx if idx.ndim == 2 else idx.reshape(len(val), -1 if len(val) else 0)
        v = np.asarray(val)
        self.val = v if v.dtype == object else np.asarray(val, dtype=np.complex128)     # object: mpmath numbers
        if self.val.ndim == 1:
            self.val = self.val[:, None]
        if mag is None:
            a = np.abs(self.val)
            if a.dtype == object:
                a = a.astype(np.float64)
            mag = a + LEAF_NOISE * (a.max(axis=0) if len(a) else 0)
        self.mag = np.asarray(mag, dtype=np.float64).reshape(self.val.shape)
        # optional error magnitude: sum of products of (|leaf| + leaf error allowance), carried like mag (or its excess
        # over mag, see EXCESS); used only for error estimates (never for the zero cuts, so values do not depend on it)
        self.emag = None if emag is None else np.asarray(emag, dtype=np.float64).reshape(self.val.shape)

    @classmethod
    def from_dense(cls, a):
        nz = np.argwhere(a != 0)
        return cls(nz, np.array([int(a[tuple(i)]) for i in nz], dtype=np.int64) if a.dtype == object else a[a != 0].astype(np.complex128))

    @classmethod
    def from_dict(cls, d, k):
        if not d:
            return cls(np.zeros((0, k)), np.zeros(0))
        return cls(np.array(list(d.keys())), np.array(list(d.values())))


def _absf(v):
    """|v| as doubles (for comparisons with thresholds; mpmath numbers are compared as doubles, which is exact
    enough for a cut placed many orders above roundoff)"""
    a = np.abs(v)
    return a.astype(np.float64) if a.dtype == object else a


def _key(idx):
    k = np.zeros(len(idx), dtype=np.int64)
    for j in range(idx.shape[1]):
        k = k * D + idx[:, j]
    return k


def _emul(ma, ea, mb, eb):
    """error magnitude of a product: magnitudes ma, mb with error magnitudes ea, eb.  As excesses (EXCESS):
    (ma + ea)(mb + eb) - ma mb, written out so that no difference of nearly equal numbers is taken."""
    return ea * mb + ma * eb + ea * eb if EXCESS else ea * eb


def _dedupe(idx, val, mag, emag=None):
    if len(val) == 0:
        return idx, val, mag, emag
    if idx.shape[1] == 0:
        tot, m = val.sum(axis=0), mag.sum(axis=0)
        em = None if emag is None else emag.sum(axis=0)[None, :]
        tot = np.where(_absf(tot) > ZERO_TOL * m, tot, 0)
        return (idx[:1], tot[None, :], m[None, :], em) if (tot != 0).any() else (idx[:0], val[:0], mag[:0], None if emag is None else emag[:0])
    k = _key(idx)
    o = np.argsort(k, kind='stable')
    k, idx, val, mag = k[o], idx[o], val[o], mag[o]
    start = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    v = np.add.reduceat(val, start, axis=0)
    m = np.add.reduceat(mag, start, axis=0)
    v = np.where(_absf(v) > ZERO_TOL * m, v, 0)
    keep = (v != 0).any(axis=1)
    em = None if emag is None else np.add.reduceat(emag[o], start, axis=0)[keep]
    return idx[start][keep], v[keep], m[keep], em


def self_trace(t, labels):
    labels = list(labels)
    idx, val, mag, emag = t.idx, t.val, t.mag, t.emag
    while True:
        rep = next(((i, j) for i in range(len(labels)) for j in range(i + 1, len(labels)) if labels[i] == labels[j]), None)
        if rep is None:
            break
        i, j = rep
        m = idx[:, i] == idx[:, j]
        sg = np.where((idx[m, i] == 0) & LORENTZIAN, -1, 1)
        keep = [c for c in range(len(labels)) if c not in (i, j)]
        idx, val, mag = idx[m][:, keep], val[m] * sg[:, None], mag[m]
        emag = None if emag is None else emag[m]
        labels = [labels[c] for c in keep]
        idx, val, mag, emag = _dedupe(idx, val, mag, emag)
    return T(idx, val, mag, emag), labels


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
    ma, mb = a.mag[ia], b.mag[ib]
    mag = ma * mb
    emag = _emul(ma, a.emag[ia], mb, b.emag[ib]) if (a.emag is not None and b.emag is not None) else None
    if sh:
        nz = (a.idx[ia][:, pa] == 0).sum(axis=1)
        if val.dtype == object:              # integer signs: an mpmath number times a double is a conversion
            flip = (nz % 2 == 1) & LORENTZIAN
            if flip.any():
                val[flip] = -val[flip]
        else:
            val = val * np.where((nz % 2 == 1) & LORENTZIAN, -1.0, 1.0)[:, None]
    idx = np.concatenate([a.idx[ia][:, ra], b.idx[ib][:, rb]], axis=1)
    idx, val, mag, emag = _dedupe(idx, val, mag, emag)
    return T(idx, val, mag, emag), [la[c] for c in ra] + [lb[c] for c in rb]


def _distinct(t, l):
    if t.idx.shape[1] < 2 or len(t.val) == 0:
        return t, l
    srt = np.sort(t.idx, axis=1)
    ok = (srt[:, 1:] != srt[:, :-1]).all(axis=1)
    return T(t.idx[ok], t.val[ok], t.mag[ok], None if t.emag is None else t.emag[ok]), l


def _distinct_on(t, cols):
    """rows whose indices in the columns cols are pairwise different (those columns go into the epsilon)."""
    if len(cols) < 2 or len(t.val) == 0:
        return t
    srt = np.sort(t.idx[:, cols], axis=1)
    ok = (srt[:, 1:] != srt[:, :-1]).all(axis=1)
    return t if ok.all() else T(t.idx[ok], t.val[ok], t.mag[ok], None if t.emag is None else t.emag[ok])


def join_distinct(a, la, b, lb):
    """join of two open parts (no shared labels) keeping rows whose indices are pairwise different."""
    na, nb = len(a.val), len(b.val)
    # bitmask of the indices used by each row
    mask_a = np.bitwise_or.reduce(np.left_shift(1, a.idx), axis=1) if a.idx.shape[1] else np.zeros(na, np.int64)
    mask_b = np.bitwise_or.reduce(np.left_shift(1, b.idx), axis=1) if b.idx.shape[1] else np.zeros(nb, np.int64)
    outi, outv, outm, oute = [], [], [], []
    track = a.emag is not None and b.emag is not None
    step = max(1, int(4e6 // max(1, nb)))
    for s0 in range(0, na, step):
        blk = slice(s0, min(na, s0 + step))
        ok = (mask_a[blk, None] & mask_b[None, :]) == 0
        ia, ib = np.nonzero(ok)
        ia = ia + s0
        outi.append(np.concatenate([a.idx[ia], b.idx[ib]], axis=1))
        outv.append(a.val[ia] * b.val[ib])
        ma, mb = a.mag[ia], b.mag[ib]
        outm.append(ma * mb)
        if track:
            oute.append(_emul(ma, a.emag[ia], mb, b.emag[ib]))
    idx = np.concatenate(outi) if outi else np.zeros((0, a.idx.shape[1] + b.idx.shape[1]), np.int64)
    val = np.concatenate(outv) if outv else np.zeros((0, a.val.shape[1]), np.complex128)
    mag = np.concatenate(outm) if outm else np.zeros((0, a.val.shape[1]))
    emag = (np.concatenate(oute) if oute else np.zeros((0, a.val.shape[1]))) if track else None
    return T(idx, val, mag, emag), list(la) + list(lb)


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
    return contract_full(factors, eps)[0]


def contract_mag(factors, eps=None):
    """as contract, and the magnitude: per column the sum of |products| that made the value (with the leaves' noise
    allowance), or 0 when no product exists.  The value's roundoff is a small multiple of unit roundoff x magnitude."""
    return contract_full(factors, eps)[:2]


def contract_full(factors, eps=None):
    """-> value, magnitude, error magnitude (the magnitude with every leaf replaced by |leaf| + its error allowance
    T.emag; None if a leaf has no emag).  emag - mag bounds, to first order, the effect of the leaves' errors; with
    EXCESS the leaves' emag are the allowances themselves and the third value is that difference."""
    items = []
    eset = set(eps) if eps is not None else set()
    for t, l in factors:
        t2, l2 = self_trace(t, l)
        if eset:
            t2 = _distinct_on(t2, [c for c, x in enumerate(l2) if x in eset])
        items.append((t2, l2))
    total = 1
    tmag = 1.0
    temag = (0.0 if EXCESS else 1.0) if all(t.emag is not None for t, _ in factors) else None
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
            if eset:
                cur = _distinct_on(cur, [c for c, x in enumerate(lc) if x in eset])
            if len(cur.val) == 0:
                return 0, 0, 0
        if lc:
            open_parts.append((cur, lc))
        else:
            if len(cur.val) == 0:
                return 0, 0, 0
            tv, tm = cur.val.sum(axis=0), cur.mag.sum(axis=0)
            total = total * np.where(_absf(tv) > ZERO_TOL * tm, tv, 0)
            if temag is not None:
                temag = _emul(tmag, temag, tm, cur.emag.sum(axis=0)) if cur.emag is not None else None
            tmag = tmag * tm
    if eps is None:
        assert not open_parts
        return total, tmag, temag
    # epsilon: its labels are all distinct directions, so drop rows with a repeated index among the open labels
    # before and after every join (otherwise the open parts form a Cartesian product)
    open_parts = [_distinct(t, l) for t, l in open_parts]
    open_parts.sort(key=lambda p: len(p[0].val))
    cur, lc = open_parts[0]
    for t, l in open_parts[1:]:
        cur, lc = join_distinct(cur, lc, t, l)
        if len(cur.val) == 0:
            return 0, 0, 0
    assert sorted(lc) == sorted(eps), (lc, eps)
    order = [lc.index(x) for x in eps]
    sg = perm_sign_rows(cur.idx[:, order])
    # eps_{a..} T^{a..}: T upper = lower * (-1)^{#time indices} = -lower (each value once)
    ev = (cur.val * sg[:, None]).sum(axis=0)
    em = (cur.mag * np.abs(sg)[:, None]).sum(axis=0)
    ev = np.where(_absf(ev) > ZERO_TOL * em, ev, 0)
    eem = None if (temag is None or cur.emag is None) else _emul(tmag, temag, em, (cur.emag * np.abs(sg)[:, None]).sum(axis=0))
    return (-total if LORENTZIAN else total) * ev, tmag * em, eem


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
