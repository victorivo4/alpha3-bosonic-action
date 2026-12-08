"""Sparse batch tensors for jets of high rank (storage only).

A dense jet atom is an int64 array [N, (10,)*rank].  For the atoms of the six- and five-field
waves (rank 6 and 7: R.2, F4.2, H.3, F4.3) that is 8 to 80 MB per jet, while a witness jet has a
few hundred nonzero components.  `Sparse` holds the same tensor as (row, packed index, value)
triples and offers the few array operations the jet constructors use, with the batch axis as
axis 0, so the constructors run unchanged on either representation.

Packed index: tensor axis j (0-based, after the batch axis) in bits 4j..4j+3, as in moneval.
"""
import numpy as np


class Sparse:
    __slots__ = ('n', 'rank', 'row', 'idx', 'val')

    def __init__(self, n, rank, row, idx, val):
        if rank > 12:
            raise ValueError('sparse jets hold at most 12 tensor axes')
        self.n, self.rank = int(n), int(rank)
        self.row = np.asarray(row, dtype=np.int64)
        self.idx = np.asarray(idx, dtype=np.uint64)
        self.val = np.asarray(val, dtype=np.int64)

    # --- construction -------------------------------------------------------------------
    @classmethod
    def zeros(cls, n, rank):
        return cls(n, rank, np.zeros(0, np.int64), np.zeros(0, np.uint64), np.zeros(0, np.int64))

    @classmethod
    def from_entries(cls, n, rank, rows, tuples, values):
        """rows [m], index tuples [m, rank], values [m]."""
        tuples = np.asarray(tuples, dtype=np.uint64).reshape(len(rows), rank)
        idx = np.zeros(len(rows), dtype=np.uint64)
        for j in range(rank):
            idx |= tuples[:, j] << np.uint64(4 * j)
        return cls(n, rank, rows, idx, values)

    @classmethod
    def from_dense(cls, a):
        a = np.asarray(a)
        nz = np.nonzero(a)
        return cls.from_entries(a.shape[0], a.ndim - 1, nz[0], np.stack(nz[1:], axis=1) if a.ndim > 1
                                else np.zeros((len(nz[0]), 0)), a[nz])

    # --- the array operations used by C7.A.jets -------------------------------------------
    @property
    def ndim(self):
        return self.rank + 1

    @property
    def shape(self):
        return (self.n,) + (10,) * self.rank

    def __len__(self):
        return self.n

    def copy(self):
        return Sparse(self.n, self.rank, self.row.copy(), self.idx.copy(), self.val.copy())

    def transpose(self, order):
        """As numpy: output axis j is input axis order[j]; the batch axis stays first."""
        order = list(order)
        if order[0] != 0 or sorted(order) != list(range(self.rank + 1)):
            raise ValueError('bad axis order')
        idx = np.zeros(len(self.idx), dtype=np.uint64)
        for j, src in enumerate(order[1:]):
            idx |= ((self.idx >> np.uint64(4 * (src - 1))) & np.uint64(15)) << np.uint64(4 * j)
        return Sparse(self.n, self.rank, self.row, idx, self.val)

    def swapaxes(self, a, b):
        order = list(range(self.rank + 1))
        order[a], order[b] = order[b], order[a]
        return self.transpose(order)

    def __add__(self, other):
        return Sparse(self.n, self.rank, np.concatenate([self.row, other.row]),
                      np.concatenate([self.idx, other.idx]), np.concatenate([self.val, other.val]))

    def __sub__(self, other):
        return Sparse(self.n, self.rank, np.concatenate([self.row, other.row]),
                      np.concatenate([self.idx, other.idx]), np.concatenate([self.val, -other.val]))

    def __mul__(self, c):
        return Sparse(self.n, self.rank, self.row, self.idx, self.val * int(c))

    __rmul__ = __mul__

    def __mod__(self, p):
        """Merge equal positions, reduce mod p, drop zeros; sorted by (row, index)."""
        if not len(self.val):
            return self
        key = (self.row.astype(np.uint64) << np.uint64(4 * self.rank)) | self.idx
        uniq, inv = np.unique(key, return_inverse=True)
        total = np.zeros(len(uniq), dtype=np.int64)
        np.add.at(total, inv, self.val % int(p))
        total %= int(p)
        keep = total != 0
        uniq = uniq[keep]
        return Sparse(self.n, self.rank, (uniq >> np.uint64(4 * self.rank)).astype(np.int64),
                      uniq & np.uint64((1 << (4 * self.rank)) - 1), total[keep])

    # --- batch handling --------------------------------------------------------------------
    def take(self, rows):
        """Jets `rows` (in that order, no repeats) as a new batch."""
        rows = np.asarray(rows, dtype=np.int64)
        new = np.full(self.n, -1, dtype=np.int64)
        new[rows] = np.arange(len(rows))
        keep = new[self.row] >= 0
        return Sparse(len(rows), self.rank, new[self.row[keep]], self.idx[keep], self.val[keep])

    @staticmethod
    def concat(parts):
        offsets = np.cumsum([0] + [q.n for q in parts])
        return Sparse(int(offsets[-1]), parts[0].rank,
                      np.concatenate([q.row + o for q, o in zip(parts, offsets)]),
                      np.concatenate([q.idx for q in parts]), np.concatenate([q.val for q in parts]))

    def scaled(self, factors, p):
        """Row n times factors[n] (or one int)."""
        f = np.asarray(factors, dtype=np.int64) % int(p)
        f = f[self.row] if f.ndim else f
        return Sparse(self.n, self.rank, self.row, self.idx,
                      (self.val.astype(np.uint64) * f.astype(np.uint64) % np.uint64(p)).astype(np.int64))

    def dense(self):
        out = np.zeros((self.n,) + (10,) * self.rank, dtype=np.int64)
        if len(self.val):
            pos = tuple(((self.idx >> np.uint64(4 * j)) & np.uint64(15)).astype(np.int64) for j in range(self.rank))
            np.add.at(out, (self.row,) + pos, self.val)
        return out

    def nonzero_counts(self):
        return np.bincount(self.row, minlength=self.n)
