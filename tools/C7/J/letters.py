"""The compiled covariant derivative (letters.c) for the letter stage of engine.py and floating.py."""
import ctypes

import numpy as np

from .program import _build, _ptr


class Kernel:
    """The tables of a background.Basis in the form letters.c reads, and the calls."""

    def __init__(self, B, place):
        self.B = B
        self.count = np.array(B.count, dtype=np.int64)
        self.deg = B.deg.astype(np.int8)
        self.poff = np.zeros(B.M + 1, dtype=np.int64)
        self.poff[1:] = np.cumsum([len(k) for k in B.pair_k])
        self.pk = np.concatenate(B.pair_k).astype(np.int32) if B.M else np.zeros(1, np.int32)
        self.act = np.full(10, -1, dtype=np.int32)
        for c, v in place.items():
            self.act[c] = v
        self.doff = np.zeros(B.nvars + 1, dtype=np.int64)
        self.doff[1:] = np.cumsum([len(B.dmap[v][0]) for v in range(B.nvars)])
        cat = lambda j: np.concatenate([B.dmap[v][j] for v in range(B.nvars)]).astype(np.int32) if B.nvars else np.zeros(1, np.int32)   # noqa: E731
        self.dsrc, self.ddst, self.dfac = cat(0), cat(1), cat(2)
        self.libs = {}

    def connection(self, gamma, degree, dtype):
        """gamma[c] = [(d, a, series of Gamma^d_ca)] -> the arrays of letters.c (series cut to `degree`)."""
        glen = self.B.count[degree]
        goff = np.zeros(101, dtype=np.int64)
        ga, gs, rows, nz, nzoff = [], [], [], [], [0]
        for c in range(10):
            by_d = {}
            for d, a, g in gamma.get(c, ()):
                by_d.setdefault(d, []).append((a, g))
            for d in range(10):
                for a, g in by_d.get(d, ()):
                    ga.append(a); gs.append(len(rows))
                    row = np.asarray(g[:glen], dtype=dtype)
                    rows.append(row)
                    nz.append(np.flatnonzero(row).astype(np.int32))
                    nzoff.append(nzoff[-1] + len(nz[-1]))
                goff[10 * c + d + 1] = len(ga)
        return dict(goff=goff, ga=np.array(ga or [0], dtype=np.int32), gs=np.array(gs or [0], dtype=np.int32),
                    gdata=np.ascontiguousarray(np.stack(rows)) if rows else np.zeros((1, glen), dtype=dtype), glen=glen,
                    gnzoff=np.array(nzoff, dtype=np.int64), gnz=np.concatenate(nz).astype(np.int32) if nz else np.zeros(1, np.int32))

    def lib(self, kind):
        """letters.c for 'modp', 'real' or 'complex' numbers."""
        lib = self.libs.get(kind)
        if lib is None:
            lib = self.libs[kind] = _build('letters.c', f'letters-{kind}', {'modp': (), 'real': ('-DREAL',), 'complex': ('-DCOMPLEX',)}[kind])
            lib.c7j_covariant.restype = ctypes.c_int64
            lib.c7j_fetch.restype = ctypes.c_int64
        return lib

    def covariant(self, conn, keys, data, rank, r, n, p=None, directions=1023, tol=1e-12):
        """One covariant derivative: keys [rows], data [rows, count[n]] -> keys, data [*, count[n - 1]], size
        [*, count[n - 1]] (floating point: the sum of the absolute values of the terms of every coefficient; a
        coefficient at most tol times its size is set to zero; modulo p zeros).
        The last r indices are sorted form slots.  p: the prime, or None for doubles (real if `data` is real,
        else complex; the connection must be of the same kind).  directions: bit c set for the derivative
        direction c (all ten by default).  Threads may call it at the same time."""
        dtype = np.dtype(np.int64) if p else (np.dtype(np.float64) if data.dtype == np.float64 else np.dtype(np.complex128))
        if conn['gdata'].dtype != dtype:
            raise TypeError('the connection and the tensor are numbers of different kinds')
        lib = self.lib('modp' if p else ('real' if dtype == np.float64 else 'complex'))
        keys = np.ascontiguousarray(keys, dtype=np.int64)
        data = np.ascontiguousarray(data[:, :self.count[n]], dtype=dtype)
        m1 = int(self.count[n - 1])
        if not len(keys):
            return np.zeros(0, np.int64), np.zeros((0, m1), dtype), np.zeros((0, m1))
        vp = ctypes.c_void_p
        got = lib.c7j_covariant(ctypes.c_int64(len(keys)), _ptr(keys, ctypes.c_int64), data.ctypes.data_as(vp), rank, r, n, _ptr(self.count, ctypes.c_int64),
                                _ptr(self.deg, ctypes.c_int8), _ptr(self.poff, ctypes.c_int64), _ptr(self.pk, ctypes.c_int32), _ptr(self.act, ctypes.c_int32),
                                _ptr(self.doff, ctypes.c_int64), _ptr(self.dsrc, ctypes.c_int32), _ptr(self.ddst, ctypes.c_int32), _ptr(self.dfac, ctypes.c_int32),
                                _ptr(conn['goff'], ctypes.c_int64), _ptr(conn['ga'], ctypes.c_int32), _ptr(conn['gs'], ctypes.c_int32),
                                conn['gdata'].ctypes.data_as(vp), ctypes.c_int64(conn['glen']), _ptr(conn['gnzoff'], ctypes.c_int64),
                                _ptr(conn['gnz'], ctypes.c_int32), ctypes.c_int64(p or 0), ctypes.c_int(directions), ctypes.c_double(tol))
        if got < 0:
            raise MemoryError('the covariant derivative ran out of memory')
        out_keys, out_data = np.zeros(got, np.int64), np.zeros((got, m1), dtype)
        size = np.zeros((got, m1) if not p else (1, 1))            # floating point: the size of every coefficient
        kept = lib.c7j_fetch(_ptr(out_keys, ctypes.c_int64), out_data.ctypes.data_as(vp), _ptr(size, ctypes.c_double))
        return out_keys[:kept], out_data[:kept], (size[:kept] if not p else None)          # modulo p: no sizes

    def mul(self, x, y, n, sized=False):
        """The product of two series (doubles: real if both are, else complex) to degree n: count[n] coefficients.
        sized: also the size of the terms of every coefficient (the sum of |x_i| |y_j| over its products)."""
        dtype = np.float64 if x.dtype == np.float64 and y.dtype == np.float64 else np.complex128
        lib = self.lib('real' if dtype == np.float64 else 'complex')
        M = int(self.count[n])
        x = np.ascontiguousarray(x[:M], dtype=dtype)
        y = np.ascontiguousarray(y[:M], dtype=dtype)
        nx, ny = np.flatnonzero(x), np.flatnonzero(y)
        if len(nx) < len(ny):
            x, y, ny = y, x, nx
        out = np.empty(M, dtype=dtype)
        nz = ny.astype(np.int32)
        fixed = self.__dict__.get('_mul_fixed')
        if fixed is None:                                        # the basis tables, passed as plain addresses
            fixed = self._mul_fixed = tuple(ctypes.c_void_p(a.ctypes.data) for a in (self.count, self.deg, self.poff, self.pk))
        args = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int,
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        if lib.c7j_mul.argtypes is None:
            lib.c7j_mul.argtypes = args
            lib.c7j_mul_sized.argtypes = args + [ctypes.c_void_p]
        if sized:
            sz = np.empty(M)
            lib.c7j_mul_sized(x.ctypes.data, y.ctypes.data, nz.ctypes.data, len(nz), n, fixed[0], fixed[1], fixed[2], fixed[3], out.ctypes.data,
                              sz.ctypes.data)
            return out, sz
        lib.c7j_mul(x.ctypes.data, y.ctypes.data, nz.ctypes.data, len(nz), n, fixed[0], fixed[1], fixed[2], fixed[3], out.ctypes.data)
        return out
