"""Checks of the zeta(3) matrix Z3 (zeta3.py) against the gluon amplitudes of one insertion of the operator
    O = 8 tr(D_e F_ab D_f F_ac [F_ec, F_bf])
in Yang-Mills theory.

    python3 -B check_zeta3.py          # about 1 min (2 cores); prints the relative differences and PASS

 1. N = 4, 5, 6: the amplitude of O equals sum_sigma Z3[id, sigma] A_YM(1, sigma, N-1, N) with Z3 from the
    recursion of Broedel, Schlotterer, Stieberger and Terasoma (the normalisation 8 of O is fixed at N = 4, 5;
    N = 6 is a prediction).
 2. N = 7, 8: the tables of Z3 (data/zeta3_N7.json, zeta3_N8.json) reproduce the amplitude of O, for random rows
    of the matrix (orderings (1, rho, N-1, N)), at random complex kinematic points not used to make the tables.

Conventions of this file (only ratios to A_YM matter, so they do not affect Z3): Lie-algebra valued fields
X = sum_P X_P T_{p1} ... T_{pk} exp(i k_P.x) with words P of legs; F_mn = d_m A_n - d_n A_m + [A_m, A_n],
D_m X = d_m X + [A_m, X], d -> i k; the classical solution (perturbiner) of the Yang-Mills equations in Lorenz
gauge with A_i = e_i for each leg; A_YM(1..N) = J_{1..N-1}.e_N (Berends-Giele current); the amplitude of an
insertion of tr(X_1 ... X_k) is the coefficient of tr(T_1 T_2 ... T_N) in it, evaluated on the perturbiner.
"""
import itertools
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zeta3          # noqa: E402

D = 10
ETA = np.diag([-1.0] + [1.0] * 9)


def mdot(a, b):
    return -a[..., 0] * b[..., 0] + np.sum(a[..., 1:] * b[..., 1:], axis=-1)


# ------------------------------------------------------------------------------------- perturbiner
def compositions(n, k):
    for cuts in itertools.combinations(range(1, n), k - 1):
        b = (0,) + cuts + (n,)
        yield tuple(b[i + 1] - b[i] for i in range(k))


class Perturbiner:
    """Currents A, F, DF (lower indices) on the cyclic arcs (a, a+1, ..., a+l-1 mod N) of length l <= lmax,
    batched over B polarisation sets eps [B, N, 10] (upper)."""

    def __init__(self, ks, eps, lmax):
        self.N = N = len(ks)
        self.ks = np.asarray(ks)
        eps = np.asarray(eps)
        self.B = eps.shape[0]
        el = eps @ ETA
        self.A, self.F, self.DF, self.K = {}, {}, {}, {}
        for a in range(N):
            kl = ETA @ self.ks[a]
            self.K[a, 1] = kl
            Aa = el[:, a]
            self.A[a, 1] = Aa
            self.F[a, 1] = 1j * (kl[None, :, None] * Aa[:, None, :] - Aa[:, :, None] * kl[None, None, :])
        for l in range(2, lmax + 1):
            for a in range(N):
                kl = sum(self.K[(a + t) % N, 1] for t in range(l))
                self.K[a, l] = kl
                comm = src = 0
                for l1 in range(1, l):
                    X, Y = (a, l1), ((a + l1) % N, l - l1)
                    AX, AY, FX, FY = self.A[X], self.A[Y], self.F[X], self.F[Y]
                    comm = comm + AX[:, :, None] * AY[:, None, :] - AX[:, None, :] * AY[:, :, None]
                    src = src + np.einsum('bm,bmn->bn', AX @ ETA, FY) - np.einsum('bmn,bm->bn', FX, AY @ ETA)
                ku = ETA @ kl
                J = 1j * np.einsum('m,bmn->bn', ku, comm) + src       # D^m F_mn = 0 with k.A = 0: k^2 A = J
                Al = J / (kl @ ku)
                self.A[a, l] = Al
                self.F[a, l] = 1j * (kl[None, :, None] * Al[:, None, :] - Al[:, :, None] * kl[None, None, :]) + comm
        for l in range(1, lmax + 1):
            for a in range(N):
                d = 1j * self.K[a, l][None, :, None, None] * self.F[a, l][:, None]
                for l1 in range(1, l):
                    X, Y = (a, l1), ((a + l1) % N, l - l1)
                    d = d + self.A[X][:, :, None, None] * self.F[Y][:, None] - self.F[X][:, None] * self.A[Y][:, :, None, None]
                self.DF[a, l] = d                                          # DF[b, r, m, n] = D_r F_mn


class Trace:
    """tr(X_1 ... X_k), X_j = 'F' (slots m n) or 'DF' (slots r m n), with the index slots contracted in pairs."""

    def __init__(self, kinds, pairs):
        self.kinds = kinds
        nslots = [2 if k == 'F' else 3 for k in kinds]
        letters = {}
        for t, (u, v) in enumerate(pairs):
            letters[u] = letters[v] = 'acdefghijklmnopqrstuvwxyz'[t]
        subs, pos = [], 0
        for n in nslots:
            subs.append('b' + ''.join(letters[pos + i] for i in range(n)))
            pos += n
        self.expr = ','.join(subs) + '->b'
        owner = [(j, i) for j, n in enumerate(nslots) for i in range(n)]
        self.raise_slot = [set() for _ in kinds]
        for u, v in pairs:
            j, i = owner[max(u, v)]
            self.raise_slot[j].add(i)

    def top(self, pt):
        """coefficient of tr(T_1 ... T_N): sum over the cyclic cuts of the trace into arcs."""
        N, k = pt.N, len(self.kinds)
        sg = np.diag(ETA)
        tot = np.zeros(pt.B, complex)
        for comp in compositions(N, k):
            for a in range(N):
                ts, s = [], a
                for j, l in enumerate(comp):
                    T = (pt.F if self.kinds[j] == 'F' else pt.DF)[s % N, l]
                    for i in self.raise_slot[j]:
                        sh = [1] * T.ndim
                        sh[1 + i] = D
                        T = T * sg.reshape(sh)
                    ts.append(T)
                    s += l
                tot = tot + np.einsum(self.expr, *ts, optimize='greedy')
        return tot


# O = 8 tr(D_e F_ab D_f F_ac [F_ec, F_bf]); slots: D_eF_ab -> 0 1 2, D_fF_ac -> 3 4 5, then two F's -> 6 7, 8 9
_TERM1 = Trace(('DF', 'DF', 'F', 'F'), ((0, 6), (1, 4), (2, 8), (3, 9), (5, 7)))   # ... F_ec F_bf
_TERM2 = Trace(('DF', 'DF', 'F', 'F'), ((0, 8), (1, 4), (2, 6), (3, 7), (5, 9)))   # ... F_bf F_ec


def operator_amp(ks, eps):
    pt = Perturbiner(ks, eps, len(ks) - 3)
    return 8 * (_TERM1.top(pt) - _TERM2.top(pt))


def ym_amp(ks, eps):
    """Berends-Giele J_{1..N-1}.e_N for ks [N, 10], eps [B, N, 10]."""
    N = len(ks)
    kl = np.asarray(ks) @ ETA
    el = np.asarray(eps) @ ETA
    A, F, K = {}, {}, {}
    for i in range(N):
        K[i, i] = kl[i]
        A[i, i] = el[:, i]
        F[i, i] = 1j * (kl[i][None, :, None] * A[i, i][:, None, :] - A[i, i][:, :, None] * kl[i][None, None, :])
    m = N - 1
    for length in range(2, m + 1):
        for i in range(0, m - length + 1):
            j = i + length - 1
            k = sum(K[t, t] for t in range(i, j + 1))
            comm = src = 0
            for s in range(i, j):
                AX, AY, FX, FY = A[i, s], A[s + 1, j], F[i, s], F[s + 1, j]
                comm = comm + AX[:, :, None] * AY[:, None, :] - AX[:, None, :] * AY[:, :, None]
                src = src + np.einsum('bm,bmn->bn', AX @ ETA, FY) - np.einsum('bmn,bm->bn', FX, AY @ ETA)
            ku = ETA @ k
            J = 1j * np.einsum('m,bmn->bn', ku, comm) + src
            if length == m:
                return np.einsum('bn,bn->b', J @ ETA, el[:, N - 1])
            Al = J / (k @ ku)
            A[i, j] = Al
            F[i, j] = 1j * (k[None, :, None] * Al[:, None, :] - Al[:, :, None] * k[None, None, :]) + comm


# ------------------------------------------------------------------------------------- random kinematics
def rand_c(rng, n):
    return rng.normal(size=n) + 1j * rng.normal(size=n)


def rand_null(rng):
    v = rand_c(rng, D)
    v[0] = np.sqrt(np.sum(v[1:] ** 2))
    return v


def momenta(rng, n):
    ks = [rand_null(rng) for _ in range(n - 2)]
    P = -sum(ks)
    q = rand_null(rng)
    lam = mdot(P, P) / (2 * mdot(q, P))
    return ks + [lam * q, P - lam * q]


def transverse(rng, k):
    q = rand_null(rng)
    r = rand_c(rng, D)
    return r - mdot(r, k) / mdot(q, k) * q


def zeta3_side(ks, eps, rho_index):
    """sum_sigma Z3[rho, sigma] A_YM(1, sigma, N-1, N) and the ordering (1, rho, N-1, N) (0-based)."""
    N = len(ks)
    Z, perms = zeta3.matrix(ks)
    ks = np.asarray(ks)
    tot = 0
    for j, sig in enumerate(perms):
        o = [0] + [s - 1 for s in sig] + [N - 2, N - 1]
        tot = tot + Z[rho_index, j] * ym_amp(ks[o], eps[:, o])
    rho = perms[rho_index]
    return tot, [0] + [s - 1 for s in rho] + [N - 2, N - 1]


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    worst = 0
    for N, rows in ((4, 1), (5, 2), (6, 6), (7, 6), (8, 6)):
        w = 0
        for r in rng.choice(math.factorial(N - 3), rows, replace=False) if N > 4 else [0]:
            ks = momenta(rng, N)
            eps = np.array([[transverse(rng, k) for k in ks] for _ in range(3)])
            lhs, order = zeta3_side(ks, eps, int(r))
            ksa = np.asarray(ks)
            rhs = operator_amp(ksa[order], eps[:, order])
            w = max(w, float(np.abs(lhs - rhs).max() / np.abs(rhs).max()))
        src = 'recursion' if N <= 6 else 'tables'
        print(f'N = {N}: |Z3 (from the {src}) . A_YM - amplitude of O| / |amplitude of O| = {w:.1e}', flush=True)
        worst = max(worst, w)
    print('PASS' if worst < 1e-10 else 'FAIL', f'(largest {worst:.1e})')
