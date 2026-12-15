"""The zeta(3) matrix Z3 of the open-superstring tree amplitudes and the field-theory KLT kernel.

    Z, perms = zeta3.matrix(ks)          ks: list of N momenta (upper components, 0-based legs), N = 4..8

The open-superstring amplitude in the basis A(1, sigma, N-1, N), sigma over the permutations of legs 2..N-2:
    A_open(1, rho, N-1, N) = sum_tau [1 + zeta(2) Z2 + zeta(3) Z3 + ...][rho|tau] A_YM(1, tau, N-1, N),
with Z3[rho, tau] a homogeneous cubic polynomial in s_ij = 2 k_i.k_j (alpha' = 1 units of this code).
Rows and columns are labelled by sigma (1-based legs, itertools order), returned as `perms`.

Sources of Z3:
  * N = 4, 5, 6: the recursion of Broedel, Schlotterer, Stieberger and Terasoma (arXiv:1304.7304) through the
    Drinfeld associator Phi(e0, e1) = 1 + zeta(2)[e0, e1] + zeta(3)[e0 - e1, [e0, e1]] + ...  The matrices e0, e1
    (linear in s_ij, integer coefficients; data/bsst_N*.json) were derived by integration by parts on the disk
    integrals.  The zeta(3) part of the N-point matrix is the zeta(3) part of the associator plus the (N-1)-point
    matrix embedded in its block.
  * N = 7, 8: exact cubic polynomials with rational coefficients (data/zeta3_N7.json, zeta3_N8.json), obtained by
    fitting each entry to the gluon amplitudes of one insertion of the operator
        O = 8 tr(D_e F_ab D_f F_ac [F_ec, F_bf]),
    whose normalisation is fixed at four and five points; check_zeta3.py checks that O reproduces the recursion at
    four to six points and that the tables reproduce O's gluon amplitudes at seven and eight points.
"""
import json
import os
from itertools import permutations
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')


def mdot(a, b):
    return -a[..., 0] * b[..., 0] + np.sum(a[..., 1:] * b[..., 1:], axis=-1)


def sij(ks, i, j):
    """s_ij = 2 k_i.k_j (0-based legs)."""
    return 2 * mdot(ks[i], ks[j])


def kernel(ks, sig, rho):
    """Field-theory KLT kernel S[sig|rho] with pivot leg 0 (0-based labels; sig, rho orderings of the same legs):
    S = prod_t ( s_{0, sig_t} + sum_{q > t, rho-order of (sig_t, sig_q) opposite to the sig-order} s_{sig_t, sig_q} )."""
    out = 1
    for t, it in enumerate(sig):
        val = sij(ks, 0, it)
        for iq in sig[t + 1:]:
            if (rho.index(it) < rho.index(iq)) != (sig.index(it) < sig.index(iq)):
                val += sij(ks, it, iq)
        out *= val
    return out


# --------------------------------------------------------------------------------- BSST recursion, N <= 6
_BSST = {}


def _bsst(N):
    if N not in _BSST:
        d = json.load(open(os.path.join(DATA, f'bsst_N{N}.json')))
        nb = len(d['basis'])

        def dense(entries):
            M = np.zeros((nb, nb))
            for r, c, v in entries:
                M[r, c] = v
            return M
        pairs = [tuple(p) for p in d['pairs']]
        E0 = {p: dense(e) for p, e in zip(pairs, d['e0'])}
        E1 = {p: dense(e) for p, e in zip(pairs, d['e1'])}
        labs = [(tuple(p), nu) for p, nu in d['basis']]
        _BSST[N] = (E0, E1, labs)
    return _BSST[N]


def bsst_row_id(N, s):
    """{sigma: Z3[id, sigma]} for sigma an ordering of the labels 2..N-2 (1-based); s: dict (i, j) -> s_ij."""
    if N == 3:
        return {(): 0}
    E0, E1, labs = _bsst(N)
    e0 = sum(s[p] * m for p, m in E0.items())
    e1 = sum(s[p] * m for p, m in E1.items())
    C = e0 @ e1 - e1 @ e0
    Dm = e0 - e1
    phi3 = Dm @ C - C @ Dm                       # zeta(3) term of the Drinfeld associator
    idx = {lab: i for i, lab in enumerate(labs)}
    j0 = idx[(tuple(range(2, N - 1)), N - 2)]
    prev = bsst_row_id(N - 1, s)
    out = {}
    for perm in permutations(range(2, N - 1)):
        v = phi3[idx[(perm, N - 2)], j0]
        if perm[-1] == N - 2:
            v = v + prev[perm[:-1]]
        out[perm] = v
    return out


# --------------------------------------------------------------------------------- operator tables, N = 7, 8
_POLY = {}


def _poly(N):
    if N not in _POLY:
        d = json.load(open(os.path.join(DATA, f'zeta3_N{N}.json')))
        perms = [tuple(p) for p in d['perms']]
        C = np.zeros((len(perms), len(d['monos'])))
        for j, m, num, den in d['terms']:
            C[j, m] = num / den
        _POLY[N] = ([tuple(v) for v in d['vars']], np.array(d['monos']), C, perms)
    return _POLY[N]


def poly_row_id(N, s):
    vars_, mon, C, perms = _poly(N)
    S = np.array([s[v] for v in vars_])
    row = C @ (S[mon[:, 0]] * S[mon[:, 1]] * S[mon[:, 2]])
    return dict(zip(perms, row))


# --------------------------------------------------------------------------------- full matrix
def matrix(ks):
    """Z3[rho, sigma] in the basis A(1, sigma, N-1, N); returns (Z3, perms) with perms the 1-based sigma's."""
    N = len(ks)
    perms = list(permutations(range(2, N - 1)))
    pidx = {p: i for i, p in enumerate(perms)}
    M = np.zeros((len(perms), len(perms)), complex)
    for r, rho in enumerate(perms):
        lab = {1: 1, N - 1: N - 1, N: N}               # leg rho[t] plays the role of leg 2 + t
        lab.update({2 + t: rho[t] for t in range(N - 3)})
        s = {(i, j): sij(ks, lab[i] - 1, lab[j] - 1) for i in range(1, N) for j in range(i + 1, N)}
        row = bsst_row_id(N, s) if N <= 6 else poly_row_id(N, s)
        for sig, v in row.items():
            M[r, pidx[tuple(lab[x] for x in sig)]] = v
    return M, perms
