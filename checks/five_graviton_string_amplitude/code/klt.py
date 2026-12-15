"""KLT and the zeta(3) single-valued KLT for 4 and 5 points.

M_n = sum_{s,r} At(1,s,n,n-1) S[s|r]_1 (sv F)_{r r'} A(1,r',n-1,n), with
sv F = 1 + 2 zeta3 M3 + ...  (Schlotterer-Stieberger). s_ij=(k_i+k_j)^2 in
mostly-plus signature; overall signs/normalizations are fixed downstream.
Legs are 0-based here: '1' -> 0.
"""
import numpy as np
from itertools import permutations
from sym import mdot


def sij(ks, i, j):
    return 2 * mdot(ks[i], ks[j])


def kernel(ks, sig, rho, variant):
    """Momentum kernel S[sig|rho]_1 with leg 0 as pivot."""
    out = 1
    for t, it in enumerate(sig):
        val = sij(ks, 0, it)
        later = sig[t + 1:] if variant == 0 else sig[:t]
        for iq in later:
            if (rho.index(it) < rho.index(iq)) != (sig.index(it) < sig.index(iq)):
                val += sij(ks, it, iq)
        out *= val
    return out


def M3_5pt(ks, sign=1):
    """zeta3 matrix for basis A(1,2,3,4,5), A(1,3,2,4,5) (0-based legs)."""
    s = lambda a, b: sign * sij(ks, a, b)
    def row(p2, p3):
        s1, s2, s3, s4, s5 = s(0, p2), s(p2, p3), s(p3, 3), s(3, 4), s(4, 0)
        s13, s24 = s(0, p3), s(p2, 3)
        m11 = s3 * (-s1 * (s1 + 2 * s2 + s3) + s3 * s4 + s4 ** 2) + s1 * s5 * (s1 + s5)
        m12 = -s13 * s24 * (s1 + s2 + s3 + s4 + s5)
        return m11, m12
    a, b = row(1, 2)
    c, d = row(2, 1)   # 2<->3 relabel: row for A_open(1,3,2,4,5)
    return np.array([[a, b], [d, c]])


def closed(ks, amp_left, amp_right, n, zeta3=False, m3sign=1, m4sign=1):
    """amp_left(order)/amp_right(order): color-ordered amplitudes for a tuple of legs.

    BDPR form; with zeta3=True the right... left slot is replaced by its
    single-valued zeta3 coefficient 2*M3*A (factor 2 dropped: normalization)."""
    s = lambda a, b: sij(ks, a, b)
    if n == 4:
        base = s(0, 1) * amp_right((0, 1, 3, 2)) * amp_left((0, 1, 2, 3))
        if zeta3:
            u, t = s(0, 1), s(1, 2)
            base = base * m4sign * u * t * (u + t)
        return base
    assert n == 5
    AL = np.array([amp_left((0, 1, 2, 3, 4)), amp_left((0, 2, 1, 3, 4))])
    AR = np.array([amp_right((1, 0, 3, 2, 4)), amp_right((2, 0, 3, 1, 4))])
    K = np.array([s(0, 1) * s(2, 3), s(0, 2) * s(1, 3)])
    if zeta3:
        AL = M3_5pt(ks, m3sign) @ AL
    return np.sum(AR * K * AL)
