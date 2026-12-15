"""Closed-string tree amplitudes (sugra and zeta3 parts) with RR and NSNS legs.

A leg is ('h', e)  graviton e(x)e,
         ('B', e, f) two-form e(x)f - f(x)e,
         ('C', e, f) RR two-form C_2 with C = e^f (F3 = i k^C),
         ('RRbisp', Btarget) arbitrary RR bispinor.
RR legs use left/right gluinos u (x) ut; their 8x8 wavefunction w is solved
from  sum w_ab u_a ut_b^T C = P+ slash(F3) P+'.
"""
import numpy as np
from itertools import product
import sym, klt
from sym import GAM, CMAT, PPLUS, mdot
from fields import threeform, low

CINV = np.linalg.inv(CMAT)
RIGHT_PROJ = CINV @ PPLUS.T @ CMAT     # u ut^T C lies in PPLUS (.) RIGHT_PROJ


def slash3(F):
    out = np.zeros((32, 32), complex)
    for a in range(10):
        for b in range(a + 1, 10):
            for c in range(b + 1, 10):
                if F[a, b, c] != 0:
                    out += F[a, b, c] * GAM[a] @ GAM[b] @ GAM[c]
    return out


def rr_wavefunction(k, F, basis):
    target = PPLUS @ slash3(F) @ RIGHT_PROJ
    rhs = target @ CINV
    # unknown w (8x8): basis @ w @ basis^T = rhs
    M = np.einsum('ia,jb->ijab', basis, basis).reshape(32 * 32, 64)
    w, res, rk, _ = np.linalg.lstsq(M, rhs.reshape(-1), rcond=None)
    err = np.abs(M @ w - rhs.reshape(-1)).max() / max(np.abs(rhs).max(), 1e-300)
    assert err < 1e-8, err
    return w.reshape(8, 8)


def rotate_last(order, leg):
    i = order.index(leg)
    return order[i + 1:] + order[:i + 1]


def closed_amp(ks, legs, zeta3):
    n = len(ks)
    rr = [i for i, L in enumerate(legs) if L[0] == 'C']
    assert len(rr) in (0, 2)
    pols_l, pols_r = {}, {}
    for i, L in enumerate(legs):
        if L[0] == 'h':
            pols_l[i] = pols_r[i] = L[1]
        elif L[0] == 'B':
            pass
    if not rr:
        # handle B legs by bilinearity: e(x)f - f(x)e
        Bs = [i for i, L in enumerate(legs) if L[0] == 'B']
        total = 0
        for choice in product((0, 1), repeat=len(Bs)):
            pl, pr, sgn = dict(pols_l), dict(pols_r), 1
            for i, c in zip(Bs, choice):
                e, f = legs[i][1], legs[i][2]
                pl[i], pr[i] = (e, f) if c == 0 else (f, e)
                sgn *= 1 if c == 0 else -1
            L = lambda o: sym.color_ordered([ks[j] for j in o], [('g', pl[j]) for j in o])
            R = lambda o: sym.color_ordered([ks[j] for j in o], [('g', pr[j]) for j in o])
            total += sgn * klt.closed(ks, L, R, n, zeta3=zeta3)
        return total
    i1, i2 = rr
    bases = {i: sym.spinor_basis(ks[i]) for i in rr}
    ws = {}
    for i in rr:
        F = threeform(ks[i], legs[i][1], legs[i][2])
        ws[i] = rr_wavefunction(ks[i], F, bases[i])
    others = [i for i in range(n) if i not in rr]
    Bs = [i for i in others if legs[i][0] == 'B']
    total = 0
    for choice in product((0, 1), repeat=len(Bs)):
        pl, pr, sgn = dict(pols_l), dict(pols_r), 1
        for i, c in zip(Bs, choice):
            e, f = legs[i][1], legs[i][2]
            pl[i], pr[i] = (e, f) if c == 0 else (f, e)
            sgn *= 1 if c == 0 else -1

        def side(pols):
            def amp_matrix(order):
                o = rotate_last(order, i2)
                st = []
                for j in o:
                    if j == i1:
                        st.append(('f', bases[i1]))
                    elif j == i2:
                        st.append(('f', bases[i2]))
                    else:
                        st.append(('g', pols[j]))
                return sym.color_ordered([ks[j] for j in o], st).T   # [a, c]
            return amp_matrix
        Lm, Rm = side(pl), side(pr)
        # closed(...) is bilinear; evaluate with matrix-valued amplitudes
        cache = {}
        def Lf(o):
            if ('L', o) not in cache: cache['L', o] = Lm(o)
            return cache['L', o]
        def Rf(o):
            if ('R', o) not in cache: cache['R', o] = Rm(o)
            return cache['R', o]
        T = closed_tensor(ks, Lf, Rf, n, zeta3)   # [a,c,b,d]
        w1, w2 = ws[i1], ws[i2]
        total += sgn * np.einsum('acbd,ab,cd->', T, w1, w2)
    return total


def closed_tensor(ks, Lf, Rf, n, zeta3):
    s = lambda a, b: klt.sij(ks, a, b)
    if n == 4:
        base = s(0, 1) * np.einsum('ac,bd->acbd', Lf((0, 1, 2, 3)), Rf((0, 1, 3, 2)))
        if zeta3:
            u, t = s(0, 1), s(1, 2)
            base = base * u * t * (u + t)
        return base
    AL = [Lf((0, 1, 2, 3, 4)), Lf((0, 2, 1, 3, 4))]
    AR = [Rf((1, 0, 3, 2, 4)), Rf((2, 0, 3, 1, 4))]
    K = [s(0, 1) * s(2, 3), s(0, 2) * s(1, 3)]
    if zeta3:
        M = klt.M3_5pt(ks)
        AL = [M[0, 0] * AL[0] + M[0, 1] * AL[1], M[1, 0] * AL[0] + M[1, 1] * AL[1]]
    return sum(K[i] * np.einsum('ac,bd->acbd', AL[i], AR[i]) for i in range(2))
