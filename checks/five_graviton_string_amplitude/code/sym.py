"""10d SYM color-ordered tree amplitudes (Berends-Giele perturbiner), numpy.

Conventions: mostly-plus eta, {G^a,G^b}=2 eta^ab, plane waves e^{ikx},
D = d + [A, .], EOM D^m F_mn = 0 (Lorenz gauge), G^m D_m lam = 0.
At most one fermion inside any current: amplitudes with two fermions are
computed with the second fermion as the LAST leg, which is always possible
by cyclicity. Overall constants are irrelevant (fixed later by 4-pt matching).
"""
import numpy as np
from functools import reduce

D = 10
ETA = np.diag([-1.0] + [1.0] * 9)


def dot(a, b):
    return a[0] * b[0] * -1 + a[1:] @ b[1:] if a.ndim == 1 else None


def mdot(a, b):
    return -a[..., 0] * b[..., 0] + np.sum(a[..., 1:] * b[..., 1:], axis=-1)


# --- gamma matrices -------------------------------------------------------
s1 = np.array([[0, 1], [1, 0]], complex)
s2 = np.array([[0, -1j], [1j, 0]], complex)
s3 = np.array([[1, 0], [0, -1]], complex)
I2 = np.eye(2, dtype=complex)


def kron(*ms):
    return reduce(np.kron, ms)


def euclid_gammas():
    gs = []
    for k in range(5):
        pre = [s3] * k
        post = [I2] * (4 - k)
        gs.append(kron(*pre, s1, *post))
        gs.append(kron(*pre, s2, *post))
    return gs  # 10 hermitian 32x32, anticommuting, square 1


EG = euclid_gammas()
GAM = [1j * EG[0]] + EG[1:]          # G^0 squares to -1
GAM = np.array(GAM)
for a in range(D):
    for b in range(D):
        ac = GAM[a] @ GAM[b] + GAM[b] @ GAM[a]
        assert np.allclose(ac, 2 * ETA[a, b] * np.eye(32))
G11 = reduce(np.matmul, list(GAM))   # V = G^0...G^9, squares to +1
assert np.allclose(G11 @ G11, np.eye(32))
PPLUS = (np.eye(32) + G11) / 2
PMINUS = (np.eye(32) - G11) / 2


def find_C(sign):
    """C with C G^a C^-1 = sign * G^aT (solve linear system)."""
    # unknown C (32x32): C G^a - sign G^aT C = 0
    rows = []
    for a in range(D):
        # vec(C G) = (G^T kron I) vec(C) ; vec(G^T C) = (I kron G^T) vec(C) (row-major)
        M = np.kron(np.eye(32), GAM[a].T) - sign * np.kron(GAM[a].T, np.eye(32))
        rows.append(M)
    M = np.vstack(rows)
    _, sv, vh = np.linalg.svd(M)
    C = vh[-1].conj().reshape(32, 32)
    assert sv[-1] < 1e-8 and sv[-2] > 1e-6
    for a in range(D):
        assert np.allclose(C @ GAM[a], sign * GAM[a].T @ C)
    return C / np.abs(C).max()


def choose_C():
    """Pick the C for which same-chirality vector bilinears are nonzero."""
    for sign in (-1, 1):
        C = find_C(sign)
        test = PPLUS.T @ C @ GAM[3] @ PPLUS
        if np.abs(test).max() > 1e-6:
            return C, sign
    raise RuntimeError


import os
_cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cmat.npy')
if os.path.exists(_cache):
    CMAT, CSIGN = np.load(_cache), -1
    for _a in range(D):
        assert np.allclose(CMAT @ GAM[_a], CSIGN * GAM[_a].T @ CMAT)
else:
    CMAT, CSIGN = choose_C()
    np.save(_cache, CMAT)
CHIR = PPLUS   # gluino chirality used for all fermions (both sides of KLT)


def slash(k):
    """G^m k_m with lower k_m = eta k^m."""
    kl = ETA @ k
    return np.einsum('m,mij->ij', kl, GAM)


# --- kinematics -------------------------------------------------------------
def rand_c(rng, n):
    return rng.normal(size=n) + 1j * rng.normal(size=n)


def rand_null(rng):
    v = rand_c(rng, D)
    # make null: solve v0 from v0^2 = sum v_i^2
    v[0] = np.sqrt(np.sum(v[1:] ** 2))
    return v


def momenta(rng, n):
    if n == 3:
        k0 = rand_null(rng)
        k1 = null_pol(rng, k0)
        return [k0, k1, -k0 - k1]
    ks = [rand_null(rng) for _ in range(n - 2)]
    P = -sum(ks)
    q = rand_null(rng)
    lam = mdot(P, P) / (2 * mdot(q, P))
    ka = lam * q
    kb = P - ka
    ks += [ka, kb]
    assert np.allclose(sum(ks), 0)
    for k in ks:
        assert abs(mdot(k, k)) < 1e-9 * (1 + np.abs(k).max() ** 2)
    return ks


def transverse(rng, k, q=None):
    if q is None:
        q = rand_null(rng)
    r = rand_c(rng, D)
    return r - mdot(r, k) / mdot(q, k) * q


def null_pol(rng, k):
    """Null transverse polarization (for a pure graviton e x e)."""
    q = rand_null(rng)
    e1 = transverse(rng, k, q)
    e2 = transverse(rng, k, q)
    a, b, c = mdot(e2, e2), 2 * mdot(e1, e2), mdot(e1, e1)
    t = (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a)
    e = e1 + t * e2
    assert abs(mdot(e, e)) < 1e-8 * np.abs(e).max() ** 2
    return e


def spinor_basis(k, chir=CHIR):
    """8 independent u with slash(k) u = 0, chirality chir."""
    ks = slash(k)
    other = np.eye(32) - chir
    cand = ks @ other               # image of k-slash on opposite chirality
    U, s, _ = np.linalg.svd(cand)
    basis = U[:, :8]
    assert s[7] > 1e-8 and s[8] < 1e-8 * s[0]
    assert np.allclose(ks @ basis, 0, atol=1e-8 * s[0])
    assert np.allclose(chir @ basis, basis)
    return basis


# --- Berends-Giele -------------------------------------------------------------
def color_ordered(ks, states):
    """states: list of ('g', e) or ('f', u). At most two fermions; if two,
    the last leg must be a fermion. Returns the amputated amplitude."""
    n = len(ks)
    nf = sum(s[0] == 'f' for s in states)
    assert nf in (0, 2)
    if nf == 2:
        assert states[-1][0] == 'f'
    m = n - 1
    A, F, L, K = {}, {}, {}, {}
    for i in range(m):
        K[i, i] = ks[i]
        if states[i][0] == 'g':
            e = states[i][1]
            A[i, i] = e
            F[i, i] = 1j * (np.outer(ks[i], e) - np.outer(e, ks[i]))
            L[i, i] = None
        else:
            A[i, i] = None
            F[i, i] = None
            L[i, i] = states[i][1]
    gl = lambda v: ETA @ v       # lower index

    def rhs(i, j):
        k = sum(ks[i:j + 1])
        g = np.zeros(D, complex)
        lam_src = 0
        Cmn = np.zeros((D, D), complex)
        any_f = False
        for s in range(i, j):
            X, Y = (i, s), (s + 1, j)
            AX, AY, LX, LY = A[X], A[Y], L[X], L[Y]
            if AX is not None and AY is not None:
                Cmn += np.outer(AX, AY) - np.outer(AY, AX)
                # [A^m, F_mn] : A_X^m F_Y,mn - F_X,mn A_Y^m   (upper-index arrays)
                g -= gl(AX) @ F[Y] - gl(AY) @ F[X]
            if AX is not None and LY is not None:
                any_f = True
                lam_src -= slash_up(AX) @ LY
            if LX is not None and AY is not None:
                any_f = True
                lam_src += slash_up(AY) @ LX
        g -= 1j * (gl(k) @ Cmn)
        return k, g, Cmn, lam_src, any_f

    def slash_up(v):
        return slash(v)

    for length in range(2, m + 1):
        for i in range(0, m - length + 1):
            j = i + length - 1
            k, g, Cmn, src, any_f = rhs(i, j)
            k2 = mdot(k, k)
            if length == m:
                last = (k, g, src, any_f)
                break
            if any_f:
                L[i, j] = -1j * slash(k) @ src / k2
                A[i, j] = None
                F[i, j] = None
            else:
                A[i, j] = g / (-k2)
                F[i, j] = 1j * (np.outer(k, A[i, j]) - np.outer(A[i, j], k)) + Cmn
                L[i, j] = None
    k, g, src, any_f = last
    if states[-1][0] == 'g':
        return mdot(g, states[-1][1])
    u = states[-1][1]
    return u.T @ CMAT @ src
