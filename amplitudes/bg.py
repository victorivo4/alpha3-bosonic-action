"""Ten-dimensional super Yang-Mills tree amplitudes by Berends-Giele recursion (gluons and gluinos), numpy.

Conventions
  * Metric eta = diag(-1, +1, ..., +1); momenta and polarisations are stored with UPPER indices here.
  * Gamma matrices Gamma^m (32 x 32) with {Gamma^m, Gamma^n} = 2 eta^{mn}, charge conjugation C, volume element
    VOL = Gamma^0 ... Gamma^9 (VOL^2 = 1); CHIR = (1 + VOL)/2 projects onto the gluino chirality of the SYM
    amplitudes computed here (the opposite chirality is obtained by reflecting x^9, see amplitude.py).
    slash(v) = v^m Gamma_m.
  * Each leg i carries a basis of its physical states: 8 transverse polarisation vectors E_i (from a random
    null frame, see `frame`) for a gluon, or the 8 on-shell spinors U_i (slash(k_i) u = 0, CHIR u = u) for a
    gluino.  A colour-ordered amplitude for a fixed assignment of gluons/gluinos ("pattern") is returned as a
    tensor with one 8-valued index per leg, so any external state is a cheap contraction.
  * Gluon field strength of a single leg: F_mn = i (k_m e_n - e_m k_n).  The recursion is the colour-ordered
    Berends-Giele recursion of 10d SYM in Lorenz gauge, with the gluino line
        src += slash(A_Y) L_X - slash(A_X) L_Y,   L = -i slash(k) src / k^2,
    and the gluino pair sourcing a gluon with the constant C_S = -1 (fixed by cyclic symmetry of the
    three-point amplitude A(f, f, g); `calibrate_cs` recomputes it).  Each gluino pair carries a factor
    PT_PAIR = 2, the normalisation for which the open-string supersymmetry Ward identity holds.
"""
import itertools
import numpy as np

D = 10
ETA = np.diag([-1.0] + [1.0] * 9)


def mdot(a, b):
    return -a[..., 0] * b[..., 0] + np.sum(a[..., 1:] * b[..., 1:], axis=-1)


# ------------------------------------------------------------------------------------------- Clifford algebra
def _euclidean_gamma(index):
    """32 x 32 Euclidean gamma matrices by the Jordan-Wigner construction (Pauli Z on earlier qubits, then X for
    an even index or Y for an odd one).  Entries are 0, +-1, +-i."""
    site, is_y = divmod(index, 2)
    M = np.zeros((32, 32), complex)
    for j in range(32):
        sign = (-1) ** sum((j >> k) & 1 for k in range(site))
        phase = ((1j if not ((j >> site) & 1) else -1j) if is_y else 1)
        M[j ^ (1 << site), j] = sign * phase
    return M


_E = [_euclidean_gamma(a) for a in range(D)]
GAM = np.array([1j * _E[0]] + _E[1:])                       # Gamma^m, upper index; (Gamma^0)^2 = -1
_SRC = [-_E[0]] + [1j * g for g in _E[1:]]
_MAJ = _SRC[0] @ _SRC[1] @ _SRC[3] @ _SRC[5] @ _SRC[7] @ _SRC[9]
CMAT = _MAJ.conj().T @ GAM[0]                               # charge conjugation matrix C
VOL = GAM[0] @ GAM[1] @ GAM[2] @ GAM[3] @ GAM[4] @ GAM[5] @ GAM[6] @ GAM[7] @ GAM[8] @ GAM[9]
CHIR = (np.eye(32) + VOL) / 2                               # chirality of the (unreflected) gluino
CHIRM = np.eye(32) - CHIR
GAMLOW = np.einsum('mn,nab->mab', ETA, GAM)                 # Gamma_m
CG_UP = np.einsum('ij,mjk->mik', CMAT, GAM)                 # C Gamma^m

for _a in range(D):
    for _b in range(D):
        assert np.allclose(GAM[_a] @ GAM[_b] + GAM[_b] @ GAM[_a], 2 * ETA[_a, _b] * np.eye(32))
assert np.allclose(VOL @ VOL, np.eye(32))


def slash(v):
    """Gamma^m v_m for an upper vector v."""
    return np.einsum('m,mij->ij', ETA @ v, GAM)


def spinor_basis(k, chir=CHIR):
    """8 independent spinors u with slash(k) u = 0 and chir u = u (k null)."""
    ks = slash(k)
    U, s, _ = np.linalg.svd(ks @ (np.eye(32) - chir))
    b = U[:, :8]
    assert s[7] > 1e-8 and s[8] < 1e-8 * s[0]
    assert np.allclose(ks @ b, 0, atol=1e-8 * s[0]) and np.allclose(chir @ b, b)
    return b


# ------------------------------------------------------------------------------------------- random frames
def rand_c(rng, n):
    return rng.normal(size=n) + 1j * rng.normal(size=n)


def rand_null(rng):
    v = rand_c(rng, D)
    v[0] = np.sqrt(np.sum(v[1:] ** 2))
    return v


def frame(rng, k):
    """A null n with k.n = 1 and 8 orthonormal transverse vectors e^i (e.k = e.n = 0): a basis of the gluon
    polarisations at momentum k (gauge fixed by n)."""
    scale = np.abs(k).max()
    while True:                                  # n must not be (nearly) parallel to k
        n = rand_null(rng)
        kn = mdot(k, n)
        if abs(kn) > 1e-6 * scale * np.abs(n).max():
            break
    n = n / kn
    vecs = []
    while len(vecs) < 8:
        v = rand_c(rng, D)
        v = v - mdot(v, n) * k - mdot(v, k) * n
        for w in vecs:
            v = v - mdot(v, w) * w
        vv = mdot(v, v)
        if abs(vv) < 1e-6 * np.abs(v).max() ** 2:  # (nearly) null direction: draw again
            continue
        vecs.append(v / np.sqrt(vv))
    return n, np.array(vecs)


# ------------------------------------------------------------------------------------------- Berends-Giele
C_S = -1.0          # gluino pair -> gluon source constant (calibrate_cs)
PT_PAIR = 2.0       # normalisation per gluino pair
EINSUM_OPTIMIZE = 'greedy'   # contraction order of the three-tensor products (False: numpy's plain loop order)


def _es(expr, *ops):
    return np.einsum(expr, *ops, optimize=EINSUM_OPTIMIZE)


def color_ordered_tensor(ks, legs, cs=None):
    """Colour-ordered tree amplitude A(1, ..., n) in the leg order given, any even number of gluinos, as a tensor
    [a_1, ..., a_n] over the leg bases.  legs[i] = ('g', E) with E [8, 10] upper polarisations, or ('f', U^T)
    with U^T [8, 32] spinors.  The last leg closes the recursion: a gluon (eps . J) or a gluino (u^T C src)."""
    cs = C_S if cs is None else cs
    n = len(ks)
    m = n - 1
    A, F, L = {}, {}, {}
    for i in range(m):
        t, b = legs[i]
        if t == 'g':
            A[i, i] = b
            F[i, i] = 1j * (np.einsum('m,an->amn', ks[i], b) - np.einsum('am,n->amn', b, ks[i]))
            L[i, i] = None
        else:
            A[i, i], F[i, i], L[i, i] = None, None, b
    last = None
    for length in range(2, m + 1):
        for i in range(0, m - length + 1):
            j = i + length - 1
            k = sum(ks[i:j + 1])
            nf = sum(legs[x][0] == 'f' for x in range(i, j + 1)) % 2
            g = Cmn = src = None
            for s in range(i, j):
                X, Y = (i, s), (s + 1, j)
                AX, AY, LX, LY = A[X], A[Y], L[X], L[Y]
                if AX is not None and AY is not None:
                    c = np.einsum('xm,yn->xymn', AX, AY)
                    c = (c - np.swapaxes(c, 2, 3)).reshape(-1, D, D)
                    gg = -(_es('xm,mp,ypn->xyn', AX, ETA, F[Y]) - _es('ym,mp,xpn->xyn', AY, ETA, F[X])).reshape(-1, D)
                    Cmn = c if Cmn is None else Cmn + c
                    g = gg if g is None else g + gg
                elif AX is not None and LY is not None:
                    v = -_es('xm,mab,yb->xya', AX, GAMLOW, LY).reshape(-1, 32)
                    src = v if src is None else src + v
                elif LX is not None and AY is not None:
                    v = _es('ym,mab,xb->xya', AY, GAMLOW, LX).reshape(-1, 32)
                    src = v if src is None else src + v
                else:
                    gg = cs * _es('xa,nab,yb->xyn', LX, CG_UP, LY).reshape(-1, D)
                    g = gg if g is None else g + gg
            if nf == 0:
                if Cmn is None:
                    Cmn = np.zeros((g.shape[0], D, D), complex)
                g = g - 1j * _es('m,mp,xpn->xn', k, ETA, Cmn)
            if length == m:
                last = (g, src)
                break
            k2 = mdot(k, k)
            if nf == 1:
                L[i, j], A[i, j], F[i, j] = -1j * src @ slash(k).T / k2, None, None
            else:
                Aij = g / (-k2)
                A[i, j] = Aij
                F[i, j] = 1j * (np.einsum('m,xn->xmn', k, Aij) - np.einsum('xm,n->xmn', Aij, k)) + Cmn
                L[i, j] = None
    g, src = last
    t, b = legs[-1]
    if t == 'g':
        out = _es('xm,mn,yn->xy', g, ETA, b)
    else:
        out = _es('xa,ab,yb->xy', src, CMAT.T, b)
    return out.reshape(tuple(len(l[1]) for l in legs))


def perm_parity(seq):
    seq = list(seq)
    return (-1) ** sum(seq[a] > seq[b] for a in range(len(seq)) for b in range(a + 1, len(seq)))


class Kin:
    """One side (left- or right-moving) of the closed string: momenta, and per leg a gluon frame and the gluino
    spinor basis of chirality `chir`."""

    def __init__(self, ks, rng, chir=CHIR):
        self.ks = ks
        self.n = len(ks)
        self.fr = [frame(rng, k) for k in ks]
        self.E = [f[1] for f in self.fr]
        self.U = [spinor_basis(k, chir) for k in ks]
        self.Upinv = [np.linalg.pinv(U) for U in self.U]

    def basis(self, i, t):
        return self.E[i] if t == 'g' else self.U[i].T

    def coeffs(self, i, t, v):
        """components of a physical polarisation vector (t = 'g') or spinor (t = 'f') of leg i in its basis."""
        if t == 'g':
            return np.array([mdot(e, v) for e in self.E[i]])
        c = self.Upinv[i] @ v
        assert np.abs(self.U[i] @ c - v).max() < 1e-8 * max(np.abs(v).max(), 1e-300), 'spinor not on shell'
        return c

    def open_tensor(self, pattern, order):
        """Colour-ordered amplitude A(order) for the gluon/gluino pattern (string over legs, 'g' or 'f'), as a tensor
        [a_0, ..., a_{n-1}] in label order.  Gluino legs are ordered by label (Grassmann sign perm_parity), and
        with gluinos the cyclic order is rotated so that the gluino of largest label closes the recursion."""
        fs = [i for i in order if pattern[i] == 'f']
        o = list(order)
        if fs:
            p = o.index(max(fs))
            o = o[p + 1:] + o[:p + 1]
        T = color_ordered_tensor([self.ks[i] for i in o], [(pattern[i], self.basis(i, pattern[i])) for i in o])
        T = T * perm_parity([i for i in o if pattern[i] == 'f']) * PT_PAIR ** (len(fs) // 2)
        return np.transpose(T, np.argsort(o))


def contract(T, ws):
    """Contract index i of T with the second index of the matrix ws[i], for every leg i."""
    for i, w in enumerate(ws):
        T = np.moveaxis(np.tensordot(w, T, axes=([1], [i])), 0, i)
    return T


def regroup(pattern_l, pattern_r):
    """Sign from moving the right-moving Grassmann labels past the left-moving ones."""
    n = len(pattern_l)
    p = sum((pattern_r[i] == 'f') * (pattern_l[j] == 'f') for i in range(n) for j in range(i + 1, n))
    return (-1) ** p


# ------------------------------------------------------------------------------------------- checks
def momenta_c(rng, n):
    """n random complex null momenta summing to zero (for checks)."""
    if n == 3:
        k0 = rand_null(rng)
        q = rand_null(rng)
        e1 = rand_c(rng, D); e1 = e1 - mdot(e1, k0) / mdot(q, k0) * q
        e2 = rand_c(rng, D); e2 = e2 - mdot(e2, k0) / mdot(q, k0) * q
        a, b, c = mdot(e2, e2), 2 * mdot(e1, e2), mdot(e1, e1)
        k1 = e1 + (-b + np.sqrt(b * b - 4 * a * c)) / (2 * a) * e2
        return [k0, k1, -k0 - k1]
    ks = [rand_null(rng) for _ in range(n - 2)]
    P = -sum(ks)
    q = rand_null(rng)
    lam = mdot(P, P) / (2 * mdot(q, P))
    return ks + [lam * q, P - lam * q]


def calibrate_cs(seed=12345):
    """C_S from cyclic symmetry of A(f1, f2, g3): the gluon closing the recursion (sourced by C_S) against a
    gluino closing it.  Returns (C_S, spread); C_S = -1."""
    rng = np.random.default_rng(seed)
    ks = momenta_c(rng, 3)
    U0, U1 = spinor_basis(ks[0]).T, spinor_basis(ks[1]).T
    q = rand_null(rng)
    Eg = []
    for _ in range(3):
        r = rand_c(rng, D)
        Eg.append(r - mdot(r, ks[2]) / mdot(q, ks[2]) * q)
    Eg = np.array(Eg)
    a_glast = color_ordered_tensor(ks, [('f', U0), ('f', U1), ('g', Eg)], cs=1.0)
    a_flast = color_ordered_tensor([ks[2], ks[0], ks[1]], [('g', Eg), ('f', U0), ('f', U1)], cs=1.0)
    a_flast = np.transpose(a_flast, (1, 2, 0))
    mask = np.abs(a_glast) > 1e-6 * np.abs(a_glast).max()
    r = a_flast[mask] / a_glast[mask]
    return complex(r.mean()), float(np.abs(r - r.mean()).max())
