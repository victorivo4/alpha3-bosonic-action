"""Tree-level type IIA and type IIB closed-string amplitudes at order zeta(3) alpha'^3, 4 to 8 points.

    python3 -B amplitude.py IIA graviton,graviton,B,B 1        # theory, states, seed
    python3 -B amplitude.py IIB G,Gb,graviton,graviton 3

Formula (Eq. (B.5) of Appendix B of the paper, with the orderings of the kernel used here):
    M_n|_{alpha'^3} = 2 zeta(3) sum_{sigma,rho,tau} At(n-1, n, sigma, 1) S[sigma|rho] Z3[rho|tau] A(1, tau, n-1, n),
with A, At the colour-ordered ten-dimensional SYM tree amplitudes of the two halves of the closed-string states
(Berends-Giele recursion, bg.py), S the field-theory KLT kernel with pivot leg 1 and Z3 the zeta(3) matrix of the
open-superstring amplitudes (zeta3.py); sigma, rho, tau run over the permutations of the legs 2, ..., n-2.  The
program returns the sum without the factor 2 zeta(3) (column `string` of checks/iia_string_amplitudes/).

NS-NS states are products of two gluons, R-R states products of two gluinos.  In type IIB both gluinos have the same
chirality; in type IIA they have opposite chiralities, obtained by reflecting x^9 on one side:
    A_-(k; e, u) = A_+(L k; L e, S u),   L = diag(1, ..., 1, -1),  S = Gamma^9 VOL,  S Gamma^m S^-1 = L^m_n Gamma^n.
The IIA amplitude has two orientations, exchanged by this reflection: 'A2' (left-moving gluinos of negative
chirality) is the orientation of the conventions of the action; 'A' is the other one.

Normalisation.  The amplitude of the action, in the normalisation of the action tables, is string / s_n with
    IIA (action/iia, J8 units):  s_n = 16 x A4 x (KN3/NH2)^(n-4),
    IIB (action/iib, L units):   s_n =      A4 x (KN3/NH2)^(n-4),          KN3 = -8, NH2 = -2, A4 = -1/6.
The constants are fixed at three and four points: string / action is KN3 for the three-point supergravity
amplitude, KN3^2/NH2 = -32 for the four-point one, and A4 for the four-point zeta(3) amplitude (L units; 16 A4 in
J8 units); each further leg
brings one more factor KN3/NH2 = 4, and the same constants are used at every n.  The factor
16 = 6144/384 is the ratio of the prefactors of J8 (zeta(3) alpha'^3 / (384 2 kappa^2)) and of L
(gamma/768 = zeta(3) alpha'^3 / (6144 2 kappa^2)).
R-R states: a field strength F (all ranks summed) corresponds to the bispinor W of physical spinors with
    F_I = -(1/4) sign_I  sum_ab W_ab  u_R,b^T C Gamma^I u_L,a,   sign_I = (-1)^{p(p-1)/2 + [0 in I]},  p = |I|,
over sorted index sets I of rank 2, 4 (IIA) or 1, 3, 5 (IIB).
"""
import itertools
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import bg                       # noqa: E402
import zeta3                    # noqa: E402
import states as ST             # noqa: E402

D = 10
ETA = bg.ETA
KN3, NH2, A4 = -8.0, -2.0, -1.0 / 6.0


def scale(n, theory='IIA'):
    """s_n: string = s_n x (amplitude of the action, in the normalisation of the action tables)."""
    return (16.0 if theory == 'IIA' else 1.0) * A4 * (KN3 / NH2) ** (n - 4)


# ---------------------------------------------------------------------------------- reflection of x^9
LAM = np.diag([1.0] * 9 + [-1.0])
S9 = bg.GAM[9] @ bg.VOL
S9I = np.linalg.inv(S9)
for _m in range(D):
    assert np.allclose(S9 @ bg.GAM[_m] @ S9I, LAM[_m, _m] * bg.GAM[_m])
assert np.allclose(S9 @ bg.CHIRM @ S9I, bg.CHIR)

# ---------------------------------------------------------------------------------- R-R bispinors
RRPROJ = -0.25
EVEN = [I for r in (2, 4) for I in itertools.combinations(range(D), r)]
ODD = [I for r in (1, 3, 5) for I in itertools.combinations(range(D), r)]


def _sign(I):
    return (-1) ** (len(I) * (len(I) - 1) // 2 + (0 in I))


def _cg(I):
    M = bg.CMAT.copy()
    for a in I:
        M = M @ bg.GAM[a]
    return M


_CGE, _SGE = np.array([_cg(I) for I in EVEN]), np.array([_sign(I) for I in EVEN])
_CGO, _SGO = np.array([_cg(I) for I in ODD]), np.array([_sign(I) for I in ODD])


def rr_bispinor(UL, UR, target, iia):
    """8 x 8 W with sum_ab W_ab RRPROJ sign_I u_R,b^T C Gamma^I u_L,a = target_I (I over EVEN or ODD)."""
    CG, SG = (_CGE, _SGE) if iia else (_CGO, _SGO)
    M = SG[:, None, None] * np.einsum('ib,nij,ja->nab', UR, CG, UL)
    M = M.reshape(len(SG), 64) * RRPROJ
    w, *_ = np.linalg.lstsq(M, target, rcond=None)
    err = np.abs(M @ w - target).max() / np.abs(target).max()
    assert err < 1e-8, f'R-R field strength not physical (relative error {err:.1e})'
    return w.reshape(8, 8)


# ---------------------------------------------------------------------------------- kinematics of both sides
class ClosedKin:
    """Left- and right-moving SYM kinematics.  chiral: 'A2' (IIA, left gluinos of negative chirality), 'A' (IIA,
    right gluinos of negative chirality) or 'B' (IIB).  `frame_seed` fixes the random gluon frames (the amplitude
    does not depend on them; the stored comparisons used the seed of the states)."""

    def __init__(self, ks_upper, frame_seed=0, chiral='A2'):
        self.chiral = chiral
        self.ku = [np.asarray(k, dtype=complex) for k in ks_upper]
        self.n = len(self.ku)
        self.flipL, self.flipR = chiral == 'A2', chiral == 'A'
        refl = [LAM @ k for k in self.ku]
        rng = np.random.default_rng
        if chiral == 'A':
            self.L, self.R = bg.Kin(self.ku, rng(frame_seed)), bg.Kin(refl, rng(frame_seed + 1))
        elif chiral == 'A2':
            self.L, self.R = bg.Kin(refl, rng(frame_seed + 1)), bg.Kin(self.ku, rng(frame_seed + 2))
        elif chiral == 'B':
            self.L, self.R = bg.Kin(self.ku, rng(frame_seed)), bg.Kin(self.ku, rng(frame_seed + 1))
        else:
            raise ValueError(chiral)

    def phys_spinors(self, i, side):
        flip = self.flipR if side == 'R' else self.flipL
        return bg.spinor_basis(self.ku[i], bg.CHIRM if flip else bg.CHIR)

    def coeffs(self, i, side, t, v):
        """components of a physical vector / spinor v at k_i in the basis of that side."""
        flip = self.flipR if side == 'R' else self.flipL
        kin = self.R if side == 'R' else self.L
        if flip:
            v = (LAM @ v) if t == 'g' else (S9 @ v)
        return kin.coeffs(i, t, v)

    def nsns(self, i, W_up):
        """bilinear W^{mn} e^L_m e^R_n of the two gluon halves -> matrix on the (left x right) bases."""
        EL = np.array([self.coeffs(i, 'L', 'g', e) for e in np.eye(D)])
        ER = np.array([self.coeffs(i, 'R', 'g', e) for e in np.eye(D)])
        return EL.T @ W_up @ ER

    def rr(self, i, target):
        UL, UR = self.phys_spinors(i, 'L'), self.phys_spinors(i, 'R')
        W = rr_bispinor(UL, UR, target, self.chiral != 'B')
        cL = np.array([self.coeffs(i, 'L', 'f', UL[:, a]) for a in range(8)])
        cR = np.array([self.coeffs(i, 'R', 'f', UR[:, b]) for b in range(8)])
        return cL.T @ W @ cR


def leg_matrices(K, i, st):
    """State -> {(left type, right type): W} with W on (left basis) x (right basis); types 'g' (gluon), 'f' (gluino).
    NS-NS part: W^{mn} = g_E^{mn} + B^{mn} + (phi/2) (eta^{mn} - (k^m q^n + q^m k^n)/k.q), with g_E the
    Einstein-frame metric perturbation (on shell, so only its transverse traceless part contributes), B the B field
    and phi the dilaton; R-R part: the bispinor of the sum of the R-R field strengths (rr_bispinor)."""
    k_low = st.kvec
    k_up = ETA @ k_low
    out = {}
    W = np.zeros((D, D), complex)
    nsns = False
    phi = complex(st.pot['phi']) if 'phi' in st.pot else 0
    if 'h' in st.pot:
        # Einstein-frame metric perturbation; IIA: h = e^{-phi/6} g_E, so g_E = h + (phi/6) eta
        gE = st.pot['h'] + (phi / 6 * ETA if st.theory == 'IIA' else 0)
        if np.abs(gE).max() > 0:
            W += ETA @ gE @ ETA; nsns = True
    if 'B' in st.pot:
        W += ETA @ st.pot['B'] @ ETA; nsns = True
    if 'phi' in st.pot:
        q_up = ETA @ st.qvec
        kq = q_up @ ETA @ k_up
        W += phi * 0.5 * (np.linalg.inv(ETA) - (np.outer(k_up, q_up) + np.outer(q_up, k_up)) / kq)
        nsns = True
    if nsns:
        out['g', 'g'] = K.nsns(i, W)
    comps = EVEN if K.chiral != 'B' else ODD
    Fs = [ST.d_form(st.k, st.pot[name]) for name in ('C0', 'C1', 'C2', 'C3') if name in st.pot]
    if 'F5' in st.pot:
        Fs.append(st.pot['F5'])
    Fs = [F for F in Fs if np.abs(F).max() > 0]
    if Fs:
        out['f', 'f'] = K.rr(i, sum(_embed(F, comps) for F in Fs))
    if not out:
        raise ValueError(f'empty state {st}')
    return out


def _embed(F, comps):
    """dense antisymmetric field strength F (lower) -> vector over the sorted index sets comps."""
    v = np.zeros(len(comps), complex)
    for j, I in enumerate(comps):
        if len(I) == F.ndim:
            v[j] = F[I]
    if np.abs(v).max() == 0 and np.abs(F).max() > 0:
        raise ValueError(f'a rank-{F.ndim} field strength does not belong to this theory')
    return v


# ---------------------------------------------------------------------------------- KLT sum
def _reduce(W, tol=1e-13):
    """W = A B^T with A, B of the smallest numerical rank (singular value decomposition)."""
    U, s, Vh = np.linalg.svd(W)
    r = max(1, int((s > tol * s[0]).sum()))
    return U[:, :r] * s[:r], Vh[:r].T


def closed_pattern(K, pl, pr, ws, Zmat, Smat, perms):
    """sum_{c,b} (Z3^T S)[c,b] <A_L(1, tau_c, n-1, n), A_R(n-1, n, sigma_b, 1)> for one gluon/gluino pattern, each
    leg's state matrix W_i = A_i B_i^T being absorbed into the left (A_i) and right (B_i) basis vectors."""
    n = K.n
    if sum(c == 'f' for c in pl) % 2 or sum(c == 'f' for c in pr) % 2:
        return 0
    redL, redR = [], []
    for i, w in enumerate(ws):
        A, B = _reduce(w)
        redL.append(A.T @ K.L.basis(i, pl[i]))
        redR.append(B.T @ K.R.basis(i, pr[i]))
    Wm = Zmat.T @ Smat if Zmat is not None else Smat
    AR = [_open(K.R, pr, (n - 2, n - 1) + perms[b] + (0,), redR) for b in range(len(perms))]
    val = 0
    for c in range(len(perms)):
        AL = _open(K.L, pl, (0,) + perms[c] + (n - 2, n - 1), redL)
        for b in range(len(perms)):
            if Wm[c, b] != 0:
                val += Wm[c, b] * np.sum(AL * AR[b])
    return bg.regroup(pl, pr) * val


def closed_pattern_full(K, pl, pr, ws, Zmat, Smat, perms):
    """The same sum with the full 8-dimensional bases on every leg (no reduction), in the order of operations
    of the computation that produced the stored comparisons (checks/iia_string_amplitudes): for n <= 6 the
    zeta(3) matrix is applied to the left amplitudes first, for n >= 7 to the kernel (Z3^T S).  Slower and,
    through the cancellations of the KLT sum, usually less accurate than closed_pattern; used to show that the
    stored values are reproduced by the same arithmetic."""
    n = K.n
    if sum(c == 'f' for c in pl) % 2 or sum(c == 'f' for c in pr) % 2:
        return 0
    full_L = [K.L.basis(i, pl[i]) for i in range(n)]
    full_R = [K.R.basis(i, pr[i]) for i in range(n)]
    AR = [bg.contract(_open(K.R, pr, (n - 2, n - 1) + s + (0,), full_R), ws) for s in perms]
    val = 0
    if n <= 6:
        AL = [_open(K.L, pl, (0,) + r + (n - 2, n - 1), full_L) for r in perms]
        if Zmat is not None:
            AL = [sum(Zmat[a, b] * AL[b] for b in range(len(perms))) for a in range(len(perms))]
        for a in range(len(perms)):
            for b in range(len(perms)):
                if Smat[a, b] != 0:
                    val += Smat[a, b] * np.sum(AL[a] * AR[b])
    else:
        Wm = Zmat.T @ Smat if Zmat is not None else Smat
        for c in range(len(perms)):
            AL = _open(K.L, pl, (0,) + perms[c] + (n - 2, n - 1), full_L)
            for b in range(len(perms)):
                if Wm[c, b] != 0:
                    val += Wm[c, b] * np.sum(AL * AR[b])
    return bg.regroup(pl, pr) * val


def _open(kin, pattern, order, bases):
    fs = [i for i in order if pattern[i] == 'f']
    o = list(order)
    if fs:
        p = o.index(max(fs))
        o = o[p + 1:] + o[:p + 1]
    T = bg.color_ordered_tensor([kin.ks[i] for i in o], [(pattern[i], bases[i]) for i in o])
    T = T * bg.perm_parity([i for i in o if pattern[i] == 'f']) * bg.PT_PAIR ** (len(fs) // 2)
    return np.transpose(T, np.argsort(o))


def closed(K, mats, zeta=True, mode='reduced'):
    """The zeta(3) amplitude (zeta=True) or the supergravity amplitude (zeta=False, Z3 -> identity).
    mode 'reduced' (default): closed_pattern; 'full': closed_pattern_full."""
    n, ks = K.n, K.ku
    perms = list(itertools.permutations(tuple(range(1, n - 2))))
    if zeta:
        Zmat, mp = zeta3.matrix(ks)
        assert [tuple(x - 1 for x in p) for p in mp] == perms
    else:
        Zmat = None
    Smat = np.array([[zeta3.kernel(ks, list(s), list(r)) for s in perms] for r in perms], dtype=complex)
    fn = closed_pattern if mode == 'reduced' else closed_pattern_full
    saved = bg.EINSUM_OPTIMIZE
    if mode == 'full':
        bg.EINSUM_OPTIMIZE = 'greedy' if n >= 7 else False
    try:
        tot = 0
        for combo in itertools.product(*[list(m.items()) for m in mats]):
            pl = ''.join(k[0] for k, _ in combo)
            pr = ''.join(k[1] for k, _ in combo)
            tot += fn(K, pl, pr, [w for _, w in combo], Zmat, Smat, perms)
    finally:
        bg.EINSUM_OPTIMIZE = saved
    return tot


def amplitude(sts, chiral=None, frame_seed=0, zeta=True, mode='reduced'):
    """Closed-string amplitude for a list of states.State (string normalisation; divide by scale(n, theory) for the
    normalisation of the action).  chiral defaults to 'A2' for IIA states and 'B' for IIB states."""
    theory = sts[0].theory
    assert all(s.theory == theory for s in sts)
    chiral = chiral or ('A2' if theory == 'IIA' else 'B')
    assert (chiral == 'B') == (theory == 'IIB')
    K = ClosedKin([ETA @ s.kvec for s in sts], frame_seed, chiral)
    return closed(K, [leg_matrices(K, i, s) for i, s in enumerate(sts)], zeta, mode)


def from_seed(theory, kinds, seed, chiral=None, zeta=True, mode='reduced'):
    """The amplitude for (states, seed), as in checks/iia_string_amplitudes/."""
    return amplitude(ST.make(kinds, seed, theory), chiral, frame_seed=seed, zeta=zeta, mode=mode)


if __name__ == '__main__':
    if len(sys.argv) < 4:
        sys.exit(__doc__.split('Formula')[0])
    theory, kinds, seed = sys.argv[1], sys.argv[2].split(','), int(sys.argv[3])
    t0 = time.time()
    sts = ST.make(kinds, seed, theory)
    for s in sts:
        print(' ', s)
    n = len(kinds)
    for ch in (('A2', 'A') if theory == 'IIA' else ('B',)):
        a = amplitude(sts, ch, frame_seed=seed)
        label = {'A2': 'IIA', 'A': 'IIA, other orientation', 'B': 'IIB'}[ch]
        print(f'{label:24s} string = {a.real:.15e} {a.imag:+.15e}i   string / s_{n} = {(a / scale(n, theory)).real:.15e}'
              f' {(a / scale(n, theory)).imag:+.15e}i')
    print(f'({time.time() - t0:.1f} s)')
