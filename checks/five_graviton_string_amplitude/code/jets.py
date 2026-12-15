"""Multilinear plane-wave jets: on-shell contact values of local Lagrangians.

A Jet holds coefficients over subsets of n nilpotent markers eps_i (eps_i^2=0);
the field configuration is a sum of plane waves eps_i * pol_i * e^{ik_i x}
evaluated at x=0. With sum k_i = 0 total derivatives drop, so the coefficient
of eps_1...eps_n in L(x=0) is the n-point contact amplitude (on-shell action
convention: no i's, no symmetry factors).
"""
import numpy as np
from forms import ETA

D = 10


class Jet:
    def __init__(self, n, arr):
        self.n, self.a = n, arr          # arr shape (2^n, ...)

    @staticmethod
    def const(n, x):
        x = np.asarray(x, complex)
        a = np.zeros((1 << n,) + x.shape, complex)
        a[0] = x
        return Jet(n, a)

    def __add__(self, o):
        return Jet(self.n, self.a + (o.a if isinstance(o, Jet) else o))
    __radd__ = __add__

    def __sub__(self, o):
        return Jet(self.n, self.a - (o.a if isinstance(o, Jet) else o))

    def __neg__(self):
        return Jet(self.n, -self.a)

    def scale(self, c):
        return Jet(self.n, self.a * c)

    def ein(self, spec, *others):
        """Generalized product: einsum over tensor indices, subset convolution over markers."""
        jets = (self,) + others
        n = self.n
        N = 1 << n
        out = None
        def rec(k, mask_used, factors):
            nonlocal out
            if k == len(jets):
                val = np.einsum(spec, *[f for f, _ in factors])
                S = mask_used
                if out is None:
                    out_arr = np.zeros((N,) + np.shape(val), complex)
                    out = out_arr
                out[S] += val
                return
            for T in range(N):
                if T & mask_used:
                    continue
                if not np.any(jets[k].a[T]):
                    continue
                rec(k + 1, mask_used | T, factors + [(jets[k].a[T], T)])
        rec(0, 0, [])
        if out is None:
            shape = np.shape(np.einsum(spec, *[j.a[0] for j in jets]))
            out = np.zeros((N,) + shape, complex)
        return Jet(n, out)

    def top(self):
        return self.a[(1 << self.n) - 1]


def inverse(g):
    """Series inverse of a matrix jet g = g0 + dg (dg nilpotent)."""
    n = g.n
    g0inv = np.linalg.inv(g.a[0])
    dg = Jet(n, g.a.copy()); dg.a[0] = 0
    out = Jet.const(n, g0inv)
    term = Jet.const(n, g0inv)
    for _ in range(n):
        term = term.ein('ab,bc,cd->ad', Jet.const(n, g0inv), dg).scale(-1).ein('ab,bc->ac', Jet.const(n, np.eye(D)) ) if False else \
            Jet.const(n, -g0inv).ein('ab,bc,cd->ad', dg, term)
        out = out + term
    return out


def sqrt_det(g):
    """sqrt(-det g) as a jet via exp(1/2 tr log(eta^-1 g))."""
    n = g.n
    eta_inv = np.linalg.inv(g.a[0])
    X = Jet.const(n, eta_inv).ein('ab,bc->ac', Jet(n, np.concatenate([np.zeros_like(g.a[:1]), g.a[1:]])))
    # log(1+X) = X - X^2/2 + X^3/3 ...
    logm = Jet.const(n, np.zeros((D, D)))
    P = Jet.const(n, np.eye(D))
    for m in range(1, n + 1):
        P = P.ein('ab,bc->ac', X)
        logm = logm + P.scale((-1) ** (m + 1) / m)
    tr = logm.ein('aa->')
    out = Jet.const(n, 1.0)
    term = Jet.const(n, 1.0)
    for m in range(1, n + 1):
        term = term.ein(',->', tr.scale(0.5)).scale(1.0 / m)
        out = out + term
    s0 = np.sqrt(-np.linalg.det(g.a[0]))
    return out.scale(s0)


def metric_jets(ks, hs):
    """g, dg[r,a,b] = d_r g_ab, ddg[r,s,a,b] for g = eta + sum eps_i h_i e^{ik_i x}."""
    n = len(ks)
    N = 1 << n
    g = np.zeros((N, D, D), complex); g[0] = ETA
    dg = np.zeros((N, D, D, D), complex)
    ddg = np.zeros((N, D, D, D, D), complex)
    for i, (k, h) in enumerate(zip(ks, hs)):
        if h is None:
            continue
        kl = ETA @ k
        g[1 << i] = h
        dg[1 << i] = 1j * np.einsum('r,ab->rab', kl, h)
        ddg[1 << i] = -np.einsum('r,s,ab->rsab', kl, kl, h)
    return Jet(n, g), Jet(n, dg), Jet(n, ddg)


def riemann_jet(g, dg, ddg):
    """Returns ginv, Gamma^l_mn, R^r_{s m n} (project convention)."""
    n = g.n
    gi = inverse(g)
    # Gamma_{k m n} = 1/2 (d_m g_kn + d_n g_km - d_k g_mn)
    Gl = Jet(n, 0.5 * (np.einsum('mkn->kmn', dg.a.transpose(0, 1, 2, 3)[..., :, :, :].reshape(dg.a.shape)[:, :, :, :]) if False else
                       0.5 * (dg.a.transpose(0, 2, 1, 3) + dg.a.transpose(0, 2, 3, 1) - dg.a)))
    # dg.a[:, r, a, b] = d_r g_ab ; want Gl[k,m,n] = 1/2(d_m g_kn + d_n g_km - d_k g_mn)
    a = dg.a
    Gl = Jet(n, 0.5 * (np.einsum('Smkn->Skmn', a) + np.einsum('Snkm->Skmn', a) - a))
    Gam = gi.ein('lk,kmn->lmn', Gl)
    # d_s Gamma_{k m n}
    b = ddg.a  # [S, s, r, a, b] = d_s d_r g_ab
    dGl = Jet(n, 0.5 * (np.einsum('Ssmkn->Sskmn', b) + np.einsum('Ssnkm->Sskmn', b) - b))
    # d_s ginv^{lk} = - ginv^{la} d_s g_ab ginv^{bk}
    dgi = gi.ein('la,sab,bk->slk', dg, gi).scale(-1)
    dGam = dgi.ein('slk,kmn->slmn', Gl) + gi.ein('lk,skmn->slmn', dGl)   # d_s Gamma^l_mn
    # R^r_{s m n} = d_m Gam^r_{n s} - d_n Gam^r_{m s} + Gam^r_{m l} Gam^l_{n s} - Gam^r_{n l} Gam^l_{m s}
    t1 = Jet(n, np.einsum('Smrns->Srsmn', dGam.a))
    t2 = Jet(n, np.einsum('Snrms->Srsmn', dGam.a))
    t3 = Gam.ein('rml,lns->rsmn', Gam)
    t4 = Gam.ein('rnl,lms->rsmn', Gam)
    R = t1 - t2 + t3 - t4
    return gi, Gam, R
