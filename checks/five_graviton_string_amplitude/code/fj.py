"""Field jets with multi-particle entries, Einstein-frame sugra action, Berends-Giele-type
two-particle currents. Uses jets.py, sym.py and forms.py of this folder.

A configuration is {mask: (k, h, b, phi)}: a plane wave e^{i k x} carried by the marker subset
`mask`, with metric perturbation h_ab (lower), two-form b_ab (lower) and dilaton phi.
Waves have one-bit masks; two-particle currents have two-bit masks.
"""
import sys, os
import numpy as np
import jets, sym
from jets import Jet, inverse, sqrt_det, riemann_jet
from forms import ETA

D = 10
EI = np.linalg.inv(ETA)


def build(n, entries):
    N = 1 << n
    g = np.zeros((N, D, D), complex); g[0] = ETA
    dg = np.zeros((N, D, D, D), complex); ddg = np.zeros((N, D, D, D, D), complex)
    B = np.zeros((N, D, D), complex); dB = np.zeros((N, D, D, D), complex)
    ddB = np.zeros((N, D, D, D, D), complex)
    P = np.zeros(N, complex); dP = np.zeros((N, D), complex); ddP = np.zeros((N, D, D), complex)
    for m, (k, h, b, phi) in entries.items():
        kl = ETA @ k
        if h is not None:
            g[m] += h; dg[m] += 1j * np.einsum('r,ab->rab', kl, h)
            ddg[m] += -np.einsum('r,s,ab->rsab', kl, kl, h)
        if b is not None:
            B[m] += b; dB[m] += 1j * np.einsum('r,ab->rab', kl, b)
            ddB[m] += -np.einsum('r,s,ab->rsab', kl, kl, b)
        if phi is not None and phi != 0:
            P[m] += phi; dP[m] += 1j * kl * phi; ddP[m] += -np.outer(kl, kl) * phi
    J = lambda a: Jet(n, a)
    return dict(g=J(g), dg=J(dg), ddg=J(ddg), B=J(B), dB=J(dB), ddB=J(ddB), P=J(P), dP=J(dP), ddP=J(ddP))


def jexp(x, c):
    """exp(c*x) for a scalar jet x with zero constant term... general: constant handled."""
    n = x.n
    x0 = x.a[0]
    dx = Jet(n, x.a.copy()); dx.a[0] = 0
    out = Jet.const(n, 1.0); term = Jet.const(n, 1.0)
    for m in range(1, n + 1):
        term = term.ein(',->', dx).scale(c / m)
        out = out + term
    return out.scale(np.exp(c * x0))


def geometry(F):
    g, dg, ddg = F['g'], F['dg'], F['ddg']
    gi, Gam, R = riemann_jet(g, dg, ddg)
    F['gi'], F['Gam'], F['Rup'] = gi, Gam, R          # R^r_{s m n}
    F['sg'] = sqrt_det(g)
    dB = F['dB'].a
    H = dB + np.einsum('Sbca->Sabc', dB) + np.einsum('Scab->Sabc', dB)   # H_abc = d_a B_bc + cyc
    # check index placement: dB[S, r, a, b] = d_r B_ab ; H_abc = d_a B_bc + d_b B_ca + d_c B_ab
    Hn = (np.einsum('Sabc->Sabc', dB) + np.einsum('Sbca->Sabc', dB) + np.einsum('Scab->Sabc', dB))
    F['H'] = Jet(g.n, Hn)
    ddB = F['ddB'].a     # [S, s, r, a, b] = d_s d_r B_ab
    dH = ddB + np.einsum('Ssbca->Ssabc', ddB) + np.einsum('Sscab->Ssabc', ddB)  # d_s H_abc
    F['dH'] = Jet(g.n, dH)
    return F


def L0(F, gf=False):
    """Einstein frame: sqrt(g)[R - 1/2 (dphi)^2 - e^{-phi} H^2/12]  (+ flat gauge fixing)."""
    gi, R, sg = F['gi'], F['Rup'], F['sg']
    Rs = gi.ein('sn,sn->', R.ein('msmn->sn'))
    kin = gi.ein('ab,a,b->', F['dP'], F['dP']).scale(-0.5)
    H = F['H']
    H2 = gi.ein('ad,be,cf,abc,def->', gi, gi, H, H)
    L = sg.ein(',->', Rs + kin - jexp(F['P'], -DIL_SIGN).ein(',->', H2).scale(1 / 12))
    if gf:
        L = L + Lgf(F)
    return L


DIL_SIGN = 1.0   # -1: dilaton coupling of the two-form flipped (two-form = C2: -e^{+phi} F^2/12)
GF_B = None   # coefficient of -1/2 (d^a B_ab)^2, fixed in calibrate()


def Lgf(F, cB=None):
    cB = GF_B if cB is None else cB
    n = F['g'].n
    dh = F['dg']                      # d_r h_ab (flat part irrelevant: dg has no constant)
    C = Jet(n, np.einsum('ra,Srab->Sb', EI, dh.a) - 0.5 * np.einsum('ab,Srab->Sr', EI, dh.a))
    out = Jet(n, np.einsum('ab,Sa->Sa', np.eye(D), C.a)).ein('a,b->', C).scale(0)
    out = C.ein('a,b->', C)
    out = Jet(n, np.einsum('...ab->...', np.zeros((1 << n, 1, 1))))
    CC = C.ein('a,b->ab', C).a
    out = Jet(n, -0.5 * np.einsum('ab,Sab->S', EI, CC))
    if cB:
        Cb = Jet(n, np.einsum('ra,Srab->Sb', EI, F['dB'].a))
        CbCb = Cb.ein('a,b->ab', Cb).a
        out = out + Jet(n, -0.5 * cB * np.einsum('ab,Sab->S', EI, CbCb))
    return out


# ---- probe basis: 55 h + 45 b + 1 phi -------------------------------------------------
def probe_basis():
    out = []
    for a in range(D):
        for b in range(a, D):
            h = np.zeros((D, D)); h[a, b] = h[b, a] = 1
            out.append(('h', h))
    for a in range(D):
        for b in range(a + 1, D):
            bb = np.zeros((D, D)); bb[a, b] = 1; bb[b, a] = -1
            out.append(('b', bb))
    out.append(('p', 1.0))
    return out


PB = probe_basis()
NB = len(PB)


def as_entry(k, v):
    t, x = v
    return (k, x if t == 'h' else None, x if t == 'b' else None, x if t == 'p' else None)


def vec_to_entry(k, c):
    h = sum(c[A] * PB[A][1] for A in range(55))
    b = sum(c[A] * PB[A][1] for A in range(55, 100))
    return (k, h, b, c[100])


def wave_entry(k, leg):
    if leg[0] == 'h':
        el = ETA @ leg[1]
        return (k, np.outer(el, el), None, None)
    if leg[0] == 'B':
        el, fl = ETA @ leg[1], ETA @ leg[2]
        return (k, None, np.outer(el, fl) - np.outer(fl, el), None)
    raise ValueError(leg)


def top(L):
    return L.top()
