"""String-frame quartic block of Wulff 2406 (1.6), normalized to unit t8t8 R^4:
    sqrt(g_s) e^{-2 Phi} [ t8t8 calR^4 - 1/4 Delta8' calR^4 ]
(Wulff: (1/4!) t8t8 calR^4 + (1/(4 4!)) (eps8eps8)' calR^4 with (eps8eps8)' = -Delta8', times 24).
calR_{abcd} = R_{abcd} + 1/2 H_{[a|ce} H_{|b]}^e_d - nabla_[a H_b]cd ; g_s = e^{Phi/2} g_E.
Evaluated as a jet (all nonlinearities and two-particle currents included); returns the top coefficient.
"""
import numpy as np, itertools
from fj import Jet, jexp, riemann_jet, sqrt_det, inverse, ETA, D

# Each 4-cycle and its reverse with weight 4: the slots are only g-antisymmetric (not eta-antisymmetric)
# at nonlinear orders, so the multilinear form must be symmetrized explicitly.
STRUCT = [(4, [(0, 1, 2, 3)]), (4, [(0, 2, 1, 3)]), (4, [(0, 2, 3, 1)]),
          (4, [(0, 3, 2, 1)]), (4, [(0, 3, 1, 2)]), (4, [(0, 1, 3, 2)]),
          (-2, [(0, 1), (2, 3)]), (-2, [(0, 2), (1, 3)]), (-2, [(0, 3), (1, 2)])]
LET = 'abcdefghijklmnopqrstuvwxyz'
T_SPECS = []
for cl, L in STRUCT:
    for cr, R in STRUCT:
        lin, lout, rin, rout = {}, {}, {}, {}
        n = 0
        for cyc in L:
            for p, s in enumerate(cyc):
                lin[s] = LET[n + p]; lout[s] = LET[n + (p + 1) % len(cyc)]
            n += len(cyc)
        for cyc in R:
            for p, s in enumerate(cyc):
                rin[s] = LET[n + p]; rout[s] = LET[n + (p + 1) % len(cyc)]
            n += len(cyc)
        T_SPECS.append((cl * cr, ','.join(lin[s] + lout[s] + rin[s] + rout[s] for s in range(4)) + '->'))


def t8t8_mixed(Qs):
    """Qs: four arrays Q[a,e,c,f] = X_{a b c d} g^{be} g^{df} (pair1: a low, e up; pair2: c low, f up)."""
    return sum(c * np.einsum(spec, *Qs, optimize=True) for c, spec in T_SPECS)


E_SPECS = None
def e_specs(prime):
    out = []
    low = 'abcdefgh'
    for s in itertools.permutations(range(8)):
        if not all(s[2 * i] < s[2 * i + 1] for i in range(4)):
            continue
        if prime and any(s[2 * i] in (2 * i, 2 * i + 1) or s[2 * i + 1] in (2 * i, 2 * i + 1) for i in range(4)):
            continue
        inv = sum(1 for i in range(8) for j in range(i + 1, 8) if s[i] > s[j])
        out.append(((-1) ** inv, ','.join(low[2 * i] + low[2 * i + 1] + low[s[2 * i]] + low[s[2 * i + 1]] for i in range(4)) + '->'))
    return out
E_PRIME = e_specs(True)
E_FULL = e_specs(False)

def delta8(Us, specs=None):
    """Us[a,b,e,f] = X_{a b}^{e f} (first pair down, second pair up). Delta^{a1..a8}_{b1..b8} contraction."""
    specs = E_PRIME if specs is None else specs
    return 16 * sum(sg * np.einsum(sp, *Us, optimize=True) for sg, sp in specs)


def string_frame(F):
    n = F['g'].n
    e = jexp(F['P'], 0.5)                       # e^{Phi/2}
    g, dg, ddg, dP, ddP = F['g'], F['dg'], F['ddg'], F['dP'], F['ddP']
    gs = e.ein(',ab->ab', g)
    dgs = e.ein(',rab->rab', dg) + e.ein(',r,ab->rab', dP, g).scale(0.5)
    ddgs = (e.ein(',srab->srab', ddg) + e.ein(',sr,ab->srab', ddP, g).scale(0.5)
            + e.ein(',s,rab->srab', dP, dg).scale(0.5) + e.ein(',r,sab->srab', dP, dg).scale(0.5)
            + e.ein(',s,r,ab->srab', dP, dP, g).scale(0.25))
    return gs, dgs, ddgs


def calR(F):
    gs, dgs, ddgs = string_frame(F)
    gi, Gam, Rup = riemann_jet(gs, dgs, ddgs)
    Rlow = gs.ein('ar,rbcd->abcd', Rup)
    H, dH = F['H'], F['dH']
    # nabla_s H_abc = d_s H_abc - Gam^e_sa H_ebc - Gam^e_sb H_aec - Gam^e_sc H_abe
    nH = dH - Gam.ein('esa,ebc->sabc', H) - Gam.ein('esb,aec->sabc', H) - Gam.ein('esc,abe->sabc', H)
    N = Jet(gs.n, 0.5 * (nH.a - np.einsum('Sbacd->Sabcd', nH.a)))         # nabla_[a H_b]cd
    HH = H.ein('ace,ef,bfd->abcd', gi, H)                                   # H_{a c e} g^{ef} H_{b f d}
    HHs = Jet(gs.n, 0.5 * (HH.a - np.einsum('Sbacd->Sabcd', HH.a)))        # H_[a|ce H_|b]^e_d
    calR = Rlow + HHs.scale(0.5) - N
    W = sqrt_det(gs).ein(',->', jexp(F['P'], -2.0))
    return calR, gi, W, dict(Rlow=Rlow, N=N, HHs=HHs, gi=gi, Gam=Gam, nH=nH)


DPHI_A = 0.5   # nabla Y uses e^{-phi/2}(nabla H - DPHI_A dphi H); 0.5 = plain nabla of Y

def calR_einstein(F):
    """Einstein-frame variant: calR = R(g_E) + 1/2 Y_[a|ce Y_|b]^e_d - nabla_[a Y_b]cd with Y = e^{-phi/2} H,
    weight sqrt(g_E) e^{-3 phi/2}.  (Same as calR at phi = 0.)"""
    gi, Gam, Rup = F['gi'], F['Gam'], F['Rup']
    g = F['g']
    Rlow = g.ein('ar,rbcd->abcd', Rup)
    e = jexp(F['P'], -0.5)
    H, dH, dP = F['H'], F['dH'], F['dP']
    Y = e.ein(',abc->abc', H)
    dY = e.ein(',sabc->sabc', dH) - e.ein(',s,abc->sabc', dP, H).scale(DPHI_A)
    nY = dY - Gam.ein('esa,ebc->sabc', Y) - Gam.ein('esb,aec->sabc', Y) - Gam.ein('esc,abe->sabc', Y)
    N = Jet(g.n, 0.5 * (nY.a - np.einsum('Sbacd->Sabcd', nY.a)))
    YY = Y.ein('ace,ef,bfd->abcd', gi, Y)
    YYs = Jet(g.n, 0.5 * (YY.a - np.einsum('Sbacd->Sabcd', YY.a)))
    cal = Rlow + YYs.scale(0.5) - N
    W = F['sg'].ein(',->', jexp(F['P'], -1.5))
    return cal, gi, W, dict(Rlow=Rlow, N=N, HHs=YYs, gi=gi, Gam=Gam, nH=nY)


def partitions(mask, k):
    """Unordered set partitions of the bit set `mask` into k nonempty blocks."""
    bits = [1 << i for i in range(16) if mask >> i & 1]
    def rec(rest, blocks):
        if not rest:
            if len(blocks) == k:
                yield list(blocks)
            return
        first, others = rest[0], rest[1:]
        for b in range(len(blocks)):
            blocks[b] |= first
            yield from rec(others, blocks)
            blocks[b] &= ~first
        if len(blocks) < k:
            blocks.append(first)
            yield from rec(others, blocks)
            blocks.pop()
    yield from rec(bits, [])


def quartic_top(F, eps_coeff=-0.25, prime=True, frame='string'):
    calRj, gi, W, _ = (calR if frame == 'string' else calR_einstein)(F)
    n = F['g'].n
    full = (1 << n) - 1
    Q = calRj.ein('abcd,be,df->aecf', gi, gi)     # t8 slots
    U = calRj.ein('abcd,ce,df->abef', gi, gi)     # Delta slots
    specs = E_PRIME if prime else E_FULL
    total = 0
    for S in range(1, full + 1):
        Wc = W.a[full ^ S]
        if not np.any(Wc):
            continue
        acc = 0
        for blocks in partitions(S, 4):
            acc += 24 * (t8t8_mixed([Q.a[b] for b in blocks]) + eps_coeff * delta8([U.a[b] for b in blocks], specs))
        total += Wc * acc
    return total
