"""Does a background solve the two-derivative equations of type IIA at a point?

    python3 -B -m C7.J.onshell BACKGROUND.py [--point r=1,...]

The C10 action (action/iia/c10) is the J8 action reduced with these equations: it is the alpha'^3 action
only on their solutions.  This file answers the question numerically, independently of the tables and of the
engine's frame: the ten-dimensional fields are lifted to eleven dimensions,

    ds^2 = h + rho^2 (dy + C1)^2,   G = F4 + H ^ (dy + C1),     h = exp(-2 phi/3) g,  rho = exp(2 phi/3),

(dF4 = H ^ F2, the convention of the tables) and the equations of eleven-dimensional supergravity are
evaluated at the point from the Taylor coefficients of the fields to second order (in the coordinates given,
with y added):

    Einstein:  R_MN = (1/12) (G_MPQR G_N^PQR - (1/12) g_MN G^2)
    Maxwell:   nabla_M G^MNPQ = -s/2 * (G ^ G)^NPQ     (the dual of G ^ G; s = +1 or -1 by orientation)

Only the field strengths are used (C1 in the gauge C1 = 0 at the point).  `residuals` returns the largest
component of each equation in an orthonormal frame and the size of its largest term (for Einstein: of the
two parts of the Ricci tensor and of the stress of G); `solves` says whether every equation holds to 1e-8
of that size.  When G ^ G does not vanish the Maxwell equation is tried with
both signs, and with +-i for a Euclidean section with imaginary flux, and the report says which one holds.
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import sympy as sp

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from C7.J import background as G                                       # noqa: E402
from C7.J import floating                                              # noqa: E402

TOLERANCE = 1e-8


def jets(bg, point):
    """Value, first and second derivatives at the point of h [10, 10], phi and the field strengths
    {label: {sorted indices: (value, gradient [10], hessian [10, 10])}} (hessians only where needed)."""
    at_sym = {s: sp.sympify(point[s]) if s in point else sp.Integer(0) for s in bg.x}
    used = set().union(*(e.free_symbols for e in list(bg.h_plain) + [bg.phi] + [v for comp in bg.forms.values() for v in comp.values()]))
    active = [s for s in bg.x if s in used]
    B = G.Basis(len(active), 2)
    ex = floating.FExpand(B, {s: complex(sp.N(v, 30)) for s, v in at_sym.items()}, active)
    place = [bg.x.index(s) for s in active]
    unit = lambda *vs: B.index[tuple(sum(int(v == w) for w in vs) for v in range(len(active)))]      # noqa: E731

    def jet(e):
        s = ex(e)
        value, grad, hess = s[0], np.zeros(10, complex), np.zeros((10, 10), complex)
        for i, a in enumerate(place):
            grad[a] = s[unit(i)]
            for j, b in enumerate(place):
                hess[a, b] = s[unit(i, j)] * (2 if i == j else 1)
        return value, grad, hess

    h = np.zeros((10, 10), complex); dh = np.zeros((10, 10, 10), complex); ddh = np.zeros((10, 10, 10, 10), complex)
    for a in range(10):
        for b in range(a, 10):
            if bg.h_plain[a, b] != 0:
                v, g1, g2 = jet(bg.h_plain[a, b])
                h[a, b] = h[b, a] = v
                dh[:, a, b] = dh[:, b, a] = g1
                ddh[:, :, a, b] = ddh[:, :, b, a] = g2
    forms = {label: {ix: jet(v) for ix, v in comp.items() if all(ix[k] < ix[k + 1] for k in range(len(ix) - 1))} for label, comp in bg.forms.items()}
    return h, dh, ddh, jet(bg.phi), forms


def antisymmetric(comp, rank, dim):
    """Dense antisymmetric array from {sorted indices: number}."""
    out = np.zeros((dim,) * rank, complex)
    for ix, v in comp.items():
        for perm in itertools.permutations(range(rank)):
            out[tuple(ix[k] for k in perm)] = G.core_sign(perm) * v
    return out


def ricci(g, dg, ddg):
    """Ricci tensor, its two parts (derivatives of the connection; products of two connections), the Christoffel
    symbols and the inverse metric at a point, from the metric, dg[c, a, b] = d_c g_ab and ddg[c, d, a, b]."""
    ginv = np.linalg.inv(g)
    dginv = -np.einsum('ma,cab,bn->cmn', ginv, dg, ginv)
    low = 0.5 * (np.einsum('nmp->mnp', dg) + np.einsum('pmn->mnp', dg) - np.einsum('mnp->mnp', dg))          # Gamma_{m, np}
    dlow = 0.5 * (np.einsum('rnmp->rmnp', ddg) + np.einsum('rpmn->rmnp', ddg) - np.einsum('rmnp->rmnp', ddg))  # d_r Gamma_{m, np}
    gamma = np.einsum('mq,qnp->mnp', ginv, low)
    dgamma = np.einsum('rmq,qnp->rmnp', dginv, low) + np.einsum('mq,rqnp->rmnp', ginv, dlow)                  # d_r Gamma^m_np
    first = np.einsum('mnmq->nq', np.einsum('pmnq->mnpq', dgamma) - np.einsum('qmnp->mnpq', dgamma))           # R^m_{nmq}, the two parts
    second = np.einsum('mnmq->nq', np.einsum('mpr,rnq->mnpq', gamma, gamma) - np.einsum('mqr,rnp->mnpq', gamma, gamma))
    return first + second, (first, second), gamma, ginv


def residuals(bg, point=None):
    """The equations at the point: {'einstein': (largest component, size of the largest term), 'maxwell': ...,
    'gg': size of G ^ G, 'sign': the sign s for which the Maxwell equation holds (0: G ^ G vanishes or neither),
    'worst': the largest residual relative to its size, 'solves': bool}."""
    h, dh, ddh, (phi, dphi, ddphi), forms = jets(bg, point or {})
    s0 = np.exp(4 * phi / 3)                                           # rho^2 and its derivatives
    ds = s0 * (4 / 3) * dphi
    dds = s0 * ((4 / 3) * ddphi + (16 / 9) * np.outer(dphi, dphi))
    F = antisymmetric({ix: v[0] for ix, v in forms['F2'].items()}, 2, 10)
    dF = np.zeros((10, 10, 10), complex)                               # dF[c, a, b] = d_c F_ab
    for c in range(10):
        dF[c] = antisymmetric({ix: v[1][c] for ix, v in forms['F2'].items()}, 2, 10)
    dA = 0.5 * F                                                       # dA[a, b] = d_a A_b in the gauge A_b = x^a F_ab / 2 + x^a x^c d_c F_ab / 3
    ddA = (dF + np.einsum('acb->cab', dF)) / 3                         # ddA[c, a, b] = d_c d_a A_b
    D = 11
    g = np.zeros((D, D), complex); dg = np.zeros((D, D, D), complex); ddg = np.zeros((D, D, D, D), complex)
    g[:10, :10] = h; g[10, 10] = s0
    dg[:10, :10, :10] = dh
    dg[:10, :10, 10] = s0 * dA; dg[:10, 10, :10] = s0 * dA
    dg[:10, 10, 10] = ds
    ddg[:10, :10, :10, :10] = ddh + s0 * (np.einsum('ca,db->cdab', dA, dA) + np.einsum('da,cb->cdab', dA, dA))
    mixed = np.einsum('c,da->cda', ds, dA) + np.einsum('d,ca->cda', ds, dA) + s0 * ddA
    ddg[:10, :10, :10, 10] = mixed; ddg[:10, :10, 10, :10] = mixed
    ddg[:10, :10, 10, 10] = dds
    ric, parts, gamma, ginv = ricci(g, dg, ddg)
    # G and its first derivatives
    H3 = {ix: v[0] for ix, v in forms['H'].items()}
    comp = {ix: v[0] for ix, v in forms['F4'].items()}
    comp.update({ix + (10,): v for ix, v in H3.items()})
    G4 = antisymmetric(comp, 4, D)
    dG4 = np.zeros((D, D, D, D, D), complex)
    H = antisymmetric(H3, 3, 10)
    for e in range(10):
        comp = {ix: v[1][e] for ix, v in forms['F4'].items()}
        Bv = dA[e]                                                     # (H ^ d_e A)_abcd
        for a, b, c, d in itertools.combinations(range(10), 4):
            w = H[a, b, c] * Bv[d] - H[a, b, d] * Bv[c] + H[a, c, d] * Bv[b] - H[b, c, d] * Bv[a]
            if w != 0:
                comp[(a, b, c, d)] = comp.get((a, b, c, d), 0) + w
        comp.update({ix + (10,): v[1][e] for ix, v in forms['H'].items()})
        dG4[e] = antisymmetric(comp, 4, D)
    cov = dG4.copy()                                                   # nabla_M G_NPQR
    for slot in range(4):
        letters = 'npqr'
        new = letters[:slot] + 's' + letters[slot + 1:]
        cov -= np.einsum(f'sm{letters[slot]},{new}->m{letters}', gamma, G4)
    Gup = np.einsum('npqr,nN,pP,qQ,rR->NPQR', G4, ginv, ginv, ginv, ginv)
    plain = np.einsum('mn,mnpqr->pqr', ginv, dG4)                     # the part without the connection
    div = np.einsum('mn,mnpqr->pqr', ginv, cov)                        # nabla^N G_NPQR
    stress = np.einsum('mpqr,nPQR,pP,qQ,rR->mn', G4, G4, ginv, ginv, ginv) / 12 - g * np.einsum('npqr,npqr->', G4, Gup) / 144
    einstein = ric - stress
    # the dual of G ^ G with lower indices: Y_NPQ = sqrt|g| eps_{NPQ I J} G^I G^J, I and J sorted
    root = np.sqrt(abs(np.linalg.det(g)))
    nonzero = [(ix, Gup[ix]) for ix in itertools.combinations(range(D), 4) if abs(Gup[ix]) > 0]
    Y = np.zeros((D, D, D), complex)
    for (I, x), (J, y) in itertools.product(nonzero, nonzero):
        if set(I) & set(J):
            continue
        rest = tuple(k for k in range(D) if k not in I and k not in J)
        for perm in itertools.permutations(range(3)):
            npq = tuple(rest[k] for k in perm)
            Y[npq] += G.core_sign(tuple(int(k) for k in np.argsort(np.argsort(npq + I + J)))) * root * x * y
    # an orthonormal frame, to measure components
    w, v = np.linalg.eigh(g.real)
    E = v / np.sqrt(np.abs(w))[None, :]                                # E[M, a]

    def top(t):                                                        # the largest frame component
        for axis in range(t.ndim):
            t = np.moveaxis(np.tensordot(t, E, axes=([axis], [0])), -1, axis)
        return float(np.abs(t).max())

    size_e = max(top(parts[0]), top(parts[1]), top(stress))            # the terms of the Einstein equation
    size_m = max(top(plain), top(div - plain), 0.5 * top(Y))
    out = {'einstein': (top(einstein), size_e), 'gg': 0.5 * top(Y)}
    best, sign = top(div), 0
    if out['gg'] > TOLERANCE * max(size_m, 1e-300):
        for s in (1, -1, 1j, -1j):                                      # +-i: a Euclidean section with imaginary G
            r = top(div + 0.5 * s * Y)
            if r < best:
                best, sign = r, s
    out['maxwell'], out['sign'] = (best, size_m), sign
    out['worst'] = max(out['einstein'][0] / size_e if size_e else 0.0, best / size_m if size_m else 0.0)
    out['solves'] = bool(out['worst'] < TOLERANCE)
    return out


def describe(report):
    e, m = report['einstein'], report['maxwell']
    text = 'solves' if report['solves'] else 'does NOT solve'
    extra = f"; G ^ G is not zero, the Maxwell equation holds with the Chern-Simons factor {report['sign']}" if report['sign'] else ''
    return (f"{text} the two-derivative equations at this point (Einstein: {e[0]:.1e} of {e[1]:.1e}; Maxwell: {m[0]:.1e} of {m[1]:.1e}{extra})")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('background', type=Path)
    ap.add_argument('--point', action='append')
    a = ap.parse_args(argv)
    bg, points = G.load(a.background)
    if a.point:
        names = {str(s): s for s in bg.x}
        points = [{names[k.strip()]: sp.sympify(v) for k, v in (item.split('=') for item in text.split(','))} for text in a.point]
    for point in points:
        shown = ', '.join(f'{k} = {v}' for k, v in point.items()) or 'the origin'
        print(f'{bg.name} at {shown}: {describe(residuals(bg, point))}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
