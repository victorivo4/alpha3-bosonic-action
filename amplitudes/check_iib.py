"""Checks of the type IIB amplitudes (no stored IIB string values are recomputed here; see README.md).

    python3 -B check_iib.py        # about 1 min; prints the numbers and PASS

 1. NS-NS states (graviton, dilaton, B): the IIB amplitude equals the IIA amplitude (both orientations), at 4 to 6
    points.  The NS-NS amplitudes of the two theories are the same; the chirality of the gluinos does not enter.
 2. Four points: for every choice of states, M_n|zeta(3) / M_sugra is the same function of the momenta,
    -s t u with s = s_12, t = s_23, u = s_13 (s_ij = 2 k_i.k_j), as supersymmetry requires (M_sugra: the same
    double copy with Z3 replaced by the identity, the supergravity amplitude).
 3. U(1) charge (P +2, G +1, Pb -2, Gb -1; graviton, F5 0): the tree-level zeta(3) amplitude with n states has
    total charge q with |q| <= 2(n - 4).  Amplitudes outside this range vanish; they test the relative
    normalisation and phase of the R-R states (C0, C2) and the NS-NS states (dilaton, B) that make up P and G.
    At four points the SL(2) symmetry also gives M(C0, C0, h, h) = M(phi, phi, h, h) and M(C2, C2, h, h) = M(B, B, h, h).
 4. T-duality along x^9 (momenta with k_9 = 0, unit radius): M_IIB(T(states)) = M_IIA(states) (orientation A2),
    with T the linearised Buscher map of the paper's T-duality equations (t_dual below), which includes the
    self-dual five-form F5 = V + *V, V = F4 ^ dx^9.  This tests every IIB R-R field strength (F1, F3, F5) against
    the IIA ones (F2, F4), whose normalisation is fixed by the comparison with the IIA action.
"""
import itertools
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import amplitude as AM     # noqa: E402
import states as ST        # noqa: E402
import zeta3               # noqa: E402

CHARGE = {'P': 2, 'Pb': -2, 'G': 1, 'Gb': -1, 'graviton': 0, 'F5': 0}
Y = 9


def t_dual(s):
    """Linearised T-duality along x^9 (k_9 = 0) of a IIA state to a IIB state, at unit radius and tau = i: the map of
    the T-duality equations of the paper (Buscher rules; R-R: C0 = -C1_9, C2_a9 = C1_a, C2_ab = -C3_ab9,
    F5 = V + *V with V = F4 ^ dx^9 for the part of F4 without a 9 index)."""
    assert s.theory == 'IIA' and s.k[Y] == 0
    p = s.pot
    z1, z2, z3 = np.zeros(10, complex), np.zeros((10, 10), complex), np.zeros((10,) * 3, complex)
    phiA = complex(p.get('phi', 0))
    h, B, C1, C3 = p.get('h', z2), p.get('B', z2), p.get('C1', z1), p.get('C3', z3)
    gSA = h + phiA * 2 / 3 * AM.ETA                        # IIA string-frame metric (h = e^{-2 phi/3} g_string)
    phiB = phiA - gSA[Y, Y] / 2
    gSB, BB = gSA.copy(), B.copy()
    for a in range(Y):
        gSB[a, Y] = gSB[Y, a] = B[a, Y]
        BB[a, Y], BB[Y, a] = gSA[a, Y], -gSA[a, Y]
    gSB[Y, Y] = -gSA[Y, Y]
    g = gSB - phiB / 2 * AM.ETA                            # IIB Einstein frame
    C2 = np.zeros((10, 10), complex)
    for a in range(Y):
        C2[a, Y], C2[Y, a] = C1[a], -C1[a]
        for c in range(Y):
            C2[a, c] = -C3[a, c, Y]
    F4 = ST.d_form(s.k, C3)
    V = np.zeros((10,) * 5, complex)
    for ix in itertools.combinations(range(Y), 4):
        if F4[ix]:
            for perm in itertools.permutations(range(5)):
                full = ix + (Y,)
                V[tuple(full[j] for j in perm)] = F4[ix] * ST.perm_sign(perm)
    pot = {'h': g, 'phi': np.array(phiB), 'C0': np.array(-C1[Y]), 'B': BB, 'C2': C2}
    if np.abs(V).max() > 0:
        pot['F5'] = V + ST.star5(V)
    return ST.State('IIB', 'T(' + s.kind + ')', s.k, s.q, pot)


def amp(theory, kinds, seed, chiral=None, zeta=True):
    return AM.amplitude(ST.make(kinds, seed, theory), chiral, frame_seed=seed, zeta=zeta)


if __name__ == '__main__':
    ok = True
    print('1. NS-NS states: |IIB - IIA| / |IIA|')
    worst = 0
    for kinds, seed in ((['graviton', 'graviton', 'B', 'B'], 1), (['graviton', 'dilaton', 'B', 'B', 'graviton'], 2),
                        (['B', 'B', 'graviton', 'graviton', 'dilaton', 'dilaton'], 3)):
        b = amp('IIB', kinds, seed)
        for ch in ('A2', 'A'):
            a = amp('IIA', kinds, seed, ch)
            d = abs(b - a) / abs(a)
            worst = max(worst, d)
        print(f'   {",".join(kinds):40s} seed {seed}: |M| = {abs(b):.3e}, difference {d:.1e}')
    ok &= worst < 1e-11
    print(f'   largest {worst:.1e}')

    print('2. four points: M_zeta3 / (M_sugra (-s t u)) for different states at the same momenta (seed 3)')
    ratios = []
    for kinds in (['graviton'] * 4, ['G', 'Gb', 'graviton', 'graviton'], ['P', 'Pb', 'G', 'Gb'], ['C0', 'C0', 'C2', 'C2'],
                  ['F5', 'F5', 'graviton', 'dilaton'], ['F5', 'F5', 'F5', 'F5'], ['C2', 'B', 'C0', 'dilaton']):
        sts = ST.make(kinds, 3, 'IIB')
        ks = [AM.ETA @ s.kvec for s in sts]
        s, t, u = zeta3.sij(ks, 0, 1), zeta3.sij(ks, 1, 2), zeta3.sij(ks, 0, 2)
        mz = AM.amplitude(sts, frame_seed=3)
        ms = AM.amplitude(sts, frame_seed=3, zeta=False)
        r = mz / (ms * (-s * t * u))
        ratios.append(r)
        print(f'   {",".join(kinds):30s} |M_zeta3| = {abs(mz):.3e}   ratio = {r.real:.15f} {r.imag:+.1e}i')
    spread = max(abs(r - 1) for r in ratios)
    print(f'   largest |ratio - 1| = {spread:.1e}')
    ok &= spread < 1e-11
    print('   SL(2) at four points (tau = i): M(C0, C0, h, h) = M(phi, phi, h, h), M(C2, C2, h, h) = M(B, B, h, h)')
    for seed in (1, 3, 5):
        for x, y in ((['C0', 'C0'], ['dilaton', 'dilaton']), (['C2', 'C2'], ['B', 'B'])):
            a, b = amp('IIB', x + ['graviton', 'graviton'], seed), amp('IIB', y + ['graviton', 'graviton'], seed)
            d = abs(a - b) / abs(b)
            ok &= d < 1e-11
            print(f'   seed {seed}: {x[0]},{x[1]},h,h vs {y[0]},{y[1]},h,h: |M| = {abs(b):.3e}, difference {d:.1e}')

    print('3. U(1) charge: |M| / (largest allowed |M| at the same momenta)')
    for n, seed, sets in ((4, 5, (['G', 'Gb', 'graviton', 'graviton'], ['P', 'Gb', 'Gb', 'graviton'], ['P', 'Pb', 'F5', 'F5'],
                                  ['G', 'G', 'graviton', 'graviton'], ['P', 'graviton', 'graviton', 'graviton'],
                                  ['P', 'G', 'Gb', 'F5'], ['G', 'G', 'G', 'Gb'])),
                          (5, 6, (['P', 'graviton', 'graviton', 'graviton', 'graviton'], ['G', 'G', 'graviton', 'F5', 'graviton'],
                                  ['P', 'G', 'Gb', 'graviton', 'graviton'],
                                  ['P', 'P', 'graviton', 'graviton', 'graviton'], ['G', 'G', 'G', 'G', 'graviton'],
                                  ['P', 'G', 'G', 'F5', 'graviton'], ['Pb', 'Pb', 'Gb', 'G', 'graviton']))):
        vals = [(kinds, amp('IIB', kinds, seed)) for kinds in sets]
        allowed = [abs(v) for k, v in vals if abs(sum(CHARGE[x] for x in k)) <= 2 * (n - 4)]
        typ = float(max(allowed))
        for kinds, v in vals:
            q = sum(CHARGE[x] for x in kinds)
            want_zero = abs(q) > 2 * (n - 4)
            r = abs(v) / typ
            good = (r < 1e-12) if want_zero else True
            ok &= good
            print(f'   n = {n}, q = {q:+d}: {",".join(kinds):36s} {r:.1e}  ({"must vanish" if want_zero else "allowed"})'
                  f'{"" if good else "  <-- FAIL"}')
    print('4. T-duality along x^9 (k_9 = 0): |M_IIB(T(states)) - M_IIA(states)| / |M_IIA(states)|')
    worst = 0
    for kinds, seed in ((['C1', 'C1', 'graviton', 'graviton'], 1), (['C3', 'C3', 'graviton', 'dilaton'], 1),
                        (['C1', 'C3', 'B', 'graviton'], 3), (['C3', 'C3', 'C3', 'C3'], 4), (['C1', 'C1', 'C3', 'C3', 'graviton'], 1),
                        (['graviton', 'dilaton', 'B', 'C1', 'C3'], 6),
                        (['C3', 'C3', 'graviton', 'graviton', 'dilaton', 'dilaton'], 1)):
        sa = ST.make(kinds, seed, 'IIA', dims=range(1, 9))
        a = AM.amplitude(sa, 'A2', frame_seed=seed)
        b = AM.amplitude([t_dual(s) for s in sa], frame_seed=seed)
        d = abs(b - a) / abs(a)
        worst = max(worst, d)
        print(f'   {",".join(kinds):40s} seed {seed}: |M| = {abs(a):.3e}, difference {d:.1e}')
    ok &= worst < 1e-10
    print('PASS' if ok else 'FAIL')
