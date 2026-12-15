"""Two-particle currents of the gauge-fixed Einstein-frame sugra action and on-shell-action amplitudes."""
import numpy as np, itertools, fj
from fj import build, geometry, L0, Lgf, PB, NB, as_entry, vec_to_entry, wave_entry, ETA, EI

def inner(u, v): return np.einsum('ab,cd,ac,bd->', u, v, EI, EI)
M = np.zeros((NB, NB))
for A in range(NB):
    for B in range(NB):
        tA, uA = PB[A]; tB, uB = PB[B]
        if tA == tB == 'h':
            M[A, B] = -0.5 * inner(uA, uB) + 0.25 * np.trace(EI @ uA) * np.trace(EI @ uB)
        elif tA == tB == 'b':
            M[A, B] = -0.5 * inner(uA, uB)
        elif tA == tB == 'p':
            M[A, B] = -1.0
MINV = np.linalg.inv(M)

def current(ki, wi, kj, wj):
    P = ki + kj
    J = np.zeros(NB, complex)
    for B in range(NB):
        F = geometry(build(3, {1: wi, 2: wj, 4: as_entry(-P, PB[B])}))
        J[B] = L0(F).top()
    c = -MINV @ J / (P @ ETA @ P)
    return vec_to_entry(P, c)

def config(ks, legs, with_currents=True):
    n = len(ks)
    ent = {1 << i: wave_entry(ks[i], legs[i]) for i in range(n)}
    if with_currents:
        for i, j in itertools.combinations(range(n), 2):
            ent[(1 << i) | (1 << j)] = current(ks[i], ent[1 << i], ks[j], ent[1 << j])
    return ent

def sugra_amp(ks, legs):
    n = len(ks)
    F = geometry(build(n, config(ks, legs)))
    return (L0(F) + Lgf(F, 1.0)).top()
