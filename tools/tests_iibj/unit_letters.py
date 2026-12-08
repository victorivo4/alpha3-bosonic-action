"""Identities of the letters on a background WITHOUT symmetry in 3 coordinates (not a solution):
 (1) D_[a P_b] = 0;  (2) (D G)_[abcd] = (P ^ Gb)_[abcd];  (3) [D_a, D_b] P_c = R_cdab P^d - 2 i (dQ)_ab P_c;
 (4) nabla_[e R_ab]cd = 0;  (5) R_a[bcd] = 0;  (6) nabla_a of a closed real form: d F3 = 0."""
import sys, itertools
import numpy as np
import sympy as sp
sys.path.insert(0, __file__.rsplit('/', 2)[0])
from iibj import letters as LT, action as AC
X = sp.symbols('t x1 x2 x3 r y1:6', real=True)
t, x1, x2, x3, r = X[:5]
g = sp.zeros(10, 10)
g[0, 0] = -(1 + r ** 2 + x1 / 3)
for i in range(1, 10):
    g[i, i] = 1 + sp.Rational(i, 7) * r + sp.Rational(1, 5) * x1 * r + x2 ** 2 / (i + 1)
g[1, 4] = g[4, 1] = sp.Rational(1, 4) * r
g[2, 3] = g[3, 2] = sp.Rational(1, 5) * x2
phi = sp.Rational(1, 3) * r + x1 * x2 / 4
chi = sp.Rational(1, 2) * r * x2 + x1 ** 2 / 3
C2 = {(1, 2): r * x1, (0, 4): x2 ** 2 + r, (5, 6): x1 * r ** 2, (2, 4): sp.sin(x1)}
B2 = {(1, 4): x2 * r, (0, 2): x1 ** 2, (5, 7): sp.cos(r) * x2, (3, 4): x1 * x2 * r}
def ext(pot):
    out = {}
    for ix in itertools.combinations(range(10), 3):
        v = 0
        for j in range(3):
            rest = ix[:j] + ix[j + 1:]
            v += (-1) ** j * sp.diff(pot.get(rest, 0), X[ix[j]])
        if v != 0:
            out[ix] = v
    return out
bg = LT.Background(X, g, phi=phi, chi=chi, F3=ext(C2), H3=ext(B2))
pt = LT.Point(bg, {t: 0, x1: sp.Rational(1, 3), x2: sp.Rational(-1, 5), r: sp.Rational(1, 2)}, {'R': 1, 'P': 2, 'Pb': 0, 'G': 1, 'Gb': 0})
L = pt.letters()
D = {k: AC.dense(ix, v, ix.shape[1]) for k, (ix, v) in L.items()}
eta = np.diag([-1.0] + [1.0] * 9)
def asym(T, axes):
    out = np.zeros_like(T)
    n = len(axes)
    for p in itertools.permutations(range(n)):
        perm = list(range(T.ndim))
        for i, a in enumerate(axes):
            perm[a] = axes[p[i]]
        out += LT.perm_sign(p) * np.transpose(T, perm)
    return out
rel = lambda a, b: np.abs(a).max() / max(np.abs(b).max(), 1e-300)
P, Pb, G, Gb, R = D[('P', 0)], D[('Pb', 0)], D[('G', 0)], D[('Gb', 0)], D[('R', 0)]
print('(1) D_[a P_b]:', rel(asym(D[('P', 1)], (0, 1)), D[('P', 1)]))
lhs = asym(D[('G', 1)], (0, 1, 2, 3)) / 6            # sum over 24 perms / 3! = 4 D_[a G_bcd] summed = (dG)_abcd
rhs = asym(np.einsum('a,bcd->abcd', P, Gb), (0, 1, 2, 3)) / 6
print('(2) DG - P^Gb:', rel(lhs - rhs, lhs), ' (DG + P^Gb:', rel(lhs + rhs, lhs), ')')
# (3) need dQ in frame: from D P and nabla P?  use the real part: Q is real; test with P's commutator and R only, solving for the U(1) piece
DDP = D[('P', 2)]
comm = DDP - np.transpose(DDP, (1, 0, 2))
curv = np.einsum('cdab,de,e->abc', R, eta, P)
rest = comm - curv                                     # should be -2 i F_ab P_c
Fab = np.einsum('abc,c->ab', rest, np.conj(P)) / np.einsum('c,c->', P, np.conj(P)) / (-2j)
print('(3) [D,D]P - R P = -2i F P:', rel(rest - (-2j) * np.einsum('ab,c->abc', Fab, P), comm), ' F real, antisymmetric:', rel(Fab.imag, Fab), rel(Fab + Fab.T, Fab), ' |F|', np.abs(Fab).max(), ' wrong sign of R:', rel(comm + curv - np.einsum('ab,c->abc', np.einsum('abc,c->ab', comm + curv, np.conj(P)) / np.einsum('c,c->', P, np.conj(P)), P), comm))
print('(4) nabla_[e R_ab]cd:', rel(asym(D[('R', 1)], (0, 1, 2)), D[('R', 1)]))
print('(5) R_a[bcd]:', rel(asym(R, (1, 2, 3)), R), ' pair symmetry:', rel(R - np.transpose(R, (2, 3, 0, 1)), R))
F3s = (G + Gb) / 2                                      # e^{phi/2}(F3 - chi H): not closed; check instead that Gb = conj(G), Pb = conj(P)
print('(6) Gb = conj G, Pb = conj P:', rel(Gb - np.conj(G), G), rel(Pb - np.conj(P), P))
print('sizes', {k: len(v[1]) for k, v in L.items()})
