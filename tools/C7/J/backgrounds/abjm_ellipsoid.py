"""The ABJM solution on the supersymmetric ellipsoid filling (Martelli-Passias-Sparks, arXiv:1110.6400), type IIA.

Eleven dimensions (abjm_squashing/README.md and uplift.py on c7/final; R7 = k = 1, so rho = 1, constant dilaton):

    ds^2_11 = (1/4) g4 + ds^2(S^7) + A eta_R + A^2 / 4,
    G = -(3i/8) vol4 + (i/4) *F ^ d eta_R,   *F = -F (anti-self-dual),

g4 = H^4 of curvature -1 in MPS coordinates (x, y, Psi, Phi), 1 < x < s < y,
    e^0 = (dPsi + y^2 dPhi)/a, e^1 = (dPsi + x^2 dPhi)/b, e^2 = a dx, e^3 = b dy,
    a^2 = (y^2 - x^2)/((x^2 - 1)(s^2 - x^2)), b^2 = (y^2 - x^2)/((y^2 - 1)(y^2 - s^2)),  vol4 = (x^2 - y^2) dx dy dPsi dPhi,
graviphoton A = t (s^2 - 1)/(2 (x + y)) (dPsi - x y dPhi)  (t = 1 is the physical solution; the family in t is a
solution for every t, since an anti-self-dual Maxwell field has no stress tensor), f = t (s^2 - 1)/(2 (x + y)^2).
S^7: Z_i = sqrt(p_i) e^{i(psi + alpha_i)} (i = 1, 2, 3), Z_4 = sqrt(p4) e^{i psi}, p4 = 1 - p1 - p2 - p3;
R-symmetry weights (1, 1, -1, -1): eta_R = u dpsi + p1 dalpha1 + p2 dalpha2 - p3 dalpha3, u = p1 + p2 - p3 - p4.

Reduced on psi: h = 10d part, rho^2 = g_psi,psi, C1 = g_psi,mu / rho^2, G = F4 + H ^ (dpsi + C1).  G is imaginary on
this Euclidean section; build() returns the REAL forms H_r, F4_r with H = i H_r, F4 = i F4_r, and a sector with k
three- and four-forms is multiplied afterwards by i^k (physics/abjm_squashing.py).
"""
import itertools

import sympy as sp

x, y, Psi, Phi = sp.symbols('x y Psi Phi', positive=True)
p1, p2, p3 = sp.symbols('p1 p2 p3', positive=True)
a1, a2, a3 = sp.symbols('alpha1 alpha2 alpha3')
psi = sp.Symbol('psi')
coordinates = [x, y, Psi, Phi, p1, p2, p3, a1, a2, a3]
dilaton = 0
ALL = coordinates + [psi]                     # 11d coordinates; psi last (index 10)


def _perm_sign(seq):
    seq = list(seq)
    sgn = 1
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                sgn = -sgn
    return sgn


def wedge(A, B):
    out = {}
    for ia, va in A.items():
        for ib, vb in B.items():
            if set(ia) & set(ib):
                continue
            idx = ia + ib
            key = tuple(sorted(idx))
            out[key] = out.get(key, 0) + _perm_sign(idx) * va * vb
    return {k: v for k, v in out.items() if v != 0}


def d(form):
    out = {}
    for idx, v in form.items():
        for c, s in enumerate(ALL):
            dv = sp.diff(v, s)
            if dv == 0 or c in idx:
                continue
            full = (c,) + idx
            key = tuple(sorted(full))
            out[key] = out.get(key, 0) + _perm_sign(full) * dv
    return {k: sp.simplify(v) for k, v in out.items() if sp.simplify(v) != 0}


def add(*forms, scale=None):
    out = {}
    for i, f in enumerate(forms):
        c = 1 if scale is None else scale[i]
        for k, v in f.items():
            out[k] = out.get(k, 0) + c * v
    return {k: v for k, v in out.items() if v != 0}


def build(s, t):
    """(string metric, dilaton, C1, H_r, F4_r, f) for squashing s and graviphoton amplitude t."""
    s, t = sp.sympify(s), sp.sympify(t)
    p4 = 1 - p1 - p2 - p3
    asq = (y ** 2 - x ** 2) / ((x ** 2 - 1) * (s ** 2 - x ** 2))
    bsq = (y ** 2 - x ** 2) / ((y ** 2 - 1) * (y ** 2 - s ** 2))
    N = 11
    g = sp.zeros(N, N)
    # (1/4) g4 = (1/4) [ (dPsi + y^2 dPhi)^2 / a^2 + (dPsi + x^2 dPhi)^2 / b^2 + a^2 dx^2 + b^2 dy^2 ]
    g[0, 0] += asq / 4
    g[1, 1] += bsq / 4
    for v, c in (((1, y ** 2), 1 / asq), ((1, x ** 2), 1 / bsq)):
        coef = [v[0], v[1]]
        for i in range(2):
            for j in range(2):
                g[2 + i, 2 + j] += coef[i] * coef[j] * c / 4
    # S^7: sum_a dp_a^2/(4 p_a) + p_a dphi_a^2, phi_i = psi + alpha_i, phi_4 = psi
    ps = [p1, p2, p3]
    for i in range(3):
        g[4 + i, 4 + i] += 1 / (4 * ps[i])
        for j in range(3):
            g[4 + i, 4 + j] += 1 / (4 * p4)
    one_forms = []                                          # p_a (dpsi + dalpha_a)^2: vectors in (alpha1..3, psi)
    for i in range(3):
        vec = {7 + i: 1, 10: 1}
        one_forms.append((ps[i], vec))
    one_forms.append((p4, {10: 1}))
    for w, vec in one_forms:
        for i, ci in vec.items():
            for j, cj in vec.items():
                g[i, j] += w * ci * cj
    # A eta_R + A^2 / 4
    A = {2: t * (s ** 2 - 1) / (2 * (x + y)), 3: -t * x * y * (s ** 2 - 1) / (2 * (x + y))}
    u = p1 + p2 - p3 - p4
    eta = {10: u, 7: p1, 8: p2, 9: -p3}
    for i, ai in A.items():
        for j, ej in eta.items():
            g[i, j] += ai * ej / 2
            g[j, i] += ai * ej / 2
        for j, aj in A.items():
            g[i, j] += ai * aj / 4
    g = g.applyfunc(sp.simplify)
    rho2 = g[10, 10]
    C1 = {(i,): sp.simplify(g[i, 10] / rho2) for i in range(10) if sp.simplify(g[i, 10]) != 0}
    h = sp.Matrix(10, 10, lambda i, j: sp.simplify(g[i, j] - g[i, 10] * g[j, 10] / rho2))
    rho = sp.sqrt(rho2)
    assert sp.simplify(rho2 - 1) == 0, rho2                  # R7 = k = 1: rho = 1, constant dilaton
    # G_r = -(3/8) vol4 + (1/4) (*F) ^ d eta_R,  *F = -F
    Aform = {(i,): v for i, v in A.items()}
    F = d(Aform)
    starF = {k: -v for k, v in F.items()}
    etaform = {(i,): v for i, v in eta.items()}
    vol4 = {(0, 1, 2, 3): x ** 2 - y ** 2}
    G = add(vol4, wedge(starF, d(etaform)), scale=[-sp.Rational(3, 8), sp.Rational(1, 4)])
    # G = F4 + H ^ (dpsi + C1):  H = components of G with psi (last), F4 = G without psi - H ^ C1
    H = {}
    for k, v in G.items():
        if 10 in k:
            assert k[-1] == 10
            H[k[:-1]] = v                                    # G_{abc psi} dx^abc ^ dpsi
    F4 = {k: v for k, v in G.items() if 10 not in k}
    F4 = add(F4, wedge(H, C1), scale=[1, -1])
    sym = lambda form: {tuple(coordinates[i] for i in k): sp.simplify(v) for k, v in form.items() if sp.simplify(v) != 0}   # noqa: E731
    f = t * (s ** 2 - 1) / (2 * (x + y) ** 2)
    return rho * h, 0, sym(C1), sym(H), sym(F4), f


def point(xv, yv, u):
    """A point with x, y given and the CP3 position at moment map u (p1 = p2 = (1+u)/4, p3 = p4 = (1-u)/4)."""
    q = (1 + sp.sympify(u)) / 4
    return {x: sp.sympify(xv), y: sp.sympify(yv), p1: q, p2: q, p3: (1 - sp.sympify(u)) / 4}


S_DEFAULT, T_DEFAULT = 2, 1
metric, _, C1, H, F4, _f = build(S_DEFAULT, T_DEFAULT)
points = [point(sp.Rational(3, 2), 3, 0)]
