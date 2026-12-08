"""Check 3 of conventions/CONVENTIONS.md (section 2.8): the two-derivative type IIA field equations on
whose solutions C10 is valid, checked against the export's two-derivative action.

Action (h frame, the J8 export, CONVENTIONS.md section 2.2), up to the overall 1/2kappa^2:

    S0 = Int d^10x sqrt|h| [ rho R(h) - 1/2 rho^3 |F2|^2 - 1/2 rho |F4|^2 - 1/2 rho^-1 |H|^2 ]
         - 1/6 Int ( B ^ F4 ^ F4 + 2 C3 ^ F4 ^ H ),
    rho = exp(2 phi/3),  F2 = dC1,  H = dB,  F4 = dC3 + B ^ F2,  |F_p|^2 = F.F / p!,
    Int w = Int d^10x w_{0...9}  (coordinates in the order of the orientation, epsilon_{0...9} = +sqrt|h|),
    [nabla_a, nabla_b] V^c = R^c_{dab} V^d,  Ric_bd = R^a_{bad}.

The script builds random polynomial fields in ten dimensions (Lorentzian metric, time first), computes the
Euler-Lagrange expressions of S0 at x = 0 numerically (complex-step derivatives in the jet variables, 4th-order
finite differences in x), and compares them with the equations written in CONVENTIONS.md section 2.8 (the
equations the C10 reduction substitutes: C7/C/eom.py and the eom_rewrite.py it imports):

  Ricci:   R_ab = 2/3 D_aD_b phi + 4/9 D_a phi D_b phi + 1/2 rho^2 F2_ax F2_b^x + 1/4 rho^-2 H_axy H_b^xy
                 + 1/12 F4_axyz F4_b^xyz - 1/36 h_ab rho^-2 H.H - 1/144 h_ab F4.F4
  R:       R = 3/4 rho^2 F2.F2 + 1/48 F4.F4 - 1/12 rho^-2 H.H
  phi:     D^2 phi = -2/3 (D phi)^2 + 3/8 rho^2 F2.F2 + 1/96 F4.F4 - 1/12 rho^-2 H.H
  C1:      D^x F2_xa = -2 D^x phi F2_xa + 1/6 rho^-2 F4_axyz H^xyz
  B:       D^x H_xab = 2/3 D^x phi H_xab + 1/2 rho^2 F4_abxy F2^xy - 1/1152 rho eps_{c1..c8 ab} F4^c1..c4 F4^c5..c8
  C3:      D^x F4_xabc = -2/3 D^x phi F4_xabc + 1/144 rho^-1 eps_{c1..c7 abc} H^c1c2c3 F4^c4..c7

(X.X = full contraction without 1/p!).  The potentials vanish at x = 0 (a gauge choice), so the Euler-Lagrange
expressions there are the gauge-invariant equations; the form equations must equal sqrt|h| rho^k (equation)
with ratio exactly +1 (k = 3, -1, 1 for C1, B, C3), and the Ricci, R and phi lines must be fixed linear
combinations of the metric and dilaton Euler-Lagrange expressions, with the exact coefficients the hand derivation
predicts (checked on two jets).

Run: python3 -B item3_iia_field_equations.py     (about 25 min on 2 cores; numpy only)
"""
import itertools
import math
import multiprocessing
import os

import numpy as np

D = 10
STEP = 1e-30          # complex step
FD = 2e-3             # finite-difference step in x


def perm_sign(p):
    p, s = list(p), 1
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]
            p[i], p[j] = p[j], p[i]
            s = -s
    return s


def partitions(sizes):
    """Ordered partitions of range(10) into sorted blocks of the given sizes, with the sign of the permutation."""
    out = []

    def rec(rest, k, acc):
        if k == len(sizes):
            flat = [i for b in acc for i in b]
            out.append((acc, perm_sign(flat)))
            return
        for c in itertools.combinations(rest, sizes[k]):
            rec([i for i in rest if i not in c], k + 1, acc + [c])
    rec(list(range(D)), 0, [])
    blocks = [np.array([a[0][k] for a in out]).T for k in range(len(sizes))]
    return blocks, np.array([s for _, s in out], float)


PART_244, SIGN_244 = partitions((2, 4, 4))
PART_343, SIGN_343 = partitions((3, 4, 3))


def antisym(t):
    """Full antisymmetrisation (sum over permutations with sign, divided by k!)."""
    k = t.ndim
    out = np.zeros_like(t)
    for p in itertools.permutations(range(k)):
        out = out + perm_sign(p) * np.transpose(t, p)
    return out / math.factorial(k)


class Fields:
    """Random polynomial fields up to cubic order around x = 0."""

    def __init__(self, seed, scale=0.15):
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(D, D)) * 0.3
        h0 = np.diag([-1.0] + [1.0] * 9) + 0.5 * (A + A.T)
        while True:                              # keep the signature (-,+,...,+), time first
            ev = np.linalg.eigvalsh(h0)
            if (ev < 0).sum() == 1 and np.linalg.det(h0[1:, 1:]) > 0 and h0[0, 0] < 0:
                break
            h0 = 0.5 * (h0 + np.diag([-1.0] + [1.0] * 9))
        sym = lambda t: 0.5 * (t + np.swapaxes(t, -1, -2))           # noqa: E731
        self.h = [h0, sym(rng.normal(size=(D, D, D))) * scale,
                  sym(self._symd(rng.normal(size=(D, D, D, D)), 2)) * scale,
                  sym(self._symd(rng.normal(size=(D, D, D, D, D)), 3)) * scale]
        self.phi = [0.3, rng.normal(size=D) * scale, self._symd(rng.normal(size=(D, D)), 2) * scale,
                    self._symd(rng.normal(size=(D, D, D)), 3) * scale]
        # potentials: zero value at x = 0 (gauge), random first, second and third derivatives
        self.C1 = [np.zeros(D), rng.normal(size=(D, D)) * scale, self._symd(rng.normal(size=(D, D, D)), 2) * scale,
                   self._symd(rng.normal(size=(D, D, D, D)), 3) * scale]
        self.B = [np.zeros((D, D))] + [self._symd(antisym_last(rng.normal(size=(D,) * (o + 2)), 2), o) * scale
                                       for o in (1, 2, 3)]
        self.C3 = [np.zeros((D, D, D))] + [self._symd(antisym_last(rng.normal(size=(D,) * (o + 3)), 3), o) * scale
                                           for o in (1, 2, 3)]

    @staticmethod
    def _symd(t, order):
        """Symmetrise the first `order` axes (the derivative axes)."""
        if order < 2:
            return t
        out = np.zeros_like(t)
        for p in itertools.permutations(range(order)):
            out = out + np.transpose(t, list(p) + list(range(order, t.ndim)))
        return out / math.factorial(order)

    @staticmethod
    def _eval(c, x, nder):
        """Value and the first `nder` derivatives at x of f(x) = c0 + c1.x + c2.xx/2 + c3.xxx/6 (derivative axes first)."""
        out = []
        for d in range(nder + 1):
            v = 0
            for o in range(d, len(c)):
                t = c[o]
                for _ in range(o - d):
                    t = np.tensordot(x, t, axes=([0], [0]))
                v = v + t / math.factorial(o - d)
            out.append(v)
        return out

    def jet(self, x):
        h, dh, ddh = self._eval(self.h, x, 2)
        phi = self._eval(self.phi, x, 0)[0]
        C1, dC1 = self._eval(self.C1, x, 1)
        B, dB = self._eval(self.B, x, 1)
        C3, dC3 = self._eval(self.C3, x, 1)
        return dict(h=h.astype(complex), dh=dh.astype(complex), ddh=ddh.astype(complex), phi=complex(phi),
                    C1=C1.astype(complex), dC1=dC1.astype(complex), B=B.astype(complex), dB=dB.astype(complex),
                    C3=C3.astype(complex), dC3=dC3.astype(complex))

    def derivs(self, x):
        """Exact field derivatives at x for the residuals: h, dh, ddh, phi, dphi, ddphi and form strengths with one derivative."""
        return dict(h=self._eval(self.h, x, 2), phi=self._eval(self.phi, x, 2), C1=self._eval(self.C1, x, 2),
                    B=self._eval(self.B, x, 2), C3=self._eval(self.C3, x, 2))


def antisym_last(t, k):
    """Antisymmetrise the last k axes."""
    n = t.ndim
    out = np.zeros_like(t)
    for p in itertools.permutations(range(k)):
        out = out + perm_sign(p) * np.transpose(t, list(range(n - k)) + [n - k + i for i in p])
    return out / math.factorial(k)


def strengths(j):
    """F2, H, F4 (lower, full antisymmetric arrays) from the jets of the potentials."""
    dC1, dB, dC3, B = j['dC1'], j['dB'], j['dC3'], j['B']
    F2 = dC1 - dC1.T
    H = dB + np.transpose(dB, (1, 2, 0)) + np.transpose(dB, (2, 0, 1))
    dc = dC3 - np.transpose(dC3, (1, 0, 2, 3)) + np.transpose(dC3, (1, 2, 0, 3)) - np.transpose(dC3, (1, 2, 3, 0))
    BF = 6 * antisym(np.einsum('ij,kl->ijkl', B, F2))
    return F2, H, dc + BF


def raise_all(T, hinv):
    for _ in range(T.ndim):
        T = np.tensordot(T, hinv, axes=([0], [0]))          # contracts the first axis, appends the raised one at the end
    return T


def riemann(h, dh, ddh):
    """R^c_{dab} with [D_a, D_b] V^c = R^c_{dab} V^d; dh[m, a, b] = d_m h_ab; Ric_bd = R^a_{bad}."""
    hinv = np.linalg.inv(h)
    low = 0.5 * (np.einsum('adb->dab', dh) + np.einsum('bda->dab', dh) - dh)     # Gamma_{d,ab} = (d_a h_db + d_b h_da - d_d h_ab)/2
    Gam = np.einsum('cd,dab->cab', hinv, low)
    dlow = 0.5 * (np.einsum('madb->mdab', ddh) + np.einsum('mbda->mdab', ddh) - ddh)
    dhinv = -np.einsum('ce,mef,fd->mcd', hinv, dh, hinv)
    dGam = np.einsum('mcd,dab->mcab', dhinv, low) + np.einsum('cd,mdab->mcab', hinv, dlow)   # d_m Gamma^c_ab
    R = (np.einsum('acbd->cdab', dGam) - np.einsum('bcad->cdab', dGam)
         + np.einsum('cae,ebd->cdab', Gam, Gam) - np.einsum('cbe,ead->cdab', Gam, Gam))
    return R, hinv, Gam


def lagrangian(j, cs=True):
    h = j['h']
    R, hinv, _ = riemann(h, j['dh'], j['ddh'])
    Rs = np.einsum('abad,bd->', R, hinv)
    rho = np.exp(2 * j['phi'] / 3)
    sq = np.sqrt(-np.linalg.det(h))
    F2, H, F4 = strengths(j)
    n2 = np.sum(F2 * raise_all(F2, hinv)) / 2
    n3 = np.sum(H * raise_all(H, hinv)) / 6
    n4 = np.sum(F4 * raise_all(F4, hinv)) / 24
    L = sq * (rho * Rs - 0.5 * rho ** 3 * n2 - 0.5 * rho * n4 - 0.5 / rho * n3)
    if cs:
        (a, b, c), s = PART_244, SIGN_244
        w1 = np.sum(s * j['B'][a[0], a[1]] * F4[b[0], b[1], b[2], b[3]] * F4[c[0], c[1], c[2], c[3]])
        (a, b, c), s = PART_343, SIGN_343
        w2 = np.sum(s * j['C3'][a[0], a[1], a[2]] * F4[b[0], b[1], b[2], b[3]] * H[c[0], c[1], c[2]])
        L = L - (w1 + 2 * w2) / 6
    return L


def symmetry_orbit(name, ix):
    """All entries of a jet array that are the same variable, with their signs. ix = (derivative axes..., field axes...)."""
    nd = {'h': 0, 'dh': 1, 'ddh': 2, 'C1': 0, 'dC1': 1, 'B': 0, 'dB': 1, 'C3': 0, 'dC3': 1}[name]
    der, fld = ix[:nd], ix[nd:]
    out = {}
    for pd in set(itertools.permutations(der)):
        if name.lstrip('d') == 'h':
            for pf in set(itertools.permutations(fld)):
                out[pd + pf] = 1
        else:
            for p in itertools.permutations(range(len(fld))):
                out[pd + tuple(fld[i] for i in p)] = perm_sign(p)
    return out


def partial(j, name, ix, cs=True):
    """d L / d (jet variable) by complex step."""
    jj = dict(j)
    arr = jj[name].copy()
    for k, s in symmetry_orbit(name, ix).items():
        arr[k] = arr[k] + 1j * STEP * s
    jj[name] = arr
    return lagrangian(jj, cs).imag / STEP


def d1(f, mu):
    e = np.zeros(D)
    e[mu] = FD
    return (-f(2 * e) + 8 * f(e) - 8 * f(-e) + f(-2 * e)) / (12 * FD)


def euler_lagrange(F, field, ix, cs=True):
    """EL expression at x = 0 for one independent component `ix` (sorted) of a field."""
    z = np.zeros(D)
    val = partial(F.jet(z), field, ix, cs)
    for mu in range(D):
        val -= d1(lambda x: partial(F.jet(x), 'd' + field, (mu,) + ix, cs), mu)
    if field == 'h':
        for mu in range(D):
            for nu in range(mu, D):
                g = lambda x: partial(F.jet(x), 'ddh', (mu, nu) + ix, cs)     # noqa: E731
                val += d1(lambda y: d1(lambda x: g(x + y), nu), mu)
    return val


def eps_contract(T1, T2, k1, k2, free):
    """eps_{c1..c(k1+k2) free...} T1^{c1..ck1} T2^{...} (upper T1, T2; lower epsilon with eps_{0..9} = +1) as a dense
    antisymmetric array in the free indices.  Done through: (T1 ^ T2 ^ e_free)_{0..9} with wedge-component counting."""
    nf = 10 - k1 - k2
    out = np.zeros((D,) * nf, complex)
    blocks, signs = partitions((k1, k2, nf))
    a, b, c = blocks
    v = signs * T1[tuple(a)] * T2[tuple(b)] * math.factorial(k1) * math.factorial(k2)
    for n in range(len(v)):
        free_ix = tuple(c[:, n])
        for p in itertools.permutations(range(nf)):
            out[tuple(free_ix[i] for i in p)] += perm_sign(p) * v[n]
    return out


def residuals(F):
    """The stated equations (CONVENTIONS.md 2.8) at x = 0, lower indices, as left side minus right side."""
    z = np.zeros(D)
    dd = F.derivs(z)
    h, dh, ddh = [np.asarray(t, float) for t in dd['h']]
    R4, hinv, Gam = riemann(h, dh, ddh)
    Ric = np.einsum('abad->bd', R4)
    Rs = np.sum(Ric * hinv)
    phi, dphi, ddphi = dd['phi']
    rho = math.exp(2 * phi / 3)
    sq = math.sqrt(-np.linalg.det(h))
    Hess = ddphi - np.einsum('cab,c->ab', Gam, dphi)
    box = np.sum(hinv * Hess)
    dphi2 = dphi @ hinv @ dphi
    j = F.jet(z)
    F2, H, F4 = [np.real(t) for t in strengths(j)]
    F2u, Hu, F4u = raise_all(F2, hinv), raise_all(H, hinv), raise_all(F4, hinv)
    s2, s3, s4 = np.sum(F2 * F2u), np.sum(H * Hu), np.sum(F4 * F4u)
    F2F2 = np.einsum('ax,bx->ab', F2, np.einsum('bx,xy->by', F2, hinv))
    HH = np.einsum('axy,bxy->ab', H, np.einsum('bxy,xu,yv->buv', H, hinv, hinv))
    F4F4 = np.einsum('axyz,bxyz->ab', F4, np.einsum('bxyz,xu,yv,zw->buvw', F4, hinv, hinv, hinv))
    res = {}
    res['Ricci'] = Ric - (2 / 3 * Hess + 4 / 9 * np.outer(dphi, dphi) + 0.5 * rho ** 2 * F2F2 + 0.25 / rho ** 2 * HH
                          + F4F4 / 12 - h * s3 / (36 * rho ** 2) - h * s4 / 144)
    res['R'] = Rs - (0.75 * rho ** 2 * s2 + s4 / 48 - s3 / (12 * rho ** 2))
    res['phi'] = box - (-2 / 3 * dphi2 + 3 / 8 * rho ** 2 * s2 + s4 / 96 - s3 / (12 * rho ** 2))
    # covariant divergences D^x X_{x...} from the exact second derivatives of the potentials
    C1, dC1, ddC1 = dd['C1']
    B, dB, ddB = dd['B']
    C3, dC3, ddC3 = dd['C3']
    # first derivatives of the field strengths at 0 (potentials vanish at 0, so dF4 = d(dC3) + dB ^ F2)
    dF2 = ddC1 - np.swapaxes(ddC1, 1, 2)                                                            # [m, i, j]
    dH = ddB + np.transpose(ddB, (0, 2, 3, 1)) + np.transpose(ddB, (0, 3, 1, 2))
    ddc = (ddC3 - np.transpose(ddC3, (0, 2, 1, 3, 4)) + np.transpose(ddC3, (0, 2, 3, 1, 4))
           - np.transpose(ddC3, (0, 2, 3, 4, 1)))
    dF4 = ddc + np.stack([6 * antisym(np.einsum('ij,kl->ijkl', dB[m], F2)) for m in range(D)])
    def nabla(dT, T):
        """D_m T_{a...} = d_m T - Gamma^c_{m a_k} T_{..c..}."""
        out = dT.copy()
        for k in range(T.ndim):
            t = np.tensordot(Gam, T, axes=([0], [k]))          # [m, a_k, rest without k]
            t = np.moveaxis(t, 1, k + 1)
            out = out - t
        return out
    div = lambda dT, T: np.tensordot(hinv, nabla(dT, T), axes=([0, 1], [0, 1]))     # noqa: E731  D^x T_{x...}
    ndphi = hinv @ dphi
    res['C1'] = (div(dF2, F2) + 2 * np.tensordot(ndphi, F2, axes=([0], [0]))
                 - np.einsum('axyz,xyz->a', F4, Hu) / (6 * rho ** 2))
    epsFF = eps_contract(F4u, F4u, 4, 4, 2) * sq
    res['B'] = (div(dH, H) - 2 / 3 * np.tensordot(ndphi, H, axes=([0], [0]))
                - 0.5 * rho ** 2 * np.einsum('abxy,xy->ab', F4, F2u) + rho / 1152 * epsFF)
    epsHF = eps_contract(Hu, F4u, 3, 4, 3) * sq
    res['C3'] = (div(dF4, F4) + 2 / 3 * np.tensordot(ndphi, F4, axes=([0], [0])) - epsHF / (144 * rho))
    src = dict(C1=np.abs(np.einsum('axyz,xyz->a', F4, Hu) / (6 * rho ** 2)).max(), B=np.abs(rho / 1152 * epsFF).max(),
               C3=np.abs(epsHF / (144 * rho)).max())
    return res, dict(h=h, hinv=hinv, rho=rho, sq=sq, src=src,
                     size=dict(Ricci=np.abs(Ric).max(), R=abs(Rs), phi=abs(box), C1=np.abs(div(dF2, F2)).max(),
                               B=np.abs(div(dH, H)).max(), C3=np.abs(div(dF4, F4)).max()))


def _metric_el(seed, a, b):
    return euler_lagrange(Fields(seed), 'h', (a, b), cs=False)


def run(seed):
    F = Fields(seed)
    res, info = residuals(F)
    hinv, rho, sq = info['hinv'], info['rho'], info['sq']
    report = {}
    # forms: EL^{indices} must equal sqrt|h| rho^k (residual with raised indices), ratio exactly 1
    for field, rank, k in (('C1', 1, 3), ('B', 2, -1), ('C3', 3, 1)):
        up = raise_all(res[field], hinv)
        worst, size = 0.0, 0.0
        for ix in itertools.combinations(range(D), rank):
            el = euler_lagrange(F, field, ix)
            expect = sq * rho ** k * up[ix]
            worst = max(worst, abs(el - expect))
            size = max(size, abs(expect), abs(el))
        report[field] = worst / size
        print(f'  {field}: max |EL - sqrt|h| rho^{k} (equation)| / max size = {worst / size:.1e}'
              f'   (the source term {"F4.H" if field == "C1" else "with epsilon"} alone is {info["src"][field] / info["size"][field]:.2f}'
              f' of the divergence term)', flush=True)
    # metric and dilaton
    E = np.zeros((D, D))
    pairs = [(a, b) for a in range(D) for b in range(a, D)]
    with multiprocessing.Pool(min(len(pairs), os.cpu_count() or 1)) as pool:
        values = pool.starmap(_metric_el, [(seed, a, b) for a, b in pairs])
    for (a, b), v in zip(pairs, values):
        E[a, b] = E[b, a] = v / (1 if a == b else 2)                     # symmetric dS/dh_ab
    jj = F.jet(np.zeros(D))
    jj['phi'] = jj['phi'] + 1j * STEP
    Ephi = lagrangian(jj, cs=False).imag / STEP
    h = info['h']
    Elow = h @ E @ h / (sq * rho)                  # lower indices, per sqrt|h| rho
    trE = np.sum(hinv * Elow)
    Ed = Ephi / (sq * rho)
    # The derivation (CONVENTIONS.md 2.8) predicts, with E_ab the metric EL expression lowered and divided by
    # sqrt|h| rho, trE its trace and Ed the dilaton EL expression divided by sqrt|h| rho:
    #   Ricci line = -E_ab + h_ab (trE/9 + Ed/12),   scalar line = (3/2) Ed,   phi line = -trE/6 + Ed.
    pred = dict(Ricci=-Elow + h * (trE / 9 + Ed / 12), R=1.5 * Ed, phi=-trE / 6 + Ed)
    sz = info['size']
    for k in ('Ricci', 'R', 'phi'):
        report[k] = np.abs(pred[k] - res[k]).max() / sz[k]
        print(f'  {k}: max |stated equation - predicted combination of the EL expressions| / size = {report[k]:.1e}')
    return report


if __name__ == '__main__':
    reports = []
    for seed in (1, 2):
        print(f'jet {seed}:', flush=True)
        reports.append(run(seed))
    worst = max(v for r in reports for v in r.values())
    print(f'largest relative deviation: {worst:.1e}')
    print('PASS' if worst < 1e-6 else 'FAIL')
