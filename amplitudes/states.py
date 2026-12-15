"""On-shell external states with small rational components, generated from an integer seed.

    sts = states.make(['graviton', 'B', 'C1', 'C3'], seed=1, theory='IIA')

These are the states of `checks/iia_string_amplitudes/` (the same random streams, so (states, seed) gives the same
momenta and polarisations as the stored comparisons).

Conventions (as in the action tables): eta = diag(-1, +1, ..., +1); a field is A exp(i k.x), so d_m -> i k_m;
tensor indices DOWN; momenta are stored with LOWER components k_m.  Forms are dense antisymmetric arrays (a p-form
is F_{a1..ap} dx^a1 ... dx^ap / p!); potential -> field strength F = i k ^ C with unit-weight wedge
(F_abc = 3 d_[a C_bc]).  Values are exact (Fractions), also available as floats.

Momenta: n null integer vectors (components |k^0| <= 3, spatial support in directions 1..9) with sum zero, every
multi-particle invariant k_S^2 (2 <= |S| <= n-2) nonzero, spanning min(n-1, 9) dimensions.  Each leg has a null
reference vector q (q.k != 0) and polarisations e with e.k = e.q = 0.

IIA states (fields of the IIA action: the metric h = e^{-2 phi/3} g_string, the dilaton phi, B, C1, C3):
  graviton  h = e1 e2 + e2 e1 (traceless, e1.e2 = 0)        dilaton  phi = 1, h = -(1/6) eta (Einstein metric fixed)
  B         B = e1 ^ e2                                     C1       C1 = e,  C3 = e1 ^ e2 ^ e3
IIB states (Einstein-frame metric g, dilaton phi, axion C0, B, C2, C4; P = (d phi + i dC0)/2, G = dC2 - i dB):
  graviton, dilaton (phi = 1), B, as above; C0 (C0 = 1); C2 = e1 ^ e2;
  F5        F5 = (U + *U)/2 with U = i k ^ e1 ^ e2 ^ e3 ^ e4 (self-dual; Hodge star with eps_{0..9} = -1);
  P, Pb     (phi, C0) = (1, -i), (1, +i): P = i k, Pb = 0 (resp. P = 0);
  G, Gb     C2 = e1 ^ e2, B = +i e1 ^ e2 (resp. -i): G = 2 i k ^ e1 ^ e2, Gb = 0 (resp. G = 0).
"""
from fractions import Fraction as F
import itertools
import random

import numpy as np

ETA = (-1,) + (1,) * 9
KINDS = {'IIA': ('graviton', 'dilaton', 'B', 'C1', 'C3'),
         'IIB': ('graviton', 'dilaton', 'B', 'C0', 'C2', 'F5', 'P', 'Pb', 'G', 'Gb')}


def ldot(a, b):
    return sum(ETA[i] * a[i] * b[i] for i in range(10))


def perm_sign(seq):
    s = 1
    seq = list(seq)
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            if seq[i] > seq[j]:
                s = -s
    return s


# ------------------------------------------------------------------------------------------------- momenta
def null_vector(rng, amp=2, dims=range(1, 9)):
    """Small-integer null vector (k^0, ...) = (A + s^2, 2 s a, A - s^2) with A = |a|^2; returned LOWER."""
    while True:
        dims = list(dims)
        special = rng.choice(dims)
        rest = [d for d in dims if d != special]
        nz = rng.randint(1, min(3, len(rest)))
        a = {d: rng.choice([x for x in range(-amp, amp + 1) if x]) for d in rng.sample(rest, nz)}
        s = rng.choice([x for x in range(-amp, amp + 1) if x])
        A = sum(v * v for v in a.values())
        up = [0] * 10
        up[0] = A + s * s
        for d, v in a.items():
            up[d] = 2 * s * v
        up[special] = A - s * s
        if rng.random() < 0.5:
            up = [-x for x in up]
        k = [F(ETA[i] * up[i]) for i in range(10)]
        if any(k[1:9]):
            return k


def _small_nulls(max_energy, dims):
    """All integer null vectors (UPPER) with 0 < k^0 <= max_energy, spatial support in dims, entries |.| <= 2."""
    out = []
    for e in range(1, max_energy + 1):
        for nz in range(1, 5):
            for pos in itertools.combinations(dims, nz):
                for vals in itertools.product((-2, -1, 1, 2), repeat=nz):
                    if sum(v * v for v in vals) == e * e:
                        v = [0] * 10
                        v[0] = e
                        for p_, a in zip(pos, vals):
                            v[p_] = a
                        out.append(tuple(v))
    return out


def _rank(rows):
    m = [[F(x) for x in r] for r in rows]
    r = 0
    for c in range(10):
        piv = next((i for i in range(r, len(m)) if m[i][c]), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        for i in range(len(m)):
            if i != r and m[i][c]:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
    return r


def _generic(ks):
    n = len(ks)
    for r in range(2, n - 1):
        for S in itertools.combinations(range(n), r):
            v = [sum(ks[i][m] for i in S) for m in range(10)]
            if ldot(v, v) == 0:
                return False
    return True


def momenta(n, seed=0, amp=2, dims=range(1, 10), max_energy=3):
    """n null momenta (LOWER, small integers) with sum zero, generic (every k_S^2 != 0, 2 <= |S| <= n-2), spanning
    min(n-1, 9) dimensions: first a direct search among small integer null vectors; fallback: solve the last two
    legs rationally and clear denominators."""
    rng = random.Random(seed)
    nulls = _small_nulls(max_energy, tuple(dims))
    known = set(nulls)
    signed = nulls + [tuple(-a for a in v) for v in nulls]
    for _ in range(2000):
        ks = [rng.choice(signed) for _ in range(n - 2)]
        K = tuple(-sum(c) for c in zip(*ks))
        opts = []
        for q1 in signed:
            q2 = tuple(a - b for a, b in zip(K, q1))
            if q2[0] and (q2 if q2[0] > 0 else tuple(-a for a in q2)) in known:
                opts.append((q1, q2))
        rng.shuffle(opts)
        for q1, q2 in opts[:20]:
            cand = [[F(ETA[m] * v[m]) for m in range(10)] for v in ks + [q1, q2]]
            if _rank(cand) == min(n - 1, 9) and _generic(cand):
                return cand
    for _ in range(100000):
        ks = [null_vector(rng, amp, dims) for _ in range(n - 2)]
        K = [sum(k[m] for k in ks) for m in range(10)]
        q = null_vector(rng, amp, dims)
        if not ldot(K, K) or not ldot(K, q):
            continue
        lam = -ldot(K, K) / (2 * ldot(K, q))
        kl = [lam * x for x in q]
        ks = ks + [kl, [-(a + b) for a, b in zip(K, kl)]]
        den = 1
        for k in ks:
            for x in k:
                den = den * x.denominator // int(np.gcd(den, x.denominator))
        ks = [[x * den for x in k] for k in ks]
        if _rank(ks) == min(n - 1, 9) and _generic(ks):
            return ks
    raise RuntimeError('no generic momenta')


# ------------------------------------------------------------------------------------------------- polarisations
def reference(k, rng, amp=2):
    """A null reference vector q (LOWER) with q_9 = 0 and q.k != 0."""
    while True:
        q = null_vector(rng, amp)
        if ldot(q, k):
            return q


def _transverse(k, q, v):
    kq = ldot(k, q)
    return [kq * v[m] - k[m] * ldot(q, v) - q[m] * ldot(k, v) for m in range(10)]


def polarisations(k, q, count, rng, amp=1):
    """`count` independent small-integer vectors e (LOWER) with e.k = e.q = 0."""
    out = []
    for _ in range(10000):
        if len(out) == count:
            break
        v = [0] * 10
        for m in rng.sample(range(0, 9), rng.randint(1, 3)):
            v[m] = rng.choice([x for x in range(-amp, amp + 1) if x])
        e = [F(x) for x in _transverse(k, q, v)]
        g = 0
        for x in e:
            g = int(np.gcd(g, int(x)))
        if g:
            e = [x / g for x in e]
        if _rank(out + [e, k]) == len(out) + 2:
            out.append(e)
    if len(out) != count:
        raise RuntimeError('no polarisations')
    return out


def orthogonalise(e1, e2):
    """e2' = (e1.e1) e2 - (e1.e2) e1, made primitive: transverse, with e1.e2' = 0 (so e1 e2' + e2' e1 is traceless)."""
    a, b = ldot(e1, e1), ldot(e1, e2)
    if not a:
        raise ArithmeticError('null polarisation')
    v = [a * y - b * x for x, y in zip(e1, e2)]
    L = 1
    for x in v:
        L = L * F(x).denominator // int(np.gcd(L, F(x).denominator))
    v = [F(x) * L for x in v]
    g = 0
    for x in v:
        g = int(np.gcd(g, int(x)))
    v = [x / g for x in v]
    if ldot(e1, v) or not any(v):
        raise ArithmeticError('orthogonalisation')
    return v


# ------------------------------------------------------------------------------------------------- tensors
def wedge(vs, scale=1):
    """scale * (v1 ^ ... ^ vr)_{a1..ar} = scale * sum_perm sign prod_i v_perm(i)[a_i] (unit weight), dense."""
    r = len(vs)
    out = np.zeros((10,) * r, dtype=complex)
    for ix in itertools.combinations(range(10), r):
        val = 0
        for perm in itertools.permutations(range(r)):
            p = perm_sign(perm)
            t = 1
            for i, a in enumerate(ix):
                t *= vs[perm[i]][a]
            val += p * t
        if val:
            for perm in itertools.permutations(range(r)):
                out[tuple(ix[j] for j in perm)] = complex(scale) * float(val) * perm_sign(perm)
    return out


def sym2(e1, e2):
    return np.array([[float(e1[a] * e2[b] + e2[a] * e1[b]) for b in range(10)] for a in range(10)], dtype=complex)


def star5(Fm):
    """Hodge star of a 5-form (dense, lower): (*A)_J = (1/5!) A^I eps_{IJ}, eps_{0..9} = -1."""
    out = np.zeros((10,) * 5, dtype=complex)
    for I in itertools.combinations(range(10), 5):
        v = Fm[I]
        if not v:
            continue
        J = tuple(m for m in range(10) if m not in I)
        val = v * (-1 if 0 in I else 1) * (-perm_sign(I + J))
        for perm in itertools.permutations(range(5)):
            out[tuple(J[j] for j in perm)] += val * perm_sign(perm)
    return out


def d_form(k, C):
    """F = i k ^ C for a dense antisymmetric C (unit weight): F_{a0..ap} = i sum_j (-1)^j k_{aj} C_{a0..^aj..ap}."""
    p = C.ndim
    kk = np.array([complex(x) for x in k])
    out = np.zeros((10,) * (p + 1), dtype=complex)
    for ix in itertools.combinations(range(10), p + 1):
        s = 0
        for j, a in enumerate(ix):
            s += (-1) ** j * kk[a] * C[ix[:j] + ix[j + 1:]]
        if s:
            for perm in itertools.permutations(range(p + 1)):
                out[tuple(ix[i] for i in perm)] = 1j * s * perm_sign(perm)
    return out


# ------------------------------------------------------------------------------------------------- states
def _vec(v):
    a = np.array([complex(x) for x in v])
    return a.real if not a.imag.any() else a


class State:
    """One external leg.  theory 'IIA' or 'IIB'; kind (a label); k: momentum, LOWER components (Fractions, or any
    numbers, complex allowed); q: null reference vector (LOWER; needed only with a dilaton); pot: dict of complex
    numpy arrays with indices down:
      IIA: 'h' (metric h = e^{-2 phi/3} g_string), 'phi', 'B', 'C1', 'C3';
      IIB: 'h' (Einstein-frame metric), 'phi', 'B', 'C0', 'C2', and 'F5' given as its self-dual field strength.
    Missing entries are zero.  Any on-shell plane wave may be given (see amplitude.leg_matrices)."""

    def __init__(self, theory, kind, k, q, pot):
        self.theory, self.kind, self.k, self.pot = theory, kind, list(k), dict(pot)
        self.q = None if q is None else list(q)

    @property
    def kvec(self):
        return _vec(self.k)

    @property
    def qvec(self):
        return _vec(self.q)

    def __repr__(self):
        ks = [int(x) if isinstance(x, F) and x.denominator == 1 else str(x) for x in self.k]
        return f'State({self.theory}:{self.kind}, k={ks})'


def _iia(kind, k, rng):
    q = reference(k, rng)
    pot = {}
    if kind == 'graviton':
        e1, e2 = polarisations(k, q, 2, rng)
        pot['h'] = sym2(e1, orthogonalise(e1, e2))
    elif kind == 'dilaton':
        pot['phi'] = np.array(1.0 + 0j)
        pot['h'] = np.diag([-1.0 / 6 * x for x in ETA]).astype(complex)   # h = e^{-phi/6} g_E, g_E unperturbed
    elif kind == 'B':
        pot['B'] = wedge(polarisations(k, q, 2, rng))
    elif kind == 'C1':
        e = polarisations(k, q, 1, rng)[0]
        pot['C1'] = np.array([float(x) for x in e], dtype=complex)
    elif kind == 'C3':
        pot['C3'] = wedge(polarisations(k, q, 3, rng))
    else:
        raise ValueError(f'unknown IIA state {kind!r}; known: {KINDS["IIA"]}')
    return State('IIA', kind, k, q, pot)


def _iib(kind, k, rng):
    q = reference(k, rng)
    pot = {}
    if kind == 'graviton':
        e1, e2 = polarisations(k, q, 2, rng)
        pot['h'] = sym2(e1, orthogonalise(e1, e2))
    elif kind in ('dilaton', 'C0', 'P', 'Pb'):
        phi, chi = {'dilaton': (1, 0), 'C0': (0, 1), 'P': (1, -1j), 'Pb': (1, 1j)}[kind]
        if phi:
            pot['phi'] = np.array(complex(phi))
        if chi:
            pot['C0'] = np.array(complex(chi))
    elif kind in ('B', 'C2', 'G', 'Gb'):
        w = wedge(polarisations(k, q, 2, rng))
        if kind == 'B':
            pot['B'] = w
        elif kind == 'C2':
            pot['C2'] = w
        else:
            pot['C2'] = w
            pot['B'] = (1j if kind == 'G' else -1j) * w
    elif kind == 'F5':
        es = polarisations(k, q, 4, rng)
        U = wedge([k] + es, 1j)
        pot['F5'] = 0.5 * (U + star5(U))                 # given as its field strength (self-dual)
    else:
        raise ValueError(f'unknown IIB state {kind!r}; known: {KINDS["IIB"]}')
    return State('IIB', kind, k, q, pot)


def make(kinds, seed, theory='IIA', dims=range(1, 10)):
    """States for the given kinds at the momenta of `seed` (the conventions of checks/iia_string_amplitudes).
    dims: the spatial directions the momenta may use (range(1, 9) gives k_9 = 0, for T-duality along x^9)."""
    ks = momenta(len(kinds), seed, dims=dims)
    rng = random.Random(seed * 7919 + 1)
    build = _iia if theory == 'IIA' else _iib
    return [build(kd, k, rng) for kd, k in zip(kinds, ks)]
