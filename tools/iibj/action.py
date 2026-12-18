"""The IIB alpha'^3 Lagrangian (operator normalisation: 768 W for the Weyl^4 term; tree weight e^{-3 phi/2}
and sqrt|g_E| NOT included) on the letters of iibj.letters.

Sources (name, origin, terms in the shared format (coeff, ((letter, ders, idx), ...), eps)):
  low<w>:<object>       the 4-6 field objects in scheme U (and W(C,T) at 7), gates.lower.objects('U') (the W(C,T) pieces come expanded,
                        with the Weyl tensor as letter 'C')
  macro8:W(C,T)         the F5^8 part of W(C,T): the AAAA rows with A -> B (evaluated from the tensor B)
  seven:<name>          seven-field term lists (gates.ladder.seven_field_objects)
  eight:<sector>        the coefficients on the sectors' basis columns (98 targets)
  eight+:<sector>       the 16 further eight-field sectors (EXTRA8; loaded by default)
  extra:<name>          further term lists given by path; the F5^8 term list is added by default (iibj/data/)
  sevenfit:<sector>     seven-field sectors stored as basis terms times a coefficient vector solved from the T-duality
                        equations (labels: action/iib/FORMAT.md)
"""
import gzip
import json
import os
import sys
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

# Companion repository: the action is read from action/iib/ (iibj/repo_action.py) unless the environment variable
# IIBJ_NUMIIB names the build tree of the computation it was assembled from (not part of this repository); then the
# original loaders below are used, with IIBJ_RESULTS the folder of the solved coefficients (coefficients.txt per sector).
NUMIIB = Path(os.environ['IIBJ_NUMIIB']) if os.environ.get('IIBJ_NUMIIB') else None
if NUMIIB is not None:
    for _p in (NUMIIB, NUMIIB / 'lower7', NUMIIB / 'solve'):
        if str(_p) not in sys.path:
            sys.path.insert(0, str(_p))
RESULTS = Path(os.environ.get('IIBJ_RESULTS') or Path(__file__).resolve().parents[1])
from . import contract as S      # noqa: E402
from . import prec as PR         # noqa: E402


BUNDLE = None


def _bundle():
    """env IIBJ_BUNDLE = gz pickle written by iibj/export_bundle.py (the full action as plain Python data, complex double
    coefficients, plus the W(C,T) macros): lets the evaluator run without the build tree."""
    global BUNDLE
    import os
    import pickle
    if BUNDLE is None and os.environ.get('IIBJ_BUNDLE'):
        BUNDLE = pickle.load(gzip.open(os.environ['IIBJ_BUNDLE']))
    if BUNDLE is None and NUMIIB is None:          # companion repository: the stored action (action/iib/)
        from . import repo_action
        BUNDLE = {'srcs': repo_action.sources(), 'w5_macros4': repo_action.w5_macros(), 'repo': True}
    return BUNDLE


DATA = Path(__file__).resolve().parent / 'data'
# the F5^8 term list (iibj/data/)
F5X8 = os.environ.get('IIBJ_F5X8', str(DATA / 'F5x8_D0_U_exact_terms_filing.txt'))
DEFAULT_EXTRA = [('F5x8', F5X8, 'real_as_is')]


# The 16 further eight-field sectors (build tree only; in this repository they are read from action/iib).  The 7-term
# F5^8 solution and P^4 F5^4 (all zero) are NOT loaded: iibj takes F5^8 from the F5^8 term list plus the full W(C,T),
# and the 7-term F5^8 solution already contains the four-T piece of W(C,T) (loading both would count it twice).
EXTRA8 = ['PPPPPbPbPbPb', 'PPPPbPbPbPbPb', 'PPPbPbPbPbPbPb', 'PbPbPbPbGGGG', 'PbPbPbPbGGGGb', 'PbPbPbPbGGGbGb',
          'GbGbGbGbGbGbGbGb', 'PGGGGGGF5', 'PPbPbPbGbGbGbGb', 'PPbPbPbPbPbGGb', 'PPPGGGGbF5', 'PPPPGGbF5F5', 'PPPPPbGGF5',
          'PPPPPGbGbF5', 'PPPPPPbF5F5', 'PbPbGGbGbGbGbGb']


def extra8_terms(sector):
    """terms of one of the EXTRA8 sectors: the exact coefficients on the sector's basis (md5 checked against the header)"""
    import hashlib
    from data import contact
    tp = next((RESULTS / 'extra8-texts').glob(f'*__{sector}_columns.txt'))
    lines = open(RESULTS / sector / 'coefficients.txt').read().splitlines()
    head = ' '.join(l for l in lines if l.startswith('#'))
    want = head.split('(md5 ')[1].split(')')[0]
    got = hashlib.md5(open(tp, 'rb').read()).hexdigest()
    if got != want:
        raise ValueError(f'{sector}: column text md5 {got} != {want} in coefficients.txt')
    t = contact.text(str(tp))
    if t.conj is None:          # dense8_cols texts: the eight-field column-text rule, as for exact8_cols
        t = contact.text(str(tp), conj='real_half' if t.self_conjugate else 'add_cc')
    coef = [Fraction(l.strip()) for l in lines if l.strip() and not l.startswith('#')]
    assert len(coef) == t.n_cols, sector
    return [(c * r, f, ep) for k, r in enumerate(coef) if r for (c, f, ep) in t.lagrangian(k)]


def sources(extra=(), eight=True, seven=True, maxwave=7, default_extra=True, extra8=True):
    """the action as a list of (name, origin, terms).  default_extra: add the F5^8 term list (and any other term list in
    DEFAULT_EXTRA) unless `extra` already holds the same text: same name, same path or same file content (md5)."""
    if _bundle() is not None:
        if not BUNDLE.get('repo'):
            return list(BUNDLE['srcs'])
        # the stored action, with the same switches as the build-tree loader below
        def keep(name):
            kind = name.split(':')[0]
            if kind.startswith('low') and int(kind[3:]) > maxwave:
                return False
            if kind in ('eight', 'eight+') and not eight or kind == 'eight+' and not extra8:
                return False
            if kind in ('seven', 'sevenfit') and not seven:
                return False
            if kind == 'extra' and not default_extra and not any(name == 'extra:' + e[0] for e in extra):
                return False
            return True
        srcs = [s for s in BUNDLE['srcs'] if keep(s[0])]
        names = {n for n, _, _ in srcs}
        for name, path, conj in extra:          # a term list given by path that is not already in the stored action
            if 'extra:' + name in names or any(_same_text((name, path, conj), e) for e in DEFAULT_EXTRA):
                continue
            raise ValueError(f'extra text {name}: reading further term lists needs the build tree (IIBJ_NUMIIB)')
        return srcs
    extra = list(extra)
    if default_extra:
        extra += [e for e in DEFAULT_EXTRA if not any(_same_text(e, x) for x in extra)]
    return _sources(extra, eight, seven, maxwave, extra8)


def _md5(path):
    import hashlib
    try:
        return hashlib.md5(open(path, 'rb').read()).hexdigest()
    except OSError:
        return None


def _same_text(a, b):
    """two extra entries (name, path, conj) carry the same term list: same name, same file, or same md5"""
    if a[0] == b[0]:
        return True
    if os.path.abspath(str(a[1])) == os.path.abspath(str(b[1])):
        return True
    ma, mb = _md5(a[1]), _md5(b[1])
    return ma is not None and ma == mb


def _sources(extra=(), eight=True, seven=True, maxwave=7, extra8=True):
    from gates import lower, ladder
    from data import contact, r4
    import replica as RP
    out = []
    for o in lower.objects('U', maxwave):
        out.append(('low%d:%s' % (o['wave'], o['name']), '', o['terms']))
    if seven:
        objs, missing = ladder.seven_field_objects(None)
        for o in objs:
            out.append(('seven:' + o['name'], '', o['terms']))
    if eight:
        for e in json.load(open(NUMIIB / 'solve' / 'cluster' / 'roster.json'))['sectors']:
            if e['kind'] != 'target':
                continue
            t = contact.text(str(NUMIIB / e['text_path']))
            from fractions import Fraction as Q
            coef = [Q(l.strip()) for l in open(RESULTS / e['sector'] / 'coefficients.txt') if l.strip() and not l.startswith('#')]
            assert len(coef) == t.n_cols and t.md5 == e['md5'], e['sector']
            terms = [(c * r, f, ep) for k, r in enumerate(coef) for (c, f, ep) in t.lagrangian(k)]
            out.append(('eight:%s' % e['sector'], '', terms))
    if eight and extra8:
        for sec in EXTRA8:
            out.append(('eight+:%s' % sec, '', extra8_terms(sec)))
    if seven:      # seven-field sectors stored as basis terms times a solved coefficient vector (the 'sevenfit' sources)
        from fractions import Fraction as Q
        sr = json.load(open(NUMIIB / 'solve' / 'cluster' / 'roster.json'))['sectors']
        rep = json.load(open(NUMIIB / 'lower7' / 'replica.json'))
        have = {k for k, e in rep.items() if e and str(e.get('availability', '')).startswith('text') and e.get('text')}
        OVERRIDE = {'GGbF5F5F5F5F5': 'real_half'}          # conjugation rule of this sector
        import copy
        seen = set()        # roster.json lists GGGbGbF5F5F5 twice ('validate' and 'check'): each sector enters ONCE
        for e in sr:        # each source enters once
            S = e['sector']
            if S in have or len(r4.species_of(S)) != 7 or not (RESULTS / S / 'coefficients.txt').exists():
                continue
            if e['kind'] not in ('fit', 'validate', 'check') or S in seen:
                continue
            seen.add(S)
            t = copy.copy(contact.text(str(NUMIIB / e['text_path'])))
            t.conj = OVERRIDE.get(S) or t.conj or ('real_as_is' if t.self_conjugate else 'add_cc')
            coef = [Q(l.strip()) for l in open(RESULTS / S / 'coefficients.txt') if l.strip() and not l.startswith('#')]
            assert len(coef) == t.n_cols, S
            terms = [(c * r, f, ep) for k, r in enumerate(coef) if r for (c, f, ep) in t.lagrangian(k)]
            out.append(('sevenfit:%s[%s]' % (S, t.conj), '', terms))
    for name, path, conj in extra:
        out.append(('extra:' + name, '', ladder.conv_r4_terms(RP.parse_terms(path), conj)))
    names = [n for n, _, _ in out]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f'source(s) loaded twice: {dup}')
    return out


def needed_orders(srcs, present):
    orders = {}
    for _, _, terms in srcs:
        for c, fs, eps in terms:
            if all(('R' if f == 'C' else f) in present for f, _, _ in fs):
                for f, d, _ in fs:
                    f = 'R' if f == 'C' else f
                    orders[f] = max(orders.get(f, 0), len(d))
    for k in present:
        orders.setdefault(k, 0)
    return orders


def weyl(Rd, eta):
    ric = np.einsum('ce,eacb->ab', eta, Rd)
    sc = np.einsum('ab,ab->', eta, ric)
    g = eta
    C = Rd - (np.einsum('ac,bd->abcd', g, ric) - np.einsum('ad,bc->abcd', g, ric) - np.einsum('bc,ad->abcd', g, ric) + np.einsum('bd,ac->abcd', g, ric)) / 8 \
        + sc * (np.einsum('ac,bd->abcd', g, g) - np.einsum('ad,bc->abcd', g, g)) / 72
    return C


def dense(idx, val, rank):
    a = np.zeros((10,) * rank, dtype=np.complex128 if np.asarray(val).dtype != object else object)
    if len(val):
        a[tuple(idx.T)] = val
    return a


def sector_of(fs):
    cnt = defaultdict(int)
    for f, _, _ in fs:
        cnt['R' if f == 'C' else f] += 1
    return tuple(cnt[x] for x in ('R', 'P', 'Pb', 'G', 'Gb', 'F5'))


_MACROS = None


def w5_macros():
    """the W(C,T) macros of degree 4 (loaded once)"""
    global _MACROS
    if _MACROS is None:
        _MACROS = _bundle()['w5_macros4'] if _bundle() is not None else json.load(gzip.open(NUMIIB / 'gates' / 'cache' / 'r4lower' / 'r4_lower_terms.json.gz'))['W5_macros']['4']
    return _MACROS


def b48(fidx, fval, lorentzian, cut_rel=1e-12):
    """The rank-6 tensor B = 3 T0 - X of the F5^8 part of W(C,T), from the sparse frame components of F5 (all
    orderings), for K points at once (fval [n, K]).  T0_{abc,def} = F_{abcmn} F_{def}^{mn};
    X_{abcdef} = sum_{i,j} (-1)^(i+j) T0_{(abc without i, d_j), (def without j, a_i)}.  Same tensor as the dense
    einsums it replaces (values below cut_rel * max|T0| per point set to zero, as there).  -> (idx [N, 6], val [N, K])."""
    fval = fval.reshape(len(fval), -1)
    K = fval.shape[1]
    obj = fval.dtype == object
    if not len(fidx):
        return np.zeros((0, 6), np.int64), np.zeros((0, K), dtype=fval.dtype)
    fidx = np.asarray(fidx, dtype=np.int64)
    mn = fidx[:, 3] * 10 + fidx[:, 4]
    order = np.argsort(mn, kind='stable')
    mn_s = mn[order]
    starts = np.flatnonzero(np.r_[True, mn_s[1:] != mn_s[:-1]])
    ends = np.r_[starts[1:], len(mn_s)]
    keys, vals = [], []
    for a0, a1 in zip(starts, ends):
        rows = order[a0:a1]
        m, n = fidx[rows[0], 3], fidx[rows[0], 4]
        sg = -1.0 if (lorentzian and ((m == 0) != (n == 0))) else 1.0
        ia = np.repeat(rows, len(rows))
        ib = np.tile(rows, len(rows))
        k = np.zeros(len(ia), np.int64)
        for c in range(3):
            k = k * 10 + fidx[ia, c]
        for c in range(3):
            k = k * 10 + fidx[ib, c]
        keys.append(k)
        vals.append(fval[ia] * fval[ib] * sg)
    keys = np.concatenate(keys)
    vals = np.concatenate(vals)
    o = np.argsort(keys, kind='stable')
    keys, vals = keys[o], vals[o]
    st = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    T0v = np.add.reduceat(vals, st, axis=0)
    T0k = keys[st]
    dig = np.stack([(T0k // 10 ** (5 - c)) % 10 for c in range(6)], axis=1)       # p q r s t u
    absT0 = np.abs(T0v)
    if obj:
        absT0 = absT0.astype(np.float64)
    big = np.maximum(1e-300, absT0.max(axis=0))
    bk, bv = [T0k], [3 * T0v]
    P1, P2, P3, Q1, Q2, Q3 = (dig[:, c] for c in range(6))
    ins = lambda x, y, z, i: (z, x, y) if i == 0 else ((x, z, y) if i == 1 else (x, y, z))   # noqa: E731
    for i in range(3):
        abc = ins(P1, P2, Q3, i)
        for j in range(3):
            de = ins(Q1, Q2, P3, j)
            k = np.zeros(len(T0k), np.int64)
            for c in abc + de:
                k = k * 10 + c
            bk.append(k)
            bv.append(-((-1) ** (i + j)) * T0v)
    keys = np.concatenate(bk)
    vals = np.concatenate(bv)
    o = np.argsort(keys, kind='stable')
    keys, vals = keys[o], vals[o]
    st = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    Bv = np.add.reduceat(vals, st, axis=0)
    Bk = keys[st]
    aB = np.abs(Bv)
    if obj:
        aB = aB.astype(np.float64)
    Bv = np.where(aB < cut_rel * big[None, :], 0, Bv)
    keep = (aB >= cut_rel * big[None, :]).any(axis=1)
    Bk, Bv = Bk[keep], Bv[keep]
    idx = np.stack([(Bk // 10 ** (5 - c)) % 10 for c in range(6)], axis=1)
    return idx, Bv


def evaluate(letters, srcs, lorentzian=True, log=None, macro8=True):
    """-> {source: {sector: value}}, stats.  letters: iibj.letters.Point.letters() (or letters.stack of several).
    Values: arrays [K] for stacked letters, numbers for the letters of one point.  The precision is the letters'
    (doubles, or mpmath numbers when the Point was made with dps=...).
    stats['_point'] = {'magnitude': per point the sum over terms of |coefficient| x (sum of |products|),
    'error': an estimate of the absolute roundoff of the total, 'unit': unit roundoff, 'dps': dps}."""
    dps = getattr(letters, 'dps', None)
    with PR.working(dps):
        return _evaluate(letters, srcs, lorentzian, log, macro8, dps)


# Error estimate per point (stats['_point']['error'], action.error(stats)):
#   ERROR_FACTOR * u * magnitude          roundoff of the contractions and sums (magnitude = sum over terms of
#                                         |coefficient| x sum of |products|)
# + sum over terms |coefficient| x (emag - magnitude)   the letters' own errors propagated to first order, with every
#                                         frame component allowed LETTER_FACTOR * u * cond * (its size: sum of
#                                         |coordinate component| x |frame vectors|); cond = loss of digits in the LDL
#                                         pivots of the frame (1 for a diagonal metric, 1/sin^2 near a T11 pole)
# + (extended precision only) 2^-52 |L|: the final rounding of the mp total to complex doubles
# u = unit roundoff of the working precision.  Calibrated in tests_iibj/d3_boundary.py, precision_t11.py and
# precision_dps.py.
# In extended precision the allowance (u = 10^-dps) is far below the spacing of the doubles that hold the magnitudes,
# so emag - magnitude is carried as a quantity of its own from the leaves on (contract.EXCESS) instead of being
# formed at the end, where it would be zero.
ERROR_FACTOR = 1.0
LETTER_FACTOR = 1.0


def _evaluate(letters, srcs, lorentzian, log, macro8, dps):
    S.LORENTZIAN = lorentzian
    sc = PR.scale(dps)
    u = PR.unit(dps)
    eta = np.diag([-1.0 if lorentzian else 1.0] + [1.0] * 9)
    single = np.asarray(letters[('R', 0)][1]).ndim != 2
    K = 1 if single else letters[('R', 0)][1].shape[1]
    sizes = getattr(letters, 'sizes', None) or {}
    cond = np.broadcast_to(np.asarray(getattr(letters, 'cond', 1.0), dtype=np.float64), (K,))

    def leaf(key, ix, v, size=None):
        t = S.T(ix, v)
        allow = LETTER_FACTOR * u * cond[None, :] * (np.asarray(size, dtype=np.float64).reshape(t.mag.shape) if size is not None and np.size(size) == t.mag.size else t.mag)
        t.emag = allow if S.EXCESS else t.mag + allow   # leaf error allowance (frame conditioning included via the sizes)
        return t
    TEN = {k: leaf(k, ix, v, sizes.get(k)) for k, (ix, v) in letters.items()}
    present = {k[0] for k, (ix, v) in letters.items() if len(v)}
    rix, rv = letters[('R', 0)]
    rv = rv.reshape(len(rv), K)
    rsz = sizes.get(('R', 0))
    rsz = np.abs(rv).astype(np.float64) if rsz is None or np.size(rsz) != rv.size else np.asarray(rsz, np.float64).reshape(rv.shape)
    cs, cerr = [], []
    aeta = np.abs(eta)
    for k in range(K):
        Rd = dense(rix, rv[:, k], 4)
        Cd = weyl(Rd, eta)
        Cd[np.abs(Cd) < 1e-11 * sc * max(1e-300, np.abs(Rd).max())] = 0
        cs.append(Cd)
        dR = np.zeros((10,) * 4)
        if len(rix):
            dR[tuple(rix.T)] = rsz[:, k]
        ricE = np.einsum('ce,eacb->ab', aeta, dR)
        scE = np.einsum('ab,ab->', aeta, ricE)
        g4 = np.einsum('ac,bd->abcd', aeta, ricE)
        cerr.append(dR + (g4 + g4.transpose(0, 1, 3, 2) + g4.transpose(1, 0, 2, 3) + g4.transpose(1, 0, 3, 2)) / 8
                    + 2 * scE * np.einsum('ac,bd->abcd', aeta, aeta) / 72)
    cs = np.stack(cs, axis=-1)
    cerr = np.stack(cerr, axis=-1)
    nzc = np.argwhere(np.abs(cs).max(axis=-1) > 0)
    TEN[('C', 0)] = leaf(('C', 0), nzc, cs[tuple(nzc.T)], cerr[tuple(nzc.T)]) if len(nzc) else S.T(np.zeros((0, 4), np.int64), np.zeros((0, K)))
    if len(nzc):
        present.add('C')
    res, stats = {}, {}
    magacc = np.zeros(K)
    errlet = np.zeros(K)
    for name, origin, terms in srcs:
        t0 = time.time()
        acc = {}
        absacc = 0.0
        st = dict(origin=origin, terms=len(terms), evaluated=0, nonzero=0)
        cache = {}
        for c, fs, eps in terms:
            if not all(f in present for f, _, _ in fs):
                continue
            key = (tuple((f, len(d), tuple(d) + tuple(ix)) for f, d, ix in fs), tuple(eps) if eps else None)
            if key not in cache:
                try:
                    cache[key] = S.contract_full([(TEN[(f, nd)], list(lab)) for f, nd, lab in key[0]], key[1])
                except KeyError:
                    cache[key] = (0, 0, 0)
            v, vm, ve = cache[key]
            st['evaluated'] += 1
            if not isinstance(v, int):
                st['nonzero'] += 1
                cc = PR.coefficient(c, dps)
                sec = sector_of(fs)
                acc[sec] = acc.get(sec, 0) + cc * v
                absacc = absacc + np.abs(cc * v)
            if not isinstance(vm, int):
                ac = abs(complex(cc if not isinstance(v, int) else PR.coefficient(c, None)))
                magacc = magacc + ac * vm
                if ve is not None:
                    errlet = errlet + ac * (ve if S.EXCESS else np.maximum(ve - vm, 0))
        st['seconds'] = round(time.time() - t0, 2)
        absacc = np.asarray(absacc).astype(np.float64) if not isinstance(absacc, float) else absacc
        st['abs_sum'] = absacc if isinstance(absacc, float) else absacc.tolist()
        stats[name] = st
        if st['evaluated']:
            res[name] = dict(acc)
            if log:
                log(f'{name} ' + str({k: v for k, v in st.items() if k != 'abs_sum'}))
    if macro8 and 'F5' in present:
        t0 = time.time()
        fix, fv = letters[('F5', 0)]
        bidx, bval = b48(fix, np.asarray(fv).reshape(len(fv), K), lorentzian, 1e-12 * sc)
        tot = np.zeros(K, dtype=complex if dps is None else object)
        if len(bval):
            TB = S.T(bidx, bval)
            for _, wt, macro in w5_macros():
                if all(k == 'A' for k, _ in macro):
                    v, vm = S.contract_mag([(TB, list(I)) for _, I in macro])
                    if not isinstance(v, int):
                        wq = Fraction(str(wt))          # the weights are stored as strings such as '1193/56'
                        w = PR.coefficient(wq, dps) if dps is not None else float(wq)
                        tot = tot + w * v / (48 ** 4 if dps is not None else 48.0 ** 4)
                        magacc = magacc + abs(float(wq)) * vm / 48.0 ** 4
        res['macro8:W(C,T)'] = {(0, 0, 0, 0, 0, 8): tot}
        stats['macro8:W(C,T)'] = dict(origin='', nonzeroB=int(np.count_nonzero(np.asarray(bval != 0))), seconds=round(time.time() - t0, 3))
    err = ERROR_FACTOR * u * magacc + errlet
    rounding = np.zeros(K)
    if dps is not None:
        # total() rounds the mp sum to complex doubles: add that rounding (|dre| + |dim| <= 2^-53 (|re| + |im|)
        # <= 2^-52 |L|), so the estimate is for the number the user actually gets
        tot = np.zeros(K, dtype=object)
        for secs in res.values():
            for v in secs.values():
                tot = tot + np.asarray(v, dtype=object).reshape(K)
        rounding = 2.0 ** -52 * np.abs(tot).astype(np.float64)
    stats['_point'] = dict(magnitude=magacc.tolist(), letter_error=errlet.tolist(), rounding=rounding.tolist(),
                           error=(err + rounding).tolist(), unit=u, dps=dps)
    if single:
        res = {n: {k: (v[0] if hasattr(v, '__len__') else v) for k, v in secs.items()} for n, secs in res.items()}
        stats['_point'] = {k: (v[0] if isinstance(v, list) else v) for k, v in stats['_point'].items()}
        for st in stats.values():               # one point: abs_sum a number, as the values
            if isinstance(st.get('abs_sum'), list) and len(st['abs_sum']) == 1:
                st['abs_sum'] = st['abs_sum'][0]
    out = Result(res)
    out.dps = dps
    return out, stats


class Result(dict):
    """{source: {sector: value}} (a dict), plus .dps: the working precision, used by total() and by_group() to add
    the pieces before rounding (the pieces of an AdS black brane cancel by 1e20 or more)"""
    dps = None


def error(stats):
    """per-point estimate of the absolute roundoff error of total(res) (number, or list for stacked letters)"""
    return stats['_point']['error']


def _plain(x):
    """sum of working numbers -> complex128 (scalar or array)"""
    a = np.asarray(x)
    if a.dtype == object:
        a = a.astype(np.complex128)
    return complex(a) if a.ndim == 0 else a


def total(res):
    """the Lagrangian at the point(s): a complex number for one point, an array [K] for stacked points (the sum is
    done in the working precision, then rounded to complex doubles)"""
    with PR.working(getattr(res, 'dps', None)):
        return _plain(sum(np.asarray(v) for secs in res.values() for v in secs.values()))


def by_group(res):
    with PR.working(getattr(res, 'dps', None)):
        g = {}
        for name, secs in res.items():
            k = name.split(':')[0]
            g[k] = g.get(k, 0) + sum(np.asarray(v) for v in secs.values())
        return {k: _plain(v) for k, v in g.items()}
