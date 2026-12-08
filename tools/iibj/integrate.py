"""Integrate the IIB alpha'^3 density of a background over chosen coordinates (tensor-product Gauss-Legendre rule),
with the measure, a per-point error estimate, optional extended precision, and a restartable record written after
every batch.

    J = int prod_k dx_k  sqrt|g_E| e^{-3 phi/2} L          (L normalised: 768 W for Weyl^4)

    from iibj import integrate as IG
    I = IG.Integrator(bg, rule=[(r, (y, r0 / (1 - y)), 0, 1, 8), ...], fixed={t: 0, ...}, out='run.json', dps='auto')
    st = I.run()      # st['J'], st['J_error'] (bound from the per-point estimates), st['groups'], timings, per-point rows

rule: one entry per integrated coordinate, (x, lo, hi, n) or (x, (y, x_of_y), lo, hi, n): n Gauss-Legendre nodes in
      y on [lo, hi], x = x_of_y(y), weight times dx/dy (e.g. y = 1 - r0/r on [0, 1] covers r0 <= r < infinity).
      Coordinates not in the rule are held at `fixed` (default 0); multiply by their volume yourself.
dps:  None = doubles at every node; an integer = every node in mpmath with that many digits; 'auto' (default) = doubles,
      and a node is recomputed with auto_dps digits when its error estimate exceeds auto_rtol x |L| (and the
      absolute floor auto_atol): on an AdS black brane that is the nodes beyond a few horizon radii.  With auto_retry
      a node still over the tolerance is tried once more at 2 auto_dps; nodes still over after that are counted in
      st['n_over_tolerance'] / st['over_tolerance'] and logged as a warning.
J_error: sum over nodes of |weight x measure| x (the node's error estimate), plus (n + 4) 2^-53 Jabs for this
      integrator's own double arithmetic (the products and the sum over the n nodes).  It does NOT include the error of the quadrature rule itself (truncation, or the rounding of
      the Gauss nodes and weights to doubles, about 1e-14 relative for 20 nodes in the D3 test).
measure: None = sqrt|g| e^{-3 phi/2} (Einstein frame, tree-level weight); or a sympy expression in the coordinates
      that multiplies sqrt|g| instead of e^{-3 phi/2} (e.g. 1 for the bare sqrt|g| L).
Restart: with out= given, a rerun continues after the last saved batch (the record keeps every node's value, error and
      precision).  The record stores every setting that changes values (rule and node list, fixed point, background,
      source list, dps, auto_*, measure, macro8); a rerun with any of them different is refused (ValueError), so two
      runs are never mixed.  keep_points=False keeps only the sums.
"""
import json
import os
import resource
import time
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp

from . import action as AC
from . import letters as LT


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def gauss_axis(x, spec, n=None):
    """-> [(x, node value (30-digit sympy Float), weight float)] for one rule entry"""
    if len(spec) == 3:
        lo, hi, n = spec
        y, xy = x, x
    else:
        (y, xy), lo, hi, n = spec
    tq, wq = np.polynomial.legendre.leggauss(int(n))
    lo, hi = float(lo), float(hi)
    ys = (hi - lo) / 2 * tq + (lo + hi) / 2
    ws = (hi - lo) / 2 * wq
    dxy = sp.diff(xy, y)
    out = []
    for yy, wy in zip(ys, ws):
        yv = sp.Float(repr(float(yy)), 30)
        out.append((x, sp.N(xy.subs(y, yv), 30), float(wy) * float(sp.N(dxy.subs(y, yv), 30))))
    return out


def _sig_md5(obj):
    import hashlib
    return hashlib.md5(repr(obj).encode()).hexdigest()


class Integrator:
    def __init__(self, bg, rule, fixed=None, srcs=None, batch=16, out=None, log=None, dps='auto', auto_dps=40,
                 auto_rtol=1e-9, auto_atol=0.0, auto_retry=True, measure=None, macro8=True):
        self.bg, self.fixed, self.batch, self.out = bg, dict(fixed or {}), batch, out
        self.log = log or (lambda m: print(m, flush=True))
        self.srcs = srcs if srcs is not None else AC.sources()
        self.dps, self.auto_dps, self.auto_rtol, self.auto_atol, self.macro8 = dps, auto_dps, auto_rtol, auto_atol, macro8
        self.auto_retry = auto_retry
        if dps == 'auto' and auto_rtol < 2.0 ** -52:
            raise ValueError(f'auto_rtol = {auto_rtol} is below 2^-52: every value is rounded to doubles, so no precision '
                             'can meet it')
        self.measure = measure
        self.orders = AC.needed_orders(self.srcs, bg.present())
        axes = [gauss_axis(e[0], e[1:]) for e in rule]
        self.nodes = []
        for combo in product(*axes):
            pt = dict(self.fixed)
            w = 1.0
            for x, xv, wv in combo:
                pt[x] = xv
                w *= wv
            self.nodes.append((pt, w))
        self.rule_sig = [[str(e[0]), str(e[1:])] for e in rule]
        # every setting that changes values: a restart must match all of them (never mix two runs in one record)
        bgsig = [str(bg.x), str(list(bg.g)), str(bg.phi), str(bg.chi)] + [str(sorted(getattr(bg, f).items(), key=str)) for f in ('F3', 'H3', 'F5')]
        srcsig = [(n, o, len(t), repr(t[0][0]) if t else None, repr(t[-1][0]) if t else None) for n, o, t in self.srcs]
        self.settings = dict(rule=self.rule_sig, fixed={str(k): str(v) for k, v in self.fixed.items()},
                             dps=dps, auto_dps=auto_dps, auto_rtol=auto_rtol, auto_atol=auto_atol, auto_retry=auto_retry,
                             measure=str(measure), macro8=macro8, background_md5=_sig_md5(bgsig),
                             sources=[n for n, _, _ in self.srcs], sources_md5=_sig_md5(srcsig),
                             nodes_md5=_sig_md5([(sorted((str(k), str(v)) for k, v in pt.items()), repr(w)) for pt, w in self.nodes]))
        self.state = dict(done=0, J=[0.0, 0.0], J_error=0.0, J_error_eval=0.0, Jabs=0.0, groups={}, t_letters=0.0,
                          t_contract=0.0, n_points=len(self.nodes), n_extended=0, n_over_tolerance=0, over_tolerance=[],
                          rule=self.rule_sig, settings=self.settings, points=[])
        if out and Path(out).exists():
            old = json.load(open(out))
            prev = old.get('settings')
            if prev != self.settings:
                diff = sorted(k for k in set(self.settings) | set(prev or {}) if (prev or {}).get(k) != self.settings.get(k))
                raise ValueError(f'{out} holds a run with other settings ({", ".join(diff) if prev else "no settings recorded"}): '
                                 'refusing to mix runs; use another output file or delete this one')
            self.state.update(old)
            self.log(f'restart: {old["done"]} of {len(self.nodes)} nodes done ({out})')

    # ---- one batch
    def _weight(self, P, pt):
        if self.measure is None:
            phi = self.bg.phi
            m = sp.exp(-sp.Rational(3, 2) * phi) if phi != 0 else sp.Integer(1)
        else:
            m = sp.sympify(self.measure)
        mv = complex(sp.N(m.subs(pt), 20)) if m.free_symbols else complex(m)
        return complex(P.sqrtg) * mv

    def _evaluate(self, chunk, dps):
        t0 = time.time()
        Ls, meas, lor = [], [], None
        for pt, w in chunk:
            P = LT.Point(self.bg, pt, self.orders, dps=dps)
            Ls.append(P.letters())
            meas.append(w * self._weight(P, pt))
            lor = P.lorentzian
        t1 = time.time()
        L = LT.stack(Ls) if len(Ls) > 1 else Ls[0]
        res, stats = AC.evaluate(L, self.srcs, lorentzian=lor, macro8=self.macro8)
        n = len(chunk)
        full = lambda v, t: np.broadcast_to(np.atleast_1d(np.asarray(v, dtype=t)), (n,)).copy()   # noqa: E731
        tot = full(AC.total(res), complex)
        err = full(AC.error(stats), float)
        groups = {k: full(v, complex) for k, v in AC.by_group(res).items()}
        return np.array(meas), tot, err, groups, t1 - t0, time.time() - t1

    def run(self, keep_points=True):
        st = self.state
        J = complex(*st['J'])
        groups = {k: complex(*v) for k, v in st['groups'].items()}
        first = self.dps if self.dps != 'auto' else None
        for c0 in range(st['done'], len(self.nodes), self.batch):
            chunk = self.nodes[c0:c0 + self.batch]
            meas, tot, err, grp, tl, tc = self._evaluate(chunk, first)
            prec = [first] * len(chunk)
            over = lambda k: err[k] > max(self.auto_atol, self.auto_rtol * abs(tot[k]))   # noqa: E731
            if self.dps == 'auto':
                levels = [self.auto_dps] + ([2 * self.auto_dps] if self.auto_retry else [])
                for level in levels:
                    redo = [k for k in range(len(chunk)) if over(k)]
                    if not redo:
                        break
                    m2, t2, e2, g2, tl2, tc2 = self._evaluate([chunk[k] for k in redo], level)
                    for j, k in enumerate(redo):
                        tot[k], err[k] = t2[j], e2[j]
                        if prec[k] is None:
                            st['n_extended'] += 1
                        prec[k] = level
                        for g in set(grp) | set(g2):
                            grp.setdefault(g, np.zeros(len(chunk), complex))
                            grp[g][k] = g2.get(g, np.zeros(len(redo), complex))[j]
                    tl, tc = tl + tl2, tc + tc2
                still = [k for k in range(len(chunk)) if over(k)]
                if still:
                    st['n_over_tolerance'] += len(still)
                    st['over_tolerance'] += [c0 + k for k in still]
                    self.log(f'  WARNING: {len(still)} node(s) still above auto_rtol after {levels[-1]} digits '
                             f'(nodes {[c0 + k for k in still]}): raise auto_dps or change coordinates')
            J += complex(np.sum(meas * tot))
            st['J_error_eval'] += float(np.sum(np.abs(meas) * err))
            st['Jabs'] += float(np.sum(np.abs(meas * tot)))
            # + this integrator's own double arithmetic: the products weight x measure x L (4 u per term) and the sum
            # over the n nodes added so far (n u per term)
            st['J_error'] = st['J_error_eval'] + (c0 + len(chunk) + 4) * 2.0 ** -53 * st['Jabs']
            for g, v in grp.items():
                groups[g] = groups.get(g, 0) + complex(np.sum(meas * v))
            st['t_letters'] += tl
            st['t_contract'] += tc
            st['done'] = c0 + len(chunk)
            if keep_points:
                for j, ((pt, w), m, v, e, p) in enumerate(zip(chunk, meas, tot, err, prec)):
                    st['points'].append(dict(x={str(k): float(sp.re(val)) for k, val in pt.items()}, w=w,
                                             over_tolerance=bool(self.dps == 'auto' and over(j)),
                                             measure=[m.real, m.imag], L=[v.real, v.imag], error=float(e), dps=p))
            st['J'] = [J.real, J.imag]
            st['groups'] = {k: [v.real, v.imag] for k, v in groups.items()}
            st['peak_mb'] = peak_mb()
            self._save()
            self.log(f'  nodes {st["done"]}/{len(self.nodes)} (extended precision {st["n_extended"]})  letters {tl:.1f}s  '
                     f'contract {tc:.1f}s  J {J:.15g} +- {st["J_error"]:.2g}  peak {peak_mb():.0f} MB')
        return st

    def _save(self):
        if not self.out:
            return
        tmp = self.out + '.tmp'
        json.dump(self.state, open(tmp, 'w'), indent=1)
        os.replace(tmp, self.out)
