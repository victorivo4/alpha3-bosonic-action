"""Thin driver around iibj (tools/iibj of this repository): integrate the IIB alpha'^3 Lagrangian density
sqrt|g_E| e^{-3 phi/2} L of a background given in coordinates over a box of coordinates with a tensor-product
Gauss-Legendre rule.  It only calls iibj's own entry points (letters.Background/Point/stack, action.sources/
needed_orders/evaluate); no contraction code here.

    J = int prod_k dx_k  sqrt|g| e^{-3 phi/2} L      (L normalised: 768 W for the Weyl^4 term)

Coordinates not listed in the rule are held at the given values (the caller multiplies by their trivial volume).
A coordinate can be mapped from a finite variable: x = map(y), y in [a, b], weight times dx/dy (e.g. r = r0/(1-y)).

usage (library):  from holo_integrate import Integrator
    I = Integrator(bg, fixed={...}, rule=[(x, (y, expr_x_of_y), a, b, n), ...], srcs=..., batch=16, out='run.json')
    I.run()   -> dict with J, per-group sums, timings (also written to `out` after every batch; restartable)
"""
import json
import os
import resource
import sys
import time
from itertools import product
from pathlib import Path

import numpy as np
import sympy as sp

IIBJ = os.environ.get('IIBJ_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'tools'))
if IIBJ not in sys.path:
    sys.path.insert(0, IIBJ)
from iibj import letters as LT, action as AC     # noqa: E402

F5X8 = AC.F5X8          # the F5^8 term list, shipped with iibj (tools/iibj/data/)


def load_action():
    """-> (sources, seconds): the stored action of this repository (action/iib/)."""
    t0 = time.time()
    srcs = AC.sources(extra=[('F5x8', F5X8, 'real_as_is')])
    return srcs, time.time() - t0


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Integrator:
    def __init__(self, bg, fixed, rule, srcs, batch=16, out=None, log=print, macro8='auto'):
        """macro8: True = always evaluate iibj's dense F5^8 part of W(C,T) (about 1-3 s per point, any background);
        'auto' = evaluate it at the first batch and keep it only if it is nonzero there (it is algebraic in F5; for a
        Freund-Rubin F5 = c (vol5 + volX5) its frame components, hence its value, are the same at every point)."""
        self.bg, self.fixed, self.srcs, self.batch, self.out, self.log = bg, dict(fixed), srcs, batch, out, log
        self.macro8 = macro8
        self.orders = AC.needed_orders(srcs, bg.present())
        axes = []
        for x, (y, xy), a, b, n in rule:
            t, w = np.polynomial.legendre.leggauss(n)
            ys = (b - a) / 2 * t + (a + b) / 2
            ws = (b - a) / 2 * w
            dxy = sp.diff(xy, y)
            ax = []
            for yy, wy in zip(ys, ws):
                yv = sp.Float(repr(float(yy)), 30)
                ax.append((x, sp.N(xy.subs(y, yv), 30), float(wy) * float(sp.N(dxy.subs(y, yv), 30))))
            axes.append(ax)
        self.nodes = []
        for combo in product(*axes):
            pt = dict(self.fixed)
            w = 1.0
            for x, xv, wv in combo:
                pt[x] = xv
                w *= wv
            self.nodes.append((pt, w))
        self.state = dict(done=0, J=0.0, Jabs=0.0, groups={}, t_letters=0.0, t_contract=0.0, n_points=len(self.nodes),
                          per_point=[])
        if out and Path(out).exists():
            old = json.load(open(out))
            if old.get('n_points') == len(self.nodes) and old.get('done', 0) < len(self.nodes):
                self.state.update({k: old[k] for k in self.state if k in old})
                self.state['J'] = complex(*old['J']) if isinstance(old['J'], list) else old['J']

    def _save(self):
        if not self.out:
            return
        s = dict(self.state)
        J = complex(s['J'])
        s['J'] = [J.real, J.imag]
        s['groups'] = {k: [complex(v).real, complex(v).imag] for k, v in s['groups'].items()}
        s['peak_mb'] = peak_mb()
        tmp = self.out + '.tmp'
        json.dump(s, open(tmp, 'w'), indent=1)
        os.replace(tmp, self.out)

    def run(self, keep_points=True):
        st = self.state
        groups = {k: complex(*v) if isinstance(v, list) else v for k, v in st['groups'].items()}
        for c0 in range(st['done'], len(self.nodes), self.batch):
            chunk = self.nodes[c0:c0 + self.batch]
            t0 = time.time()
            Ls, meas = [], []
            for pt, w in chunk:
                P = LT.Point(self.bg, pt, self.orders)
                Ls.append(P.letters())
                phi = complex(sp.N(self.bg.phi.subs(pt), 20)) if self.bg.phi != 0 else 0.0
                meas.append(w * complex(P.sqrtg) * np.exp(-1.5 * phi))
            t1 = time.time()
            m8 = self.macro8 if isinstance(self.macro8, bool) else True
            res, stats = AC.evaluate(LT.stack(Ls) if len(Ls) > 1 else Ls[0], self.srcs, lorentzian=P.lorentzian, macro8=m8)
            if self.macro8 == 'auto':
                v8 = np.abs(np.ravel(res.get('macro8:W(C,T)', {}).get((0, 0, 0, 0, 0, 8), [0]))).max()
                self.macro8 = bool(v8 > 0)
                st['macro8_first_batch'] = float(v8)
            t2 = time.time()
            meas = np.array(meas)
            tot = np.atleast_1d(AC.total(res)).astype(complex)
            st['J'] = complex(st['J']) + complex(np.sum(meas * tot))
            for name, secs in res.items():
                for sec, v in secs.items():
                    g = name.split(':')[0]
                    groups[g] = groups.get(g, 0) + complex(np.sum(meas * np.atleast_1d(v)))
                    st['Jabs'] += float(np.sum(np.abs(meas * np.atleast_1d(v))))
            st['groups'] = groups
            st['t_letters'] += t1 - t0
            st['t_contract'] += t2 - t1
            st['done'] = c0 + len(chunk)
            if keep_points:
                for (pt, w), m, v in zip(chunk, meas, tot):
                    st['per_point'].append([{str(k): float(sp.re(val)) for k, val in pt.items()}, w, [v.real, v.imag]])
            self._save()
            self.log(f'  points {st["done"]}/{len(self.nodes)}  letters {t1 - t0:.1f}s  contract {t2 - t1:.1f}s  '
                     f'J so far {complex(st["J"]):.12g}  peak {peak_mb():.0f} MB', flush=True)
        return st
