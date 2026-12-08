"""Vacuum AdS5 x X5 (X5 = S5, T11): value of the full alpha'^3 Lagrangian (normalised with Weyl^4 part 768 W) at a few points, the
pieces by source group, the F5 frame components (self-duality check) and the Weyl^4 value 768 W_GKT[C] from the
evaluator's own Weyl tensor.  usage: python3 vacuum_check.py X5 [npoints=3]"""
import json, sys, time
import numpy as np, sympy as sp
import holo_integrate as HI
import backgrounds as BG
LT, AC = HI.LT, HI.AC
X5 = sys.argv[1]
npts = int(sys.argv[2]) if len(sys.argv) > 2 else 3
srcs, tl = HI.load_action()
bg, info = BG.black_brane(0, X5)
orders = AC.needed_orders(srcs, bg.present())
rng = np.random.default_rng(7)
out = []
for k in range(npts):
    pt = {BG.t: 0, BG.x1: 0, BG.x2: 0, BG.x3: 0, BG.r: sp.Rational(13, 10) + k}
    for s, lo, hi in info['rng']:
        pt[s] = sp.Float(float(lo + (hi - lo) * (0.1 + 0.8 * rng.random())), 20)
    t0 = time.time()
    P = LT.Point(bg, pt, orders)
    L = P.letters()
    F = L[('F5', 0)]
    fr = sorted({tuple(sorted(i)): complex(v).real for i, v in zip(F[0].tolist(), F[1]) if list(i) == sorted(i)}.items())
    res, stats = AC.evaluate(L, srcs, lorentzian=P.lorentzian)
    tot = complex(np.ravel(AC.total(res))[0])
    # Weyl^4 (GKT W) from the dense Weyl tensor, frame indices, Lorentzian eta
    eta = np.diag([-1.0] + [1.0] * 9)
    Rd = AC.dense(L[('R', 0)][0], L[('R', 0)][1], 4).real
    C = AC.weyl(Rd, eta)
    Cu = np.einsum('abcd,ae,bf,cg,dh->efgh', C, eta, eta, eta, eta)
    W = np.einsum('hmnk,pmnq,hrsp,qrsk->', Cu, C, np.einsum('hrsp,rR,sS->hRSp', C, eta, eta), np.einsum('qrsk->qrsk', Cu)) if False else None
    # W = C^{hmnk} C_{pmnq} C_h^{rsp} C^q_{rsk} + 1/2 C^{hkmn} C_{pqmn} C_h^{rsp} C^q_{rsk}; mixed positions via eta
    def up(T, pos):
        for p in pos:
            T = np.moveaxis(np.tensordot(eta, T, axes=([1], [p])), 0, p)
        return T
    W1 = np.einsum('hmnk,pmnq,hrsp,qrsk->', up(C, [0, 1, 2, 3]), C, up(C, [1, 2, 3]), up(C, [0]))
    W2 = np.einsum('hkmn,pqmn,hrsp,qrsk->', up(C, [0, 1, 2, 3]), C, up(C, [1, 2, 3]), up(C, [0]))
    Wv = W1 + 0.5 * W2
    out.append(dict(point={str(a): float(b) for a, b in pt.items()}, total=[tot.real, tot.imag],
                    groups={k_: complex(np.ravel(v)[0]).real for k_, v in AC.by_group(res).items()},
                    W768=float(768 * Wv), maxWeyl=float(np.abs(C).max()), F5_frame=fr[:2] + fr[-2:], seconds=time.time() - t0))
    print(json.dumps(out[-1]), flush=True)
print(json.dumps(dict(X5=X5, load_s=tl, total_over_pieces=[abs(p['total'][0]) / max(abs(v) for v in p['groups'].values()) for p in out], peak_mb=HI.peak_mb())))
