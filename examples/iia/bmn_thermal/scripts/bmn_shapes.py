"""BMN coefficient functions, exactly (input: bmn_coefficients.py output).  Per u: the zeta integral of each coefficient (L2 / [zeta^2 (1 - zeta^2)^2] = A + B zeta^2, from zeta = 1/2 and 1/4),
then the shape u^beta P(u^7) / (u^7 - 1)^m of each, P a polynomial (search over beta, m; checked at extra u).

    python3 -B scripts/bmn_shapes.py results/points.jsonl SHAPES.json      (from examples/iia/bmn_thermal)
"""
import json, sys, sympy as sp
from collections import defaultdict
R = sp.Rational
rows = defaultdict(dict)
for l in open(sys.argv[1]):
    d = json.loads(l); rows[(R(d['u']), R(d['zeta']))][d['vector']] = d
def coeffs(r):
    L = {k: sp.sympify(v['L2']) for k, v in r.items()}
    q = dict(YY=L['Y'], dd=L['dY'], CC=L['C'], Yd=L['Y+dY'] - L['Y'] - L['dY'], YC=L['Y+C'] - L['Y'] - L['C'],
             dC=L['dY+C'] - L['dY'] - L['C'], D=L['D'], K=L['K'], a=L['a'])
    q['L0'] = sp.sympify(r['Y']['L0'])
    return q
I = {}
for u in sorted({u for u, z in rows}):
    a, b = rows.get((u, R(1, 2))), rows.get((u, R(1, 4)))
    if not a or not b or len(a) < 10 or len(b) < 10:
        continue
    qa, qb = coeffs(a), coeffs(b)
    I[u] = {}
    for k in qa:
        v1, v2 = qa[k] / (R(1, 4) * R(9, 16)), qb[k] / (R(1, 16) * R(225, 256))
        B = (v1 - v2) * 16 / 3; A = v1 - B / 4
        I[u][k] = sp.nsimplify(A * R(8, 105) + B * R(8, 315))
us = sorted(I)
print('u values:', us)
X = sp.Symbol('X')
uu = sp.Symbol('u', positive=True)
shapes = {}
for k in I[us[0]]:
    found = None
    for m in range(0, 5):
        for twob in range(-60, 61):
            beta = R(twob, 2)
            pts = [(u ** 7, I[u][k] * (u ** 7 - 1) ** m / u ** beta) for u in us]
            if any(not sp.sympify(v).is_Rational for _, v in pts):
                continue
            for deg in range(0, len(pts) - 2):
                poly = sp.interpolate(pts[:deg + 1], X) if deg else pts[0][1]
                if all(sp.sympify(poly).subs(X, x) == v for x, v in pts[deg + 1:]):
                    found = (m, beta, deg, sp.factor(poly), len(pts) - deg - 1)
                    break
            if found:
                break
        if found:
            break
    if found:
        m, beta, deg, poly, nchk = found
        print(f'{k}: u^({beta}) P(u^7) / (u^7 - 1)^{m}, P of degree {deg} (checked at {nchk}): P = {poly}')
        shapes[k] = dict(beta=str(beta), m=m, degree=deg, checked_at=nchk, P=str(poly),
                         expr=str(uu ** beta * sp.sympify(poly).subs(X, uu ** 7) / (uu ** 7 - 1) ** m))
    else:
        print(f'{k}: shape not found with {len(us)} values of u')

if len(sys.argv) > 2:
    json.dump(shapes, open(sys.argv[2], 'w'), indent=1)
