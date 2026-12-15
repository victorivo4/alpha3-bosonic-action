"""Exact quadratic coefficient and radial beta moments on H4."""
from fractions import Fraction as Q
import json

import sympy as s

from pathlib import Path

RADII = ('0', '1/4', '1/2', '3/4', '1/3')
Q_NODES = ('0', '1')

def output_path(point):
    filename = '_'.join(point).replace('/', '-') + '.json'
    return Path(__file__).resolve().parent / 'ball-points' / filename
from integrate import AMPLITUDES, GRADES, J0, T_INVERSE, internal_average

def cp_sample(radius, q, amp):
    with output_path((radius,q,amp)).open() as path:
        row = json.load(path)
    exact=Q(row['density'])
    for p,a in row['evidence']:
        assert exact.numerator*pow(exact.denominator,-1,p)%p == a
    return s.Rational(exact.numerator,exact.denominator)

def cp_average(radius):
    vals = {}
    for q in Q_NODES:
        runs = [cp_sample(radius,q,t)-J0 for t in AMPLITUDES]
        vals[q] = (T_INVERSE*s.Matrix(runs))[0]
    return internal_average(vals)

r2=s.Symbol('r_squared')
f=lambda r:(1-s.Rational(r)**2)**2/4
values = {r: cp_average(r)/f(r)**2 for r in RADII}
poly=s.Poly(s.interpolate([(s.Rational(r)**2,values[r]) for r in RADII[:4]],r2),r2)
assert poly.eval(s.Rational(RADII[-1])**2)==values[RADII[-1]]
raw_moment = sum(c * s.Rational(3, 4*(n+2)) for (n,),c in poly.terms())
effective = raw_moment / s.Rational(3,8)
a0 = effective * s.Rational(3,2) / J0
print('Pointwise quadratic polynomial / f²',poly.as_expr())
print('Integrated ball projection',raw_moment)
print('Effective coefficient multiplying f²',effective)
print('a0',a0)
print('Held-out radius r=1/3 passed.')
