"""Extract the rational C10 coefficients and exactly integrate their basis."""
from fractions import Fraction as Q
import json

import sympy as s

from pathlib import Path

FIT_POINTS = [('2', '5/4', str(y)) for y in range(3, 8)]
CHECK_POINT = ('3', '3/2', '5')
Q_NODES = ('0', '1', '3/4', '1/2')
AMPLITUDES = ('1', '2', '3')

def destination(point):
    filename = '_'.join(point).replace('/', '-') + '.json'
    return Path(__file__).resolve().parent / 'exact-points' / filename

J0 = s.Integer(-442368)
GRADES = (2, 4, 6)
T_MATRIX = s.Matrix([[s.Rational(t)**grade for grade in GRADES] for t in AMPLITUDES])
T_INVERSE = T_MATRIX.inv()

def load(point):
    with destination(point).open() as saved:
        record = json.load(saved)
    assert tuple(record['point']) == point
    value = Q(record['density'])
    for p, residue in record['evidence']:
        assert (value.numerator * pow(value.denominator, -1, p)) % p == residue
    return s.Rational(value.numerator, value.denominator)

def moment(q):
    q = s.Rational(q)
    return (q*q - 1)/(q*q + 1)

def internal_average(values):
    """Integrate the polynomial in u² with distribution (3/4)(1-u²) du."""
    variables = s.Symbol('u_squared')
    poly = s.Poly(s.interpolate([(moment(q)**2, value) for q, value in values.items()], variables), variables)
    return sum(coefficient*s.Rational(3, (2*i+1)*(2*i+3)) for (i,),coefficient in poly.terms())

def amplitude_coefficients(point, q):
    values = [load((*point, q, t))-J0 for t in AMPLITUDES]
    return dict(zip(GRADES, T_INVERSE*s.Matrix(values)))

def evaluate(point):
    order = Q_NODES if point in FIT_POINTS[:2]+[CHECK_POINT] else Q_NODES[:3]
    samples = {q:amplitude_coefficients(point, q) for q in order}
    if len(samples)==4:
        z=s.Symbol('u_squared')
        poly=s.Poly(s.interpolate([(moment(q)**2, item[4]) for q,item in samples.items()], z), z)
        assert poly.degree() <= 2, (point, poly)
    grades = (2,4,6) if len(order)==4 else (2,4)
    return {grade:internal_average({q:value[grade] for q,value in samples.items()}) for grade in grades}

def external_basis(point):
    p,x,y = map(s.Rational,point)
    z = x+y
    v = (-p*p+x*x+y*y-1)/z**2
    vhv = (-p**4+p*p*x*x-p*p*x*y+p*p*y*y-p*p+x**3*y-x*x*y*y+x*x+x*y**3-x*y+y*y-1)/z**4
    h2 = (3*p**4-4*p*p*x*x-2*p*p*x*y-4*p*p*y*y+3*x**4+6*x**3*y+12*x*x*y*y-4*x*x+6*x*y**3-2*x*y+3*y**4-4*y*y+3)/z**4
    f = (p*p-1)/(2*z*z)
    return f, [1,v,v*v,vhv,h2], [1,v]

def main():
    points = FIT_POINTS+[CHECK_POINT]
    values = {point:evaluate(point) for point in points}
    geom = {point:external_basis(point) for point in points}
    quartic = s.Matrix([geom[point][1] for point in FIT_POINTS]).inv() * s.Matrix(
        [values[point][4]/geom[point][0]**4 for point in FIT_POINTS])
    sextic = s.Matrix([geom[point][2] for point in FIT_POINTS[:2]]).inv() * s.Matrix(
        [values[point][6]/geom[point][0]**6 for point in FIT_POINTS[:2]])
    f,q6,d6 = geom[CHECK_POINT]
    assert f**4*s.Matrix(q6).dot(quartic) == values[CHECK_POINT][4]
    assert f**6*s.Matrix(d6).dot(sextic) == values[CHECK_POINT][6]
    early = amplitude_coefficients(FIT_POINTS[0], '3/4')
    assert J0+sum(4**grade*coefficient for grade,coefficient in early.items()) == load((*FIT_POINTS[0],'3/4','4'))

    quartic_wxi = quartic.dot(s.Matrix([s.Rational(1,40),s.Rational(1,140),s.Rational(3,1120),s.Rational(1,448),s.Rational(39,1120)]))
    quartic_wxi2 = quartic.dot(s.Matrix([0,0,s.Rational(1,3360),s.Rational(1,960),s.Rational(1,160)]))
    sextic_wxi2 = sextic.dot(s.Matrix([s.Rational(1,480),s.Rational(1,2640)]))
    print('Quartic raw pointwise coefficients',list(quartic))
    print('Sextic raw pointwise coefficients',list(sextic))
    print('Integrated quartic wxi, wxi²',quartic_wxi,quartic_wxi2)
    print('Integrated sextic wxi²',sextic_wxi2)
    quartic_current = [quartic[0]/2,-quartic[2]/7,quartic[4]]
    sextic_current = sextic[0]/2
    A,B,C = quartic_current
    D = sextic_current
    assert quartic == s.Matrix([2*A,-7*A+2*B-3*C,-7*B,2*B-6*C,C])
    assert sextic == s.Matrix([2*D,-11*D])
    print('Quartic current coefficients (v, V v, H v)',quartic_current)
    print('Sextic current coefficient (v)',sextic_current)
    print('a1',quartic_wxi/J0)
    print('a2',(quartic_wxi2+sextic_wxi2)/J0)
    print('Holdouts passed: s=3, separate quartic and sextic, and t=4 at one local point.')

if __name__=='__main__':
    main()
