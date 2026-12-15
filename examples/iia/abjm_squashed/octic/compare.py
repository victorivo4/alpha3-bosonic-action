"""Cross-check each octic C10 sector against the previous toric local limit."""
import sys

from sympy import Rational, diag

from octic import prepare
from sparse import add, alpha3, background, engine, program, root_of_minus_one, tables, wedge
from C7.J.backgrounds import abjm_ellipsoid as toric


def old(q):
    """The same lower-dimensional scaling limit in moment-angle coordinates."""
    u = (q*q - 1)/(q*q + 1)
    p = [(1+u)/4]*2 + [(1-u)/4]*2
    g = diag(*([Rational(1,4)]*4), *([0]*7))
    for i in range(3):
        for j in range(3):
            g[i+4,j+4] = 1/(4*p[3]) + (1/(4*p[i]) if i == j else 0)
    x0, _, x2, _ = toric.coordinates[:4]
    signs = [1,1,-1,-1]
    for i, (w, sign) in enumerate(zip(p, signs)):
        omega = {10:1, 1:sign*x0/2, 3:sign*x2/2}
        if i < 3:
            omega[7+i] = 1
        for a, oa in omega.items():
            for b, ob in omega.items():
                g[a,b] += w*oa*ob
    c1 = {(i,):g[i,10] for i in (1,3,7,8,9) if g[i,10]}
    h = g[:10,:10] - g[:10,10]*g[10,:10]
    d_eta = {(4+i,7+i):signs[i] for i in range(3)}
    for i in range(2):
        d_eta[4+i,10] = 2
    g4 = {k:-Rational(v,4) for k,v in wedge({(0,1):1,(2,3):1},d_eta).items()}
    h3 = {k[:-1]:v for k,v in g4.items() if k[-1] == 10}
    f4 = add({k:v for k,v in g4.items() if k[-1] !=10}, wedge(h3,c1), scale=[1,-1])
    cv = lambda form: {tuple(toric.coordinates[i] for i in k):v for k,v in form.items()}
    bg,_ = alpha3.as_background(dict(coordinates=toric.coordinates,metric=h,dilaton=0,
                                     C1=cv(c1),H=cv(h3),F4=cv(f4)))
    tabs,cont=tables()
    return engine.Point(bg,{},tabs,cont)


def sector_values(point,p):
    tabs,compiled=tables()
    i=int(root_of_minus_one(p))
    values=program.table_values(compiled, program.run(compiled,point.leaves(p,i),p),p)
    orient=point.eps_factor(p)*pow(background.residue(point.measure0,p),-1,p)%p
    for name in values:
        # The same Euclidean form phases multiply both expressions.
        if name.endswith('.odd'):
            values[name]=values[name]*orient%p
    return values


q=Rational(sys.argv[1])
pointA=prepare(q)
pointB=old(q)
for p in background.prime_stream(pointA):
    try:
        a=sector_values(pointA,p)
        b=sector_values(pointB,p)
    except ZeroDivisionError:
        continue
    mismatch=[(name,a[name],b[name]) for name in a if a[name]!=b[name]]
    assert not mismatch, mismatch[:20]
    print(q, p, len(a), sum(v!=0 for v in a.values()), flush=True)
    break
