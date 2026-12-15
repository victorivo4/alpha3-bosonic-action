"""Fit totally free polynomials. Only standard library. Call fit.py nodes.txt [tbasis_results.txt]."""
from decimal import Decimal as D, getcontext
from pathlib import Path
import sys
getcontext().prec=75
z3=D('1.202056903159594285399738161511449990764986292340498881792')
def read(name):
    return [[D(s) for s in line.split()] for line in Path(name).read_text().splitlines() if line.strip() and not line.startswith("#")]
def fit(rows,j):
    # Scale x by 100. Solve normal equations in Decimal with 75 significant digits.
    a=[[D(1)]+[(100/r[0].sqrt())**k for k in range(1,j)]+r[-4:] for r in rows]
    h=[[sum(r[k]*r[l] for r in a) for l in range(j+4)] for k in range(j)]
    for k in range(j):
        h[k]=[v/h[k][k] for v in h[k]]
        for l in range(j):
            if l!=k: h[l]=[u-h[l][k]*v for u,v in zip(h[l],h[k])]
    est=[q*10**6/z3 for q in h[3][-4:]]
    residual=max(abs(sum(v*w[-1] for v,w in zip(row,h))-row[-1]) for row in a)
    return est,residual
rows=read(sys.argv[1])
sets=[[r for r in rows if r[1]==i] for i in (0,1)]
assert len(sets[0])==len(sets[1])==33
def fmt(a):return ' '.join(f'{v:.4e}' for v in a)
print('maximum absolute base vs refined differences f2..f10')
print(fmt([max(abs(r[k]-s[k]) for r,s in zip(*sets)) for k in range(-5,0)]))
if len(sys.argv)>2:
    old={r[0]:r[1:5] for r in read(sys.argv[2])}
    for lam in (1000,100000):
        fresh=next(r[-5:-1] for r in sets[1] if r[0]==lam)
        print(lam,'refined vs old |diff| f2..f8',fmt([abs(x-y) for x,y in zip(fresh,old[lam])]))
print('fine minlam n J  X4 X6 X8 X10  rel.err.4 rel.err.6 rel.err.8 rel.err.10 max.abs.residual10')
for i,rs in enumerate(sets):
    for l in (1000,1500,2000):
        rr=[r for r in rs if r[0]>=l]
        for j in (10,9,11,12):
            est,res=fit(rr,j)
            # Compare only after the solve
            err=[abs(x/y-1) for x,y in zip(est,[96,-2160,100800,-7938000])]
            print(i,l,len(rr),j,*[f'{v:.12f}' for v in est],fmt(err+[res]))
env=[r[:-1] for r in read(Path(sys.argv[1]).with_name('envelope.txt'))]
assert len(env)==33 and all(u[0]==v[0] for u,v in zip(env,sets[1]))
print('maximum absolute envelope vs refined differences f2..f10')
print(fmt([max(abs(r[k]-s[k]) for r,s in zip(env,sets[1])) for k in range(-5,0)]))
print('envelope J=10 all points',*[f'{v:.10f}' for v in fit(env,10)[0]])
weights=[]
for k in range(33):
    impulse=[[r[0],0,0,0,int(k==j)] for j,r in enumerate(env)]
    weights.append(fit(impulse,10)[0][-1])
print('absolute amplification sum |w_i|, J=10',sum(abs(a) for a in weights))
for i in (-2,-1):
    print('sum |w_i delta_i| refined vs base, envelope',fmt([sum(abs(w*(a[i]-b[i])) for w,a,b in zip(weights,sets[1],v)) for v in (sets[0],env)]))
