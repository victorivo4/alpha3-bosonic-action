"""Exact, point-adapted affine chart for the ABJM ellipsoid."""
import os
import sys
import json
import time
import functools
from pathlib import Path
import numpy as np
import sympy as S

default_tools = Path(__file__).resolve().parent / "frozen" / "tools"
sys.path.insert(0, os.environ.get("C10_FROZEN_TOOLS", str(default_tools)))
from C7.A.sectors import root_of_minus_one
from C7.J import alpha3, engine, background, program
from C7.J.backgrounds.abjm_ellipsoid import wedge, add

x,y=S.symbols("x y")
beta1,beta2=S.symbols("beta1 beta2")
re=S.symbols("r1:4")
im=S.symbols("j1:4")
coords=(x,y,beta1,beta2,*re,*im)
ONE=S.Integer(1)
def derivative(form):
    terms={}
    for idx,value in form.items():
        for i,var in enumerate(coords):
            if i not in idx:
                derivative=S.diff(value,var)
                if derivative:
                    orders=(i,*idx)
                    sign=(-1)**sum(k<i for k in idx)
                    key=tuple(sorted(orders))
                    terms[key]=terms.get(key,0)+sign*derivative
    return terms

def build(s,x0,y0,t):
    norm=1+sum(v*v for v in (*re,*im))
    asp=(y*y-x*x)/((x*x-1)*(s*s-x*x))
    bsp=(y*y-x*x)/((y*y-1)*(y*y-s*s))
    det=y0*y0-x0*x0
    # beta1=dPsi+x0^2 dPhi, beta2=dPsi+y0^2 dPhi. Orientation positive.
    dpsi=S.Matrix([y0*y0,-x0*x0])/det
    dphi=S.Matrix([-1,1])/det
    e_y=dpsi+y*y*dphi
    e_x=dpsi+x*x*dphi
    cfg=t*(s*s-1)/(2*(x+y))*(dpsi-x*y*dphi)
    cfg0=cfg.subs({x:x0,y:y0})
    A_vec=cfg-cfg0
    field=derivative({(2,):cfg[0],(3,):cfg[1]})

    fm=S.zeros(10,10)
    fm[0,0]=asp/4
    fm[1,1]=bsp/4
    em=(e_y*e_y.T/asp+e_x*e_x.T/bsp)/4
    fm[2:4,2:4]=em

    # Horizontal CP3 metric with the R action covariantized by A.
    p=S.Matrix([*re,*im])
    jp=S.Matrix([-v for v in im]+list(re))
    cp=S.eye(6)/norm-(p*p.T+jp*jp.T)/norm**2
    K=S.Matrix([-im[0],-im[1],0,re[0],re[1],0])
    kk=cp*K
    fm[4:10,4:10]=cp
    fm[4:10,2:4]=kk*A_vec.T
    fm[2:4,4:10]=A_vec*kk.T
    fm[2:4,2:4]=em+(K.T*kk)[0]*A_vec*A_vec.T

    mu=(re[0]**2+re[1]**2+im[0]**2+im[1]**2-re[2]**2-im[2]**2-1)/norm
    theta={(i+4,):jp[i]/norm for i in range(6)}
    eta={(i+4,):jp[i]/norm*(1 if i%3<2 else -1) for i in range(6)}
    C1=add(theta,{(i+2,):mu*A_vec[i]/2 for i in range(2)})
    H={k[:-1]:v for k,v in wedge(field,derivative({(10,):-mu/4})).items()}
    vol={(0,1,2,3):-(y*y-x*x)/det}
    F4=add(vol,wedge(field,derivative(eta)),wedge(H,C1),scale=[-S.Rational(3,8),-S.Rational(1,4),-1])
    cv=lambda form: {tuple(coords[i] for i in k):v for k,v in form.items() if v!=0}
    return dict(coordinates=coords,metric=fm,dilaton=0,C1=cv(C1),H=cv(H),F4=cv(F4))

@functools.lru_cache(maxsize=1)
def tables():
    return alpha3.tables("c10")

@functools.lru_cache(maxsize=8)
def _background(s,x0,y0,t):
    bg,_=alpha3.as_background(build(s,x0,y0,t))
    return bg

def prepare(s,x0,y0,q,t, *, old=False):
    s,x0,y0,q,t=map(S.Rational,(s,x0,y0,q,t))
    tabs,cont=tables()
    if old:
        from C7.J.backgrounds import abjm_ellipsoid as E
        metric, dil, c1, h, f4, _ = E.build(s,t)
        bg,_=alpha3.as_background(dict(coordinates=E.coordinates,metric=metric,dilaton=dil,C1=c1,H=h,F4=f4))
        point=E.point(x0,y0,(q*q-1)/(q*q+1))
    else:
        bg=_background(s,x0,y0,t)
        point={x:x0,y:y0,re[0]:q}
    return engine.Point(bg,point,tabs,cont)

def residue(pt,p):
    tabs,cont=tables()
    ri=int(root_of_minus_one(p))
    ls=pt.leaves(p,ri)
    outs=program.run(cont,ls,p)
    by_table=program.table_values(cont,outs,p)
    total=0
    for name,val in by_table.items():
        n=sum(count for field,count in engine.core.parse_sector(tabs[name]["sector"]).items() if field in ("H","F4"))
        prefactor=pow(ri,n,p)
        if name.endswith(".odd"):
            prefactor*=-ri*pt.eps_factor(p)*pow(background.residue(pt.measure0,p),-1,p)
        total=(total+prefactor*val)%p
    return total

def value(s,x0,y0,q,t,prime=None,*,old=False):
    pt=prepare(s,x0,y0,q,t,old=old)
    p=prime or next(background.prime_stream(pt))
    return p,residue(pt,p)

def exact(s,x0,y0,q,t, *, confirms=3, min_primes=5, max_primes=40, evidence=None):
    pt=prepare(s,x0,y0,q,t)
    mixed,modulus=0,1
    recent=None
    agreed=0
    rows=[]
    for p in background.prime_stream(pt,max_primes):
        try:
            a=residue(pt,p)
        except ZeroDivisionError:
            continue
        rows.append((p,a))
        mixed,modulus=engine.core.crt([mixed,a],[modulus,p])
        val=engine.core.rational(mixed,modulus)
        if val is not None and val==recent:
            agreed+=1
        else:
            recent,agreed=val,0
        if agreed>=confirms and len(rows)>=min_primes:
            if evidence is not None:
                evidence[:] = rows
            return val
    raise ArithmeticError(f"No stable rational reconstruction after {len(rows)} primes: {s,x0,y0,q,t}")

if __name__=='__main__':
    if sys.argv[1:]==['--batch']:
        for ln in sys.stdin:
            coords=json.loads(ln)
            evidence=[]
            val=exact(*coords,evidence=evidence)
            print(json.dumps({"point":coords,"value":str(val),"residues":evidence}),flush=True)
    else:
        st=time.monotonic()
        pt=tuple(map(S.Rational, sys.argv[1:6]))
        if '--exact' in sys.argv:
            evidence=[]
            print(exact(*pt,evidence=evidence),evidence,flush=True)
        else:
            prime=int(sys.argv[6]) if len(sys.argv)>6 else None
            print(*value(*pt,prime))
        print('Seconds:',time.monotonic()-st,file=sys.stderr)
