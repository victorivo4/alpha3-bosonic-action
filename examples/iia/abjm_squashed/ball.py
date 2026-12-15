"""Compute the quadratic C10 projection on the conformally flat H4 ball."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import lru_cache
import json
import multiprocessing
from pathlib import Path
import sys

import sympy as s

from sparse import add, alpha3, background, coords, derivative, engine, re, im, residue, tables, wedge
from samples import AMPLITUDES

RADII = ('0', '1/4', '1/2', '3/4', '1/3')
Q_NODES = ('0', '1')
OUTPUT = Path(__file__).resolve().parent / 'ball-points'

@lru_cache(maxsize=12)
def build(radius,t):
    x,y,z,w = coords[:4]
    omega = 1-x*x-y*y-z*z-w*w
    cfg = t*s.Matrix([-y,x-radius,-w,z])/2
    field = {(0,1):t,(2,3):t}
    norm = 1+sum(v*v for v in (*re,*im))
    p = s.Matrix([*re,*im])
    jp = s.Matrix([-v for v in im]+list(re))
    cp = s.eye(6)/norm-(p*p.T+jp*jp.T)/norm**2
    K = s.Matrix([-im[0],-im[1],0,re[0],re[1],0])
    kk = cp*K
    ext_metric = s.eye(4)/omega**2
    g = s.zeros(10,10)
    g[:4,:4] = ext_metric + (K.T*kk)[0]*cfg*cfg.T
    g[4:,4:] = cp
    g[4:,:4] = kk*cfg.T
    g[:4,4:] = cfg*kk.T
    u=(re[0]**2+re[1]**2+im[0]**2+im[1]**2-re[2]**2-im[2]**2-1)/norm
    theta={(i+4,):jp[i]/norm for i in range(6)}
    eta={(i+4,):jp[i]/norm*(1 if i%3<2 else -1) for i in range(6)}
    C1=add(theta,{(i,):u*cfg[i]/2 for i in range(4) if cfg[i]})
    H={k[:-1]:v for k,v in wedge(field,derivative({(10,):-u/4})).items()}
    vol={(0,1,2,3):-16/omega**4}
    F4=add(vol,wedge(field,derivative(eta)),wedge(H,C1),scale=[-s.Rational(3,8),-s.Rational(1,4),-1])
    cv=lambda form: {tuple(coords[i] for i in k):v for k,v in form.items() if v!=0}
    bg,_ = alpha3.as_background(dict(coordinates=coords, metric=g, dilaton=0, C1=cv(C1), H=cv(H), F4=cv(F4)))
    return bg

def output_path(case):
    return OUTPUT / ('_'.join(case).replace('/','-')+'.json')

def run(case):
    output = output_path(case)
    if output.exists():
        return None
    radius,q,t = map(s.Rational,case)
    bg = build(radius,t)
    table, contraction = tables()
    pt = engine.Point(bg,{coords[0]:radius,re[0]:q},table,contraction)
    mixed, modulus = 0, 1
    previous = None
    confirmations = 0
    evidence = []
    for p in background.prime_stream(pt,30):
        try:
            a=residue(pt,p)
        except ZeroDivisionError:
            continue
        evidence.append((p,a))
        mixed,modulus = engine.core.crt([mixed,a],[modulus,p])
        value=engine.core.rational(mixed,modulus)
        confirmations = confirmations+1 if value is not None and value==previous else 0
        previous = value
        if confirmations>=3 and len(evidence)>=5:
            break
    else:
        raise ArithmeticError(f'Unstable CRT for {case}')
    temp=output.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(point=case,density=str(value),evidence=evidence))+'\n')
    temp.replace(output)
    return case,value

def main():
    OUTPUT.mkdir(exist_ok=True)
    points = [(r,q,t) for t in AMPLITUDES for r in RADII for q in Q_NODES
              if not output_path((r,q,t)).exists()]
    print(f'{len(points)} quadratic projection samples pending',flush=True)
    tables()
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]),mp_context=multiprocessing.get_context('fork')) as pool:
        for job in as_completed([pool.submit(run,case) for case in points]):
            print(job.result(),flush=True)

if __name__=='__main__':
    main()
