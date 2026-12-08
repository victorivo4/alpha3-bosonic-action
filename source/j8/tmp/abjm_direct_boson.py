"""Pointwise bosonic ABJM Laplace data from the generic covariant Hessian.

No spectral target enters this builder.  The real Euclidean reference uses
i times the Chern--Simons connection; the electric flux is then continued
analytically to q=6i/R7 (no complex conjugation of q in the reverse block).
The frame indices 0..3 are H4 and 4..10 are S7. Circle tangent is index10.
"""
from itertools import combinations,combinations_with_replacement,permutations
from pathlib import Path
import json
import numpy as np

D=11
S2=list(combinations_with_replacement(range(D),2))
L3=list(combinations(range(D),3))
L2=list(combinations(range(D),2))
Sidx={v:i for i,v in enumerate(S2)}
Fidx={v:i for i,v in enumerate(L3)}

def sign(v):return (-1)**sum(v[i]>v[j] for i in range(len(v)) for j in range(i+1,len(v)))
def form(I):
 a=np.zeros((D,)*len(I),dtype=float)
 for p in permutations(I):a[p]=sign(p)
 return a

HB=[]
for a,b in S2:
 h=np.zeros((D,D));h[a,b]=h[b,a]=1;HB.append(h)
CB=[form(I) for I in L3]

def components_h(h):return np.array([h[a,b] for a,b in S2])
def components_c(c):return np.array([c[I] for I in L3])

def generator_h(a,b):
 A=np.zeros((D,D));A[a,b]=1;A[b,a]=-1
 return np.stack([components_h(A@h+h@A.T) for h in HB],axis=1)

def generator_form(a,b,p):
 bas=list(combinations(range(D),p));idx={I:i for i,I in enumerate(bas)}
 M=np.zeros((len(bas),len(bas)))
 for col,I in enumerate(bas):
  # action on wedge basis: e_b -> e_a, e_a -> -e_b
  for r,x in enumerate(I):
   if x not in (a,b):continue
   J=list(I);J[r]=a if x==b else b
   if len(set(J))<p:continue
   M[idx[tuple(sorted(J))],col]+=(1 if x==b else -1)*sign(J)
 return M

def build(R7=2.,electric=True):
 ka=-4/R7**2;ks=1/R7**2
 q=6*(1j if electric else 1)/R7
 G=q*form((0,1,2,3));g2=np.einsum('abcd,abcd->',G,G)
 T=np.einsum('mabc,nabc->mn',G,G)
 Ric=np.diag([3*ka]*4+[6*ks]*7);R=np.trace(Ric)
 Riem=np.zeros((D,D,D,D))
 for lo,hi,k in [(0,4,ka),(4,11,ks)]:
  for a in range(lo,hi):
   for b in range(lo,hi):Riem[a,b,a,b]+=k;Riem[a,b,b,a]-=k
 Nh=np.array([[.5*np.einsum('mn,mn->',h,t)-.25*np.trace(h)*np.trace(t) for t in HB] for h in HB])
 N=np.zeros((231,231));N[:66,:66]=Nh;N[66:,66:]=np.eye(165)
 Vh=[]
 for h in HB:
  tr=np.trace(h);hr=np.einsum('mn,mn->',h,Ric);ht=np.einsum('mn,mn->',h,T)
  YR=Ric@h+h@Ric-R*h/2-np.eye(D)*hr/2-tr*Ric/2+R*tr*np.eye(D)/4
  YG=-(T@h+h@T)/12-np.einsum('mpab,nqab,pq->mn',G,G,h,optimize=True)/4
  YG+=np.eye(D)*ht/24+tr*T/24-tr*g2*np.eye(D)/192+g2*h/96
  Y=YR+YG;GY=Y-np.eye(D)*np.trace(Y)/9
  EL=-2*np.einsum('mpnq,pq->mn',Riem,h)+Ric@h+h@Ric
  Vh.append(components_h(EL-2*GY))
 V=np.zeros((231,231),complex);V[:66,:66]=np.stack(Vh,axis=1)
 def hodge(p):
  bas=list(combinations(range(D),p))
  vals=[]
  for I in bas:
   na=sum(x<4 for x in I);ns=p-na
   vals.append(na*(4-na)*ka+ns*(7-ns)*ks)
  return np.diag(vals)
 V[66:,66:]=hodge(3)
 B=np.zeros((D,231,231),complex)
 for p in range(D):
  ep=np.eye(D)[:,p]
  Hc=[];CS=np.zeros((165,165),complex)
  for j,(I,c) in enumerate(zip(L3,CB)):
   u=np.einsum('mabc,abc->m',G,c)
   v=np.einsum('mbc,nbc->mn',G[:,p],c)
   sca=np.einsum('abc,abc->',G[p],c)
   bp=-(np.outer(ep,u)+np.outer(u,ep))/6+(v+v.T)/2+np.eye(D)*sca/9
   Hc.append(components_h(bp))
   used=[0,1,2,3,p]+list(I)
   if len(set(used))==8:
    J=tuple(x for x in range(D) if x not in used)
    CS[Fidx[J],j]=1j*q*sign(list(J)+[0,1,2,3,p]+list(I))
  Hc=np.stack(Hc,axis=1)
  B[p,:66,66:]=Hc;B[p,66:,:66]=-Hc.T@Nh;B[p,66:,66:]=CS
 C=-B/2
 E=V+sum(c@c for c in C)
 J=np.zeros((55,231,231))
 for n,(a,b) in enumerate(L2):
  J[n,:66,:66]=generator_h(a,b);J[n,66:,66:]=generator_form(a,b,3)
 OmLC=np.zeros((D,D,231,231))
 for n,(a,b) in enumerate(L2):
  k=ka if b<4 else ks if a>=4 else 0
  OmLC[a,b]=k*J[n];OmLC[b,a]=-k*J[n]
 ghosts={'diff':-Ric,'form2':hodge(2),'form1':hodge(1),'form0':np.zeros((1,1))}
 return dict(B=B,C=C,V=V,E=E,N=N,Nh=Nh,J=J,OmegaLC=OmLC,G=G,Riemann=Riem,Ricci=Ric,
             R=np.array(R),G2=np.array(g2),R7=np.array(R7),q=np.array(q),**{'E_'+s:v for s,v in ghosts.items()})

def main():
 data=build();B,C,V,E,N,J=data['B'],data['C'],data['V'],data['E'],data['N'],data['J']
 eps=1e-9
 assert max(np.max(abs(N@bp+(N@bp).T)) for bp in B)<eps
 assert np.max(abs(N@V-(N@V).T))<eps
 assert all(np.max(abs(N@j+j.T@N))<eps for j in J)
 R=data['R'].item();g2=data['G2'].item()
 assert abs(np.trace(E)-(91*R-35*g2/36))<eps
 assert abs(np.trace(C[10]@C[10])-g2/8)<eps
 comm=lambda a,b:a@b-b@a
 commE=[np.linalg.norm(comm(c,E)) for c in C]
 Om=[data['OmegaLC'][a,b]+comm(C[a],C[b]) for a,b in L2]
 covOm=[max(np.linalg.norm(comm(c,om)) for c in C) for om in Om]
 meta={'R7':data['R7'].item(),'q':str(data['q'].item()),'R':R,'G2':str(g2),
       'dimension':231,'traceE':str(np.trace(E)),'traceCcircle2':str(np.trace(C[10]@C[10])),
       'commutator_C_E_norms':commE,'max_commutator_C_Omega_norm':max(covOm),
       'Vh_eigenvalues':{str(round(x.real,9)):int(sum(abs(y-x)<1e-7 for y in np.linalg.eigvals(V[:66,:66]))) for x in np.linalg.eigvals(V[:66,:66])}}
 path=Path(__file__).with_suffix('.npz');np.savez_compressed(path,**data)
 Path(__file__).with_suffix('.json').write_text(json.dumps(meta,indent=2)+'\n')
 print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
