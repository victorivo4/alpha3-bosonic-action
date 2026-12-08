"""Validate exact polarization-tensor extraction without n! DAG expansion."""
from fractions import Fraction as F
from collections import Counter
from math import factorial
from pathlib import Path
import json,time
from full_field_geometry_dag import Geometry
from full_field_geometry_independent_audit import LexicalEvaluator,jet_value,zeros
from base_rnc_kk_jets import Jet,variable

class PolarizedEvaluator(LexicalEvaluator):
    def value(self,node,env):
        row=self.g.d.nodes[node]
        if row[0]=='atom' and row[1].startswith('P_'):
            n=int(row[1].split('_')[1]);vals=tuple(env[a] for a in row[2]);D,I=vals[:n],vals[n:]
            if any(a>=self.d for a in D+I) or sorted(D)!=sorted(I):return F(0)
            return F(__import__('math').prod(factorial(v) for v in Counter(D).values()))
        return super().value(node,env)

def main():
    start=time.time();Jet.configure(2,8);x,y=variable(0),variable(1);s=x+2*y+3*x*y+x*x/7
    num=Jet(1);power=Jet(1)
    for n in range(1,9):power*=s;num+=power/F(factorial(n))
    g=Geometry(8);ev=PolarizedEvaluator(g,2,{'s':lambda I,D:jet_value(s,D)})
    checks=0
    for n in range(9):
        for a in (0,n//2,n):
            D=(0,)*a+(1,)*(n-a);labels=tuple('d'+str(k) for k in range(n))
            node=g.jet_fixed(g.rho(),labels)
            assert not any(g.d.nodes[k][0]=='x' for k in g.d.reachable([node]))
            got=ev.value(node,dict(zip(labels,D)));want=jet_value(num,D)
            assert got==want,(D,got,want)
            if n<=3:
                old=g.jet(g.rho(),labels)
                assert ev.value(old,dict(zip(labels,D)))==got
            checks+=1
    # A zero vertical partial derivative follows from P_n, not by dropping
    # the full vertical covariant derivative, which is independently tested.
    node=g.jet_fixed(g.rho(),('d',));assert ev.value(node,{'d':2})==0
    out={'scope':'Fixed unnormalized P_n exact jet extraction, no heat operation',
         'rho_mixed_derivative_checks_through_order8':checks,
         'direct_derivative_crosschecks_through_order3':True,
         'vertical_coordinate_derivative_zero':True,
         'P_definition':'P_n(D;I)=sum_permutations product H(D_r,I_perm(r)); no1/n!',
         'passed':True,'seconds':time.time()-start,'DAG_nodes':len(g.d.nodes)}
    Path('tmp/full_field_geometry_fixed_jet_check.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))

if __name__=='__main__':main()
