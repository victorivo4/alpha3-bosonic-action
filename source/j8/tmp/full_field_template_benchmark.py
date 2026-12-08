import time,resource,json
from pathlib import Path
from full_field_coefficient_kernels import CoefficientKernels
from full_field_geometry_dag import Geometry
q=time.perf_counter();g=Geometry(8);k=CoefficientKernels('form0',g);s=k.states[0];records=[]
for kind,n,V in [('M',8,('v','w')),('A',7,('v',)),('B',6,())]:
 t=time.perf_counter();b=k.J(kind,tuple('d'+str(i) for i in range(n)),V,s,s,prefix=kind+str(n)+'_')
 rec=dict(kind=kind,derivatives=n,seconds=time.perf_counter()-t,nodes=len(g.d.nodes),reachable=len(g.d.reachable([x.scalar_expression for x in b])),branches=len(b),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 records.append(rec);Path('tmp/full_field_template_benchmark.json').write_text(json.dumps(records,indent=2)+'\n');print(rec,flush=True)
