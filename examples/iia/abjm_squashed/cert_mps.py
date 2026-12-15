from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
from multiprocessing import get_context
import json,os,time

from certify import monomial_classes, verify
from sparse import tables

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"certified-mps"

def process(source):
    dest=OUT/source.name
    if dest.exists():
        prior=json.loads(dest.read_text())
        if 'certificate_primes' in prior:
            return source.name,prior['certificate_primes'],'cached'
    data=json.loads(source.read_text())
    evidence={}
    n=verify(*data['point'],data['density'],evidence=evidence,prior=data['evidence'])
    tmp=dest.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps({**data,'certificate_primes':n,**evidence})+'\n')
    tmp.replace(dest)
    return source.name,n,'certified'

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    files=list(sorted((ROOT/"exact-points").glob('*.json')))
    # Read immutable contraction metadata once, before forking.
    tables()
    monomial_classes()
    with ProcessPoolExecutor(max_workers=8,mp_context=get_context('fork')) as pool:
        tasks={pool.submit(process,p):p for p in files}
        failed=0
        for i,f in enumerate(as_completed(tasks),1):
            try:
                name,n,state=f.result()
                print(i,'/',len(files),name,state,n,flush=True)
            except Exception as e:
                failed+=1
                print(i,'/',len(files),tasks[f],repr(e),flush=True)
    if failed:
        raise RuntimeError(f'{failed} certificates failed')
