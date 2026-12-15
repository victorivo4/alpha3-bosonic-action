"""Verify the exact H4 ball sample values with a covering CRT modulus."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
import sys

import sympy as s

from ball import OUTPUT, build
from sparse import coords, engine, re, tables
from certify import verify_point

CERTIFIED = Path(__file__).resolve().parent / 'certified-ball'

def run(path):
    out = CERTIFIED / path.name
    if out.exists():
        return
    data = json.loads(path.read_text())
    radius,q,t = map(s.Rational,data['point'])
    table, contraction = tables()
    pt=engine.Point(build(radius,t),{coords[0]:radius,re[0]:q},table,contraction)
    cert = {}
    count = verify_point(pt,data['density'],prior=data['evidence'],evidence=cert)
    temp=out.with_suffix('.tmp')
    temp.write_text(json.dumps({**data,'certificate':cert},sort_keys=True)+'\n')
    temp.replace(out)
    return data['point'],count

if __name__ == '__main__':
    CERTIFIED.mkdir(exist_ok=True)
    inputs=sorted(OUTPUT.glob('*.json'))
    assert len(inputs)==30,len(inputs)
    tables()
    with ProcessPoolExecutor(max_workers=5,mp_context=multiprocessing.get_context('fork')) as pool:
        for job in as_completed([pool.submit(run,filepath) for filepath in inputs]):
            print(job.result(),flush=True)
