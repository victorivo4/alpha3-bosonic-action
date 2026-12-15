"""Exact C10 point samples for the analytic MPS integral."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import sympy as sp

from sparse import exact, alpha3

OUTPUT = Path(__file__).resolve().parent / 'exact-points'
FIT_POINTS = [('2', '5/4', str(y)) for y in range(3, 8)]
CHECK_POINT = ('3', '3/2', '5')
Q_NODES = ('0', '1', '3/4', '1/2')
AMPLITUDES = ('1', '2', '3')

def destination(point):
    return OUTPUT / ('_'.join(point).replace('/', '-') + '.json')

def calculate(point):
    output = destination(point)
    if output.exists():
        return None
    evidence = []
    started = time.monotonic()
    result = exact(*map(sp.Rational, point), evidence=evidence)
    item = dict(point=point, density=str(result), evidence=evidence,
                elapsed=round(time.monotonic()-started, 2))
    temp = output.with_suffix('.tmp')
    temp.write_text(json.dumps(item) + '\n')
    temp.replace(output)
    return point, result, item['elapsed']

def main():
    OUTPUT.mkdir(exist_ok=True)
    plan = [(s, x, y, q, t) for t in AMPLITUDES for (s,x,y) in FIT_POINTS+[CHECK_POINT]
            for q in (Q_NODES if (s,x,y) in FIT_POINTS[:2]+[CHECK_POINT] else Q_NODES[:3])]
    plan += [('2', '5/4', '3', '3/4', '4')]
    plan += list(tuple(p.split(',')) for p in sys.argv[2:])
    plan = list(dict.fromkeys(plan))
    pending = [point for point in plan if not destination(point).exists()]
    print(f'{len(pending)} exact C10 samples pending', flush=True)
    alpha3.tables('c10')
    with ProcessPoolExecutor(max_workers=int(sys.argv[1]), mp_context=multiprocessing.get_context('fork')) as pool:
        jobs = {pool.submit(calculate, pt): pt for pt in pending}
        for future in as_completed(jobs):
            pt = jobs[future]
            try:
                print(future.result(), flush=True)
            except Exception as exc:
                print('FAILED', pt, repr(exc), flush=True)
                raise

if __name__ == '__main__':
    main()
