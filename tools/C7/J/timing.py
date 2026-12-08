"""Time per point on the test backgrounds of C7/J/backgrounds/synthetic.py (no symmetry; they do not solve the
equations of motion: timing and cross-checks only).

    python3 -B -m C7.J.timing C7/E/tables K KIND [--exact] [--log]

K: number of coordinates the fields depend on.  KIND: wgeo / wall (nearly diagonal frame; metric, dilaton and
C1 / all five fields), geo / all (every metric component varies).  Prints one line of JSON at the end; --log
prints the stages as they finish, with the time and the memory so far.
"""
import json
import resource
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE / 'backgrounds'))
from C7.J import background as G, core, engine, floating, program     # noqa: E402
from synthetic import fields, warped                                  # noqa: E402


def main():
    folder, k, kind = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    tables = core.load_tables(folder)
    prog = program.cached(tables, log=print)
    d = warped(k, kind[1:]) if kind[0] == 'w' else fields(k, kind)
    bg = G.Background(d['coordinates'], d['metric'], dilaton=d['dilaton'], B=d.get('B'), C1=d['C1'], C3=d.get('C3'), name=f'{kind}{k}')
    t, c = time.time(), time.process_time()
    peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20                       # noqa: E731
    log = (lambda text: print(f'[{time.time() - t:8.1f} s, {peak():6.2f} GiB] {text.strip()}', file=sys.stderr, flush=True)) if '--log' in sys.argv else None
    if '--exact' in sys.argv:
        rep = engine.evaluate(bg, {}, tables, prog, log=log)
        out = dict(J8=str(rep['J8']), J8_float=float(rep['J8']), primes=len(rep['primes']) + 1)
    else:
        rep = floating.evaluate(bg, {}, tables, prog, log=log)
        out = dict(J8=[rep['J8'].real, rep['J8'].imag], size=rep['size'], leaves_s=rep['leaves_s'], contraction_s=rep['contraction_s'], matches=rep['matches'],
                   entries=rep['entries'], nonzero_terms=rep['nonzero_terms'])
    print(json.dumps(dict(coordinates=k, kind=kind, **out, wall_s=round(time.time() - t, 2), cpu_s=round(time.process_time() - c, 2),
                          peak_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2))))


if __name__ == '__main__':
    main()
