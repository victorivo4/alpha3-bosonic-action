#!/usr/bin/env python
"""
Driver for scripts/tbasis.py: computes f_2, f_4, f_6, f_8 (d^{2p}/dM^{2p} of N^-2 log Z at M=0, planar, exact in
lambda) on a list of lambda values, twice (base settings, and refined settings Nm*1.3, ng=22, panel 0.8),
and appends to out/tbasis_results.txt:
    lambda  f2  f4  f6  f8   |df2| |df4| |df6| |df8|  (refined - base)   Nm  Q  seconds
Restartable (skips lambdas already present).
Run: OMP_NUM_THREADS=1 python scripts/run_tbasis.py [lambda ...]
"""
import os, sys, time, math
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tbasis as tb

OUT = os.path.join(HERE, "..", "out", "tbasis_results.txt")
DEFAULT = ['300', '400', '500', '700', '1000', '1400', '2000', '3000', '4000', '5000', '7000', '10000', '14000',
           '20000', '30000', '40000', '50000', '70000', '100000', '140000', '200000']


def main(lams):
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            if line.strip() and not line.startswith('#'):
                done.add(line.split()[0])
    else:
        with open(OUT, 'w') as fh:
            fh.write("# provenance: scripts/run_tbasis.py (scripts/tbasis.py), float64, exact finite-lambda planar perturbation theory\n")
            fh.write("# lambda f2 f4 f6 f8 d2 d4 d6 d8 Nm Q seconds   (d = refined - base)\n")
    for ls in lams:
        if ls in done:
            print('skip', ls); continue
        t0 = time.time()
        fd, info = tb.solve(float(ls))
        Nm = info['Nm']
        fr, info2 = tb.solve(float(ls), int(1.3 * Nm), 22, 0.8)
        d = [fr[p] - fd[p] for p in range(1, 5)]
        line = (f"{ls} " + " ".join(f"{fd[p]:.17e}" for p in range(1, 5)) + " " +
                " ".join(f"{x:.2e}" for x in d) + f" {Nm} {info['Q']} {time.time() - t0:.1f}\n")
        with open(OUT, 'a') as fh:
            fh.write(line)
        print(line, end='', flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
