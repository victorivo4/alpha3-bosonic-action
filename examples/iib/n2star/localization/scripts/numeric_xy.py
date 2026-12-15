#!/usr/bin/env python
"""
Direct deterministic quadrature of the EXACT planar double integral (no Fourier/Mellin step):

    D(lambda) = int dx dy rho(x) rho(y) K'(x - y),
    rho(x) = 2 sqrt(mu^2 - x^2)/(pi mu^2),  mu = sqrt(lambda)/(2 pi),
    K(x) = -H'(x)/H(x) = x [psi(1+ix) + psi(1-ix) + 2 gamma_E],
    K'(x) = 2 Re psi(1+ix) + 2 gamma_E - 2 x Im psi'(1+ix).

The double integral is written exactly as an iterated integral over the difference v = (y-x)/mu
and the centre of mass:  D = 2 int_0^2 dv p(v) K'(mu v),
    p(v) = (8/pi^2) int_0^{1-v/2} dw sqrt( (1-(w-v/2)^2) (1-(w+v/2)^2) )
(autocorrelation of the unit semicircle; both integrals done by mpmath tanh-sinh quadrature).
K' is also checked against its definition from H(x) = prod_n (1+x^2/n^2)^n e^{-x^2/n}.

Writes one line per lambda (incremental) to out/xy_results.txt:  lambda  D_xy  seconds
Run:  OMP_NUM_THREADS=1 python3 scripts/numeric_xy.py [lambda ...]
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import mpmath as mp

mp.mp.dps = 42
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "xy_results.txt")

def Kp(x):
    z = 1 + 1j * x
    return 2 * mp.re(mp.digamma(z)) + 2 * mp.euler - 2 * x * mp.im(mp.psi(1, z))

def Kp_from_H(x):
    # K'(x) = -(log H)''(x),  log H(x) = sum_n [ n log(1 + x^2/n^2) - x^2/n ]
    # termwise second derivative: -(log H)'' = sum_n [ 2/n - 2 n (n^2 - x^2)/(n^2 + x^2)^2 ]
    return mp.nsum(lambda n: 2 / n - 2 * n * (n ** 2 - x ** 2) / (n ** 2 + x ** 2) ** 2, [1, mp.inf])

def logH(x):
    return mp.nsum(lambda n: n * mp.log(1 + x ** 2 / n ** 2) - x ** 2 / n, [1, mp.inf])

def p(v):
    a = v / 2
    h = lambda w: mp.sqrt(max(mp.mpf(0), (1 - (w - a) ** 2) * (1 - (w + a) ** 2)))
    top = 1 - a
    if top <= 0:
        return mp.mpf(0)
    pts = [mp.mpf(0)]
    mid = top - 2 * v
    if mid > 0:
        pts.append(mid)
    pts.append(top)
    return 8 / mp.pi ** 2 * mp.quad(h, pts)

def D_xy(lam):
    mu = mp.sqrt(lam) / (2 * mp.pi)
    pts = [mp.mpf(0)]
    x = 1 / mu
    while x < 2:
        pts.append(x); x *= 2
    pts += [mp.mpf('1.9'), mp.mpf(2)]
    pts = sorted(set([q for q in pts if q <= 2]))
    return mp.re(2 * mp.quad(lambda v: p(v) * Kp(mu * v), pts))

def checks():
    print("== checks ==")
    for x in [mp.mpf('0.3'), mp.mpf('1.7'), mp.mpf('12.5')]:
        a, b = Kp(x), Kp_from_H(x)
        c = -mp.diff(logH, x, 2)
        print(f"K'({x}): digamma = {mp.nstr(a, 25)}  series = {mp.nstr(b, 25)}  -d^2 logH = {mp.nstr(c, 20)}")
    norm = 2 * mp.quad(p, [0, mp.mpf('0.01'), mp.mpf('0.1'), 1, 2])
    print("normalisation 2 int_0^2 p(v) dv =", mp.nstr(norm, 30))
    # second moment: <(x-y)^2>/mu^2 = 2 <u^2> = 1/2 for the unit semicircle
    m2 = 2 * mp.quad(lambda v: v ** 2 * p(v), [0, mp.mpf('0.1'), 1, 2])
    print("second moment 2 int v^2 p(v) dv =", mp.nstr(m2, 30), " (expected 1/2)")

def main(lams):
    checks()
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            if line.strip() and not line.startswith('#'):
                done.add(line.split()[0])
    else:
        with open(OUT, 'w') as fh:
            fh.write("# provenance: scripts/numeric_xy.py ; D_xy = direct iterated quadrature of int rho rho K'(x-y), mp.dps=42\n")
            fh.write("# lambda  D_xy  seconds\n")
    for lam_s in lams:
        if lam_s in done:
            print("skip", lam_s); continue
        t0 = time.time()
        d = D_xy(mp.mpf(lam_s))
        line = f"{lam_s} {mp.nstr(d, 40)} {time.time() - t0:.1f}\n"
        with open(OUT, 'a') as fh:
            fh.write(line)
        print(line, end='', flush=True)

if __name__ == "__main__":
    lams = sys.argv[1:] or ['1', '100', '1000', '10000', '100000', '1000000']
    main(lams)
