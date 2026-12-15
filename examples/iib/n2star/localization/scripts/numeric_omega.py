#!/usr/bin/env python
"""
Deterministic high-precision evaluation of the planar quantity
    D(lambda) = N^-2 d^2 log Z/dM^2 |_{M=0}
in two representations (see README):

 (B) Bessel/Fourier form:   D = int_0^oo dw  w/(2 sinh^2(w/2)) * [1 - 4 J_1(mu w)^2/(mu w)^2],  mu = sqrt(lambda)/(2 pi)
 (MB) Mellin-Barnes form:   D = (1/2 pi) int_{-oo}^{oo} dt I(c + i t),  c = -1,
       I(s) = -(mu/2)^{-s} Gamma(3-s) Gamma(2-s) Gamma(s/2) zeta(1-s) / (Gamma(2-s/2)^2 Gamma(3-s/2)).

Writes one line per lambda (incremental, restartable) to out/omega_results.txt:
    lambda  D_B  D_MB  |D_B - D_MB|  quad_error_estimate_B  seconds
Run:  OMP_NUM_THREADS=1 python3 scripts/numeric_omega.py [lambda ...]
"""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import mpmath as mp

mp.mp.dps = 45
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "omega_results.txt")

def one_minus_rhohat2(t):
    # 1 - (2 J1(t)/t)^2 ; series for small t to avoid cancellation
    if abs(t) < mp.mpf('1e-3'):
        # (2J1(t)/t) = sum_k (-1)^k (t/2)^{2k} / (k! (k+1)!)
        s = mp.mpf(0); term_t = mp.mpf(1)
        for k in range(0, 30):
            s += (-1) ** k * (t / 2) ** (2 * k) / (mp.factorial(k) * mp.factorial(k + 1))
        return 1 - s * s
    return 1 - (2 * mp.besselj(1, t) / t) ** 2

def D_bessel(lam):
    mu = mp.sqrt(lam) / (2 * mp.pi)
    f = lambda w: w / (2 * mp.sinh(w / 2) ** 2) * one_minus_rhohat2(mu * w)
    Wmax = mp.mpf(110)     # f(110) ~ 220 e^{-110} ~ 3e-46
    h = mp.pi / mu
    nint = int(Wmax / h) + 1
    pts = [mp.mpf(0)] + [k * h for k in range(1, nint + 1)]
    # also make sure the small-w region (w < 1) is resolved even when h is large
    extra = [mp.mpf(x) for x in ('0.05', '0.1', '0.25', '0.5', '1', '2', '4', '8', '16', '32', '64')]
    pts = sorted(set(pts + [e for e in extra if e < pts[-1]]))
    val, err = mp.quad(f, pts, error=True)
    return val, err

def I(s, mu):
    return -mp.power(mu / 2, -s) * mp.gamma(3 - s) * mp.gamma(2 - s) * mp.gamma(s / 2) * mp.zeta(1 - s) / (
        mp.gamma(2 - s / 2) ** 2 * mp.gamma(3 - s / 2))

def D_MB(lam, c=mp.mpf(-1)):
    mu = mp.sqrt(lam) / (2 * mp.pi)
    # integrand is conjugate-symmetric in t; D = (1/pi) int_0^oo Re I(c+it) dt
    g = lambda t: mp.re(I(c + 1j * t, mu))
    # oscillation period in t ~ 2 pi / log(mu/2); break the range accordingly
    per = 2 * mp.pi / max(mp.mpf(1), abs(mp.log(mu / 2)))
    T = mp.mpf(80)        # e^{-pi T/2} ~ 1e-55
    n = int(T / per) + 1
    pts = [k * T / n for k in range(n + 1)]
    return mp.quad(g, pts) / mp.pi

def main(lams):
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT):
            if line.strip() and not line.startswith('#'):
                done.add(line.split()[0])
    else:
        with open(OUT, 'w') as fh:
            fh.write("# provenance: scripts/numeric_omega.py ; D_B = Bessel/Fourier integral, D_MB = Mellin-Barnes integral; mp.dps=45\n")
            fh.write("# lambda  D_B  D_MB  |D_B-D_MB|  quad_err_est_B  seconds\n")
    for lam_s in lams:
        if lam_s in done:
            print("skip", lam_s); continue
        lam = mp.mpf(lam_s)
        t0 = time.time()
        dB, eB = D_bessel(lam)
        dM = D_MB(lam)
        dt = time.time() - t0
        line = f"{lam_s} {mp.nstr(dB, 40)} {mp.nstr(dM, 40)} {mp.nstr(abs(dB - dM), 3)} {mp.nstr(eB, 3)} {dt:.1f}\n"
        with open(OUT, 'a') as fh:
            fh.write(line)
        print(line, end='', flush=True)

if __name__ == "__main__":
    lams = sys.argv[1:] or ['1', '10', '100', '300', '1000', '3000', '10000', '30000', '100000', '300000', '1000000']
    main(lams)
