#!/usr/bin/env python3
"""
Compute the high-precision (34+ significant digit) finite-lambda dataset of
f_2(lambda), f_4(lambda), f_6(lambda), f_8(lambda) across 36 values of lambda in [10^2, 10^6],
writing incrementally to data/f2k_table.txt and data/f2k_diagnostics.txt,
plus discretization convergence checks in data/convergence_check.txt.
"""
import os
import time
import resource
import mpmath as mp
from solver_bessel import solve_f2k_bessel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_PATH = os.path.join(ROOT, 'data', 'f2k_table.txt')
DIAG_PATH = os.path.join(ROOT, 'data', 'f2k_diagnostics.txt')
CONV_PATH = os.path.join(ROOT, 'data', 'convergence_check.txt')

# 36 couplings spanning [10^2, 10^6]:
# 34 exact integer squares lambda = s^2 (so sqrt(lambda) = s is exact integer!) plus 1000 and 100000.
S_GRID = [
    10, 12, 14, 17, 20, 24, 28, 32, 38, 45, 52, 60,
    70, 80, 90, 100, 115, 130, 150, 170, 195, 220,
    250, 285, 320, 360, 410, 465, 530, 600, 680, 775, 880, 1000
]
LAMBDAS = sorted({s * s for s in S_GRID} | {1000, 100000})


def peak_rss_mb():
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS, ru_maxrss is in bytes
    return ru / (1024.0 * 1024.0)


def main():
    mp.mp.dps = 65
    t_start = time.time()

    with open(TABLE_PATH, 'w') as ftab, open(DIAG_PATH, 'w') as fdiag:
        ftab.write("# lambda f_2 f_4 f_6 f_8\n")
        ftab.flush()
        fdiag.write("# lambda N Q_tot tail_r1 tail_r2 tail_r3 elapsed_s peak_rss_mb\n")
        fdiag.flush()

        results_by_lam = {}
        for idx, lam_int in enumerate(LAMBDAS, 1):
            lam_s = str(lam_int)
            # T_max=92, P_gl=30, omega_h_target=9.5; the cutoff T_max=92 limits f_6 to about 34 digits (data/convergence_check.txt)
            res = solve_f2k_bessel(
                lam_s,
                N=None,
                T_max=92.0,
                P_gl=30,
                omega_h_target=9.5,
                chunk_size=2048,
                dps=70,
            )
            results_by_lam[lam_int] = res
            s_f2 = mp.nstr(res['f2'], 38, min_fixed=0, max_fixed=0)
            s_f4 = mp.nstr(res['f4'], 38, min_fixed=0, max_fixed=0)
            s_f6 = mp.nstr(res['f6'], 38, min_fixed=0, max_fixed=0)
            s_f8 = mp.nstr(res['f8'], 38, min_fixed=0, max_fixed=0)

            ftab.write(f"{lam_int} {s_f2} {s_f4} {s_f6} {s_f8}\n")
            ftab.flush()

            rss = peak_rss_mb()
            tm = res['tail_max']
            fdiag.write(
                f"{lam_int} {res['N']} {res['Q_tot']} "
                f"{tm[1]:.3e} {tm[2]:.3e} {tm[3]:.3e} "
                f"{res['elapsed']:.2f} {rss:.1f}\n"
            )
            fdiag.flush()
            print(
                f"[{idx:2d}/{len(LAMBDAS)}] lam={lam_int:>7d} N={res['N']:3d} Q={res['Q_tot']:5d} "
                f"tail3={tm[3]:.2e} time={res['elapsed']:5.2f}s rss={rss:5.1f}MB",
                flush=True,
            )

    # Discretization convergence audit at 4 representative couplings up to 10^6:
    with open(CONV_PATH, 'w') as fconv:
        fconv.write("# Discretization convergence check: baseline vs refined (N+60, T_max=102, P_gl=34, wh=8.0)\n")
        fconv.write("# lambda N_base N_ref Q_base Q_ref |df2| |df4| |df6| |df8|\n")
        for lam_int in [100, 10000, 100000, 1000000]:
            base = results_by_lam[lam_int]
            ref = solve_f2k_bessel(
                str(lam_int),
                N=base['N'] + 60,
                T_max=102.0,
                P_gl=34,
                omega_h_target=8.0,
                chunk_size=2048,
                dps=70,
            )
            df2 = float(abs(base['f2'] - ref['f2']))
            df4 = float(abs(base['f4'] - ref['f4']))
            df6 = float(abs(base['f6'] - ref['f6']))
            df8 = float(abs(base['f8'] - ref['f8']))
            line = (
                f"{lam_int} {base['N']} {ref['N']} {base['Q_tot']} {ref['Q_tot']} "
                f"{df2:.3e} {df4:.3e} {df6:.3e} {df8:.3e}"
            )
            fconv.write(line + "\n")
            fconv.flush()
            print("CONV:", line, flush=True)

    print(f"All done in {time.time() - t_start:.1f}s; peak RSS = {peak_rss_mb():.1f} MB", flush=True)


if __name__ == '__main__':
    main()
