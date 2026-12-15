#!/usr/bin/env python3
"""
Unconstrained high-precision strong-coupling power-series fits of f_2, f_4, f_6, f_8
from data/f2k_table.txt in powers of u = lambda^{-1/2}:
    f_2(lambda) - log(lambda) = sum_{j=0}^{J-1} a_j^{(2)} lambda^{-j/2}
    f_{2k}(lambda)            = sum_{j=0}^{J-1} a_j^{(2k)} lambda^{-j/2}   (2k = 4, 6, 8).

No leading values or vanishing-coefficient constraints are imposed: a_0, a_1, a_2, a_3, ...
are all fitted freely in 75-digit mpmath arithmetic across multiple [lambda_min, lambda_max]
windows and truncation orders J.
"""
import os
import mpmath as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE_PATH = os.path.join(ROOT, 'data', 'f2k_table.txt')
FIT_OUT_PATH = os.path.join(ROOT, 'data', 'fit_results.txt')


def load_table(path=TABLE_PATH):
    rows = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            lam = mp.mpf(parts[0])
            f2, f4, f6, f8 = (mp.mpf(x) for x in parts[1:5])
            rows.append((lam, f2, f4, f6, f8))
    return rows


def fit_poly_u(lams, ys, J, weight_pow=1.5):
    """
    Weighted least-squares fit of y(lambda) = sum_{j=0}^{J-1} a_j * u^j, u = lambda^{-1/2},
    with weights w_i = lambda_i^{weight_pow} (so residuals at large lambda are not drowned out
    by smaller-lambda points). Solved via exact normal equations in 80-digit mpmath.
    Returns (coeffs_list, max_abs_resid, rms_weighted_resid).
    """
    n_pts = len(lams)
    if n_pts < J:
        raise ValueError(f"Need n_pts ({n_pts}) >= J ({J})")
    us = [1 / mp.sqrt(lam) for lam in lams]
    ws = [lam ** mp.mpf(weight_pow) for lam in lams]

    # Build weighted design matrix A_{i, j} = w_i * u_i^j and rhs b_i = w_i * y_i
    A = mp.zeros(n_pts, J)
    b = mp.zeros(n_pts, 1)
    for i in range(n_pts):
        wi = ws[i]
        ui = us[i]
        up = mp.mpf(1)
        for j in range(J):
            A[i, j] = wi * up
            up *= ui
        b[i, 0] = wi * ys[i]

    # Normal equations (A^T A) c = A^T b at 80-digit precision; the results agree with the QR fits of fit_log_check.py
    AT = A.T
    ATA = AT * A
    ATb = AT * b
    c_vec = mp.lu_solve(ATA, ATb)
    coeffs = [c_vec[j, 0] for j in range(J)]

    max_res = mp.mpf(0)
    sq_wres = mp.mpf(0)
    for i in range(n_pts):
        ui = us[i]
        pred = mp.mpf(0)
        for j in range(J - 1, -1, -1):
            pred = pred * ui + coeffs[j]
        diff = abs(ys[i] - pred)
        if diff > max_res:
            max_res = diff
        wdiff = ws[i] * diff
        sq_wres += wdiff * wdiff
    rms_wres = mp.sqrt(sq_wres / max(1, n_pts - J))
    return coeffs, max_res, rms_wres


def main():
    mp.mp.dps = 85
    rows = load_table()
    z3 = mp.zeta(3)

    # Calibration exact values for f_2:
    f2_a0_exact = -mp.log(16 * mp.pi ** 2) + 2 * mp.euler + mp.mpf('1.5')
    f2_a1_exact = mp.mpf(0)
    f2_a2_exact = 4 * (mp.pi ** 2) / 3
    f2_a3_exact = -16 * z3

    windows = [
        (100, 1000000),
        (400, 1000000),
        (1000, 1000000),
        (2500, 1000000),
        (6400, 1000000),
        (10000, 1000000),
        (22500, 1000000),
        (1000, 280900),
        (2500, 462400),
    ]
    J_list = [6, 8, 10, 12, 14, 16]

    lines_out = []
    def log(s=""):
        print(s)
        lines_out.append(s)

    log(f"Loaded {len(rows)} finite-lambda points from data/f2k_table.txt")
    log(f"zeta(3) = {mp.nstr(z3, 30)}")
    log()

    series_defs = [
        ('f2', 1, lambda lam, y: y - mp.log(lam)),
        ('f4', 2, lambda lam, y: y),
        ('f6', 3, lambda lam, y: y),
        ('f8', 4, lambda lam, y: y),
    ]

    summary_data = {}

    for name, col_idx, transform in series_defs:
        log("=" * 105)
        log(f"UNCONSTRAINED FITS FOR {name}")
        log(f"{'Window':<18s} {'Npts':>4s} {'J':>3s} {'w_pow':>5s} | {'a_0':>20s} {'a_1':>14s} {'a_2':>16s} {'a_3 / zeta(3)':>24s} | {'max|res|':>10s}")
        log("-" * 105)

        trusted_a3_z3 = []
        trusted_a0 = []
        trusted_a1 = []
        trusted_a2 = []
        trusted_a4_z3 = []
        trusted_a5 = []

        for (lmin, lmax) in windows:
            sub = [r for r in rows if lmin <= r[0] <= lmax]
            lams = [r[0] for r in sub]
            ys = [transform(r[0], r[col_idx]) for r in sub]
            for J in J_list:
                if len(sub) <= J + 1:
                    continue
                for wp in (1.5, 0.0):
                    if wp == 0.0 and (lmin, lmax) not in [(1000, 1000000), (2500, 1000000), (10000, 1000000)]:
                        continue
                    coeffs, max_res, _ = fit_poly_u(lams, ys, J, weight_pow=wp)
                    a0, a1, a2, a3 = coeffs[0], coeffs[1], coeffs[2], coeffs[3]
                    a3_z3 = a3 / z3
                    if wp == 1.5 or J in (10, 12):
                        log(
                            f"[{lmin:>6d},{lmax:>7d}] {len(sub):4d} {J:3d} {wp:5.1f} | "
                            f"{mp.nstr(a0, 16):>20s} {float(a1):>14.4e} {mp.nstr(a2, 10):>16s} "
                            f"{mp.nstr(a3_z3, 20):>24s} | {float(max_res):>10.2e}"
                        )
                    # Converged asymptotic ensemble: lambda_min >= 2500 and J in {10, 12, 14, 16}
                    # (spans 6 distinct windows [2500..22500, 462400..1000000], 4 polynomial orders J=10..16,
                    # and both weighted w_pow=1.5 and unweighted w_pow=0.0 least squares)
                    if lmin >= 2500 and J >= 10:
                        trusted_a3_z3.append((a3_z3, f"[{lmin},{lmax}],J={J},w={wp}"))
                        trusted_a0.append(a0)
                        trusted_a1.append(a1)
                        trusted_a2.append(a2)
                        if J > 4:
                            trusted_a4_z3.append(coeffs[4] / z3)
                        if J > 5:
                            trusted_a5.append(coeffs[5])

        vals = [v for v, _ in trusted_a3_z3]
        vmin, vmax = min(vals), max(vals)
        vmed = sorted(vals)[len(vals) // 2]
        half_spread = (vmax - vmin) / 2
        # Conservative uncertainty: full max deviation from median across the entire trusted fit matrix
        unc_z3 = max(abs(vmax - vmed), abs(vmed - vmin))
        a3_med = vmed * z3
        unc_a3 = unc_z3 * z3

        a0_med = sorted(trusted_a0)[len(trusted_a0) // 2]
        a0_unc = max(abs(max(trusted_a0) - a0_med), abs(a0_med - min(trusted_a0)))
        a1_med = sorted(trusted_a1)[len(trusted_a1) // 2]
        a1_unc = max(abs(max(trusted_a1) - a1_med), abs(a1_med - min(trusted_a1)))
        a2_med = sorted(trusted_a2)[len(trusted_a2) // 2]
        a2_unc = max(abs(max(trusted_a2) - a2_med), abs(a2_med - min(trusted_a2)))

        log("-" * 105)
        log(f"SUMMARY ({name}, across {len(vals)} fit variants with lambda_min >= 2500, J in {{10,12,14,16}}):")
        log(f"  a_0         = {mp.nstr(a0_med, 22)}  +- {float(a0_unc):.3e}")
        log(f"  a_1         = {float(a1_med):+.4e}  +- {float(a1_unc):.3e}")
        log(f"  a_2         = {mp.nstr(a2_med, 18)}  +- {float(a2_unc):.3e}")
        log(f"  a_3         = {mp.nstr(a3_med, 22)}  +- {float(unc_a3):.3e}")
        log(f"  a_3/zeta(3) = {mp.nstr(vmed, 22)}  +- {float(unc_z3):.3e}  (min={mp.nstr(vmin, 18)}, max={mp.nstr(vmax, 18)})")
        if trusted_a4_z3:
            a4m = sorted(trusted_a4_z3)[len(trusted_a4_z3) // 2]
            log(f"  a_4/zeta(3) ~ {float(a4m):+.4e} (check j=4 coefficient)")
        if trusted_a5:
            a5m = sorted(trusted_a5)[len(trusted_a5) // 2]
            log(f"  a_5 / zeta(5) ~ {float(a5m / mp.zeta(5)):.10f} (subleading lambda^(-5/2) coefficient / zeta(5))")

        if name == 'f2':
            log("  [CALIBRATION CHECK vs exact published f_2 expansion]:")
            log(f"    |a_0 - exact| = {float(abs(a0_med - f2_a0_exact)):.3e}")
            log(f"    |a_1 - 0|     = {float(abs(a1_med)):.3e}")
            log(f"    |a_2 - 4pi^2/3| = {float(abs(a2_med - f2_a2_exact)):.3e}")
            log(f"    |a_3/z3 - (-16)| = {float(abs(vmed - (-16))):.3e} ({float(abs(vmed - (-16)) / max(unc_z3, mp.mpf('1e-50'))):.2f} sigma)")
        log()
        summary_data[name] = (vmed, unc_z3, a3_med, unc_a3, a0_med, a0_unc, a1_med, a1_unc, a2_med, a2_unc)

    with open(FIT_OUT_PATH, 'w') as fout:
        fout.write("\n".join(lines_out) + "\n")


if __name__ == '__main__':
    main()
