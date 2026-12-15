#!/usr/bin/env python
"""
Blind strong-coupling fits of the EXACT finite-lambda planar Taylor coefficients f_{2p}(lambda) =
d^{2p}/dM^{2p} (N^-2 log Z)|_{M=0}, p = 2,3,4, computed by scripts/tbasis.py (data: out/tbasis_results.txt).

Nothing from the analytic strong-coupling derivation is used in the fits: the ansatz is
    f_{2p}(lambda) = sum_{j in J} a_j lambda^{-j/2}   (+ optionally b log(lambda) + b' log(lambda)/lambda)
with ALL integer and half-integer powers free (including j = 1, 2 which the analysis predicts to vanish).
Weighted least squares (weights 1/sigma, sigma = max(|refined - base|, 3e-16 |f|)) in mpmath.
Several ansatz sizes and lambda windows are used; the spread of a_3 is the quoted uncertainty.

Predictions (analytic strong-coupling expansion, see README):  a_0 = 6, -60, 1680 ;  a_1 = a_2 = 0 ;  a_3/zeta(3) = 96, -2160, 100800.
Run: python scripts/fit_higher.py  > out/fit_higher.txt
"""
import os
import mpmath as mp

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
z3 = mp.zeta(3)


def load():
    rows = []
    for line in open(os.path.join(HERE, "..", "out", "tbasis_results.txt")):
        if line.startswith('#') or not line.strip():
            continue
        q = line.split()
        lam = mp.mpf(q[0])
        f = [mp.mpf(x) for x in q[1:5]]
        d = [abs(float(x)) for x in q[5:9]]
        rows.append((lam, f, d))
    rows.sort(key=lambda r: r[0])
    return rows


def wls(rows, p, powers, logs=(), lmin=0, lmax=1e99, shift=0):
    data = [r for r in rows if lmin <= r[0] <= lmax]
    cols = []
    for j in powers:
        cols.append(lambda L, j=j: L ** (-mp.mpf(j) / 2))
    for kind in logs:
        if kind == 'log':
            cols.append(lambda L: mp.log(L))
        if kind == 'log/lam':
            cols.append(lambda L: mp.log(L) / L)
    n, m = len(data), len(cols)
    if n < m:
        return None
    A = mp.matrix(n, m); b = mp.matrix(n, 1)
    for i, (L, f, d) in enumerate(data):
        val = f[p - 1] - shift
        sig = max(d[p - 1], 3e-16 * abs(float(f[p - 1])))     # floor: float64 resolution of the unshifted value
        for c in range(m):
            A[i, c] = cols[c](L) / sig
        b[i] = val / sig
    Q, R = mp.qr(A)
    x = mp.lu_solve(R[:m, :m], (Q.T * b)[:m, :])
    res = A * x - b
    chi2 = sum(res[i] ** 2 for i in range(n))
    return x, chi2, n


PRED = {2: (6, 96), 3: (-60, -2160), 4: (1680, 100800)}


def main():
    rows = load()
    print("provenance: out/tbasis_results.txt (scripts/run_tbasis.py -> scripts/tbasis.py, float64); fits: scripts/fit_higher.py")
    print(f"lambda values: {[mp.nstr(r[0], 6) for r in rows]}")
    print("max |refined-base| (f2,f4,f6,f8):", [max(r[2][k] for r in rows) for k in range(4)])
    print()
    print("(R) subtracted ratio R = lambda^{3/2} (f_2p - a_0^pred)/zeta(3); predicted limit a_3/zeta(3), no 1/lambda term predicted")
    print(f"{'lambda':>8} {'p=2 (->96)':>22} {'p=3 (->-2160)':>22} {'p=4 (->100800)':>22}")
    for L, f, d in rows:
        out = []
        for p in (2, 3, 4):
            out.append(mp.nstr(L ** 1.5 * (f[p - 1] - PRED[p][0]) / z3, 14))
        print(f"{mp.nstr(L, 7):>8} {out[0]:>22} {out[1]:>22} {out[2]:>22}")
    print()
    configs = [
        ("J=0..7", list(range(0, 8)), (), 300),
        ("J=0..8", list(range(0, 9)), (), 300),
        ("J=0..9", list(range(0, 10)), (), 300),
        ("J=0..10", list(range(0, 11)), (), 300),
        ("J=0..8", list(range(0, 9)), (), 1000),
        ("J=0..9", list(range(0, 10)), (), 1000),
        ("J=0..7", list(range(0, 8)), (), 3000),
        ("J=0..9 + log, log/lam", list(range(0, 10)), ('log', 'log/lam'), 300),
        ("J=0..8 + log, log/lam", list(range(0, 9)), ('log', 'log/lam'), 1000),
    ]
    for p in (2, 3, 4):
        a0p, a3p = PRED[p]
        print(f"(F) blind fits for f_{2*p}:  predicted a_0 = {a0p}, a_1 = a_2 = 0, a_3/zeta(3) = {a3p}")
        print(f"   {'ansatz':<24} {'lam_min':>7} {'npts':>4} {'a_0':>22} {'a_1':>11} {'a_2':>11} {'a_3/zeta(3)':>22} {'rel.dev a_3':>11} {'a_4':>11} {'a_5':>11} {'b_log':>10} {'chi2/dof':>9}")
        a3s = []
        nolog, withlog = [], []
        best = None
        for name, powers, logs, lmin in configs:
            r = wls(rows, p, powers, logs, lmin)
            if r is None:
                continue
            x, chi2, n = r
            dof = max(1, n - len(powers) - len(logs))
            a = {j: x[i] for i, j in enumerate(powers)}
            blog = mp.nstr(x[len(powers)], 3) if logs else ''
            a3 = a[3] / z3
            if chi2 / dof < 10:
                a3s.append(a3)
                (nolog if not logs else withlog).append(abs((a3 - a3p) / a3p))
            if not logs and (best is None or chi2 / dof < best[0]):
                best = (chi2 / dof, a3, name, lmin)
            print(f"   {name:<24} {lmin:>7} {n:>4} {mp.nstr(a[0], 18):>22} {mp.nstr(a[1], 3):>11} {mp.nstr(a[2], 3):>11} "
                  f"{mp.nstr(a3, 16):>22} {mp.nstr((a3 - a3p) / a3p, 2):>11} {mp.nstr(a[4], 4):>11} {mp.nstr(a[5], 5):>11} {blog:>10} {mp.nstr(chi2 / dof, 3):>9}")
        spread = max(abs(v - a3p) for v in a3s) / abs(a3p)
        print(f"   ==> fits with chi2/dof < 10: {len(a3s)};  max |a_3/zeta(3) - ({a3p})|/|{a3p}| among them = {mp.nstr(spread, 3)}")
        print(f"   ==> acceptable fits without log terms: {len(nolog)}, max rel.dev {mp.nstr(max(nolog), 3) if nolog else '-'};"
              f"  with free log terms: {len(withlog)}, max rel.dev {mp.nstr(max(withlog), 3) if withlog else '-'}")
        print(f"   ==> smallest chi2/dof (no log terms): {best[2]}, lam>={best[3]}: a_3/zeta(3) = {mp.nstr(best[1], 14)},"
              f" rel.dev {mp.nstr((best[1] - a3p) / a3p, 3)}, chi2/dof = {mp.nstr(best[0], 3)}")
        print()


def accuracy(rows):
    """f_2 = D(lambda) is known to 40 digits from two independent computations (out/xy_results.txt, out/omega_results.txt)."""
    ref = {}
    for fn in ("xy_results.txt", "omega_results.txt"):
        path = os.path.join(HERE, "..", "out", fn)
        if os.path.exists(path):
            for line in open(path):
                if line.startswith('#') or not line.strip():
                    continue
                q = line.split()
                ref[mp.mpf(q[0])] = mp.mpf(q[1])
    print("(A) accuracy of the float64 data: f_2 from scripts/tbasis.py versus the 40-digit D(lambda) of out/xy_results.txt, out/omega_results.txt")
    worst = 0
    for L, f, d in rows:
        if L in ref:
            e = abs(f[0] - ref[L]) / ref[L]
            worst = max(worst, e)
            print(f"   lambda={mp.nstr(L, 7):>8}  f_2 = {mp.nstr(f[0], 17)}   D = {mp.nstr(ref[L], 20)}   rel.err = {mp.nstr(e, 2)}")
    print(f"   worst relative error {mp.nstr(worst, 2)}")
    print()


def constrained(rows):
    print("(C) semi-constrained fits (NOT blind): a_0 fixed to the integer found by the blind fits (= Russo-Zarembo value),")
    print("    a_1 = a_2 = 0 imposed (blind fits: consistent with 0); free a_3 .. a_J; last three rows also impose a_4 = 0.")
    print("    Also reports a_5/zeta(5).")
    z5 = mp.zeta(5)
    for p in (2, 3, 4):
        a0p, a3p = PRED[p]
        for J, lmin, no4 in ((8, 300, 0), (9, 300, 0), (8, 1000, 0), (9, 1000, 0), (7, 3000, 0),
                             (9, 300, 1), (9, 1000, 1), (8, 3000, 1)):
            powers = [j for j in range(3, J + 1) if not (no4 and j == 4)]
            r = wls(rows, p, powers, (), lmin, shift=a0p)
            if r is None:
                continue
            x, chi2, n = r
            dof = max(1, n - len(powers))
            a = {j: x[i] for i, j in enumerate(powers)}
            a3 = a[3] / z3
            a4s = mp.nstr(a[4], 3) if 4 in a else '(=0)'
            print(f"   f_{2*p}: J={J} lam>={lmin:<5} n={n:>2}  a_3/zeta(3) = {mp.nstr(a3, 16):>20}  rel.dev {mp.nstr((a3 - a3p) / a3p, 2):>9}"
                  f"   a_4 = {a4s:>10}   a_5/zeta(5) = {mp.nstr(a[5] / z5, 8):>14}   chi2/dof = {mp.nstr(chi2 / dof, 3)}")
    print("    observation (not derived): a_5/zeta(5) = 12, -288, 11340, -756000 for d^2..d^8 would follow from a lambda^{-5/2}")
    print("    term 3 zeta(5) M^2 (2 - M^2) (1+M^2)^{-3/2}; d^2 = 12 zeta(5) is the known M=0 result.")


if __name__ == "__main__":
    main()
    accuracy(load())
    constrained(load())
