#!/usr/bin/env python3
"""Independent QR fits of the table data/f2k_table.txt, with and without a log.

Run from any directory: python3 -B /path/to/scripts/fit_log_check.py
Only mpmath and the standard library are required. No solver or fit routine of
this folder is imported. Input and output paths are relative to this script.

The objective is sum_i [w_i * (prediction_i - datum_i)]**2, with residual
multipliers w_i = lambda_i**1.5 or 1 (not weights under a square root).
All polynomial coefficients and the optional b are
free. The added term is b * lambda**(-3/2) * log(lambda), with natural log.

We scale u=lambda**(-1/2) to x=u/max(u) and divide all row weights by max(w).
These invertible scalings leave the objective's minimizer unchanged. In
this basis c_j = d_j/max(u)**j and b = d_log/max(u)**3. In particular the
logarithm remains log(lambda), not log(x): no hidden shift of c_3 occurs.

Householder QR (mpmath.qr_solve) avoids normal equations. Every fit is run
at 100 and 140 decimal digits, reparsing the input each time. A stringent
absolute/relative stability check on every coefficient guards arithmetic
error, including cancellation in the reported changes. This checks working
precision, not input accuracy or asymptotic truncation bias. The table has
38 printed significant digits; output digits do not imply physical accuracy.
"""

import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import mpmath as mp


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "f2k_table.txt"
OUTPUT = ROOT / "data" / "fit_log_check.txt"
WINDOWS = ((2500, 1000000), (6400, 1000000), (10000, 1000000),
           (22500, 1000000), (2500, 462400))
ORDERS = (10, 11, 12, 13, 14, 15, 16)
WEIGHT_POWERS = ("1.5", "0")
PRECISIONS = (100, 140)


def read_table():
    """Parse decimals directly at the active mpmath precision."""
    rows = []
    for line in INPUT.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Expected lambda, f2, f4, f6, f8")
        row = tuple(mp.mpf(field) for field in fields)
        if row[0] <= 0 or not all(mp.isfinite(x) for x in row):
            raise ValueError("Nonpositive coupling or nonfinite datum")
        rows.append(row)
    if not rows or len({r[0] for r in rows}) != len(rows):
        raise ValueError("Empty table or repeated coupling")
    return rows


def fit(rows, column, terms, weight_power, with_log):
    """Return physical coefficients, c3/zeta(3), and max unweighted residual."""
    nparams = terms + int(with_log)
    if len(rows) < nparams:
        raise ValueError("Underdetermined fit")
    umax = max(1 / mp.sqrt(row[0]) for row in rows)
    weights = [row[0] ** mp.mpf(weight_power) for row in rows]
    wmax = max(weights)
    design = mp.matrix(len(rows), nparams)
    rhs = mp.matrix(len(rows), 1)
    for i, row in enumerate(rows):
        x = 1 / (mp.sqrt(row[0]) * umax)
        w = weights[i] / wmax
        for j in range(terms):
            design[i, j] = w * x**j
        if with_log:
            design[i, terms] = w * x**3 * mp.log(row[0])
        rhs[i] = w * row[column]
    scaled, _ = mp.qr_solve(design, rhs)
    coeffs = [scaled[j] / umax**j for j in range(terms)]
    if with_log:
        coeffs.append(scaled[terms] / umax**3)
    residuals = []
    for row in rows:
        u = 1 / mp.sqrt(row[0])
        prediction = mp.polyval(list(reversed(coeffs[:terms])), u)
        if with_log:
            prediction += coeffs[-1] * u**3 * mp.log(row[0])
        residuals.append(abs(prediction - row[column]))
    return {"coeffs": coeffs, "ratio": coeffs[3] / mp.zeta(3),
            "residual": max(residuals), "dof": len(rows) - nparams}


def compute_ensemble(dps):
    results = {}
    with mp.workdps(dps):
        rows = read_table()
        for lower, upper in WINDOWS:
            subset = [r for r in rows if lower <= r[0] <= upper]
            for terms in ORDERS:
                for wp in WEIGHT_POWERS:
                    for name, column in (("f6", 3), ("f4", 2)):
                        for with_log in (False, True):
                            if len(subset) < terms + int(with_log):
                                continue
                            key = (name, lower, upper, terms, wp, with_log)
                            result = fit(subset, column, terms, wp, with_log)
                            result["n"] = len(subset)
                            results[key] = result
    return results


def main():
    low = compute_ensemble(PRECISIONS[0])
    high = compute_ensemble(PRECISIONS[1])
    with mp.workdps(PRECISIONS[1]):
        if low.keys() != high.keys():
            raise ArithmeticError("Precision runs selected different fits")
        coefficient_discrepancy = mp.mpf(0)
        ratio_discrepancy = mp.mpf(0)
        for key in high:
            for a, b in zip(low[key]["coeffs"], high[key]["coeffs"]):
                coefficient_discrepancy = max(
                    coefficient_discrepancy, abs(a - b) / max(1, abs(b)))
            ratio_discrepancy = max(ratio_discrepancy,
                                   abs(low[key]["ratio"] - high[key]["ratio"]))
        if coefficient_discrepancy > mp.mpf("1e-60") or ratio_discrepancy > mp.mpf("1e-65"):
            raise ArithmeticError("100/140 digit precision check failed: coefficients="
                                  + mp.nstr(coefficient_discrepancy, 8)
                                  + ", ratios=" + mp.nstr(ratio_discrepancy, 8))

        def fmt(value):
            return mp.nstr(value, 27)

        lines = [
            "Least-squares fits of f6 and f4 from data/f2k_table.txt to sum_{j<J} c_j lambda**(-j/2), with and without an added term b*lambda**(-3/2)*log(lambda).",
            "Input: data/f2k_table.txt; natural log; no fixed coefficients.",
            "Fits with J=11, 13, 15 are additional to the ensemble of scripts/fit_strong_coupling.py, which uses J=10, 12, 14, 16.",
            "Objective: sum (lambda**w_pow * residual)**2. w_pow=0 means unweighted.",
            "Scaled Householder QR; dps=100 and 140, output from 140-digit run.",
            "Maximum scaled coefficient precision discrepancy: " + fmt(coefficient_discrepancy),
            "Maximum absolute ratio precision discrepancy: " + fmt(ratio_discrepancy),
            "Delta = (c3/zeta3 with log) - (c3/zeta3 without log).",
            "b multiplies lambda**(-3/2)*log(lambda), without a zeta3 normalization.",
            "Statement tested for f6: abs(Delta) < 0.000216, which is 1e-7 relative to 2160.",
            "Zero dof means interpolation; zero residual is not a goodness-of-fit test.",
            "Printed digits reflect fit arithmetic, not accuracy of the physical asymptotic model.",
            "",
        ]
        for name, target in (("f6", -2160), ("f4", 96)):
            lines += [name,
                      "| window | N | J | w_pow | dof poly/log | c3/z3 poly | "
                      "c3/z3 log | Delta | b | abs(Delta)/abs(target) | "
                      "below 1e-7 (f6 only) | max residual poly/log |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
            deviations = []
            changes = []
            deviations_by_order = {terms: [] for terms in ORDERS}
            changes_by_order = {terms: [] for terms in ORDERS}
            for lower, upper in WINDOWS:
                for terms in ORDERS:
                    for wp in WEIGHT_POWERS:
                        key = (name, lower, upper, terms, wp, False)
                        if key not in high:
                            continue
                        base = high[key]
                        label = f"[{lower},{upper}], J={terms}, w_pow={wp}"
                        deviations.append((abs(base["ratio"] - target), label))
                        deviations_by_order[terms].append(abs(base["ratio"] - target))
                        log = high.get(key[:-1] + (True,))
                        prefix = [f"[{lower},{upper}]", str(base["n"]), str(terms), wp]
                        if log is None:
                            cells = prefix + [f"{base['dof']}/NA", fmt(base["ratio"]),
                                              "NA", "NA", "NA", "NA", "NA",
                                              fmt(base["residual"]) + "/NA"]
                            lines.append("| " + " | ".join(cells) + " |")
                            continue
                        delta = log["ratio"] - base["ratio"]
                        changes.append((abs(delta), label, wp, log["dof"]))
                        changes_by_order[terms].append(abs(delta))
                        status = "NA"
                        if name == "f6":
                            status = "yes" if abs(delta) < mp.mpf("0.000216") else "NO"
                        cells = prefix + [f"{base['dof']}/{log['dof']}",
                                          fmt(base["ratio"]), fmt(log["ratio"]),
                                          fmt(delta), fmt(log["coeffs"][-1]),
                                          fmt(abs(delta)/abs(target)), status,
                                          fmt(base["residual"]) + "/" + fmt(log["residual"])]
                        lines.append("| " + " | ".join(cells) + " |")
            worst, label = max(deviations)
            lines += ["", f"Maximum polynomial deviation from {target}: {fmt(worst)}; relative {fmt(worst/abs(target))}; {label}"]
            worst, label, _, _ = max(changes)
            lines.append(f"Maximum log-induced absolute change: {fmt(worst)}; relative to {abs(target)} {fmt(worst/abs(target))}; {label}")
            if name == "f6":
                for wp in WEIGHT_POWERS:
                    group = [r for r in changes if r[2] == wp]
                    largest = max(group)
                    count = sum(r[0] < mp.mpf("0.000216") for r in group)
                    lines.append(f"w_pow={wp}: {count}/{len(group)} below 1e-7; maximum change {fmt(largest[0])}; {largest[1]}")
                lines.append("Variants at or above 1e-7: " + ("; ".join(r[1] for r in changes if r[0] >= mp.mpf("0.000216")) or "none"))
                lines.append("Zero-dof log variants: " + "; ".join(r[1] + ", change=" + fmt(r[0]) for r in changes if r[3] == 0))
            for terms in ORDERS:
                deviation = max(deviations_by_order[terms], default=None)
                change = max(changes_by_order[terms], default=None)
                lines.append(
                    f"J={terms}: maximum deviation of c3/zeta3 from {target} without log "
                    f"{fmt(deviation) if deviation is not None else 'NA'}; "
                    f"maximum change from the log {fmt(change) if change is not None else 'NA'}")
            lines.append("")
        OUTPUT.write_text("\n".join(lines) + "\n")
        print("Wrote data/fit_log_check.txt; all precision checks passed.")


if __name__ == "__main__":
    main()
