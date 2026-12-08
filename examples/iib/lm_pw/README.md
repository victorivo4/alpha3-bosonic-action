# Lunin-Maldacena and Pilch-Warner: the integrated alpha'^3 Lagrangian vanishes

On both backgrounds the central charge a is protected, so the alpha'^3 Lagrangian integrated over the internal space
must vanish. These are the backgrounds on which the eight-field sectors enter (20 of them, 11 with P), unlike the
AdS black branes, which see only the R and F5 sectors.

## Stored results

`lm_pw_run_summary.txt` is the run's summary, with every sector piece listed.

| run | quantity | value | sum of the absolute pieces | ratio |
|---|---|--:|--:|--:|
| LM, rho 0.02, 45 points (lmA) | c_1 (gh^2) | -3.68e7 | 1.59e17 | 2.3e-10 |
| | c_2 (gh^4) | +1.18e7 | 2.73e17 | 4.3e-11 |
| | c_3 (gh^6) | +1.50e7 | 2.36e17 | 6.3e-11 |
| LM, rho 0.01, 54 points (lmB) | c_1 | -2.95e6 | 1.59e17 | 1.9e-11 |
| | c_2 | -4.72e5 | 2.73e17 | 1.7e-12 |
| | c_3 | -1.26e8 | 2.36e17 | 5.4e-10 |
| PW, 12 Gauss nodes (pwA) | I_0 (charge 0) | -2.03e8 | 1.40e17 | 1.5e-9 |
| PW, 16 Gauss nodes (pwB) | I_0 | +4.13e6 | 1.40e17 | 2.9e-11 |

LM: the coefficients c_n of gh^{2n}, from a contour in the complex deformation parameter (radius rho), terms of weight
#G + #Gb + 2(#P + #Pb) <= 6 (enough for c_1..c_3); c_0 is the undeformed value, not a test. PW: only charge 0
(#G - #Gb = 0) is a condition, since the charge-q terms integrate to zero over the U(1) angle. All vanish to the
roundoff of their pieces (pieces up to 8e16).

**The seven-field sector G^2 Gb^2 F5^3 (4183 coefficients) is counted once**, as in `action/iib`.

The 16 eight-field sectors stored under the label `eight+:` (`action/iib/FORMAT.md`) do not enter these numbers: every one has weight
#G + #Gb + 2(#P + #Pb) >= 8 (outside the LM truncation), and none is free of P with charge 0 (outside the PW condition).

## One-point recompute

    python3 pw_one_point.py [NODE]     # default node 5 of the 12-node rule; 2.5 minutes, 0.7 GB

recomputes the charge-0 PW Lagrangian at one node with the stored action and `tools/iibj`, and compares it with the
stored value of an independent contraction code (own letters and contractions; `expected_pw_nodes_n12.json`).
Result (examples/EXPECTED.md): L = 1.963123200897e12 against 1.963123124551e12,
relative difference 3.9e-8, inside the evaluator's error estimate (1.0e7, against pieces of 1.96e15); every group of
sources agrees, the eight-field group to 8e-11.

`lmpw/`: the LM and PW backgrounds as sympy functions, checked against the two-derivative IIB equations (`lmpw/README.md`).
