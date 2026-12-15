# Examples: the expected output and time of each script

Measured on 30 Nov 2026 on 2 cores (Intel Xeon 2.1 GHz, 7 GiB, shared machine), Python 3.13, with the code and data of
this repository. The first run of the IIA evaluator compiles each action's contraction program (about 60 s for C7, 17 s
for C10) and keeps it in the system temporary folder; the times below are with the program already compiled. Every IIB
script reads the action first (about 15 s).

Normalizations: IIA, Delta S = zeta(3) alpha'^3/(384 * 2 kappa^2) Int sqrt|h| rho^-2 J8 with 2 kappa^2 = (2 pi)^7,
alpha' = 1, and delta F = -zeta(3)/(49152 pi^7) Int d^9x sqrt|h| rho^-2 J8 for a static background. IIB,
S = (1/2 kappa^2) Int sqrt(-g_E) [R + ... + (gamma/768) e^{-3 phi/2} L], gamma = zeta(3) alpha'^3/8. The derivations
(boundary terms, background subtraction, units) are in the headers of the scripts.

## IIA (`examples/iia/`, evaluator `tools/C7/J`)

### ABJM on S^3: the alpha'^3 correction to F_S3

    cd examples/iia && python3 -B abjm_s3.py c10 3 2 > out.json        # 13 s

Expected (`out.json`): `R7_8_J8 = -442368`, `integrand_per_unit_volume = -110592` (exact), the same J8 at three points
(homogeneity spread 0), on shell, and

    deltaF = 0.060896914116786541561 = zeta(3) k^2 / (8 pi^2) for k = 2,   ratio 1.0

equal to the localization value (Airy function, Beccaria-Tseytlin arXiv:2306.02862 eq. 2.7), independent of R7 (of N).
Parameters R7, k are arguments; `c7` gives the same exactly (exact mode, about 80 s).

### ABJM black brane x CP3: the alpha'^3 correction to the free energy density

    python3 -B abjm_black_brane.py c10 16          # 53 s

Expected: `polynomial_in_s: true`, J8 = -16384/243 + 149504/243 s^6 - 4096/3 s^9 + 2048/243 s^12 (C10, R7 = 3, k = 2;
checked on two held-out nodes), `int_exact = -47104/2187`, and

    coef_zeta3_k2_T3 = 0.010806817123523757367 = 11/(324 pi):   delta f = +11 zeta(3) k^2 T^3 / (324 pi)

that is f = f0 [1 - 11 zeta(3)/(32 sqrt2 pi^3) lambda^{-3/2}] = f0 [1 - 0.009423 lambda^{-3/2}], lambda = N/k. With
`c7` the density is another polynomial (they differ by total derivatives) with the same integral -47104/2187.
`weyl_over_volume_part = -23/12`: the Weyl-dependent terms reverse the sign of the volume part (the
pure Weyl^4 term contributes +1/12, with the sign it has for D3 branes; the reversal comes from the terms with two and three AdS4 Weyl
tensors coupled to F4, F2 and the CP3 curvature). The one literature value, Garousi-Ghodsi-Khosravi arXiv:0807.1478
(Weyl^4 only), converts to f0 (1 - 0.00107 lambda^{-3/2}): same sign, 8.8 times smaller, from an incomplete action.

### Black D0 brane (BFSS at temperature T): a1

    python3 -B black_d0.py 6                       # 3.6 min (C7, exact, 6 nodes)

Expected: `single_power: true`, the radial integrand is exactly -(1633622445/256) w^32 at every node,
`integral_exact = -544540815/2816` (= 2Q/33, Q = -1633622445/512), and

    aF = 3.43760586546291,   a1_energy = -12.3753811156665,   dS_over_N2_coef = -15.8129869811294

in E/N^2 = 7.41 t^{14/5} + a1 t^{23/5}, t = T/lambda^{1/3}. Lattice fits with a0 = 7.41 fixed: -9.90 +- 0.31
(arXiv:2210.04881) and -10.0 +- 0.4 (arXiv:1606.04948): ours is about 25% larger (arXiv:2611.25022
quotes this as a ~20% tension). This number is also one of the evaluator's gates (2Q/33).

## IIB (`examples/iib/`, evaluator `tools/iibj`)

### AdS5 x S5 and AdS5 x T^{1,1}: the Lagrangian vanishes on the vacuum

    cd examples/iib && python3 -B vacuum_check.py S5 3      # 21 s
    python3 -B vacuum_check.py T11 3                         # 23 s

Expected: at every point the pieces are exactly, for S5, low4 -215040, low5 +1105920, low6 -5713920, extra (the F5^8
term list) +4823040, and for T^{1,1} low4 -288768, low5 +958464, low6 -5492736, extra +4823040; they sum to 0 within
roundoff (|total|/largest piece below 3e-15). Literature: 0 (the first-order shift of a = c vanishes).

### AdS5 black brane x S5 (near-extremal D3): F = F0 (1 + c zeta(3) lambda^{-3/2})

    python3 -B run_free_energy.py S5 1/2 6 0 6 OUT.json 4   # 20 s

Expected: `"c": 1.8750000000118` (c - 15/8 = 1.2e-11), `J_red_with_tail = 178596.15367965`, tail exponent p = 16.0000.
Literature: c = 15/8 (Gubser-Klebanov-Tseytlin hep-th/9805156, Pawelczyk-Theisen hep-th/9808126; the F5 terms do not
change it, Myers-Paulos-Sinha arXiv:0806.2156). Arguments: X5, a = r0^4, radial nodes, angular nodes (0 = one internal
point times the volume, which homogeneity allows), batch, output, cut rc (the tail beyond rc r0 is a fitted power law).

### AdS5 black brane x T^{1,1}

    python3 -B run_free_energy.py T11 1/2 6 0 6 OUT.json 4  # 20 s

Expected: `"c": 1.875000000012` (c - 15/8 = 1.2e-11), `J_red_with_tail = 105834.757736`. Literature: 15/8 for every
Einstein-Sasaki space (Myers-Paulos-Sinha arXiv:0806.2156).

### Lunin-Maldacena and Pilch-Warner

Stored results and the PW one-point recompute: `iib/lm_pw/README.md`.

    cd examples/iib/lm_pw && python3 -B pw_one_point.py 5     # 2.5 min, 0.7 GB

Expected: `L = 1.963123200897e+12`, stored (independent code) 1.963123124551e+12, relative difference 3.9e-08, error
estimate 1.0e+07; groups `eight` +9.4708902672e+14, `sevenfit` -8.4052154979e+14, `seven` -1.4067183079e+14,
`low6` +3.6067419202e+13 (each equal to the stored value to 1e-10 or better).

### N=2* on S^4: the coefficient of (ma)^6

Stored results and their sources: `iib/n2star/README.md`.

    cd examples/iib/n2star && python3 -B verify.py                               # 2 s
    cd examples/iib/n2star/localization && python3 -B scripts/fit_higher.py     # 3 s

Expected: `verify.py` ends with ALL PASS: Ktilde_6 = 173717.529002007 (u1 = 0.3) and 173717.4222708126 (u1 = 0.6),
X6 = -2160.00026894 +- 0.00133 (relative 6.1e-7), the contributions per number of fields of the paper's table, and
the term counts 796, 9784, 69886, 124341, 61494 (checked against `action/iib/sectors/`). `fit_higher.py` prints
`localization/out/fit_higher.txt`; for f_6 the best blind fit gives a_3/zeta(3) = -2159.9999610268 (rel. dev. -1.8e-8).

### Thermal BMN: b2

Stored results and their sources: `iia/bmn_thermal/README.md`.

    cd examples/iia/bmn_thermal && python3 -B verify.py                         # 10 s

Expected: ALL PASS; the closed-form integral I = 0.2723056192471354209 equals the stored bulk result to 1e-20;
b0 = 3.43760586546291, b2 = -0.00120997657642068, -72 b2/5 = 0.01742. Rerunning `scripts/bmn_shapes.py` on
`results/points.jsonl` (2.4 min) reproduces `results/shapes.json` exactly.
