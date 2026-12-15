# Tree-level type IIA and IIB closed-string amplitudes at order ζ(3)

A self-contained generator of the order-ζ(3)α′³ term of the tree-level type IIA and type IIB closed-string amplitudes,
at 4 to 8 points, for all bosonic states: graviton, dilaton, B field and the R-R fields (C1 and C3 in IIA; C0, C2
and the self-dual five-form in IIB, and the U(1) charge eigenstates P, P̄, G, Ḡ). It is the computation described in
Appendix B of the paper, and it is the string side of `checks/iia_string_amplitudes/`. Python 3 and numpy only.

    python3 -B amplitude.py IIA graviton,B,C1,C3 1       # theory, states, seed: one amplitude, both IIA orientations
    python3 -B amplitude.py IIB G,Gb,graviton,F5 3
    python3 -B verify.py                                 # recomputes stored lines, ends with PASS (10 s)

The first command prints string = 1.98995101747199e+12 (orientation A2) and string / s_4 = −7.46231631552e+11, the
amplitude of the IIA action: the stored comparison line (graviton,B,C1,C3, seed 1) has action = −746231631552 exactly.
From Python (run in this folder):

    import amplitude as AM, states as ST
    M = AM.from_seed('IIA', ['graviton', 'B', 'C1', 'C3'], 1)      # orientation A2 (chiral='A' for the other one)
    print(M / AM.scale(4, 'IIA'))                                   # the amplitude of the action, J8 units
    sts = ST.make(['graviton', 'B', 'C1', 'C3'], 1, 'IIA')          # the states; any plane waves: ST.State(...)
    M = AM.amplitude(sts)                                           # the same amplitude, up to rounding (the
                                                                    # random gluon frames differ: frame_seed)

## What is computed

The closed-string amplitude at order α′³ (Eq. (B.5) of Appendix B, written with the orderings of the kernel used here),

    M_n|α′³ = 2ζ(3) Σ_{σ,ρ,τ} Ã(n−1, n, σ, 1) S[σ|ρ] Z3[ρ|τ] A(1, τ, n−1, n),

with σ, ρ, τ the permutations of the legs 2, …, n−2:

* **A, Ã**: the colour-ordered tree amplitudes of ten-dimensional super Yang-Mills for the two halves of each closed
  string state, computed by Berends-Giele recursion (`bg.py`). An NS-NS state is a product of two gluons, an R-R
  state a product of two gluinos. Each leg carries a basis of 8 gluon polarisations or 8 on-shell gluino spinors, and a
  state is a matrix on (left basis) × (right basis).
* **S**: the field-theory KLT kernel with pivot leg 1 (`zeta3.kernel`),
  S[σ|ρ] = Π_t ( s_{1σ_t} + Σ_{q>t} θ(σ_t, σ_q) s_{σ_t σ_q} ), where θ = 1 if σ_t and σ_q appear in opposite orders in
  σ and ρ, and 0 otherwise.
* **Z3**: the ζ(3) matrix of the open-superstring amplitudes, A_open(1, ρ, n−1, n) = Σ_τ [1 + ζ(2) Z2 + ζ(3) Z3 + …][ρ|τ]
  A(1, τ, n−1, n), whose entries are cubic polynomials in s_ij = 2 k_i·k_j (α′ = 1) (`zeta3.py`):
  * n = 4, 5, 6: the recursion of Broedel, Schlotterer, Stieberger and Terasoma (arXiv:1304.7304) through the
    ζ(3) term [e0 − e1, [e0, e1]] of the Drinfeld associator; the matrices e0, e1 (linear in s_ij with integer
    coefficients, `data/bsst_N4.json` … `bsst_N6.json`) were derived by integration by parts on the disk integrals.
  * n = 7, 8: exact cubic polynomials with rational coefficients (`data/zeta3_N7.json`, 555 nonzero coefficients;
    `data/zeta3_N8.json`, 2,102), obtained by fitting every entry to the gluon amplitudes of one insertion of
    O = 8 tr(D_e F_ab D_f F_ac [F_ec, F_bf]) (normalisation fixed at four and five points) and rounding to
    rationals. `check_zeta3.py` (5 s) checks both: the gluon amplitudes of O equal Σ_τ Z3[ρ|τ] A(1, τ, n−1, n)
    with Z3 from the recursion at 4, 5 and 6 points (to 7.2e-15, 2.0e-15, 2.0e-14), and with Z3 from the tables at
    7 and 8 points (to 1.3e-14, 6.7e-14), for random rows ρ at random complex kinematic points (6 at n = 6, 7, 8).

The program returns the sum without the factor 2ζ(3) (the column `string` of `checks/iia_string_amplitudes/`).

**Chirality.** In type IIB the two gluinos of an R-R state have the same chirality. In type IIA they have opposite
chiralities, obtained by reflecting x⁹ on one side: A₋(k; e, u) = A₊(Lk; Le, Su), with L = diag(1, …, 1, −1),
S = Γ⁹ Γ₁₁ and S Γᵐ S⁻¹ = Lᵐₙ Γⁿ. The IIA amplitude has two orientations, exchanged by this reflection: `A2` (the
left-moving gluinos have negative chirality) is the orientation of the conventions of the action and is the default;
`A` is the other one (stored as `other_orientation` in `checks/iia_string_amplitudes/`).

**Normalisation.** The amplitude of the action, in the normalisation of the action tables, is string / s_n:

| theory | action tables | s_n |
|---|---|---|
| IIA | `action/iia/` (J8 units) | 16 × A4 × (KN3/NH2)^(n−4) |
| IIB | `action/iib/` (L units) | A4 × (KN3/NH2)^(n−4) |

with KN3 = −8, NH2 = −2, A4 = −1/6, so s_n = −8/3, −32/3, −128/3, −512/3, −2048/3 for IIA at n = 4, …, 8.
The constants are fixed at three and four points: string/action is KN3 = −8 for the three-point supergravity
amplitude, KN3²/NH2 = −32 for the four-point one, and A4 for the four-point ζ(3) amplitude (with the α′³ action
normalised like L; 16 A4 in J8 units). Each further leg brings one
more factor KN3/NH2 = 4, and the same constants are used at every n; nothing is adjusted at n ≥ 5. The factor
16 is the ratio of the prefactors of J8, ζ(3)α′³/(384·2κ²), and of L, γ/768 = ζ(3)α′³/(6144·2κ²)
(`conventions/CONVENTIONS.md`, P8 = 16·J8).

**States** (`states.py`). The fields and conventions are those of the action tables (`conventions/CONVENTIONS.md`):
η = diag(−1, 1, …, 1), plane waves A e^{ik·x}, indices down, forms with unit-weight wedge, F = i k ∧ C.
`states.make(kinds, seed, theory)` gives on-shell states with small integer momenta (|k⁰| ≤ 3, generic: every
multi-particle invariant nonzero) and integer polarisations, from the same random streams as the stored comparisons:

* IIA (metric h = e^{−2φ/3} g_string, dilaton φ, B, C1, C3): graviton h = e₁e₂ + e₂e₁ (traceless); dilaton φ = 1
  with h = −η/6 (Einstein-frame metric unperturbed); B = e₁∧e₂; C1 = e; C3 = e₁∧e₂∧e₃.
* IIB (Einstein-frame metric, φ, C0, B, C2, F5): graviton, dilaton, B as above; C0 = 1; C2 = e₁∧e₂;
  F5 = (U + ⋆U)/2 with U = i k∧e₁∧e₂∧e₃∧e₄ (ε₀₁…₉ = −1); P, P̄: (φ, C0) = (1, ∓i), so P = (dφ + i dC0)/2 = i k,
  P̄ = 0 (or the reverse); G, Ḡ: C2 = e₁∧e₂, B = ±i e₁∧e₂, so G = dC2 − i dB = 2i k∧e₁∧e₂, Ḡ = 0 (or the reverse).

Any other on-shell plane wave can be given as a `states.State` (momentum and potentials; complex momenta allowed).
The NS-NS part of a state enters as W^{mn} = g_E^{mn} + B^{mn} + (φ/2)(η^{mn} − (k^m q^n + q^m k^n)/k·q), with g_E
the Einstein-frame metric perturbation and q the reference vector of the leg; an R-R field strength F (all ranks
summed) as the bispinor W of physical spinors with

    F_I = −(1/4) sign_I Σ_ab W_ab u_R,bᵀ C Γ^I u_L,a,     sign_I = (−1)^{p(p−1)/2 + [0 ∈ I]},  p = |I|,

over sorted index sets I of rank 2, 4 (IIA) or 1, 3, 5 (IIB).

**Evaluation.** By default (`mode='reduced'`) each leg's state matrix is factorised by a singular value decomposition
and absorbed into the left and right basis vectors, so a graviton or B field carries 2 basis vectors per side instead
of 8. This is faster and, because the KLT sum has large cancellations, more accurate. `mode='full'` keeps all 8 basis
vectors on every leg and the order of operations of the original computation of the stored comparisons.

## Files

| file | content |
|---|---|
| `amplitude.py` | the closed-string amplitude: states → leg matrices, KLT sum, normalisation; command line |
| `bg.py` | 10d SYM Berends-Giele recursion with gluons and gluinos; gamma matrices, charge conjugation, chirality |
| `zeta3.py` | Z3 (recursion at n ≤ 6, tables at n = 7, 8) and the KLT kernel |
| `states.py` | on-shell states from (states, seed), IIA and IIB |
| `data/` | e0, e1 of the recursion (`bsst_N*.json`) and the n = 7, 8 tables of Z3 (`zeta3_N*.json`), with a description in each file |
| `verify.py` | recomputes 10 stored lines and prints PASS |
| `validate.py` | recomputes any set of lines of `checks/iia_string_amplitudes/comparisons.tsv` |
| `check_zeta3.py` | Z3 against the gluon amplitudes of O, n = 4 to 8 (PASS) |
| `check_iib.py` | the IIB checks below (PASS) |
| `validation/` | the per-line results of `validate.py` (below); `five_graviton.py`, the comparison with `checks/five_graviton_string_amplitude/` |

## Validation

### Type IIA: the stored string amplitudes of `checks/iia_string_amplitudes/`

The lines were recomputed from (states, seed) alone with `validate.py`: all lines at 4, 5 and 6 points, 171 of 197 at
7 points and 28 of 125 at 8 points (`validation/iia_reduced.tsv`, one line per comparison; `validation/iia_full_4_5.tsv`,
the 4- and 5-point lines in mode full; columns: n, states, seed, the recomputed string value, the stored one, their
relative difference, the deviations dev_stored and dev_new defined below, and the time in seconds).

The stored values are double-precision numbers whose own rounding error is visible: they differ from s_n × the exact
(rational) action by the deviations listed in `checks/iia_string_amplitudes/README.md`, up to 6.4e-11 at 4 points,
1.1e-7 at 6, 5.3e-7 at 7 and 7.3e-5 at 8:

| n | lines recomputed (of stored) | with action ≠ 0 | largest deviation, stored | largest deviation, recomputed | median deviation, stored / recomputed | relative difference from stored: largest, median | action = 0: largest \|string\| / median \|s_n action\|, stored / recomputed | time per amplitude: median, largest |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4 | 140 (140) | 34 | 6.4e-11 | 1.4e-12 | 3e-14 / 2e-14 | 6.5e-11, 5e-14 | 1e-05 / 9e-07 | 0.2 s, 0.4 s |
| 5 | 26 (26) | 11 | 1.2e-10 | 2.1e-12 | 4e-12 / 3e-14 | 1.2e-10, 4e-12 | 2e-09 / 7e-12 | 0.2 s, 0.3 s |
| 6 | 670 (670) | 531 | 1.1e-07 | 9.0e-10 | 8e-12 / 2e-13 | 1.1e-07, 8e-12 | 6e-04 / 2e-05 | 0.4 s, 6.6 s |
| 7 | 171 (197) | 156 | 5.3e-07 | 3.7e-10 | 4e-11 / 1e-13 | 5.3e-07, 4e-11 | 1e-03 / 2e-08 | 8.6 s, 155 s |
| 8 | 28 (125) | 24 | 8.3e-06 | 3.5e-11 | 8e-09 / 1e-12 | 8.3e-06, 8e-09 | 4e-05 / 5e-11 | 18 s, 109 s |

Deviation means |string / (s_n × action) − 1| with the exact action of the comparison line. Times: this machine,
2 cores, two amplitudes computed in parallel (one per core), state generation included, mode reduced. At 7 and 8
points the lines not recomputed are the most expensive ones: the cost grows by a factor of about 4 for every leg whose
state matrix has rank 8 (dilaton, C1, C3; a graviton or B field has rank 2), and the lines recomputed are all those
with at most 6 such legs at 7 points and at most 4 at 8 points (`validate.py --max-full-rank`).

* **Mode full** (the order of operations of the original computation): at 4 and 5 points all 166 lines agree with the
  stored values to 1e-15 or better: 156 bit for bit, and the
  10 others, all-R-R configurations, to rounding of the R-R wavefunctions (the five with action ≠ 0 to 7e-16; the
  other five are zero to the same precision). The 6- to 8-point values were computed on other machines. For
  three 6-point lines (graviton,B,B,B,C1,C3 at seeds 19 and 20, C1,C3,C3,C3,C3,C3 at seed 1) mode full gives the
  same value as the original code run on this machine (bit for bit for the first two, 2e-15 for the third), and both
  differ from the stored values by 2.6e-11, 1.1e-12 and 2.2e-14: rounding differences between machines, amplified by
  the cancellations of the KLT sum. A relative agreement of 1e-12 with every stored value is therefore beyond any
  double-precision evaluation; the meaningful test is the comparison with the exact action.
* **Default evaluation** (the table): on every recomputed line with action ≠ 0 the recomputed value is closer to (or
  as close to) s_n × the exact action as the stored one, except for 8 of 34 lines at 4 points (where both deviations
  are below 3e-13) and 26 of 531 at 6 points (both below 2.3e-10); its largest deviation is 1.4e-12, 2.1e-12, 9.0e-10, 3.7e-10 and
  3.5e-11 at n = 4, …, 8 (the stored values of the same lines: up to 8.3e-6). Every difference from the stored value is within the sum
  of the two deviations. Where the stored value is itself accurate (deviation ≤ 1e-13: 23 lines at 4 and 5 points,
  32 at 6, 3 at 7, none at 8), the two agree to 2e-13 or better (`verify.py` recomputes some of them).
* **Lines with action = 0** (configurations that vanish at every seed, and zeros at particular momenta): the
  recomputed |string| is at most the fraction in the table of the median |s_n × action| at the same n.

### Type IIA: the five-graviton amplitude of `checks/five_graviton_string_amplitude/`

At the 11 kinematic points of that folder (random complex momenta, null polarisations, h = ε ε), the amplitude of
`amplitude.py` (NS-NS states are the same in both theories) agrees with the string amplitude of that folder's own code
to 6.2e-13 or better (`validation/five_graviton.py`, 1 s), so it reproduces the ratios to the action stored in
`results.jsonl` to the same precision.

### Type IIB (`check_iib.py`, 20 s)

No stored IIB string amplitudes are recomputed here: the IIB string values of the paper's IIB determination are not
part of this repository. What is checked:

1. NS-NS states (graviton, dilaton, B) at 4, 5, 6 points: the IIB amplitude equals the IIA amplitude (both
   orientations) to 1.3e-12.
2. Four points: M|ζ(3) / M_sugra = −s t u (s = s₁₂, t = s₂₃, u = s₁₃) for NS-NS, R-R and mixed states (to 2e-16;
   M_sugra is the same double copy with Z3 replaced by the identity), and the SL(2) relations
   M(C0, C0, h, h) = M(φ, φ, h, h), M(C2, C2, h, h) = M(B, B, h, h) at τ = i (to 4.3e-13).
3. U(1) charge (P +2, G +1, P̄ −2, Ḡ −1): amplitudes with |q| > 2(n − 4) vanish (4 points, q = 2; 5 points,
   q = ±4), to 1.6e-14 of the largest allowed amplitude at the same momenta; allowed ones (5 points, q = 2) do not.
4. T-duality along x⁹ (momenta with k₉ = 0): M_IIB(T(states)) = M_IIA(states) (orientation A2) at 4, 5 and 6 points,
   to 2.7e-12, for states with C1, C3, B, graviton and dilaton legs, where T is the linearised Buscher map used for the
   T-duality equations of the paper (R-R part: C0 = −C1₉, C2_{a9} = C1_a, C2_{ab} = −C3_{ab9}, F5 = V + ⋆V with
   V = F4 ∧ dx⁹). This tests the IIB R-R field strengths F1, F3 and F5 against the IIA ones.

Not checked here: IIB amplitudes against stored IIB string values, and the IIB normalisation s_n against the IIB
action directly (it follows from the IIA one by the factor 16 above, and the T-duality relation 4 is the one the
T-duality equations of the paper use, with the IIB action amplitude equal to 16 × the IIA one).

