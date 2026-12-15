# The IIA action against the IIA string amplitudes (4 to 8 points)

The paper states (end of the section on the IIA action) that the IIA action reproduces the IIA tree-level string
amplitudes at 4 to 8 points for all external states tested, with no fitted coefficients. This folder holds every
comparison behind that statement, one line per choice of external states and momenta, and a script that recomputes
the summary below from them.

    python3 -B verify.py          # 1 s; recomputes every ratio and the tables below, ends with PASS

## What is compared

For n external states, each a graviton, dilaton, B field, C1 or C3, at momenta and polarisations generated from an
integer seed (rational, on shell):

* **action**: the n-point amplitude of the IIA alpha'^3 action in its on-shell form C10 (the tables of
  `action/iia/c10/`), computed exactly: residues modulo 10 primes (14 at 8 points) reconstructed as a rational.
  It is stored as its parity-even and parity-odd parts (`action_even`, `action_odd`; the action is their sum);
* **string**: the zeta(3) part of the IIA tree-level closed-string amplitude (the KLT double copy of the open-string
  amplitudes), in double precision.

The ratio string / action is a fixed constant at each n, given by the normalisations of the string and the action
conventions, not fitted:

    string = s_n x action,    s_n = 16 x A4 x (KN3/NH2)^(n-4),    KN3 = -8, NH2 = -2, A4 = -1/6,

so s_4 = -8/3, s_5 = -32/3, s_6 = -128/3, s_7 = -512/3, s_8 = -2048/3. KN3 and NH2 relate the three-point vertex and
the propagator of the two conventions and A4 the four-point amplitude; they are fixed at three and four points
(`amplitudes/README.md`) and the same constants are used at every n. Each line gives
ratio = string / (s_n x action) and deviation = |ratio - 1|.

The IIA amplitude has two orientations (the left- or the right-moving side carries the opposite chirality), exchanged
by the reflection of one spacetime direction. The conventions of the action (`conventions/CONVENTIONS.md`) are those
of the orientation stored as `string_re`, `string_im`; the other one is stored too (`other_orientation_re`,
`other_orientation_im`) and is not used.

## Result

| n | s_n | lines | state combinations | lines (combinations) with action != 0 | largest deviation | at (states, seed) | source of the lines |
|--:|--:|--:|--:|--:|--:|--|--|
| 4 | -8/3 | 140 | 70 | 34 (24) | 6.4e-11 | graviton,graviton,B,B, seed 1 | `rerun_4pt` |
| 5 | -32/3 | 26 | 26 | 11 (11) | 1.2e-10 | graviton,graviton,graviton,graviton,dilaton, seed 1 | `rerun_5pt` |
| 6 | -128/3 | 670 | 110 | 531 (96) | 1.1e-07 | graviton,B,dilaton,dilaton,C1,C1, seed 1 | `ias_iia6p`, `torch_iia6`, `torch_iia6b`, `torch_iia6c`, `torch_iia6p`, `torch_iia6s2`, `torch_iia6s2p` |
| 7 | -512/3 | 197 | 101 | 181 (94) | 5.3e-07 | graviton,B,dilaton,dilaton,dilaton,C1,C1, seed 1 | `torch_iia78` |
| 8 | -2048/3 | 125 | 85 | 113 (80) | 7.3e-05 | B,dilaton,dilaton,dilaton,dilaton,dilaton,C1,C1, seed 1 | `ias_iia78`, `torch_iia78` |

Every line with a nonzero action agrees with string = s_n x action. The largest deviation, 7.3e-5, is at 8 points
(the string amplitude is computed in double precision; the same states at seed 2 agree to 4.9e-7); all other lines
agree to 1e-5 or better.

Lines where the action is exactly zero (configurations that vanish at every seed, for example every NSNS configuration
with an odd number of B fields, and zeros at particular momenta): the string amplitude is small compared with the
nonzero amplitudes at the same n. |string| relative to the median |s_n x action| of the lines with action != 0:

| n | lines with action = 0 | median | largest | at |
|--:|--:|--:|--:|--|
| 4 | 106 | 0e+00 | 1.3e-05 | graviton,graviton,graviton,B, seed 1 |
| 5 | 15 | 1e-19 | 1.5e-09 | graviton,graviton,B,B,B, seed 1 |
| 6 | 139 | 5e-13 | 5.9e-04 | graviton,graviton,graviton,graviton,C1,C3, seed 5 |
| 7 | 16 | 7e-11 | 9.7e-04 | B,B,B,B,B,B,B, seed 1 |
| 8 | 12 | 8e-14 | 1.7e-04 | B,B,B,B,B,B,B,dilaton, seed 1 |

No coefficient of the action was adjusted: the C10 tables used are those of `action/iia/c10/` (the nonzero coefficients of all 790
tables are identical; the tables of this repository also list the basis terms whose coefficient is 0).

## Files

* `comparisons.tsv`: 1158 lines: n, states (in the order of the records), seed, source (the run folder(s) of the records), action_even,
  action_odd (exact rationals), the string amplitude (real, imaginary), the other orientation, ratio, deviation.
* `excluded.tsv`: 11 lines of the first two 6-point runs (`torch_iia6`, `torch_iia6b`) that are not used. These runs
  restricted the action tables to the letters that the external states can make nonzero. That is exact unless F4 is
  nonzero (states with C3, or with both C1 and B): then the B field strength is also sourced at nonlinear order by
  F2 ^ F4 and F4 ^ F4, which the restriction missed; it was fixed on 1 Dec 2026. The lines of these runs with such
  states are excluded; all their other lines are used. Two of the excluded lines deviate (by 0.15 and 0.03); every
  excluded state combination was computed again after the fix and agrees.
* `not_verified.tsv`: the comparisons that cannot be checked from the stored records, and the 5-point state
  combinations not computed (see Sources): 5 points, not computed: 100; 6 points, records incomplete: 3; 7 points, action not reconstructible from the stored residues: 11; 8 points, action not reconstructible from the stored residues: 79. At 7 and 8 points the action is reconstructed from residues
  modulo 10 or 14 primes; for these lines the residues present do not determine the rational.
* `verify.py`: recomputes every ratio from the exact action and the stored string value and prints the tables above.
* `provenance/`: `consolidate.py` assembles the stored records (merging the runs that split a comparison over primes,
  over blocks of terms of the action or over blocks of the KLT sum, and checking that pieces computed twice agree),
  `build_table.py` writes the three files above, `run45.sh` ran the 4- and 5-point comparisons.

## Sources

* 6 to 8 points: stored records of runs computed on computing clusters from 1 Dec 2026, kept in the authors' private
  working repositories (results repository at commit 7f58d0a8; code folders `code/iia6*_2026-12-01` and
  `code/iia78*_2026-12-02`/`-03`, comparison scripts `cmp6.py`, `cmp7.py`, `num5.py`, `str5.py`-`str7.py`, `recon.py`).
  The column `source` gives the run labels: `torch_iia6`, `torch_iia6b`, `torch_iia6c`, `torch_iia6p`, `torch_iia6s2`,
  `torch_iia6s2p`, `ias_iia6p` (6 points) and `torch_iia78`, `ias_iia78` (7 and 8 points). Not used, because they are
  not string comparisons: `ias_iia6null`, `ias_iia6null2`, `torch_iia6null3` (which combinations of five-point-invisible
  terms six points see) and `torch_iia78diag`, `torch_iia78diag2` (timing).
* 4 and 5 points: not in these records; computed for this folder on 14 Dec 2026 with the same code (folder
  `code/iia78pz3_2026-12-03/kit78` of the authors' private working repository, commit 6ba6c44112; md5 of `cmp6.py`
  22394dd553344fc64584746dd15c7e04, `num5.py` 2ef2c77407a68c0db220b029f66d2d77, `str6.py`
  441286a8bffc9cd5cfc299731c78ed1a, `recon.py` ed866726c698921020c90dea5983b4dc) and the C10 tables of that code:
  `provenance/run45.sh 4 1,2` (all 70 state combinations, seeds 1 and 2; 9-65 s each) and `provenance/run45.sh 5 1`
  (seed 1, cheapest first; the 5-point combinations with RR legs take 3-10 min and 2-3 GB each, and those not reached
  are listed in `not_verified.tsv`).
* The string side of this code is published in `amplitudes/`, which recomputes the string values from (states, seed)
  alone. In the order of operations of the original computation (its mode `full`) it reproduces the stored 4- and
  5-point values to 1e-15 or better (bit for bit for 156 of the 166 lines); its default evaluation agrees with every
  stored value checked within the rounding error of the stored value (`amplitudes/README.md`, Validation). At 7 and 8
  points the stored values used an equivalent form of the zeta(3) disk matrix (Berends-Giele currents of
  bi-adjoint scalars with alpha'^3 contact vertices, matched to the recursion at four to six points), which agrees
  with the tables of `amplitudes/data/` to 5e-14 at 7 points and 4e-13 at 8 points (four random complex kinematic
  points each).
