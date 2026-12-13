# C7/J: the alpha'^3 density J8 of a background, from the C7 tables

> Run the commands below from `tools/`. The tables are in `action/iia/` and are named by action: where this manual
> writes the folder `C7/E/tables`, write `c7` (`c10` for the minimal on-shell basis).

A general tool. Give a ten-dimensional background as explicit functions of coordinates (string-frame metric,
dilaton, field strengths or potentials) and a point; get the J8 density there, with its breakdown by sector
and by number of fields. Screw, AdS4 x CP3, D0 and two backgrounds without symmetry are only tests.

## Use

    python3 -B -m C7.J.run MY_BACKGROUND.py [--action c7|c10] [--point r=1,...] [--exact] [--sectors]
                                            [--json OUT.json] [--jobs N] [--threads T]
                                            [--max-primes N] [--no-precision-check]

(`--tables C7/E/tables`, the older way to name the tables, still works and means `--action c7`.)

### Two actions

| | `--action c7` (default) | `--action c10` |
|---|---|---|
| what | the J8 action off shell: 382 tables, 450,567 basis terms (422,771 with nonzero coefficient), up to 6 derivatives on a letter | the same action in the minimal on-shell basis C10: 790 tables, 108,855 basis terms (105,559 with nonzero coefficient), at most 2 derivatives |
| valid on | any background | **solutions of the two-derivative equations only** |
| density at a point | the J8 density | differs from the C7 density by a total derivative; equal to it on homogeneous solutions |
| integrated action, free energy | yes | yes, the same as C7 on solutions |
| time, 4 coordinates, all five fields | 12 s | 1.3 s |
| floating point | 5 to 15 digits | can lose every digit where large sectors cancel (AdS4 x CP3: none left); run.py then switches to the exact mode by itself (see below) |

Every run prints whether the background solves the two-derivative equations at the point (`onshell.py`:
the fields are lifted to eleven dimensions and the supergravity equations are evaluated numerically), and
warns when `c10` is used on a background that does not.

### Writing a background

A background is one Python file with sympy expressions. These names are read:

    coordinates = [t, r, ...]         ten symbols, the time coordinate first if the signature is Lorentzian
    metric      = sympy.Matrix(...)   string-frame metric, lower indices
    dilaton     = ...
    F2 = {(t, r): ...}                field strengths (H, F2, F4), one entry per component up to antisymmetry,
    C1 = {t: ...}                     or the potentials (B, C1, C3): H = dB, F2 = dC1, F4 = dC3 + B ^ F2
    points      = [{r: 1, ...}]       where to evaluate; coordinates not listed are 0
    orientation = -1                  (optional) the other orientation of space

Fields that are absent are left out; their sectors then cost nothing. A complete file (the black D0 brane,
`C7/J/backgrounds/d0.py`; `screw.py` and `ads4_cp3.py` are two more):

    import sympy as sp
    t, r = sp.symbols('t r', positive=True)
    angles = sp.symbols('theta1:9')
    coordinates = [t, r, *angles]
    x = sp.Rational(7, 16)
    harmonic = r ** -7
    f = 1 - x / r ** 7
    metric = sp.zeros(10, 10)
    metric[0, 0] = -f / sp.sqrt(harmonic)
    metric[1, 1] = sp.sqrt(harmonic) / f
    w = sp.sqrt(harmonic) * r ** 2
    for k in range(8):
        metric[2 + k, 2 + k] = w
        w = w * sp.sin(angles[k]) ** 2
    dilaton = sp.Rational(3, 4) * sp.log(harmonic)
    C1 = {t: -1 / harmonic}
    points = [{r: 1, **{s: sp.pi / 2 for s in angles}}]

(The names `H`, `F2`, `F4`, `B`, `C1`, `C3` are the fields: do not use them for anything else in the file.
`background.load` stops with a clear message when one of them is not a dict, for example a
harmonic function called `H`.)

The metric must not be degenerate at the point in the coordinates given (on a sphere: not at a pole).

### What the output means

    d0 at r = 1, theta1 = pi/2, ..., theta8 = pi/2
      J8 = -116894.468432307   (even -116894.468432307, odd 0)
      by field count: 1: 6278182.69542896, 2: -21528344.076867, ..., 8: -73150993.3713053
      rho = 1, measure sqrt|h| rho^-2 = 1.0, integrand J8 * measure = -116894.468432307
      series in 8 variables to degree 8 (12870 monomials); good to about 0.0001; leaves 1.36 s, contractions 0.08 s; 1.6 s

* **J8**: the total density at the point, the sum over sectors of rho^(n(F2) - n(H)) times the sector's table.
  `even` and `odd` are its parts without and with the epsilon tensor.
* **by field count**: the same total split by the number of letters (R, P, H, F2, F4) in a term, 1 to 8. Large
  pieces can cancel, as here.
* **by sector** (`--sectors`, and always in `--json`): one line for every nonzero table, named
  `<sector>.<even or odd>`; a sector names its letters, for example `Hx2_F2_F4x3` is two H, one F2, three F4.
* **rho, measure, integrand**: rho = exp(2 phi/3) and sqrt|h| rho^-2 at the point. The action is
  zeta(3) alpha'^3 / (384 * 2 kappa^2) times the integral of the integrand over the ten coordinates.
* **good to about**: the error of the floating-point value, from the precision guard (below). Where large
  sectors cancel, digits are lost (D0: five); near a horizon digits are lost inside the letters.

Conventions (full statement: `conventions/CONVENTIONS.md` at the top of this repository): h = exp(-2 phi/3) g, dF4 = H ^ F2,
epsilon_{0...9} = +1 in the order of the coordinates.

### Floating point or exact

**Precision guard.** A floating-point value has two errors, and the report gives the larger as `error`:
`error_contraction`, about 1e-15 times the sum of the absolute values of all terms (`size`: where large
sectors cancel), and `error_letters`, ten times the change of J8 when the whole evaluation is done a second
time in other units of the coordinates (x divided by fixed factors between 1.1 and 2.2; J8 is a scalar, so
only the rounding changes) and with zero tests 100 times finer. The second number sees what the first cannot:
coefficients that cancel so much that the 1e-12 zero test takes them for zero (most of what is lost near a
horizon, where 1/f is large) and rounding where large terms cancel inside a letter. Near a horizon `J8_check`
(in the report; zero tests at 1e-14) is often much closer to the exact value than `J8`, but it has no error
estimate of its own. `digits` = log10(|J8| / error);
`warning` is a text when fewer than 6 digits are reliable, else None. `run.py` acts on it: below 6 digits
(`--min-digits`) it reruns the point in the exact mode and says so; where the exact mode is impossible (an
irrational point) or does not finish (`--max-primes`) it prints a loud WARNING in the output and on stderr,
and `--json` records `precision_warning`. `--no-auto-exact` keeps the floating-point value (with the
warning). Nobody gets a value without digits silently. `--no-precision-check` (`check=False` in Python)
skips the second pass: about half the time, and then `error` is `error_contraction` only (`error_letters`
None). Measured on 16 points
where the exact value is known (`tests_fixes.py`): the true error was below `error` at every point, and where the guard says 6 digits
or more the value has them; the guard is about one digit pessimistic near a horizon.

* Without `--exact`: **floating point**, at any point (two passes with the precision guard).
* With `--exact`: modulo primes, the answer is an **exact number**. The point must be one where every Taylor
  coefficient is rational (it stops with `NotExact` otherwise). Decimals such as 0.97 are taken as the
  fractions they write, by one rule (`background.exact_decimal`) in `run.py`, `engine.evaluate` and `alpha3`;
  a repeating decimal 0.333333333333333 is 333333333333333/10^15, not 1/3: give 1/3. Primes are added until the values settle (8 to 14 passes at simple
  points, more for rationals of large height: 23 for the black D0 at r = 400), up to `--max-primes`
  (default 200; `max_primes=` in `engine.evaluate`).

The zero tests of the floating point compare every Taylor coefficient with the size of its own terms, so letters are
not lost at points far from the local scale of the coordinates or near horizons.

### Taylor coefficients in a parameter, exactly (`parameter.py`)

When a background depends on a parameter t (a deformation amplitude, a mass) and floating point cannot resolve
the density (C10 on RR backgrounds: pieces of 1e21), `parameter.evaluate` gives the coefficients of t^0..t^K
exactly. t is one more series variable that derivatives never act on, and the frame at the point is a series in t.
The program runs at K W + 1 values of t (W = most letters in a term), or K W/2 + 1 with `even=True`, and
interpolation gives the coefficients. `multi=n` runs n values of t in one pass of the IIB port's multi-value executor.

    rep = parameter.evaluate(bg, point, tables, program, parameter=t, order=2, even=True, multi=10)
    rep['J8'][2], rep['integrand'][2], rep['J8_imaginary_forms'][2], rep['groups'][2]

Check: `python3 -B -m C7.J.check_parameter` (black D0, x as the parameter; the C10 density is an exact quartic in x).
Cost: about 10 s per point on thermal BMN, about 5.5 min on the ABJM ellipsoid (2 cores, C10).

### Many points, several cores

* `--jobs N`: N points at the same time, one process and one core each (the points are independent; the
  output keeps their order).
* One point alone uses all cores for its contractions. `--threads T` (or the environment variable
  `C7J_THREADS`) sets the number. The values do not depend on it.

Starting up (reading the tables and the formulas) takes some seconds and is done once, not per point. The
very first run compiles the tables (about a minute) and keeps the result in the temporary folder.
From Python: `floating.evaluate(bg, point, tables, program, threads=None, check=True)` and
`engine.evaluate(..., max_primes=None)` return the report as a dictionary (`J8`, `sectors`, `fields`, `even`,
`odd`, `size`, `rho`, `measure`, timings; in floating point also `error`, `digits`, `warning`,
`error_contraction`, `error_letters`, `J8_check`, `check_s`).

## The entry point: `alpha3.py`

    python3 -B -m C7.J.alpha3 BACKGROUND.py [--point r=1,...] [--integrate r=1:2:16 ...] [--action auto|c7|c10]
                                            [--exact | --float] [--sectors] [--json OUT.json] [--jobs N]

or from Python

    from C7.J import alpha3
    res = alpha3.correction('my_background.py', {'r': 1}, integrate={'theta': (0, 'pi', 16)})
    print(res.report()); res['lagrangian'], res['by_sector'], res['invariance']

The background is a file, a `Background`, or a dict of the same fields. Out come J8, the Lagrangian density
sqrt|h| rho^-2 J8 (units zeta(3) alpha'^3 / (384 2 kappa^2)), its pieces by sector and by field count, the
integral over the directions asked for (Gauss-Legendre, with its rounding error), whether the background
solves the two-derivative equations, and which of the numbers are field-redefinition invariant. The action is
chosen by itself (`auto`: C10 on a solution, C7 otherwise), and so is exactness (floating point unless it
keeps fewer than 6 digits; then exact at the point as given, or at the nearest rationals). `run.py` is the
lower-level command line.

**Example 1: AdS4 x CP3** (`backgrounds/ads4_cp3.py`). The floating-point pass of C10 keeps no digit here
(terms of 1e21 for a value of 4e5), so the exact mode is used by itself:

    $ python3 -B -m C7.J.alpha3 C7/J/backgrounds/ads4_cp3.py
    ads4_cp3 at z = 1/2, action c10 (exact)
      J8 = -442368   lagrangian sqrt|h| rho^-2 J8 = -442368
      by field count: 4: 884736, 5: 2949120, 6: -605131776, 7: 32154088956021/32, 8: -32134861578357/32
      solves the two-derivative equations at this point
      invariance: the density at a point is not field-redefinition invariant ..., unless the space is homogeneous

AdS4 x CP3 is homogeneous, so here the density is the invariant: R7^8 J8 = -442368, the round-sphere constant
`a` of the ABJM work, the same with C7.

**Example 2: the black D0** (`backgrounds/d0.py`, x = (r0/r)^7 = 7/16 at r = 1). The density at a point depends
on the action:

    $ python3 -B -m C7.J.alpha3 C7/J/backgrounds/d0.py                 # C10: J8 = 431320199.292536
    $ python3 -B -m C7.J.alpha3 C7/J/backgrounds/d0.py --action c7     # C7:  J8 = -116894.46841532

Neither is an observable. The free energy is: it comes from the radial integral of the density from the
horizon, and both actions give A = sum_k p_k / (7k - 23/2) = -544540815/2816 = 2Q/33 for
J8 = r^-8 p((r0/r)^7), and so the free-energy coefficient aF = 3.4376058654629118 (`examples/iia/black_d0.py`)
(`python3 -B -m C7.J.gates_c10`; the polynomial p is found exactly from 11 points, see `gates_c10.d0`).

**Example 3: AdS2 x S3 x T5 with F2, H and F4** (`backgrounds/ads2_s3_t5.py`, AdS3 x S3 x T5 of eleven
dimensions reduced on the fibre of AdS3):

    $ python3 -B -m C7.J.alpha3 C7/J/backgrounds/ads2_s3_t5.py
    ads2_s3_t5 at x = 0, chi = pi/2, theta = pi/2, action c10 (exact)
      J8 = 0   lagrangian sqrt|h| rho^-2 J8 = 0
      by field count: 4: 864, 5: 51264, 6: -300544, 7: 138430858487/768, 8: -138240074999/768

Homogeneous again, so the 0 is invariant (the eleven-dimensional J8 of this solution vanishes). At an
irrational point (`--point x=1/3,chi=1,theta=2/3`) the exact mode is impossible; the floating-point value then
comes with a WARNING that it is 0 within its error.

An integral: `--integrate r=0:3:24` on `backgrounds/screw.py` gives the integral over 0 < r < 3 of the
Lagrangian density with 24 nodes, 9377.15985522089 +- 2.3e-08 with C10 (exact integral 9377.142136; the
difference is the error of the 24-node rule). Over a finite range it is not invariant: C7 gives 9377.13932873592
+- 0.00068 (exact 9377.139323), so the total derivatives leave boundary terms of 0.0028 at r = 3.
The exact integrals over 0 < r < 3 are C7 9377.139323 (the closed form 157.5 a (a^-9 - (a^2 + 9)^-4.5), a = 3/5, from
J8 = (2835/2)(b/rho)^8) and C10 9377.142136; they differ by 0.0028, the boundary terms at r = 3. The C10 24-node value
is 0.018 above its exact integral: quadrature error.

## C10 against C7

    python3 -B -m C7.J.gates_c10          # 6 minutes

Which outputs can be compared, and what was found (all exact numbers):

| background | solves the equations | what is compared | C7 | C10 | known |
|---|---|---|---|---|---|
| AdS4 x CP3 | yes | density at a point (homogeneous) | -442,368 (even 2,123,712, odd -2,566,080) | the same three numbers | the same |
| AdS3 x S3 x T4, NS-NS flux (new) | yes | density at a point (homogeneous) | 0 | 0 | 0 |
| AdS3 x S3 x S3 x S1, NS-NS flux (new) | yes | density at a point (homogeneous) | 0 | 0 | 0 |
| AdS3 x S3 x T4 with H and F4, and with F4 only (`ads3_s3_t4_rr.py`) | yes | density at a point (homogeneous) | 0, 0 | 0, 0 | 0 |
| AdS3 x S3 x S3 x S1 with H and F4, and with F4 only (`ads3_s3_s3_s1_rr.py`) | yes | density at a point (homogeneous) | 0, 0 | 0, 0 | 0 |
| AdS2 x S3 x T5 with F2, H and F4, rho = 1/2 (`ads2_s3_t5.py`) | yes | density at a point (homogeneous) | 0 | 0 | 0 |
| screw | yes | integrated over the plane: sum_k P_k / (9 + 2k), J8 = (b/rho)^8 P(a^2/rho^2) | 315/2 | 315/2 | 315/2 |
| black D0 | yes | integrated from the horizon, pure powers of the cut-off dropped: A = sum_k p_k / (7k - 23/2), J8 = r^-8 p((r0/r)^7) | -544540815/2816 | -544540815/2816 | 2Q/33, Q = -1633622445/512 |
| extremal D0 | yes | the u = 0 end of the same polynomial | density 0 | density 121092386947/256: a total derivative | |
| no symmetry (`synthetic.py`) | **no** | nothing: C10 is not the action there | 63.31, 65.34 | 3.87, -112.1 | |

The last five are the two NS-NS backgrounds reduced from eleven dimensions on other circles (a circle at
an angle in the torus, or the fibre of AdS3 over AdS2), so their eleven-dimensional J8 is the same 0; they
test the sectors with F4, with F2, H and F4 together, and the weights with rho != 1.

The densities at a point do differ on the solutions that are not homogeneous, as they may:
screw P = 2835/2 for C7 and -459/2 + 24948 w - 138216 w^2 + 380400 w^3 - 285821 w^4 for C10;
D0 p = Q u^4 for C7 and 121092386947/256 - 1522764621/16 u + 3975659835/32 u^2 - 18333774291/64 u^3 +
2091120885/512 u^4 for C10. The integrated numbers agree exactly. The polynomials are found exactly (exact
engine at 8 and 11 points, interpolation, two spare points each).

Time per point, C7 against C10, two cores, floating point unless said (one floating-point pass; the default adds the check
pass of the precision guard, about twice the time; `--no-precision-check` for one pass):

| background | C7 | C10 |
|---|---|---|
| AdS4 x CP3 | 1.0 s; exact 14 s | 0.18 s; exact 1.8 s |
| black D0 | 1.0 s; exact 9 s | 0.11 s; exact 1.1 s |
| screw | 0.5 s; exact 4.3 s | 0.08 s; exact 1.0 s |
| no symmetry, 1 coordinate, all five fields | 1.3 s | 0.17 s |
| no symmetry, 2 coordinates, all five fields | 2.1 s | 0.21 s |
| no symmetry, 4 coordinates, all five fields | 8.5 s | 0.76 s |
| every metric component different, 1 coordinate, with dilaton and C1 | 3.6 s | 0.31 s |
| every metric component different, 1 coordinate, all five fields | 296 s, 13 GiB (8 cores) | 12.8 s, 1.0 GiB |
| 10 coordinates, metric, dilaton, C1 | 131 s, 3.9 GiB | 0.9 s |
| 10 coordinates, all five fields | 278 s, 14.3 GiB (8 cores) | 15.5 s, 1.1 GiB |

With C10 the leaves are small (series to degree 3 instead of 8, 13 leaves instead of 730) and about 90% of
the time of the large cases is in the contractions: 3e9 pairs of entries that contribute, at about 4 ns each.

## Time per point

Two cores, floating point (one pass; the check pass of the precision guard, the default, about doubles it); `python3 -B -m C7.J.timing C7/E/tables K KIND`. Test backgrounds
without symmetry (`backgrounds/synthetic.py`): a nearly diagonal frame, every entry a different function.

| fields depend on | metric, dilaton, C1 | all five fields | the other evaluator (`iia/evaluate.py`, normal; not part of this repository) |
|---|---|---|---|
| 1 coordinate | 0.6 s (exact: 8 s) | 1.3 s (exact: 17 s), 1.4 GiB | 575 s; 1181 s with all five |
| 2 coordinates | 0.8 s | 2.7 s, 1.4 GiB | its shortcut `auto` gave no result in 10 min |
| 4 coordinates | 1.3 s, 1.3 GiB | **12 s** (one core: 19 s), 2.0 GiB | |
| 10 coordinates | 131 s, 3.9 GiB | 278 s, 14.3 GiB (8 cores): J8 = 180365.3551584996 | |

Where the time goes at four coordinates with all five fields: 4 s in the leaves (4.8 s on one core)
and 7 to 8 s in the contractions on two cores (13.7 s on one). There are 256 million
pairs of entries that contribute; to find them the executor reads 214 million entries, tries 356 million
choices of a list and looks up 92 million.

A metric with **every component a different function** of one coordinate, with dilaton and C1
(`synthetic.fields(1, 'geo')`): 8 s (leaves 7 s, contractions 1 s), 1.6 GiB; J8 = -17.21314023881673, and
exactly -344965129517454264337369/20040801662647008502560 (184 s).

## Tests

    python3 -B -m C7.J.gates c7 --black-d0
    python3 -B -m C7.J.check_program c7 --quick
    python3 -B -m C7.J.tests_fixes [--quick]                 # precision guard, horizons, empty leaves, primes; 3 to 4 minutes

| test | known answer | exact | floating point |
|---|---|---|---|
| screw, rho = 1 | 2835/2 | equal, 4.8 s | off by 3.1e-10 of 1.7e6, 0.5 s |
| AdS4 x CP3 from Poincare and Fubini-Study coordinates | even 2,123,712, odd -2,566,080; 23 sectors stored | equal, every sector, 17.2 s | off by 1.0e-5 of 4.4e11, 0.9 s |
| extremal D0 | 0 | 0, 10.8 s | 1.9e-5 of 1.9e11, 1.1 s |
| black D0, r = 1, x = 7/16 (arXiv:2611.25022) | -1633622445/512 x^4 | equal, 10.9 s | off by 4.4e-5 of 1.2e11, 1.1 s |
| no symmetry, 1 coordinate: metric, dilaton, C1 (`synthetic.warped(1, 'geo')`) | 1258748730967104127189/19881747681197429070 = 63.31177475698116; the other evaluator: 63.3117747569809 | equal, 8.1 s | off by 6.4e-14, 0.7 s |
| no symmetry, 1 coordinate: all five fields (`synthetic.warped(1, 'all')`) | 15733423347975000856/240782411363982705 = 65.34290963716329; the other evaluator: 65.34290963716322 | equal, 17.4 s | off by 8.5e-14, 1.1 s |

The last two do not solve the equations of motion. Their exact values come from this code; the independent
check is **the other evaluator** (`iia/evaluate.py`, `method="normal"`, not part of this repository: heat-kernel traces in normal
coordinates, 575 s and 1181 s), which gives the same numbers to 13 to 15 digits. The gates keep both numbers
and fail if they move apart.

`check_program`: the program equals `C7.A.moneval` term by term, on all 422,771 terms with nonzero coefficient
(the evaluator leaves out the zero coefficients when it loads the tables), on three random jets
with the symmetries of real ones (216,575 even terms nonzero on one, 163,051 odd terms nonzero on another),
and the complex executor equals the modular one on jets of small integers. The program takes 1.0, 3.0 and
11.9 s where `moneval` takes 13, 51 and 193 s.

## How it works

1. **Series** (`background.py` modulo p, `floating.py` in doubles). sympy only reads the formulas. Every
   function is expanded around the point as a truncated power series in the coordinates the fields depend
   on, numerically (numpy), to the order the sectors present need. Metric, inverse, connection, curvature.
2. **The tables as one program** (`program.py`, compiled once). A letter enters a term with some of its
   indices traced among themselves; a **leaf** is a letter with those traces taken. The 422,771 terms with
   nonzero coefficient use 730 leaves. Every term is contracted two partial products at a time in its cheapest order
   (`terms_cost.c`), and a partial product that occurs in several terms is computed once: 917,087 products
   instead of 2,210,358.
3. **Antisymmetric indices as sets.** The slots of a form, each antisymmetric pair of a curvature letter and
   the indices of the epsilon are kept with one entry for every *set* of values, not one for every order (24
   times fewer for F4). Before two partial products are joined, the labels of such a group are put in a
   standard order and the sign goes to the term; a join of two groups over c indices is c! times a sum over
   common sets. No product has more than 3 groups and 6 other indices.
4. **Leaves, never whole letters** (`engine.py`). The derivatives are applied innermost first and a trace is
   taken as soon as both of its indices exist. For six derivatives of the curvature the largest object has
   three indices instead of ten. Leaves with a common beginning share the work (about 1,500 objects). The
   covariant derivative and the product of long series are compiled (`letters.c`). In floating point the
   letters of a real background are made in real numbers, and the five kinds of letters (R, P, H, F2, F4) at
   the same time on several cores.
5. **Execution** (`exec.c`). Every condition of a join is the equality of a small number: a joined index is
   a digit, and "c indices of a group" is a set of c values. One side of a product is *listed*: one record
   for every entry and every choice of its sets, sorted by all digits and sets. The other side is *read*
   entry by entry and looked up, so nearly every pair that is examined contributes . The list of a tensor that many products read in the same way is made once. Products that do not
   depend on each other run on several cores; the result does not depend on the number of cores. Modulo p
   for the exact mode. In floating point the arithmetic is real: a component with n time indices is a real
   number times (-i)^n, and the signs of contracted time indices go to the lists.

## Memory and range

* **Every metric component different and all five fields**, and **ten coordinates with all five fields**, with the
  C7 action need about 14 GiB (8 cores: 296 s, 13.0 GiB, J8 = 30.016838934336995, and 278 s, 14.3 GiB,
  J8 = 180365.3551584996). These backgrounds are not solutions, so the C10 action does not apply to them.
* The exact mode is meant for a few coordinates: its series stage uses series of full length.

## Files

`run.py` (command line), `gates.py` (tests), `timing.py`, `check_program.py`; `tests_fixes.py` (points far from
the local scale, horizons, empty leaves, primes; with `backgrounds/abjm_black_brane.py` and `backgrounds/d2_black.py`); `program.py`, `terms_cost.c`,
`exec.c` (the program and its execution); `engine.py` (exact), `floating.py` (doubles), `letters.py`,
`letters.c` (the compiled covariant derivative); `background.py`, `core.py` (series, input format,
reconstruction of exact numbers; also the first engine, kept as the reference for the new one);
`backgrounds/` (`d0.py`, `screw.py`, `ads4_cp3.py`, `ads3_s3_t4.py`, `ads3_s3_s3_s1.py`, `ads3_s3_t4_rr.py`,
`ads3_s3_s3_s1_rr.py`, `ads2_s3_t5.py`, and `synthetic.py`: the test backgrounds without
symmetry); `alpha3.py` (the entry point), `onshell.py` (does a background solve the two-derivative equations),
`gates_c10.py` (C10 against C7).
