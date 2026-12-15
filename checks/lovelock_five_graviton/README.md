# The ε₁₀ε₁₀R⁴ coefficient, fixed by the five-graviton T-duality equations

The pure-metric four-field terms of the action are ℛ⁴ = t₈t₈R⁴ − ⅛ε₁₀ε₁₀R⁴ (Euclidean ε₁₀). On shell there are 7
independent four-Riemann invariants (sector hhhh). Four-graviton amplitudes see only 6 of them: the four-Riemann
part of ε₁₀ε₁₀R⁴ (the eight-dimensional Euler density) vanishes on every four-graviton state. It first contributes
at five points. This folder holds the data showing that the five-graviton T-duality equations fix it, and that the
coefficient in our action satisfies them exactly.

## The equations

Write the hhhh part of the action as Σⱼ xⱼ wⱼ over the 33 written words wⱼ of `hhhh_words.tsv` (contractions of four
Riemann tensors; they span the 7 on-shell invariants). Each kinematic state gives one linear equation in the xⱼ:

- **four gravitons:** Σⱼ Mⱼ xⱼ = target, where Mⱼ is the word wⱼ evaluated on the state (the term linear in each
  external wave) and the target is 16 × the four-point IIA amplitude from the IIA action, on the T-dual state;
- **five gravitons:** the same, with Mⱼ the word evaluated on the five-graviton classical solution (its nonlinear
  Riemann tensor), and target 16 × the five-point IIA amplitude. No five-field term with only gravitons exists at
  this order, and the other four-field terms do not contribute to five gravitons (their column `other_4field_terms`
  is 0 on every row), so the five-graviton equations involve only the 33 xⱼ.

All values are exact, modulo four primes of 31 bits (2147483629, 2147483549, 2147483497, 2147483489), on 33
four-graviton and 24 five-graviton states per prime.

## Result

At each of the four primes:

| quantity | value |
|---|---|
| rank of the 33 four-graviton equations | 6 |
| rank of the four- and five-graviton equations together | 7 = the number of independent invariants |
| new directions added by the five-graviton equations | 1 (nonzero on 3 of the 24 states) |
| equations violated by the coefficients of our action (`hhhh_words.tsv`, column 3) | 0 of 33 + 0 of 24 |

So the T-duality equations fix all 7 coefficients of the four-graviton terms uniquely, including the one that no
four-point amplitude sees, and the solution is the coefficient set of our action, which was obtained independently
from string amplitudes.

## Files

| file | content |
|---|---|
| `hhhh_words.tsv` | the 33 words (indices contracted pairwise) and their coefficients in the action |
| `rows_4graviton.tsv` | per prime and state: the 33 word values and the target |
| `rows_5graviton.tsv` | per prime and state: the 33 word values, the target (16 × IIA), and the contribution of the other four-field terms (0) |
| `verify.py` | recomputes every number of the table above from these files (Python 3, exact integers, under a second) |
| `provenance/lovelock5.py` | the script that computed the rows (needs the T-duality solver, not part of this repository) |
| `provenance/result.json` | its summary output |

Computed on 8 December 2026 (five-graviton rows: one job, 24 states × 4 primes, 17 minutes on one node; the
four-graviton rows are those of the four-field T-duality solve).

Run the check:

    python3 verify.py
