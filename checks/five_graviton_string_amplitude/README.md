# The ε₁₀ε₁₀R⁴ coefficient, checked on the five-graviton string amplitude

The pure-metric four-field terms of the action are ℛ⁴ = t₈t₈R⁴ − ⅛ε₁₀ε₁₀R⁴ (Euclidean ε₁₀), i.e.
t₈t₈R⁴ − ¼Δ₈R⁴ with Δ₈R⁴ = δ^{a₁…a₈}_{b₁…b₈} R_{a₁a₂}{}^{b₁b₂} ⋯ R_{a₇a₈}{}^{b₇b₈}. The ε₁₀ε₁₀ term has no four-point
amplitude, so its coefficient is first tested by five gravitons. This folder compares, at random five-graviton
kinematic points, the order-ζ(3) term of the tree-level closed-string amplitude with the same amplitude computed
from the action.

- **String side:** the five-point closed-string amplitude at order ζ(3)α′³, from the KLT double copy of the
  open-string amplitudes, with the single-valued α′³ disk matrix of Schlotterer and Stieberger
  (`code/closed_amps.py`, `code/klt.py`).
- **Action side:** t₈t₈R⁴ − ¼Δ₈R⁴ evaluated on the classical solution of two-derivative supergravity with five
  external gravitons (plane waves plus the two-particle currents, so the exchange diagrams with one α′³ vertex are
  included), taking the term linear in each external wave (`code/l8quartic.py`, `code/fj.py`, `code/currents.py`).

The overall constant between the two sides is fixed before the comparison: −2/3 = (−1/6) × 4, the ratio
string/action of the four-point ζ(3) amplitudes (−1/6) times the factor 4 that one more external leg contributes, fixed
by the supergravity amplitudes (string/action ratio −8 at three points, −32 at four, −128 at five; the five-point one
is checked in the first row of the table below). Nothing is fitted to five-point data.

## Result

On 11 random real five-graviton points (seeds 1, 2 and 3; `results.jsonl`):

| ratio | over the 11 points |
|---|---|
| string supergravity amplitude / (−128 × action supergravity amplitude) | 1, to 7 × 10⁻¹⁴ |
| string ζ(3) amplitude / (−2/3 × action with t₈t₈R⁴ − ¼Δ₈R⁴) | 1, to 9 × 10⁻¹⁴ |
| the same with the Δ₈ (ε₁₀ε₁₀) term removed (control) | off by 6 × 10⁻⁴ to 0.3 |

So the five-graviton string amplitude confirms the coefficient −⅛ of ε₁₀ε₁₀R⁴, and the comparison is sensitive to
it: without that term the two sides disagree at every point.

## Files

| file | content |
|---|---|
| `run.py` | the comparison; `python3 run.py SEED NPOINTS` prints one JSON line per point (about 90 s per point on one core; Python 3 and NumPy only) |
| `code/` | the string-amplitude and action evaluators it uses (on the first run `code/sym.py` writes a small cache, `code/cmat.npy`) |
| `results.jsonl` | the 11 points above |

Run on 14 December 2026; the same comparison at one point was first made on 3 October 2026.
