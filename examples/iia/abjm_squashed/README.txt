Exact C10 projection on the ABJM squashed sphere

This folder holds the computation behind the squashed-sphere ABJM section of the
paper and its appendix. Every number quoted there is printed by the replay
scripts below from the stored exact values:

  python3 integrate.py       quartic and sextic coefficients c1, c2, c3 (current
                             coefficients) and c4; a1 = a2 = 0 and the sextic
                             a3 = 0 (integrated wxi^2 terms vanish)
  python3 integrate_ball.py  j2/f^2 = 2654208 r^4 + 4412560661631/160 r^2
                             - 1470936129237/80, hence j2 = 294912 f^2 + total
                             divergence (294207515793/128, 55296/5)
  python3 verify_records.py  the certified point values, including the six
                             octic values (tau_A^8 term zero) and the round-sphere
                             baseline j0 = -442368
  python3 mps_conformal.py   the conformal-parallel identity of the graviphoton
                             and the moments of the external invariants

(Run the scripts from this folder.)

The inputs use the C10 tables of this repository (action/iia/c10) and their
evaluator, as archived in frozen_iiaabjm_sq0.tgz (MD5 10ec87271c84b26525c481d2508c26f0),
which is kept in the authors' private working repository (folder
code/iiaabjm_tq_2026-12-02). The replay scripts below start from the stored exact
values and need nothing from that archive.

Arithmetic replay

  python3 verify_records.py
  python3 integrate.py
  python3 integrate_ball.py
  python3 mps_conformal.py

The verifier checks the residues against the saved exact rationals and
checks that each product of distinct primes exceeds the integer bound.
The two integration scripts recover the action coefficients from the
sample values and integrate powers of the moment map and external
invariants symbolically. The last script derives the conformal-parallel
identity and the external moments from the four-dimensional metric.

Recomputing the contractions

To regenerate point values or recompute the arithmetic bounds, extract
the pinned archive to obtain frozen/tools, then set C10_FROZEN_TOOLS to
that tools directory. NumPy, SymPy and a C compiler are needed.

  python3 samples.py 8
  python3 ball.py 5
  python3 cert_mps.py
  python3 certify_ball.py

The first two commands take a worker count. The certification drivers
compute denominator and absolute-value bounds and check additional
primes. To recompute from scratch, run from a fresh copy of the scripts
with the saved point and certificate directories omitted.
The octic/octic.py script certifies the eighth power on the local
large-graviphoton scaling limit.

The invariant projection uses CP3 moments 3/((2j+1)(2j+3)) for u^(2j)
and analytic hyperbolic integrals. No numerical quadrature enters the
calculation.
