# Checking kit: re-solve the T-duality equations of two eight-field IIB sectors

    python3 check_kit.py          # numpy only; about 30 s for 1201 columns and 6 minutes for 2798 columns (2 cores)

The eight-field IIB coefficients are the unique solution, sector by sector, of the T-duality equations: one linear
equation per set of momenta and polarisations ("row"), the sector's terms evaluated on the states against the target
b = 16 x (IIA amplitude of the T-dual states, from C10) minus the exchange diagrams of the lower-field IIB terms
(scheme U) and minus the contribution of the seven-field terms that feed into the sector. This kit takes two
representative sectors and checks, modulo the prime 2147483629:

1. the rows have full rank (one solution);
2. that solution equals the published coefficients (`data/<SECTOR>.coefficients.txt.gz`; the same numbers as in
   `action/iib`);
3. the published coefficients satisfy every row, including the hold-out rows the solve did not use.

| sector | columns | rows (hold-out) | seven-field feeders | result | time |
|---|--:|--:|---|---|--:|
| G^2 Gb^2 F5^4 (`GGGbGbF5F5F5F5`, "1201") | 1201 | 1257 (19) | GGGbGbF5F5F5 (4183), GGbF5F5F5F5F5 (464) | PASS: rank 1201, solution = published, 0 rows violated | 27 s |
| G^3 Gb^3 F5^2 (`GGGGbGbGbF5F5`, "2798") | 2798 | 2840 (16) | GGGbGbF5F5F5 (4183) | PASS: rank 2798, solution = published, 0 rows violated | 342 s |

For both sectors the scattering-amplitude method gives the same unique solution (`../checks/`).

## What is stored

`data/<SECTOR>.npz` (numpy): `M` (rows x columns, uint32) the column values, `rhs` the right-hand side, `feeder_terms`
the feeders' part of it, `seeds` (the seed of each row; hold-out rows have seeds >= 900000000), `prime`, and
`members`/`members_sha256`: every file of the exact record that was read, with its sha256.

Each row is known exactly over Q: integer numerators `num_i` of the columns with one denominator `L_i`, the target
`b0_i`, and the feeder values `V_{i,S,k}` (one per column k of each feeder S). The system is
`num_i . x = L_i (b0_i - sum_S sum_k r_{S,k} V_{i,S,k})`. For 2798 columns the exact rows take several hundred MB, so
the kit stores them reduced modulo the prime: `M = num mod p`, `rhs = L (b0 - sum_S f_S) mod p`,
`f_S = sum_k r_{S,k} V_{i,S,k} mod p`. `make_kit.py` wrote the `.npz` from the exact record of the computation
(which is not part of this repository, so `make_kit.py` documents how the kit was made and cannot be rerun here);
the sha256 list traces every stored number to that record. The solver is Gauss-Jordan elimination modulo the prime.

The IIA tables are checked by the evaluator gates (`tools/`, known exact answers on several backgrounds) and by
`check_program` (the contraction program equals the reference evaluator on all 422,771 terms of C7 with nonzero coefficient).
