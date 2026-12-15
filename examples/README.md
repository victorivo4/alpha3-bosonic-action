# examples

One script per result below; commands, expected outputs and times in `EXPECTED.md`.

| folder | number | script |
|---|---|---|
| `iia/` | ABJM free energy on S^3 | `abjm_s3.py` |
| `iia/` | ABJM black brane free energy density | `abjm_black_brane.py` (runs `radial.py`, then `bb_integrate.py`) |
| `iia/` | black D0 brane, a1 | `black_d0.py` (runs `radial.py`, then `d0_integrate.py`) |
| `iib/` | AdS5 x S5 and AdS5 x T^{1,1} vacua | `vacuum_check.py S5`, `vacuum_check.py T11` |
| `iib/` | AdS5 black brane x S5, x T^{1,1} | `run_free_energy.py S5 ...`, `run_free_energy.py T11 ...` |
| `iib/lm_pw/` | Lunin-Maldacena, Pilch-Warner | stored results; `pw_one_point.py` |
| `iib/n2star/` | N=2* on S^4, order m^6: Ktilde_6 = 55296 pi, X6 = -2160 | `exact/j6.m` and `exact/check_j6.py`; numerical check: stored results and `verify.py` |
| `iib/n2star/localization/` | N=2* on S^4: X6 = -2160 from localization | table, fits and scripts; `verify.py` |
| `iia/bmn_thermal/` | thermal BMN, order mu^2: b2 | stored results; `verify.py`, `scripts/` |
| `iia/abjm_squashed/` | ABJM on the squashed sphere: j2 = 294912 f^2, j4, j6, j8 | stored exact values; `integrate.py`, `integrate_ball.py`, `verify_records.py`, `mps_conformal.py` (README.txt) |

The drivers find `tools/` from their own location (override: `C7J_ROOT`, `IIBJ_ROOT`). `abjm_black_brane.py` and
`black_d0.py` run the radial loop and the integration.
