# The actions printed term by term

Every nonzero coefficient of both actions, printed from the tables of this repository, for reading. The tables
themselves (`../iia/`, `../iib/`) are the reference; these PDFs only display them.

| file | what | terms | pages |
|---|---|---|---|
| `IIA_action_off_shell.pdf` | IIA, off-shell form C7, 1 to 8 fields (`../iia/c7/`) | 422,771 | 2162 |
| `IIA_action_on_shell.pdf` | IIA, on-shell form C10, 4 to 8 fields (`../iia/c10/`) | 105,559 | 647 |
| `IIB_action_4-5-6_fields.pdf` | IIB, 4 to 6 fields (`../iib/sectors/`) | 80,466 | 758 |
| `IIB_action_7_fields.pdf` | IIB, 7 fields | 124,293 | 3540 |
| `IIB_action_8_fields_part1.pdf` | IIB, 8 fields, first half of the sectors (by file name) | 30,754 | 2488 |
| `IIB_action_8_fields_part2.pdf` | IIB, 8 fields, second half | 30,710 | 1636 |

The IIB files hold all 266,223 nonzero terms of the 266,301 lines of `../iib/sectors/` (78 lines have coefficient 0).
The F5^8 part of W(C,T), which `../iib/` gives as a tensor contraction, is not printed term by term.
Each file starts with a cover page that states the normalization, the notation and the order of the terms
(`../../conventions/CONVENTIONS.md` has the full conventions).

To print them again (Python 3, reportlab, DejaVu fonts; under 2 minutes each), from the repository's top folder:

    python3 tools/action_pdf/make_pdf_iia.py c7  action/iia/c7/tables  IIA_action_off_shell.pdf
    python3 tools/action_pdf/make_pdf_iia.py c10 action/iia/c10/tables IIA_action_on_shell.pdf
    python3 tools/action_pdf/make_pdf_iib.py action/iib/sectors IIB_action_4-5-6_fields.pdf --only 4,5,6
    python3 tools/action_pdf/make_pdf_iib.py action/iib/sectors IIB_action_7_fields.pdf --only 7
    python3 tools/action_pdf/make_pdf_iib.py action/iib/sectors IIB_action_8_fields_part1.pdf --only 8 --part 1/2
    python3 tools/action_pdf/make_pdf_iib.py action/iib/sectors IIB_action_8_fields_part2.pdf --only 8 --part 2/2

The content is the same on every run; the files differ only in their creation date.
