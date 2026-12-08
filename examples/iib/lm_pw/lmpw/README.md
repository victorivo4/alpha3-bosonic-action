# lmpw/: Lunin-Maldacena and Pilch-Warner backgrounds as verified inputs

Explicit sympy backgrounds in the conventions of `conventions/CONVENTIONS.md`, in the format of `iibj.letters.Background`, each
checked against the two-derivative IIB equations.

| file | content |
|---|---|
| `iib2d.py` | the checker (class `Check`): Einstein, dilaton, axion, both three-form equations, F5 self-duality and Bianchi identity, at a point, 40 digits (the orientation of `conventions/CONVENTIONS.md`) |
| `lm.py` | Lunin-Maldacena, real deformation `fields(L, g0, gh)`; complex deformation `fields_complex(L, g0, gh, angle)`; `background(...)` returns an `iibj` Background |
| `sl2.py` | SL(2,R) image of any background |
| `pw.py` | Pilch-Warner `fields(L0, g0, phase)`; `background(...)` returns an `iibj` Background |

The signs and constants written in `lm.py` and `pw.py` are the ones for which the equations hold. Check (from
`examples/iib/lm_pw`, 6 s):

    python3 -B -c "
    import sympy as S
    from lmpw import lm, pw, iib2d
    for m, p in ((lm, {lm.r: 1, lm.al: S.Rational(7, 10), lm.th: S.Rational(3, 5)}), (pw, pw.POINT)):
        f = m.fields(); r = iib2d.Check(f['X'], f['metric'], f['phi'], f['chi'], H3=f['H3'], F3=f['F3'], F5=f['F5']).run(p, verbose=False)
        print(f['name'], 'largest residual %.1e, largest term %.1e' % (max(abs(v[0]) for v in r.values()), max(abs(v[1]) for v in r.values())))
    "

Expected: `LM(L=1,g0=1,gh=1/2) largest residual 1.5e-37, largest term 1.8e+03` and
`PW(L0=1,g0=1) largest residual 4.4e-38, largest term 8.8e+02` (every equation holds to the 40-digit working precision).

Use with the evaluator:
```python
from lmpw import lm
bg = lm.background(L=1, g0=1, gh=sympy.Rational(1, 2))     # iibj.letters.Background
pt = iibj.letters.Point(bg, {lm.r: 1, lm.al: a, lm.th: b}, orders)   # fields depend on al, th only (and r trivially)
```
The alpha'^3 Lagrangian must be integrated over al, th in (0, pi/2) with sqrt|g| (times the tree weight e^{-3 phi/2});
the angles p1, p2, p3 and AdS5 are symmetry directions.

Pilch-Warner:
```python
from lmpw import pw
bg = pw.background(L0=1, g0=1)                               # iibj.letters.Background
pt = iibj.letters.Point(bg, {pw.r: 1, pw.th: a, pw.be: 9/10, pw.ps: 3/10, pw.ph: 1/5}, orders)
```
The Lagrangian (a scalar) depends only on th (SU(2) x U(1)_R symmetry; U(1)_R rotates G by a phase, which the action
does not see), but the components depend on be, ps, ph too, so give a generic point. Integrate over th in (0, pi/2):
int_M5 L sqrt|g| = 32 pi^3 int_0^{pi/2} d th L(th) sqrt|g|/sin(be), with sqrt|g|/sin(be) a function of th and r only.
Letters: P = Pb = 0 (constant tau), Q = 0, G.G = 0; nonzero R, G, Gb, F5.
