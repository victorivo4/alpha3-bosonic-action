#!/usr/bin/env python3
"""Check the numbers of the thermal BMN appendix against the stored results.

    python3 -B verify.py          (about 10 s; needs mpmath and sympy)

The closed form of the integral I quoted in the paper,
    I = int_1^inf du u^(-13/2) (4099397801 - 7398073315 u^-7)/145210884 Y(u)^2,
is computed here by quadrature and compared with the stored bulk result Q2/Q0 (results/q2.json), via
Q2/Q0 = -16c/63 + I at fixed r_h.  Then c, b0, b2 and the numbers derived from them are recomputed.
"""
import json
import os

import mpmath as mp
import sympy as s

mp.mp.dps = 40
HERE = os.path.dirname(os.path.abspath(__file__))
ok = True


def check(name, cond):
    global ok
    ok &= bool(cond)
    print(('PASS ' if cond else 'FAIL ') + name)


g = lambda x: mp.gamma(mp.mpf(x) / 7)                                   # noqa: E731
c = -g(5) * g(3) * g(6) / (g(1) * g(4) * g(9))
print('c =', mp.nstr(c, 20))
check('c = -Gamma(5/7)Gamma(3/7)Gamma(6/7)/(Gamma(1/7)Gamma(4/7)Gamma(9/7)) = -0.3177 (eq. thermal-bmn-regular)',
      mp.nstr(c, 4) == '-0.3177')


def Y(x):
    w = x ** -7
    return (x ** -1 * mp.hyp2f1(mp.mpf(1) / 7, mp.mpf(4) / 7, mp.mpf(5) / 7, w)
            + c * x ** -3 * mp.hyp2f1(mp.mpf(3) / 7, mp.mpf(6) / 7, mp.mpf(9) / 7, w))


q2 = json.load(open(os.path.join(HERE, 'results', 'q2.json')))
ratio = mp.mpf(q2['ratio'])
Q0 = s.Rational(q2['Q0'])
check('Q0 = -5186103/352 exactly, and (105/8) Q0 = 2Q/33 with the D0 value Q = -1633622445/512',
      Q0 == s.Rational(-5186103, 352) and Q0 * s.Rational(105, 8) == 2 * s.Rational(-1633622445, 512) / 33)
check('Q2 at cut-offs 20 and 30 agree to 1e-16 relative',
      abs(mp.mpf(q2['Q2']) - mp.mpf(q2['Q2_cut20'])) < mp.mpf('1e-16') * abs(mp.mpf(q2['Q2'])))
I = mp.quad(lambda u: u ** (-mp.mpf(13) / 2) * (4099397801 - 7398073315 * u ** -7) / 145210884 * Y(u) ** 2,
            [1, 1.5, 2, 4, 8, 32, mp.inf])
I_stored = ratio + 16 * c / 63
print('I (closed form, quadrature) =', mp.nstr(I, 25))
print('Q2/Q0 + 16c/63 (stored)     =', mp.nstr(I_stored, 25))
check('I = 0.2723 and equals the stored bulk result to 1e-18', mp.nstr(I, 4) == '0.2723' and abs(I - I_stored) < mp.mpf('1e-18'))
check('-16c/63 + (23/2)(32c/315) = 32c/35', s.Rational(-16, 63) + s.Rational(23, 2) * s.Rational(32, 315) == s.Rational(32, 35))

z3 = mp.zeta(3)
b0 = 1728701 * (15 * mp.pi ** 2) ** (mp.mpf(4) / 5) * z3 / (11 * mp.mpf(2) ** (mp.mpf(43) / 5) * mp.mpf(7) ** (mp.mpf(23) / 5))
b2 = (1728701 * mp.mpf(15) ** (mp.mpf(4) / 5) * z3 / (11 * mp.mpf(2) ** (mp.mpf(83) / 5) * mp.mpf(7) ** (mp.mpf(13) / 5)
      * mp.pi ** (mp.mpf(2) / 5)) * (32 * c / 35 + I))
print('b0 =', mp.nstr(b0, 15), ' b2 =', mp.nstr(b2, 15))
check('b0 = 3.438 and b0 = -(5/18) a1 with a1 = -12.3753811156665 (examples/iia/black_d0.py)',
      mp.nstr(b0, 4) == '3.438' and abs(b0 + mp.mpf(5) / 18 * mp.mpf('-12.3753811156665')) < mp.mpf('1e-12'))
b2_stored = None
for line in open(os.path.join(HERE, 'results', 'b2.txt')):
    if line.startswith('b2 = '):
        b2_stored = mp.mpf(line.split('=')[1])
check('b2 = -0.001210 (eq. thermal-bmn-free), equal to results/b2.txt (b0 (7/(16 pi))^2 [Q2/Q0 - (23/5) tau2]) to 1e-14',
      mp.nstr(b2, 4) == '-0.00121' and abs(b2 - b2_stored) < mp.mpf('1e-14'))
check('-72 b2/5 = 0.01742 (footnote on the Monte Carlo energy)', mp.nstr(-72 * b2 / 5, 4) == '0.01742')
print('classical F ratio, coefficient of (mu/T)^2: 49c/(160 pi^2) =', mp.nstr(49 * c / (160 * mp.pi ** 2), 10))
print('ALL PASS' if ok else 'SOME CHECKS FAILED')
