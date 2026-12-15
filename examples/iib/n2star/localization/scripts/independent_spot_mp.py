#!/usr/bin/env python3
"""Independent arbitrary-precision check at lambda=100, in real space.

No imports from scripts/. Kernels come from the product defining H: a
finite rational sum plus a convergent Hurwitz-zeta power-series tail.
The U-mode density and its support are expanded through (M^2)^2. T-mode
projection of the exact Hilbert transform gives their coefficients.
The Hellmann-Feynman derivative then gives f2, f4, f6.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import time
import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]


def kernel_function(cutoff=16, terms=38):
    # |z| <= 10/pi, so |z|/(cutoff+1) < 0.188. The omitted tail
    # after p=38 remains below 1e-45 even after six derivatives.
    coeff = {}
    for r in range(2, 7):
        coeff[r] = [(-1)**(p+1)*mp.zeta(2*p-1, cutoff+1)/p
                    *mp.factorial(2*p)/mp.factorial(2*p-r)
                    for p in range(max(2, (r+1)//2), terms+1)]

    def kernel(z):
        z2 = z*z
        out = [mp.mpf(0) for _ in range(5)]
        for n in range(1, cutoff+1):
            denominator = n*n+z2
            out[0] -= 2*z2*(3*n*n+z2)/(n*denominator**2)
            ir, ii = z/denominator, -n/denominator
            re, im = ir*ir-ii*ii, 2*ir*ii
            for r in range(3, 7):
                re, im = re*ir-im*ii, re*ii+im*ir
                out[r-2] += 2*n*((-1)**(r-1))*mp.factorial(r-1)*re
        for r in range(2, 7):
            pmin = max(2, (r+1)//2)
            value = mp.polyval(list(reversed(coeff[r])), z2)
            out[r-2] += value*z**(2*pmin-r)
        return out
    return kernel


def kernel_matrices(left, right, a0, kernel):
    matrices = {r: mp.matrix(len(left), len(right)) for r in range(2, 7)}
    # Reflection symmetry halves the expensive evaluations. No floating
    # point keys or interpolated kernel tables are used.
    for i in range((len(left)+1)//2):
        for j in range(len(right)):
            values = kernel(a0*(left[i]-right[j]))
            for r, value in zip(range(2, 7), values):
                matrices[r][i, j] = value
                matrices[r][len(left)-1-i, len(right)-1-j] = (-1)**r*value
    return matrices


def solve(q, modes, dps=55, cutoff=16, terms=38):
    mp.mp.dps = dps
    a0 = 5/mp.pi
    th = [(i+mp.mpf('0.5'))*mp.pi/q for i in range(q)]
    ph = [(i+1)*mp.pi/(q+1) for i in range(q)]
    # Enforce reflection exactly to match the symmetry used in kernels.
    u = [mp.cos(t) for t in th]
    v = [mp.cos(t) for t in ph]
    for i in range(q//2):
        u[q-1-i], v[q-1-i] = -u[i], -v[i]
    w0 = mp.matrix([2*mp.sin(t)**2/(q+1) for t in ph])
    project = mp.matrix([[2*mp.cos((2*j+1)*t)/q for t in th] for j in range(modes)])
    evaluate = mp.matrix([[mp.sin((2*j+1)*t)/mp.sin(t) for j in range(modes)] for t in ph])
    kernel = kernel_function(cutoff, terms)
    k = kernel_matrices(u, v, a0, kernel)
    beta1 = project*(a0/2*(k[3]*w0))
    a1 = -a0*beta1[0]/4
    c1 = beta1/2
    c1[0] = 0
    ev1 = evaluate*c1
    w1 = mp.matrix([w0[i]*ev1[i] for i in range(q)])
    d4 = mp.matrix([[(u[i]-v[j])*k[4][i,j] for j in range(q)] for i in range(q)])
    beta2 = project*(a1/2*(k[3]*w0)+a0/2*(k[3]*w1)+a0*a1/2*(d4*w0)+a0/24*(k[5]*w0))
    a2 = -a0*beta2[0]/4-a1*a1/(2*a0)
    c2 = beta2/2
    c2[0] = 0
    ev2 = evaluate*c2
    w2 = mp.matrix([w0[i]*ev2[i] for i in range(q)])
    k = kernel_matrices(v, v, a0, kernel)
    h0 = h1 = h2 = mp.mpf(0)
    for i in range(q):
        for j in range(q):
            d = v[i]-v[j]
            p0 = w0[i]*w0[j]
            p1 = w1[i]*w0[j]+w0[i]*w1[j]
            p2 = w2[i]*w0[j]+w0[i]*w2[j]+w1[i]*w1[j]
            h0 -= p0*k[2][i,j]
            h1 -= p1*k[2][i,j]+p0*(a1*d*k[3][i,j]+k[4][i,j]/6)
            h2 -= p2*k[2][i,j]+p1*(a1*d*k[3][i,j]+k[4][i,j]/6)+p0*(a2*d*k[3][i,j]+a1*a1*d*d*k[4][i,j]/2+a1*d*k[5][i,j]/6+k[6][i,j]/120)
    return h0, 6*h1, 120*h2


def main():
    mp.mp.dps = 55
    row = next(line for line in (ROOT/"data/f2k_table.txt").read_text().splitlines() if line.startswith("100 "))
    reference = [mp.mpf(x) for x in row.split()[1:4]]
    output = ROOT/"data/independent_spot_mp.txt"
    with output.open('w') as stream:
        stream.write('Independent 55-digit solution in real space with the product kernel, lambda=100; minus_table = value - data/f2k_table.txt.\n')
        previous = None
        for q, modes, cutoff, terms in ((80, 32, 16, 38), (112, 48, 16, 38),
                                       (144, 64, 16, 38), (112, 48, 24, 48)):
            start = time.monotonic()
            values = solve(q, modes, cutoff=cutoff, terms=terms)
            stream.write(f'q={q}, modes={modes}, kernel_cutoff={cutoff}, kernel_terms={terms}, elapsed_s={time.monotonic()-start:.2f}\n')
            for i, (r, value, tab) in enumerate(zip((2,4,6), values, reference)):
                stream.write(f'f{r}={mp.nstr(value,45)}; minus_table={mp.nstr(value-tab,12)}')
                if previous is not None:
                    stream.write('; refinement_change='+mp.nstr(value-previous[i],12))
                stream.write('\n')
            stream.flush()
            previous = values
            print(f'Finished q={q}, modes={modes}', flush=True)


if __name__ == '__main__':
    main()
