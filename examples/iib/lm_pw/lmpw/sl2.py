"""SL(2,R) images of a IIB background in the reference conventions (conventions/CONVENTIONS.md) (Einstein metric and F5 do not change):
    tau -> (a tau + b)/(c tau + d),   C2 -> a C2 + b B,   B -> c C2 + d B     (a d - b c = 1, tau = chi + i e^{-phi}).
Then F3 - tau H -> (F3 - tau H)/(c tau + d), so G -> G * |c tau + d|/(c tau + d) (a local U(1) rotation), and
F5 = dC4 + (B ^ F3 - C2 ^ H)/2 is invariant.  iib2d.Check verifies the equations on the images."""
import sympy as sp


def transform(f, a, b, c, d, name=None):
    a, b, c, d = map(sp.sympify, (a, b, c, d))
    assert sp.simplify(a * d - b * c - 1) == 0
    out = dict(f)
    chi, y = f['chi'], sp.exp(-f['phi'])
    den = (c * chi + d) ** 2 + c ** 2 * y ** 2
    out['chi'] = ((a * chi + b) * (c * chi + d) + a * c * y ** 2) / den
    out['phi'] = -sp.log(y / den)

    def mix(u, v, cu, cv):
        r = {k: cu * u.get(k, 0) + cv * v.get(k, 0) for k in set(u) | set(v)}
        return {k: e for k, e in r.items() if e != 0}
    for pot_c, pot_b in (('C2', 'B'), ('F3', 'H3')):
        out[pot_c] = mix(f[pot_c], f[pot_b], a, b)
        out[pot_b] = mix(f[pot_c], f[pot_b], c, d)
    out['name'] = name or f"{f.get('name', '')} sl2({a},{b},{c},{d})"
    return out
