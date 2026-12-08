"""Write the full action (as iibj.action.sources sees it, with the F5^8 term list) and the W(C,T) macros as plain Python
data to a gz pickle, for runs without the build tree.
usage: python3 -m iibj.export_bundle OUT.pkl.gz [F5x8 text] [--complex]
Coefficients are written exactly, as pairs of Fractions (re, im), so the bundle also serves extended precision (dps=...);
--complex writes complex doubles, the older format; the double-precision values are the same either way."""
import gzip
import json
import pickle
import sys

from . import action as AC


def plain(c):
    return complex(float(c.re), float(c.im)) if hasattr(c, 're') else complex(float(c))


def exact(c):
    from fractions import Fraction
    return (Fraction(c.re), Fraction(c.im)) if hasattr(c, 're') else (Fraction(c), Fraction(0))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    conv = plain if '--complex' in sys.argv else exact
    out = args[0]
    f5x8 = args[1] if len(args) > 1 else AC.F5X8
    srcs = AC._sources(extra=[('F5x8', f5x8, 'real_as_is')], extra8=True)   # with the 16 eight+ sectors
    import gc
    data = srcs
    for i in range(len(srcs)):
        name, origin, terms = srcs[i]
        tt = [(conv(c), tuple((str(f), tuple(int(x) for x in d), tuple(int(x) for x in ix)) for f, d, ix in fs),
               tuple(int(x) for x in eps) if eps else None) for c, fs, eps in terms]
        srcs[i] = (name, origin, tt)
        del terms
        pass
    prim = json.load(gzip.open(AC.NUMIIB / 'gates' / 'cache' / 'r4lower' / 'r4_lower_terms.json.gz'))
    pickle.dump({'srcs': data, 'w5_macros4': prim['W5_macros']['4']}, gzip.open(out, 'wb'), protocol=4)
    print(out, len(data), 'sources', sum(len(t) for _, _, t in data), 'terms')


if __name__ == '__main__':
    main()
