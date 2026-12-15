"""Compare the group-theory count of independent monomials with the off-shell IIA tables.

    python3 -B verify.py            # compares the stored counts (pointwise_ranks.jsonl.gz) with ../term_counts.tsv
    python3 -B verify.py --rerun    # first recomputes the counts with pointwise_rank.py (about 20 s), then compares
"""
import gzip
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def letter_counts(sector):
    c = Counter()
    for tok in sector.split('_'):
        m = re.match(r'([A-Za-z0-9]+?)(?:x(\d+))?$', tok)
        c[m.group(1)] += int(m.group(2) or 1)
    return c


def main():
    counts = HERE / 'pointwise_ranks.jsonl.gz'
    if '--rerun' in sys.argv:
        out = HERE / 'pointwise_ranks.rerun.jsonl.gz'
        subprocess.run([sys.executable, '-B', 'pointwise_rank.py', '--parity', 'both', '--output', str(out)],
                       cwd=HERE, check=True)
        same = gzip.open(out, 'rt').read() == gzip.open(counts, 'rt').read()
        print('recomputed counts identical to the stored ones:', same)
        out.unlink()
        if not same:
            sys.exit('FAIL')
    rank = {}
    for line in gzip.open(counts, 'rt'):
        r = json.loads(line)
        rank[(r['sector'], r['parity'])] = r['evaluation_rank']
    tables = agree = total = 0
    per_n = Counter()
    bad = []
    for line in open(HERE.parent / 'term_counts.tsv'):
        f = line.rstrip('\n').split('\t')
        if f[0] == 'table' or f[2] == '-':
            continue
        sector, parity = f[0].rsplit('.', 1)
        tables += 1
        r = rank.get((sector, parity))
        if r == int(f[2]):
            agree += 1
            total += r
            per_n[sum(letter_counts(sector).values())] += r
        else:
            bad.append((f[0], f[2], r))
    print('off-shell tables:', tables, ' equal to the group-theory count:', agree)
    print('independent monomials per number of letters:', dict(sorted(per_n.items())), ' total:', total)
    if bad or tables != 382 or total != 450567:
        print('differences:', bad[:10])
        sys.exit('FAIL')
    print('PASS')


if __name__ == '__main__':
    main()
