#!/usr/bin/env python3
"""not_verified.tsv from the consolidate.py log and the 5-point configurations not reached.
    make_not_verified.py CONSOLIDATE.log N5.jsonl OUT.tsv"""
import ast
import itertools
import json
import re
import sys

log, n5, out = sys.argv[1:4]
rows = []
for line in open(log):
    m = re.match(r"RECON FAILED (\[.*\]) (\d+) (\S+) primes_used (\d+)", line)
    if m:
        st = ast.literal_eval(m.group(1))
        rows.append((len(st), ','.join(st), m.group(2), 'action not reconstructible from the stored residues',
                     '%s primes complete; the rational has a larger height' % m.group(4), m.group(3)))
        continue
    m = re.match(r"INCOMPLETE parts \((\(.*\)), (\d+), (\d+)\): primes (\d+)/(\d+), string (\w+)", line)
    if m:
        st = ast.literal_eval(m.group(1))
        rows.append((len(st), ','.join(st), m.group(2), 'records incomplete',
                     'action residues at %s of %s primes; string %s' % (m.group(4), m.group(5), 'present' if m.group(6) == 'True' else 'missing'), ''))
        continue
    if line.startswith(('INCOMPLETE', 'CONFLICT', 'STRING DUPLICATE')):
        raise SystemExit('unhandled log line: ' + line)
done = {(tuple(sorted(json.loads(l)['kinds'])), int(json.loads(l)['seed'])) for l in open(n5)}
for c in itertools.combinations_with_replacement(['graviton', 'dilaton', 'B', 'C1', 'C3'], 5):
    if (tuple(sorted(c)), 1) not in done:
        rows.append((5, ','.join(c), '1', 'not computed', 'run time on the machine used (3-10 min, 2-3 GB per combination with RR legs)', ''))
with open(out, 'w') as f:
    f.write('# comparisons that cannot be checked from the stored records, and 5-point combinations not computed\n')
    f.write('n\tstates\tseed\tstatus\tdetail\tsource\n')
    for r in sorted(rows, key=lambda r: (r[0], r[3], r[1], int(r[2]))):
        f.write('\t'.join(map(str, r)) + '\n')
print(len(rows))
