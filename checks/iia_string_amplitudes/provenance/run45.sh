#!/bin/bash
# The 4- and 5-point comparisons: cmp6.py of the kit for every multiset of {graviton, dilaton, B, C1, C3} of size N,
# for the given seeds, cheapest first (by the number of C3, then C1); completed (states, seed) are skipped; per-row time limit.
#   KIT=<kit78 folder> bash run45.sh N SEEDS OUT.jsonl [LIMIT_S]       e.g.  bash run45.sh 4 1,2 n4.jsonl 900
# The kit: folder code/iia78pz3_2026-12-03/kit78 of the authors' private working repository (code5/, R4full/, vendor/),
# with its C10 tables unpacked in $KIT/c10tables. Its string side is published in amplitudes/ of this repository.
N=$1; SEEDS=$2; OUT=$(realpath -m $3); LIMIT=${4:-900}
cd $KIT/code5
export PYTHONPATH=$KIT/code5 NUMIIB_BLAS=1 OMP_NUM_THREADS=1 RRPROJ=-0.25 NUMIIB_NOSCIPY=1 C10TAB=$KIT/c10tables R4FULL=$KIT/R4full NUMIIB_MAXEL=2000000000
CFG=$(mktemp)
python3 - "$N" > $CFG <<'PY'
import itertools, sys
n = int(sys.argv[1])
sp = ['graviton', 'dilaton', 'B', 'C1', 'C3']
cf = list(itertools.combinations_with_replacement(sp, n))
cf.sort(key=lambda c: (c.count('C3'), c.count('C1')))
for c in cf:
    print(','.join(c))
PY
for s in ${SEEDS//,/ }; do
  while read k; do
    grep -q "\"kinds\": \[\"${k//,/\", \"}\"\], \"seed\": $s," $OUT 2>/dev/null && continue
    t0=$(date +%s); timeout $LIMIT python3 cmp6.py $k $s 10 $OUT > /dev/null 2>&1; rc=$?
    echo "$k $s rc=$rc $(( $(date +%s)-t0 ))s" >> $OUT.log
  done < $CFG
done
rm -f $CFG
