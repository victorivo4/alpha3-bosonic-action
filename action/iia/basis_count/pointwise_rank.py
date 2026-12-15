"""Exact image of polynomial evaluation on INTERFACES v0.1 bianchi-mode jets.

All statements refer to generic kinematic tensors. This representation-ring
calculation needs no amplitude, EOM, IBP, dF4 equation or Wick rotation.
"""
import argparse
from collections import Counter,defaultdict
from fractions import Fraction
from functools import lru_cache
import gzip
import json
from math import factorial,lcm
from pathlib import Path

from atlas import FIELDS,inventory
from gram_rank import keyspace,lost_character
from schouten_rank import single_epsilon_character


def vector_slots(k):
    return {(1,)*k:1}


@lru_cache(None)
def complete(n):
    order=factorial(n)
    return {tuple(sorted(s)):order//keyspace.z(s) for s in keyspace.partitions(n)},order


def term_product(x,y):
    a,n=x
    b,m=y
    return keyspace.pmul(a,b),n*m


def term_difference(x,y):
    a,n=x
    b,m=y
    common=lcm(n,m)
    poly=Counter({t:c*(common//n) for t,c in a.items()})
    poly.subtract({t:c*(common//m) for t,c in b.items()})
    return {t:c for t,c in poly.items() if c},common


def two_row_schur(a,b):
    # Jacobi-Trudi: s_(a,b) = h_a h_b - h_(a+1) h_(b-1).
    return term_difference(term_product(complete(a),complete(b)),
                           term_product(complete(a+1),complete(b-1)))


@lru_cache(None)
def atom(field,k):
    if field=='R':
        # Linear algebraic curvature S_(2,2) or first Bianchi jet S_(3,2).
        irreducible=two_row_schur(3 if k else 2,2)
        return term_product((vector_slots(max(k-1,0)),1),irreducible)
    if field=='P':
        if k<1:
            raise ValueError('P requires a derivative')
        if k==1:
            return vector_slots(1),1
        return term_product((vector_slots(k-2),1),complete(2))
    form=keyspace.letter_group(field,k)
    if field=='F4' or not k:
        return form
    r=keyspace.RANK[field]
    # At the inner derivative the exterior map V x Λ^r V -> Λ^(r+1) V
    # is onto. Outer derivatives are ordered and unconstrained.
    image=term_product((vector_slots(k-1),1),(keyspace.signed_sym(r+1),factorial(r+1)))
    return term_difference(form,image)


@lru_cache(None)
def tensor_character(cycles,eps,dimension):
    slots=sum(cycles)
    if eps:
        return single_epsilon_character(cycles,dimension)
    if slots%2:
        return 0
    return (keyspace.fixed_matchings(cycles)
            -(lost_character(slots//2,cycles,dimension) if slots>2*dimension else 0))


@lru_cache(None)
def image_dimension(shape,eps,dimension=10):
    poly,den={():1},1
    for (field,k),m in Counter(shape).items():
        single,base=atom(field,k)
        symmetric,power=keyspace.wreath(single,base,m)
        poly=keyspace.pmul(poly,symmetric)
        den*=power
    value=Fraction(sum(c*tensor_character(t,eps,dimension) for t,c in poly.items()),den)
    if value.denominator!=1 or value<0:
        raise ArithmeticError(f'invalid invariant multiplicity for {shape}: {value}')
    return int(value)


def splitname(shape):
    return '_'.join(f'{field}.{d}'+(f'x{n}' if n>1 else '')
                    for (field,d),n in Counter(shape).items())


def sector_count(sector,eps):
    counts=keyspace.parse(sector)
    d=8-sum(keyspace.WEIGHT[k]*v for k,v in counts.items())+counts['P']
    splits={}
    for jets in keyspace.derivative_splits(counts,d):
        shape=tuple(sorted(jets.elements(),key=lambda x:(FIELDS.index(x[0]),x[1])))
        splits[splitname(shape)]=image_dimension(shape,eps)
    return splits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parity',choices=['j8','both'],default='j8')
    parser.add_argument('--output',type=Path,required=True)
    opts=parser.parse_args()
    records=[]
    for s in inventory('census',opts.parity):
        splits=sector_count(s['sector'],s['eps']) if s['pairable'] else {}
        records.append(dict(sector=s['sector'],parity='odd' if s['eps'] else 'even',
                            weight=8,evaluation_rank=sum(splits.values()),split_ranks=splits))
    records.sort(key=lambda x:(x['sector'],x['parity']))
    content=''.join(json.dumps(x,separators=(',',':'))+'\n' for x in records).encode()
    with opts.output.open('wb') as out:
        with gzip.GzipFile(filename='',fileobj=out,mode='wb',mtime=0) as packed:
            packed.write(content)


if __name__=='__main__':
    main()
