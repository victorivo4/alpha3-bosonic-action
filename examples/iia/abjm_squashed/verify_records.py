"""Check the saved rational values, residue products, and integer bounds."""
import json
from fractions import Fraction
from math import prod
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def prime_under_2_32(p):
    if p < 2 or p >= 2**32:
        return False
    for base in (2, 3, 5, 7, 11):
        if p == base:
            return True
        if p % base == 0:
            return False
    odd = p-1
    shifts = 0
    while odd % 2 == 0:
        odd //= 2
        shifts += 1
    for base in (2, 3, 5, 7, 11):
        residue = pow(base,odd,p)
        if residue in (1,p-1):
            continue
        for _ in range(shifts-1):
            residue = residue*residue % p
            if residue == p-1:
                break
        else:
            return False
    return True

def verify(data, value):
    p_values = [row[0] for row in data["residues"]]
    assert len(set(p_values)) == len(p_values)
    assert all(prime_under_2_32(p) for p in p_values)
    assert prod(p_values) == int(data["modulus"]) > int(data["int_bound"])
    denominator = int(data["den"])
    assert denominator % value.denominator == 0
    for prime, real, imaginary in data["residues"]:
        assert denominator % prime != 0
        assert imaginary == 0
        assert value.numerator * pow(value.denominator,-1,prime) % prime == real

for name,total in [('certified-mps',64),('certified-ball',30),('octic',6)]:
    names = sorted((ROOT/name).glob('*.json'))
    assert len(names) == total, (name,len(names))
    for filename in names:
        with filename.open() as source:
            data = json.load(source)
        if name == 'octic':
            verify(data,Fraction(0))
            continue
        value = Fraction(data['density'])
        point_dir = 'exact-points' if name == 'certified-mps' else 'ball-points'
        point = json.loads((ROOT/point_dir/filename.name).read_text())
        assert value == Fraction(point['density']) and data['point'] == point['point']
        verify(data.get('certificate',data),value)
    print(f'{name}  {total} certified values')

with (ROOT/'certified-baseline'/'mps.json').open() as source:
    verify(json.load(source),Fraction(-442368))
print('certified-baseline  -442368')
