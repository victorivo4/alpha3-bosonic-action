# Exact count of the independent monomials of the off-shell IIA action

For every sector (a choice of letters and a parity), this folder counts the independent monomials with group theory,
without evaluating any monomial. The count equals the number of basis monomials of every off-shell table in
`../c7/tables/`: 382 of 382 tables, 450,567 monomials in all.

    python3 -B verify.py            # stored counts against ../term_counts.tsv: PASS, 1 s
    python3 -B verify.py --rerun    # recomputes the counts first (about 20 s on one core), then compares

## The count

At a point, the derivatives of each letter form a representation of GL(10), fixed by the letter's symmetries and
Bianchi identities. With V the vector representation, S_λ V the irreducible representation with Young diagram λ, and
k the number of derivatives (in the order they appear, so the outer ones are free vector factors):

| letter | representation |
|---|---|
| R | S_(2,2) V |
| ∇^k R, k ≥ 1 | V^⊗(k−1) ⊗ S_(3,2) V |
| H, F₂ (form degree r) | Λ^r V |
| ∇^k H, ∇^k F₂, k ≥ 1 | V^⊗(k−1) ⊗ ker(V ⊗ Λ^r V → Λ^(r+1) V) |
| ∇^k F₄ | V^⊗k ⊗ Λ⁴ V |
| ∇φ | V |
| ∇^k φ, k ≥ 2 | V^⊗(k−2) ⊗ Sym² V |

A sector with m copies of a letter (with a given number of derivatives) takes the m-th symmetric power of its
representation, and the tensor product over the different letters. The number of independent parity-even monomials
is the number of O(10) invariants in this product; for parity-odd monomials (one ε₁₀), it is the number of invariants
that change sign under reflections. The identities special to ten dimensions are included automatically, because only
diagrams with at most ten rows occur. Different distributions of the derivatives among the letters are independent,
so a sector's count is the sum over these distributions.

## Files

| file | content |
|---|---|
| `pointwise_rank.py` | the count for every sector and parity; writes `pointwise_ranks.jsonl.gz` |
| `pointwise_ranks.jsonl.gz` | the stored counts: one line per sector and parity, with the count per distribution of derivatives |
| `atlas.py`, `gram_rank.py`, `schouten_rank.py`, `keyspace.py` | the list of sectors and the character computations it uses |
| `keyspaces.json`, `sectors.csv` | the sectors and their distributions of derivatives |
| `verify.py` | the comparison with `../term_counts.tsv` |

Computed on 21 Nov 2026; rerun on 15 Dec 2026 with identical output. Python 3 only.
