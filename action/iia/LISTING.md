# Readable listing: the R^4 tables

Every table can be printed this way with `python3 list_terms.py <c7|c10> <sector>.<parity>`. Labels are letters,
repeated labels are contracted with the (Euclidean, orthonormal) frame metric of h; `R` is the Riemann tensor of h.
The sector `Rx4.even` is the pure four-Riemann part of J8.

## C10 (minimal on-shell basis)

The complete on-shell basis of this table (7 terms) with every coefficient; 4 of them are 0.

```
# c10 Rx4 even: 7 basis terms, 3 with nonzero coefficient
             0  R_{abcd} R_{abcd} R_{efgh} R_{egfh}
             0  R_{abcd} R_{abce} R_{dfgh} R_{egfh}
           -24  R_{abcd} R_{abef} R_{cegh} R_{dgfh}
            24  R_{abcd} R_{abef} R_{cgeh} R_{dgfh}
             0  R_{abcd} R_{acef} R_{bgdh} R_{egfh}
             0  R_{abcd} R_{aecf} R_{bgdh} R_{egfh}
            48  R_{abcd} R_{aecf} R_{bgeh} R_{dhfg}
```

## C7 (off shell)

The complete basis of this table (26 independent four-Riemann scalars) with every coefficient; 5 of them are 0.

```
# c7 Rx4 even: 26 basis terms, 21 with nonzero coefficient
             0  R_{abcd} R_{abcd} R_{efgh} R_{efgh}
             0  R_{abcd} R_{abce} R_{dfgh} R_{efgh}
             0  R_{abcd} R_{abef} R_{cdgh} R_{efgh}
           -12  R_{abcd} R_{abef} R_{cegh} R_{dfgh}
             0  R_{abcd} R_{abef} R_{cgeh} R_{dgfh}
             0  R_{abcd} R_{aecf} R_{bgdh} R_{egfh}
            48  R_{abcd} R_{aecf} R_{bgeh} R_{dgfh}
      1987/162  R_{abab} R_{cdcd} R_{efef} R_{ghgh}
      -772/405  R_{abab} R_{cdcd} R_{efeg} R_{fhgh}
       784/135  R_{abab} R_{cdcd} R_{efgh} R_{efgh}
     12416/225  R_{abab} R_{cdce} R_{dfeg} R_{fhgh}
   -93904/4725  R_{abab} R_{cdce} R_{dffg} R_{ehgh}
   -31526/1575  R_{abab} R_{cdce} R_{dfgh} R_{efgh}
     -1853/675  R_{abab} R_{cdef} R_{cdgh} R_{efgh}
   -74864/4725  R_{abab} R_{cdef} R_{cgeh} R_{dgfh}
      2326/405  R_{abac} R_{bdcd} R_{efeg} R_{fhgh}
       568/135  R_{abac} R_{bdcd} R_{efgh} R_{efgh}
          80/9  R_{abac} R_{bdce} R_{dfeg} R_{fhgh}
         272/9  R_{abac} R_{bdce} R_{dffg} R_{ehgh}
           -40  R_{abac} R_{bdce} R_{dfgh} R_{efgh}
        -136/9  R_{abac} R_{bdde} R_{cffg} R_{ehgh}
         172/9  R_{abac} R_{bdde} R_{cfgh} R_{efgh}
        -244/9  R_{abac} R_{bdef} R_{cdeg} R_{fhgh}
            38  R_{abac} R_{bdef} R_{cdgh} R_{efgh}
         232/9  R_{abac} R_{bdef} R_{cedg} R_{fhgh}
           -32  R_{abac} R_{bdef} R_{cgeh} R_{dgfh}
```
