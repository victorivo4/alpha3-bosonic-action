// Runs a contraction program (C7/J/program.py) on sparse tensors: modulo a prime below 2^31, in real doubles
// (-DREAL) or in complex doubles (-DCOMPLEX).
//
// A tensor has r ordinary indices and groups of antisymmetric indices.  An entry is (key, value): ordinary
// index j in bits 4j..4j+3 of the key, and above them, for group g, ten bits: the set of values its indices
// take.  The entry stands for the component whose indices of each group take these values in ascending
// order; any other order is the same number times the sign of the permutation, and a repeated value gives
// zero.  Form slots, the two antisymmetric pairs of a curvature letter and what is left of the epsilon are
// such groups.
//
// Node 0 is the epsilon (one group of ten), nodes 1..L are the leaves given by the caller, the following
// nodes are products of two earlier nodes.  A product is described by (program.py writes this, with the
// labels of every group arranged to fit):
//   noo, then noo pairs (a, b): ordinary index a of A joined with ordinary index b of B;
//   for every group i of A: c, then c ordinary indices of B that take the first c indices of the group;
//   for every group j of B: c, then c ordinary indices of A;
//   ngg, then ngg triples (i, j, c): the next c indices of group i of A joined with the next c of group j
//   of B: c! times the sum over the sets of c common values.
// What is left of a group stays a group (two or more indices) or becomes an ordinary index (one).  Output:
// groups of A, then of B; ordinary: kept of A, single ones of A's groups, kept of B, single ones of B's.
//
// How a product is computed.  Every condition of the join is an equality of a small number: a joined
// ordinary index is a digit, and each "c indices of a group" is a set of c values (a field).  One side is
// *listed*: for every entry and every way of choosing the sets of its groups there is a record (key of all
// digits and sets, what is left of the entry for the output, value with its sign), sorted by key.  The other
// side is *read* entry by entry: the digits and the sets that the entry fixes by itself are looked up in the
// list (a hash of that part of the key), and under them the list's distinct choices of the remaining sets
// are either tried one by one against the entry's groups, or, when there are many, the entry's own choices
// are looked up (a hash of the full key).  Every pair found is one term of the sum; the sums are kept in rows
// (one per output word of the read side, one column per output word of the list: an indexed add per term).  Lists of a tensor that many products read in the
// same way are kept with it.
//
// REAL: a component with n indices equal to 0 (time) is stored as the real number x with value x (-i)^n
// (C7/J/core.py, the Wick rule); a contracted pair of time indices then gives a factor -1, which the list
// carries.  The epsilon is stored as 1, so an odd term comes out divided by i.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(COMPLEX)
#include <complex.h>
typedef double complex V;
#define FLOATING 1
#elif defined(REAL)
typedef double V;
#define FLOATING 1
#else
typedef int64_t V;
#endif
#define MAXG 6            // groups of a node
#define MAXP 6            // fields of one group in one product
#define MAXF 8            // fields of one product
#define MAXO 16           // ordinary indices of a node
#define WINDOW 4096       // products that are scheduled together
#define GOLD 0x9E3779B97F4A7C15ULL

static int64_t P;
static double Pinv;
static inline V vmul(V a, V b) {
#ifdef FLOATING
  return a * b;
#else
  uint64_t x = (uint64_t)a * (uint64_t)b;                        // below 2^62; the quotient from a double is off by one at most
  uint64_t q = (uint64_t)((double)x * Pinv);
  int64_t r = (int64_t)(x - q * (uint64_t)P);
  return r < 0 ? r + P : (r >= P ? r - P : r);
#endif
}
static inline V vneg(V a) {
#ifdef FLOATING
  return -a;
#else
  return a ? P - a : 0;
#endif
}
#ifdef FLOATING
#define TOL 1e-12
#ifdef COMPLEX
static inline double vsize(V a) { return fabs(creal(a)) + fabs(cimag(a)); }
#else
static inline double vsize(V a) { return fabs(a); }
#endif
#endif

// ---- the c-subsets of a set of s values, as sets of places 0..s-1, with the sign of moving them in front ----
static uint16_t SUBS[2048]; static uint8_t SUBP[2048]; static int SUB0[11][11], SUBN[11][11];
static void subsets_init(void) {
  int at = 0;
  for (int s = 0; s <= 10; s++) for (int c = 0; c <= s; c++) {
    SUB0[s][c] = at;
    for (unsigned S = 0; S < (1u << s); S++) if (__builtin_popcount(S) == c) {
      unsigned rest = ((1u << s) - 1) ^ S; int par = 0;
      for (unsigned x = S; x; x &= x - 1) par ^= __builtin_popcount(rest & ((x & -x) - 1));
      SUBS[at] = (uint16_t)S; SUBP[at] = par & 1; at++;
    }
    SUBN[s][c] = at - SUB0[s][c];
  }
}
// the sign of taking the set X out of the set rem (X inside rem) and putting it in front, in ascending order
static inline int cross_par(unsigned rem, unsigned X) {
  unsigned rest = rem ^ X; int p = 0;
  for (unsigned x = X; x; x &= x - 1) p ^= __builtin_popcount(rest & ((x & -x) - 1));
  return p & 1;
}
static inline int64_t choose(int n, int k) { int64_t c = 1; for (int j = 0; j < k; j++) c = c * (n - j) / (j + 1); return c; }

// ---- a product, as the two sides see it ---------------------------------------------------------------
// The key of a join: bits [0, gbits) the sets that the read side cannot fix by itself; then the digits, four
// bits each; then the other sets, ten bits each.
typedef struct {                                       // everything a list depends on
  uint8_t nd, dig[MAXO];                               // joined digits: bit offsets in the entry, in key order
  uint8_t nset, set_c[MAXG], set_pos[MAXG][10], set_bit[MAXG];      // its digits that a group of the other side takes: the set goes to the key
  uint8_t ng, gbit[MAXG], gnf[MAXG], gc[MAXG][MAXP], gfbit[MAXG][MAXP];   // its groups: bit offset in the entry, fields in order (size, key bit offset)
  int8_t out_g[MAXG], out_s[MAXG];                     // what is left of a group in the list's output word: bit offset as a group, or as a digit (-1: no)
  uint8_t nk, keep[MAXO];                              // kept digits: bit offsets in the entry; digit j of the output word
  uint8_t gbits, keybits;
} LSpec;
typedef struct {
  LSpec L; int32_t sig; int64_t Lchoices;
  uint64_t LmaskO; uint8_t LbitsO, LshO, LshG;         // the list's output word -> the product's key
  uint8_t Rdig[MAXO];                                  // the read side: its joined digits in the same order
  uint8_t Rnset, Rset_c[MAXG], Rset_pos[MAXG][10], Rset_bit[MAXG];  // its digits that a group of the listed side takes (bit offset above gbits)
  uint8_t Rnfull, Rfull_gbit[MAXG], Rfull_bit[MAXG];   // groups used up by one field: the set goes to the key
  uint8_t Rnfree, Rfree_gbit[MAXG], Rfree_out[MAXG];   // groups that are not joined
  uint8_t Rnchg, Rch_gbit[MAXG]; int8_t Rch_out_g[MAXG], Rch_out_s[MAXG];   // groups with a choice
  uint8_t Rnch, Rch_grp[MAXF], Rch_c[MAXF], Rch_bit[MAXF];          // their fields in order: group, size, bit offset in the key
  uint8_t Rnk, Rkeep[MAXO], Rkeep_dst[MAXO];
  int64_t Rchoices;
} Role;
typedef struct { Role role[2]; int scalar; int64_t fact; } Plan;       // role[0]: A is listed; role[1]: B is listed

typedef struct { int type, c, ia, jb, pos[10]; } Fld;   // 0: group ia of A takes c digits of B at pos; 1: group jb of B takes digits of A; 2: group with group
typedef struct {
  int ng[2], r[2], gs[2][MAXG];
  int noo, oo[2][MAXO];
  int nf; Fld f[MAXF];
  int left[2][MAXG], nfg[2][MAXG];
  int nk[2], keep[2][MAXO], no[2], ngo[2];
  int os[2][MAXG], og[2][MAXG];                        // what is left of a group: its place among its side's single digits / groups (-1: none)
} Join;

static int join_parse(Join *q, const int8_t *sa, const int8_t *sb, const int8_t *so, const int16_t *d) {
  memset(q, 0, sizeof *q);
  const int8_t *sh[2] = {sa, sb};
  for (int s = 0; s < 2; s++) {
    q->ng[s] = sh[s][0]; q->r[s] = sh[s][MAXG + 1];
    if (q->ng[s] > MAXG || q->r[s] > MAXO) return 5;
    for (int g = 0; g < q->ng[s]; g++) q->left[s][g] = q->gs[s][g] = sh[s][1 + g];
  }
  int used[2][MAXO] = {{0}};
  q->noo = *d++;
  if (q->noo > MAXO) return 5;
  for (int j = 0; j < q->noo; j++) { q->oo[0][j] = *d++; q->oo[1][j] = *d++; used[0][q->oo[0][j]] = 1; used[1][q->oo[1][j]] = 1; }
  for (int s = 0; s < 2; s++) for (int g = 0; g < q->ng[s]; g++) {
    int c = *d++;
    if (!c) continue;
    if (q->nf == MAXF || c > 10) return 5;
    Fld *f = &q->f[q->nf++];
    f->type = s; f->c = c; f->ia = s == 0 ? g : -1; f->jb = s == 1 ? g : -1;
    for (int t = 0; t < c; t++) { f->pos[t] = *d++; used[1 - s][f->pos[t]] = 1; }
    q->left[s][g] -= c; q->nfg[s][g]++;
  }
  int ngg = *d++;
  for (int k = 0; k < ngg; k++) {
    if (q->nf == MAXF) return 5;
    Fld *f = &q->f[q->nf++];
    f->type = 2; f->ia = *d++; f->jb = *d++; f->c = *d++;
    q->left[0][f->ia] -= f->c; q->left[1][f->jb] -= f->c; q->nfg[0][f->ia]++; q->nfg[1][f->jb]++;
  }
  int og = 0, oo = 0, sizes[2 * MAXG];
  for (int s = 0; s < 2; s++) {
    for (int a = 0; a < q->r[s]; a++) if (!used[s][a]) q->keep[s][q->nk[s]++] = a;
    int singles = 0;
    for (int g = 0; g < q->ng[s]; g++) {
      if (q->left[s][g] < 0 || q->nfg[s][g] > MAXP) return 3;
      q->os[s][g] = q->og[s][g] = -1;
      if (q->left[s][g] >= 2) { q->og[s][g] = q->ngo[s]++; sizes[og++] = q->left[s][g]; }
      else if (q->left[s][g] == 1) q->os[s][g] = singles++;
    }
    q->no[s] = q->nk[s] + singles; oo += q->no[s];
  }
  if (og != so[0] || oo != so[MAXG + 1] || og > MAXG || oo > MAXO || 4 * oo + 10 * og > 64) return 4;
  for (int g = 0; g < og; g++) if (sizes[g] != so[1 + g]) return 4;
  return 0;
}

static int make_role(Role *ro, const Join *q, int Ls) {
  memset(ro, 0, sizeof *ro);
  const int Rs = 1 - Ls;
  int det[MAXF], bit[MAXF], order[MAXF], n = 0;
  for (int f = 0; f < q->nf; f++) {
    const Fld *F = &q->f[f];
    if (F->type == Ls) det[f] = 1;                                 // a group of the listed side takes digits of the read side
    else { int g = Rs == 0 ? F->ia : F->jb; det[f] = (q->nfg[Rs][g] == 1 && F->c == q->gs[Rs][g]); }
  }
  for (int f = 0; f < q->nf; f++) if (q->f[f].type == Rs) order[n++] = f;        // the listed side gives digits
  for (int g = 0; g < q->ng[Ls]; g++) for (int f = 0; f < q->nf; f++) {
    const Fld *F = &q->f[f];
    if (F->type != Rs && (Ls == 0 ? F->ia : F->jb) == g) order[n++] = f;
  }
  if (n != q->nf) return 3;
  int at = 0;
  for (int k = 0; k < n; k++) if (!det[order[k]]) { bit[order[k]] = at; at += 10; }
  LSpec *L = &ro->L;
  L->gbits = (uint8_t)at;
  at += 4 * q->noo;
  for (int k = 0; k < n; k++) if (det[order[k]]) { bit[order[k]] = at; at += 10; }
  if (at > 62) return 6;
  L->keybits = (uint8_t)at;
  int ord[MAXO];                                                   // the joined pairs by the place of the listed side's index
  for (int j = 0; j < q->noo; j++) ord[j] = j;
  for (int a = 1; a < q->noo; a++) for (int b = a; b > 0 && q->oo[Ls][ord[b]] < q->oo[Ls][ord[b - 1]]; b--) { int t = ord[b]; ord[b] = ord[b - 1]; ord[b - 1] = t; }
  L->nd = (uint8_t)q->noo;
  for (int j = 0; j < q->noo; j++) { L->dig[j] = (uint8_t)(4 * q->oo[Ls][ord[j]]); ro->Rdig[j] = (uint8_t)(4 * q->oo[Rs][ord[j]]); }
  for (int k = 0; k < n; k++) {
    int f = order[k]; const Fld *F = &q->f[f];
    if (F->type == Rs) {                                           // the listed side gives the digits
      int s = L->nset++;
      L->set_c[s] = (uint8_t)F->c; L->set_bit[s] = (uint8_t)bit[f];
      for (int t = 0; t < F->c; t++) L->set_pos[s][t] = (uint8_t)(4 * F->pos[t]);
    } else if (F->type == Ls) {                                    // the read side gives the digits
      int s = ro->Rnset++;
      ro->Rset_c[s] = (uint8_t)F->c; ro->Rset_bit[s] = (uint8_t)(bit[f] - L->gbits);
      for (int t = 0; t < F->c; t++) ro->Rset_pos[s][t] = (uint8_t)(4 * F->pos[t]);
    }
  }
  // the listed side's groups and output word: kept digits, single digits, groups
  L->ng = (uint8_t)q->ng[Ls]; L->nk = (uint8_t)q->nk[Ls];
  for (int j = 0; j < q->nk[Ls]; j++) L->keep[j] = (uint8_t)(4 * q->keep[Ls][j]);
  ro->Lchoices = 1;
  for (int g = 0; g < q->ng[Ls]; g++) {
    L->gbit[g] = (uint8_t)(4 * q->r[Ls] + 10 * g);
    L->out_g[g] = q->og[Ls][g] < 0 ? -1 : (int8_t)(4 * q->no[Ls] + 10 * q->og[Ls][g]);
    L->out_s[g] = q->os[Ls][g] < 0 ? -1 : (int8_t)(4 * (q->nk[Ls] + q->os[Ls][g]));
    int left = q->gs[Ls][g];
    for (int f = 0; f < q->nf; f++) {
      const Fld *F = &q->f[f];
      if (F->type == Rs || (Ls == 0 ? F->ia : F->jb) != g) continue;
      L->gc[g][L->gnf[g]] = (uint8_t)F->c; L->gfbit[g][L->gnf[g]++] = (uint8_t)bit[f];
      ro->Lchoices *= choose(left, F->c); left -= F->c;
    }
  }
  int oo = q->no[0] + q->no[1];
  ro->LbitsO = (uint8_t)(4 * q->no[Ls]); ro->LmaskO = ((uint64_t)1 << ro->LbitsO) - 1;
  ro->LshO = (uint8_t)(Ls == 0 ? 0 : 4 * q->no[0]); ro->LshG = (uint8_t)(4 * oo + (Ls == 0 ? 0 : 10 * q->ngo[0]));
  // the read side
  int baseO = Rs == 0 ? 0 : 4 * q->no[0], baseG = 4 * oo + (Rs == 0 ? 0 : 10 * q->ngo[0]);
  ro->Rnk = (uint8_t)q->nk[Rs];
  for (int j = 0; j < q->nk[Rs]; j++) { ro->Rkeep[j] = (uint8_t)(4 * q->keep[Rs][j]); ro->Rkeep_dst[j] = (uint8_t)(baseO + 4 * j); }
  ro->Rchoices = 1;
  for (int g = 0; g < q->ng[Rs]; g++) {
    int gb = 4 * q->r[Rs] + 10 * g, nf = q->nfg[Rs][g];
    if (nf == 0) { int x = ro->Rnfree++; ro->Rfree_gbit[x] = (uint8_t)gb; ro->Rfree_out[x] = (uint8_t)(baseG + 10 * q->og[Rs][g]); continue; }
    int first = -1;
    for (int f = 0; f < q->nf && first < 0; f++) if (q->f[f].type != Ls && (Rs == 0 ? q->f[f].ia : q->f[f].jb) == g) first = f;
    if (nf == 1 && det[first]) { int x = ro->Rnfull++; ro->Rfull_gbit[x] = (uint8_t)gb; ro->Rfull_bit[x] = (uint8_t)(bit[first] - L->gbits); continue; }
    int x = ro->Rnchg++, left = q->gs[Rs][g];
    ro->Rch_gbit[x] = (uint8_t)gb;
    ro->Rch_out_g[x] = q->og[Rs][g] < 0 ? -1 : (int8_t)(baseG + 10 * q->og[Rs][g]);
    ro->Rch_out_s[x] = q->os[Rs][g] < 0 ? -1 : (int8_t)(baseO + 4 * (q->nk[Rs] + q->os[Rs][g]));
    for (int f = 0; f < q->nf; f++) {
      const Fld *F = &q->f[f];
      if (F->type == Ls || (Rs == 0 ? F->ia : F->jb) != g) continue;
      if (det[f]) return 3;
      int k = ro->Rnch++;
      ro->Rch_grp[k] = (uint8_t)x; ro->Rch_c[k] = (uint8_t)F->c; ro->Rch_bit[k] = (uint8_t)bit[f];
      ro->Rchoices *= choose(left, F->c); left -= F->c;
    }
  }
  return 0;
}

// ---- tensors and lists ----------------------------------------------------------------------------------
typedef struct { uint64_t k, o; V v; } Rec;
typedef struct List {
  int32_t sig; struct List *next;
  int64_t nrec, ngrp, nbkt, bytes;
  uint64_t *gkey; int64_t *gstart;                     // the distinct keys, and the first record of each (one more at the end)
  uint64_t *bkey; int64_t *bstart;                     // the distinct upper parts of the key, and the first key of each
  uint32_t *hslot; uint64_t hmask; int hshift;         // upper part -> its number + 1
  uint32_t *fslot; uint64_t fmask; int fshift;         // full key -> its number + 1
  uint64_t *okey; V *val;
  int32_t *col; uint64_t *colkey; int64_t ncol;        // the distinct output words of the records: record z has colkey[col[z]]
} List;
typedef struct { int64_t n; uint64_t *key; V *val; void *block; List *lists; atomic_flag lock; } T;

struct HSlot { uint64_t key; int32_t idx; uint32_t gen; };
typedef struct HMap { struct HSlot *s; uint64_t cap, alloc, mask; int shift; uint32_t gen; int64_t n; int err; } HMap;
static int hmap_begin(HMap *h, int64_t want) {
  uint64_t cap = 64;
  while (cap < 2 * (uint64_t)want) cap <<= 1;
  if (cap > h->alloc) {
    free(h->s); h->s = calloc(cap, sizeof(struct HSlot));
    if (!h->s) { h->alloc = 0; return 1; }
    h->alloc = cap; h->gen = 0;
  }
  if (++h->gen == 0) { for (uint64_t j = 0; j < h->alloc; j++) h->s[j].gen = 0; h->gen = 1; }
  h->cap = cap; h->mask = cap - 1; h->shift = 64 - __builtin_ctzll(cap); h->n = 0; h->err = 0;
  return 0;
}
static void hmap_grow(HMap *h) {                                     // twice the slots, the same numbers
  int64_t n = h->n, k = 0;
  struct HSlot *keep = malloc((n + 1) * sizeof(struct HSlot));
  if (!keep) { h->err = 1; return; }
  for (uint64_t j = 0; j < h->cap; j++) if (h->s[j].gen == h->gen) keep[k++] = h->s[j];
  if (hmap_begin(h, (int64_t)h->cap)) { free(keep); h->err = 1; return; }
  for (int64_t i = 0; i < k; i++) {
    uint64_t j = (keep[i].key * GOLD) >> h->shift;
    while (h->s[j].gen == h->gen) j = (j + 1) & h->mask;
    h->s[j] = keep[i]; h->s[j].gen = h->gen;
  }
  h->n = n;
  free(keep);
}
static inline int32_t hmap_get(HMap *h, uint64_t key) {          // the index of the key, a new one if it is not there
  uint64_t j = (key * GOLD) >> h->shift;
  for (;;) {
    struct HSlot *e = &h->s[j];
    if (e->gen != h->gen) {
      e->gen = h->gen; e->key = key; int32_t idx = e->idx = (int32_t)h->n++;
      if (2 * (uint64_t)h->n > h->cap) hmap_grow(h);
      return idx;
    }
    if (e->key == key) return e->idx;
    j = (j + 1) & h->mask;
  }
}
static int hmap_keys(HMap *h, uint64_t **keys, int64_t *cap) {
  if (h->n > *cap) { free(*keys); *cap = h->n + h->n / 2; *keys = malloc(*cap * 8); if (!*keys) { *cap = 0; return 1; } }
  for (uint64_t j = 0; j < h->cap; j++) if (h->s[j].gen == h->gen) (*keys)[h->s[j].idx] = h->s[j].key;
  return 0;
}
typedef struct { uint64_t key; V val;
#ifdef FLOATING
  double size;
#endif
  uint32_t gen; } Slot;
typedef struct {                                       // one thread's working memory and counters
  Slot *slot, *tmp; uint64_t cap_alloc, cap, mask, tmp_cap; int shift; uint32_t gen;
  uint32_t *used; uint64_t nused, used_cap;
  V acc; double acc_size;
  Rec *ra, *rb; int64_t rcap, nr;
  void *lblock; int64_t lcap;
  int64_t matches, entries, largest, reads, tests, probes, listed, nlists;
  HMap rows;                                           // the row accumulator (see emit_group)
  int arena_on, flushed; int64_t acols, nrows, rows_max, arena_cap; char *arena; size_t rowbytes;
  const Role *aro;
  int err;
} Ctx;

// ---- the sum of the products with one output key --------------------------------------------------------
static void acc_stamp(Ctx *c) { if (++c->gen == 0) { for (uint64_t j = 0; j < c->cap_alloc; j++) c->slot[j].gen = 0; c->gen = 1; } }
static void acc_size_to(Ctx *c, uint64_t cap) {
  if (cap > c->cap_alloc) {
    free(c->slot); c->slot = calloc(cap, sizeof(Slot)); c->cap_alloc = c->slot ? cap : 0; c->gen = 0;
    if (!c->slot) { c->err = 1; return; }
  }
  if (cap / 2 + 2 > c->used_cap) {
    uint32_t *u = realloc(c->used, (cap / 2 + 2) * sizeof(uint32_t));
    if (!u) { c->err = 1; return; }
    c->used = u; c->used_cap = cap / 2 + 2;
  }
  acc_stamp(c);
  c->cap = cap; c->mask = cap - 1; c->shift = 64 - __builtin_ctzll(cap); c->nused = 0;
}
static void acc_begin(Ctx *c, uint64_t want) {
  uint64_t cap = 64;
  while (cap < want) cap <<= 1;
  c->acc = 0; c->acc_size = 0;
  acc_size_to(c, cap);
}
static void acc_grow(Ctx *c) {
  uint64_t n = c->nused;
  if (c->cap >= ((uint64_t)1 << 32)) { c->err = 8; c->nused = 0; return; }
  if (n > c->tmp_cap) { free(c->tmp); c->tmp_cap = n + n / 2; c->tmp = malloc(c->tmp_cap * sizeof(Slot)); if (!c->tmp) { c->tmp_cap = 0; c->err = 1; c->nused = 0; return; } }
  for (uint64_t j = 0; j < n; j++) c->tmp[j] = c->slot[c->used[j]];
  acc_size_to(c, c->cap * 4);
  if (c->err) return;
  for (uint64_t j = 0; j < n; j++) {
    uint64_t h = (c->tmp[j].key * GOLD) >> c->shift;
    while (c->slot[h].gen == c->gen) h = (h + 1) & c->mask;
    c->slot[h] = c->tmp[j]; c->slot[h].gen = c->gen; c->used[c->nused++] = (uint32_t)h;
  }
}
static inline void acc_add(Ctx *c, uint64_t key, V v) {
  uint64_t h = (key * GOLD) >> c->shift;
  for (;;) {
    Slot *e = &c->slot[h];
    if (e->gen != c->gen) {
      e->gen = c->gen; e->key = key; e->val = v;
#ifdef FLOATING
      e->size = vsize(v);
#endif
      c->used[c->nused++] = (uint32_t)h;
      if (2 * c->nused > c->cap) acc_grow(c);
      return;
    }
    if (e->key == key) {
#ifdef FLOATING
      e->val += v; e->size += vsize(v);
#else
      int64_t s = e->val + v; e->val = s >= P ? s - P : s;
#endif
      return;
    }
    h = (h + 1) & c->mask;
  }
}


// ---- the row accumulator ----------------------------------------------------------------------------------
// The key of a product's entry is (the read side's output word) | (the list's output word placed).  The sums
// are kept in rows: one row per read-side word met so far, one column per distinct output word of the list,
// so that adding a term costs an indexed add instead of a hash lookup.  When the rows would take more than
// ARENA_BYTES they are moved into the hash accumulator and the rows start again.
#define ARENA_BYTES ((int64_t)1 << 27)
#define ARENA_COLS 65536
static inline void acc_add_sized(Ctx *c, uint64_t key, V v, double size) {
  uint64_t h = (key * GOLD) >> c->shift;
  for (;;) {
    Slot *e = &c->slot[h];
    if (e->gen != c->gen) {
      e->gen = c->gen; e->key = key; e->val = v;
#ifdef FLOATING
      e->size = size;
#else
      (void)size;
#endif
      c->used[c->nused++] = (uint32_t)h;
      if (2 * c->nused > c->cap) acc_grow(c);
      return;
    }
    if (e->key == key) {
#ifdef FLOATING
      e->val += v; e->size += size;
#else
      int64_t s = e->val + v; e->val = s >= P ? s - P : s;
#endif
      return;
    }
    h = (h + 1) & c->mask;
  }
}
static __thread int64_t arena_keys_cap; static __thread uint64_t *arena_keys_t;
static int arena_flush(Ctx *c, const List *ls) {                    // every row into the hash accumulator
  if (hmap_keys(&c->rows, &arena_keys_t, &arena_keys_cap)) return 1;
  const Role *ro = c->aro;
  const uint64_t mO = ro->LmaskO; const int bO = ro->LbitsO, sO = ro->LshO, sG = ro->LshG;
  for (int64_t r = 0; r < c->nrows; r++) {
    const V *zr = (const V *)(c->arena + r * c->rowbytes);
#ifdef FLOATING
    const double *sr = (const double *)(c->arena + r * c->rowbytes + c->acols * sizeof(V));
#endif
    for (int64_t j = 0; j < c->acols; j++) {
#ifdef FLOATING
      if (sr[j] == 0) continue;
      double size = sr[j];
#else
      if (zr[j] == 0) continue;
      double size = 0;
#endif
      uint64_t o = ls->colkey[j];
      acc_add_sized(c, arena_keys_t[r] | ((o & mO) << sO) | ((o >> bO) << sG), zr[j], size);
      if (c->err) return 1;
    }
  }
  c->nrows = 0; c->flushed = 1;
  return hmap_begin(&c->rows, 32);
}
static char *arena_row(Ctx *c, const List *ls, uint64_t ok) {
  int32_t r = hmap_get(&c->rows, ok);
  if (c->rows.err) { c->err = 1; return NULL; }
  if (r == c->nrows) {
    if (r == c->rows_max) {
      if (arena_flush(c, ls)) { c->err = 1; return NULL; }
      r = hmap_get(&c->rows, ok);
    }
    memset(c->arena + (int64_t)r * c->rowbytes, 0, c->rowbytes);
    c->nrows++;
  }
  return c->arena + (int64_t)r * c->rowbytes;
}
static int arena_begin(Ctx *c, const Role *ro, const List *ls) {
#ifdef FLOATING
  c->rowbytes = ls->ncol * (sizeof(V) + sizeof(double));
#else
  c->rowbytes = ls->ncol * sizeof(V);
#endif
  int64_t rows = ARENA_BYTES / (int64_t)c->rowbytes;
  if (rows < 4) return 0;
  if (rows > ((int64_t)1 << 20)) rows = (int64_t)1 << 20;
  if (!c->arena) { c->arena = malloc(ARENA_BYTES); if (!c->arena) return 0; c->arena_cap = ARENA_BYTES; }
  c->acols = ls->ncol; c->rows_max = rows; c->nrows = 0; c->flushed = 0; c->aro = ro;
  if (hmap_begin(&c->rows, 32)) return 0;
  c->arena_on = 1;
  return 1;
}
// the product's entries from the rows (no flush happened) into O
static int arena_finish(Ctx *c, const List *ls, T *O) {
  c->arena_on = 0;
  if (hmap_keys(&c->rows, &arena_keys_t, &arena_keys_cap)) return 1;
  const Role *ro = c->aro;
  const uint64_t mO = ro->LmaskO; const int bO = ro->LbitsO, sO = ro->LshO, sG = ro->LshG;
#ifdef FLOATING
#define AKEEP (sr[j] > 0 && vsize(zr[j]) > TOL * sr[j])
#else
#define AKEEP (zr[j] != 0)
#endif
  int64_t n = 0;
  for (int64_t r = 0; r < c->nrows; r++) {
    const V *zr = (const V *)(c->arena + r * c->rowbytes);
#ifdef FLOATING
    const double *sr = (const double *)(c->arena + r * c->rowbytes + c->acols * sizeof(V));
#endif
    for (int64_t j = 0; j < c->acols; j++) if (AKEEP) n++;
  }
  if (!n) return 0;
  O->block = malloc(n * (8 + sizeof(V)));
  if (!O->block) return 1;
  O->key = O->block; O->val = (V *)((char *)O->block + 8 * n);
  int64_t e = 0;
  for (int64_t r = 0; r < c->nrows; r++) {
    const V *zr = (const V *)(c->arena + r * c->rowbytes);
#ifdef FLOATING
    const double *sr = (const double *)(c->arena + r * c->rowbytes + c->acols * sizeof(V));
#endif
    for (int64_t j = 0; j < c->acols; j++) if (AKEEP) { uint64_t o = ls->colkey[j]; O->key[e] = arena_keys_t[r] | ((o & mO) << sO) | ((o >> bO) << sG); O->val[e++] = zr[j]; }
  }
  O->n = n; c->entries += n; if (n > c->largest) c->largest = n;
  return 0;
}

// ---- listing a tensor -----------------------------------------------------------------------------------
static int recs_room(Ctx *c, int64_t n) {
  if (n <= c->rcap) return 0;
  int64_t cap = n + n / 4 + 64;
  Rec *a = realloc(c->ra, cap * sizeof(Rec));
  if (!a) return 1;
  c->ra = a;
  Rec *b = realloc(c->rb, cap * sizeof(Rec));
  if (!b) return 1;
  c->rb = b; c->rcap = cap;
  return 0;
}
typedef struct { const LSpec *sp; Ctx *c; unsigned rem[MAXG]; uint64_t ok0; V val; } Lister;
static void list_rec(Lister *w, int g, int f, uint64_t K, int par) {
  const LSpec *sp = w->sp;
  while (g < sp->ng && f == sp->gnf[g]) { g++; f = 0; }
  if (g == sp->ng) {
    uint64_t ok = w->ok0;
    for (int x = 0; x < sp->ng; x++) {
      if (sp->out_g[x] >= 0) ok |= (uint64_t)w->rem[x] << sp->out_g[x];
      else if (sp->out_s[x] >= 0) ok |= (uint64_t)__builtin_ctz(w->rem[x]) << sp->out_s[x];
    }
    Rec *r = &w->c->ra[w->c->nr++];
    r->k = K; r->o = ok; r->v = par ? vneg(w->val) : w->val;
    return;
  }
  unsigned r = w->rem[g]; int c = sp->gc[g][f], s = __builtin_popcount(r), b = sp->gfbit[g][f];
  if (c == s) {
    w->rem[g] = 0;
#ifdef REAL
    list_rec(w, g, f + 1, K | ((uint64_t)r << b), par ^ (int)(r & 1));
#else
    list_rec(w, g, f + 1, K | ((uint64_t)r << b), par);
#endif
    w->rem[g] = r;
    return;
  }
  int el[10], n = 0;
  for (unsigned x = r; x; x &= x - 1) el[n++] = __builtin_ctz(x);
  for (int z = SUB0[s][c], e = z + SUBN[s][c]; z < e; z++) {
    unsigned X = 0;
    for (unsigned S = SUBS[z]; S; S &= S - 1) X |= 1u << el[__builtin_ctz(S)];
    w->rem[g] = r ^ X;
#ifdef REAL
    list_rec(w, g, f + 1, K | ((uint64_t)X << b), par ^ SUBP[z] ^ (int)(X & 1));
#else
    list_rec(w, g, f + 1, K | ((uint64_t)X << b), par ^ SUBP[z]);
#endif
  }
  w->rem[g] = r;
}
// the records of a tensor in c->ra (c->nr of them); 1: out of memory
static int list_records(Ctx *c, const T *t, const LSpec *sp, int64_t choices) {
  if (recs_room(c, t->n * choices)) return 1;
  c->nr = 0;
  Lister w; w.sp = sp; w.c = c;
  for (int64_t i = 0; i < t->n; i++) {
    uint64_t key = t->key[i], K = 0; int par = 0;
    for (int j = 0; j < sp->nd; j++) {
      uint64_t d = (key >> sp->dig[j]) & 15;
      K |= d << (sp->gbits + 4 * j);
#ifdef REAL
      par ^= (d == 0);
#endif
    }
    int ok = 1;
    for (int s = 0; s < sp->nset && ok; s++) {
      unsigned m = 0;
      for (int u = 0; u < sp->set_c[s]; u++) {
        unsigned x = (unsigned)(key >> sp->set_pos[s][u]) & 15;
        if (m >> x & 1) { ok = 0; break; }
        par ^= __builtin_popcount(m >> (x + 1)) & 1; m |= 1u << x;
      }
      K |= (uint64_t)m << sp->set_bit[s];
#ifdef REAL
      par ^= (int)(m & 1);
#endif
    }
    if (!ok) continue;
    w.ok0 = 0;
    for (int j = 0; j < sp->nk; j++) w.ok0 |= ((key >> sp->keep[j]) & 15) << (4 * j);
    for (int g = 0; g < sp->ng; g++) w.rem[g] = (unsigned)(key >> sp->gbit[g]) & 1023;
    w.val = t->val[i];
    list_rec(&w, 0, 0, K, par);
  }
  return 0;
}
// sorted by key; returns the array that holds them (c->ra or c->rb)
static Rec *recs_sort(Ctx *c, int64_t n) {
  Rec *a = c->ra, *b = c->rb;
  if (n <= 24) {
    for (int64_t i = 1; i < n; i++) { Rec x = a[i]; int64_t j = i; while (j > 0 && a[j - 1].k > x.k) { a[j] = a[j - 1]; j--; } a[j] = x; }
    return a;
  }
  uint64_t diff = 0;
  for (int64_t i = 1; i < n; i++) diff |= a[i].k ^ a[0].k;
  for (int byte = 0; byte < 8; byte++) {
    if (!((diff >> (8 * byte)) & 255)) continue;
    int64_t count[257] = {0};
    for (int64_t i = 0; i < n; i++) count[((a[i].k >> (8 * byte)) & 255) + 1]++;
    for (int x = 0; x < 256; x++) count[x + 1] += count[x];
    for (int64_t i = 0; i < n; i++) b[count[(a[i].k >> (8 * byte)) & 255]++] = a[i];
    Rec *t = a; a = b; b = t;
  }
  return a;
}
// The list of a tensor.  own: in memory of its own (kept with the tensor); otherwise in the thread's.
static List *list_build(Ctx *c, const T *t, const Role *ro, int own) {
  const LSpec *sp = &ro->L;
  if (list_records(c, t, sp, ro->Lchoices)) { c->err = 1; return NULL; }
  int64_t n = c->nr;
  Rec *r = recs_sort(c, n);
  int64_t ngrp = 0, nbkt = 0;
  for (int64_t i = 0; i < n; i++) if (i == 0 || r[i].k != r[i - 1].k) { ngrp++; if (i == 0 || (r[i].k >> sp->gbits) != (r[i - 1].k >> sp->gbits)) nbkt++; }
  uint64_t hcap = 4;
  while (hcap < 2 * (uint64_t)nbkt) hcap <<= 1;
  if (nbkt >= ((int64_t)1 << 31)) { c->err = 8; return NULL; }
  uint64_t fcap = 4;
  while (fcap < 2 * (uint64_t)ngrp) fcap <<= 1;
  int64_t bytes = sizeof(List) + (ngrp + 1) * 16 + (nbkt + 1) * 16 + n * (8 + sizeof(V)) + n * 12 + 8 + hcap * 4 + fcap * 4 + 64;
  char *mem;
  if (own) mem = malloc(bytes);
  else {
    if (bytes > c->lcap) { free(c->lblock); c->lcap = bytes + bytes / 2; c->lblock = malloc(c->lcap); if (!c->lblock) c->lcap = 0; }
    mem = c->lblock;
  }
  if (!mem) { c->err = 1; return NULL; }
  List *ls = (List *)mem; mem += sizeof(List);
  ls->gkey = (uint64_t *)mem; mem += (ngrp + 1) * 8; ls->gstart = (int64_t *)mem; mem += (ngrp + 1) * 8;
  ls->bkey = (uint64_t *)mem; mem += (nbkt + 1) * 8; ls->bstart = (int64_t *)mem; mem += (nbkt + 1) * 8;
  ls->okey = (uint64_t *)mem; mem += n * 8; ls->val = (V *)mem; mem += n * sizeof(V);
  ls->colkey = (uint64_t *)mem; mem += n * 8 + 8; ls->col = (int32_t *)mem; mem += n * 4;
  ls->hslot = (uint32_t *)mem; mem += hcap * 4;
  memset(ls->hslot, 0, hcap * 4);
  ls->fslot = (uint32_t *)mem;
  memset(ls->fslot, 0, fcap * 4);
  ls->fmask = fcap - 1; ls->fshift = 64 - __builtin_ctzll(fcap);
  ls->nrec = n; ls->ngrp = ngrp; ls->nbkt = nbkt; ls->bytes = bytes; ls->next = NULL; ls->sig = ro->sig;
  ls->hmask = hcap - 1; ls->hshift = 64 - __builtin_ctzll(hcap);
  int64_t g = 0, b = 0;
  for (int64_t i = 0; i < n; i++) {
    if (i == 0 || r[i].k != r[i - 1].k) {
      uint64_t K1 = r[i].k >> sp->gbits;
      if (i == 0 || K1 != (r[i - 1].k >> sp->gbits)) {
        ls->bkey[b] = K1; ls->bstart[b] = g;
        uint64_t h = (K1 * GOLD) >> ls->hshift;
        while (ls->hslot[h]) h = (h + 1) & ls->hmask;
        ls->hslot[h] = (uint32_t)(++b);
      }
      ls->gkey[g] = r[i].k; ls->gstart[g++] = i;
      uint64_t f = (r[i].k * GOLD) >> ls->fshift;
      while (ls->fslot[f]) f = (f + 1) & ls->fmask;
      ls->fslot[f] = (uint32_t)g;
    }
    ls->okey[i] = r[i].o; ls->val[i] = r[i].v;
  }
  if (hmap_begin(&c->rows, n)) { c->err = 1; return NULL; }        // the column numbers
  for (int64_t i = 0; i < n; i++) ls->col[i] = hmap_get(&c->rows, ls->okey[i]);
  ls->ncol = c->rows.n;
  for (uint64_t j = 0; j < c->rows.cap; j++) if (c->rows.s[j].gen == c->rows.gen) ls->colkey[c->rows.s[j].idx] = c->rows.s[j].key;
  ls->gkey[g] = 0; ls->gstart[g] = n; ls->bkey[b] = 0; ls->bstart[b] = g;
  c->listed += n; c->nlists++;
  return ls;
}
static void lists_free(T *t) { for (List *x = t->lists; x;) { List *nx = x->next; free(x); x = nx; } t->lists = NULL; }

// ---- reading the other side ------------------------------------------------------------------------------
typedef struct {
  Ctx *c; const Role *ro; const List *ls; int scalar;
  unsigned rem[MAXG]; uint64_t base, K1; V rv; int64_t g0, g1;
} Reader;
static inline void emit_group(Reader *w, int64_t g, int par) {
  const Role *ro = w->ro; const List *ls = w->ls; Ctx *c = w->c;
  uint64_t ok = w->base;
  for (int x = 0; x < ro->Rnchg; x++) {
    if (ro->Rch_out_g[x] >= 0) ok |= (uint64_t)w->rem[x] << ro->Rch_out_g[x];
    else if (ro->Rch_out_s[x] >= 0) ok |= (uint64_t)__builtin_ctz(w->rem[x]) << ro->Rch_out_s[x];
  }
  V v = par ? vneg(w->rv) : w->rv;
  int64_t z0 = ls->gstart[g], z1 = ls->gstart[g + 1];
  c->matches += z1 - z0;
  if (w->scalar) {
    for (int64_t z = z0; z < z1; z++) {
      V x = vmul(v, ls->val[z]);
#ifdef FLOATING
      c->acc += x; c->acc_size += vsize(x);
#else
      int64_t s = c->acc + x; c->acc = s >= P ? s - P : s;
#endif
    }
    return;
  }
  if (c->arena_on) {                                               // one row per output word of the read side, one column per word of the list
    char *row = arena_row(c, ls, ok);
    if (!row) return;
    V *zr = (V *)row;
    const int32_t *col = ls->col; const V *val = ls->val;
#ifdef FLOATING
    double *sr = (double *)(row + c->acols * sizeof(V));
    for (int64_t z = z0; z < z1; z++) { V x = v * val[z]; zr[col[z]] += x; sr[col[z]] += vsize(x); }
#else
    for (int64_t z = z0; z < z1; z++) { int64_t t = zr[col[z]] + vmul(v, val[z]); zr[col[z]] = t >= P ? t - P : t; }
#endif
    return;
  }
  const uint64_t mO = ro->LmaskO; const int bO = ro->LbitsO, sO = ro->LshO, sG = ro->LshG;
  for (int64_t z = z0; z < z1; z++) {
    uint64_t o = ls->okey[z];
    acc_add(c, ok | ((o & mO) << sO) | ((o >> bO) << sG), vmul(v, ls->val[z]));
  }
}
// the entry's own choices of the sets, each looked up among the keys g0..g1 of its part of the list
static void read_choices(Reader *w, int k, uint64_t G, int par) {
  const Role *ro = w->ro;
  if (k == ro->Rnch) {
    const List *ls = w->ls; uint64_t want = (w->K1 << ro->L.gbits) | G;
    w->c->probes++;
    uint64_t f = (want * GOLD) >> ls->fshift; uint32_t g;
    while ((g = ls->fslot[f]) && ls->gkey[g - 1] != want) f = (f + 1) & ls->fmask;
    if (g) emit_group(w, g - 1, par);
    return;
  }
  int x = ro->Rch_grp[k], c = ro->Rch_c[k]; unsigned r = w->rem[x]; int s = __builtin_popcount(r);
  if (c > s) return;
  int el[10], n = 0;
  for (unsigned y = r; y; y &= y - 1) el[n++] = __builtin_ctz(y);
  for (int z = SUB0[s][c], e = z + SUBN[s][c]; z < e; z++) {
    unsigned X = 0;
    for (unsigned S = SUBS[z]; S; S &= S - 1) X |= 1u << el[__builtin_ctz(S)];
    w->rem[x] = r ^ X;
    read_choices(w, k + 1, G | ((uint64_t)X << ro->Rch_bit[k]), par ^ SUBP[z]);
  }
  w->rem[x] = r;
}
static double scan_factor = 2.0;                                     // scan the list's choices when there are at most this many times the entry's
static void read_side(Ctx *c, const Role *ro, const T *R, const List *ls, int scalar, V fact) {
  Reader w; w.c = c; w.ro = ro; w.ls = ls; w.scalar = scalar;
  const int nd = ro->L.nd;
  const int64_t scan_limit = (int64_t)(scan_factor * ro->Rchoices);
  c->reads += R->n;
  for (int64_t i = 0; i < R->n; i++) {
    uint64_t key = R->key[i], K1 = 0; int par0 = 0, ok = 1;
    for (int j = 0; j < nd; j++) K1 |= ((key >> ro->Rdig[j]) & 15) << (4 * j);
    for (int s = 0; s < ro->Rnset && ok; s++) {
      unsigned m = 0;
      for (int u = 0; u < ro->Rset_c[s]; u++) {
        unsigned x = (unsigned)(key >> ro->Rset_pos[s][u]) & 15;
        if (m >> x & 1) { ok = 0; break; }
        par0 ^= __builtin_popcount(m >> (x + 1)) & 1; m |= 1u << x;
      }
      K1 |= (uint64_t)m << ro->Rset_bit[s];
    }
    if (!ok) continue;
    for (int x = 0; x < ro->Rnfull; x++) K1 |= ((key >> ro->Rfull_gbit[x]) & 1023) << ro->Rfull_bit[x];
    uint64_t h = (K1 * GOLD) >> ls->hshift; uint32_t b;
    while ((b = ls->hslot[h]) && ls->bkey[b - 1] != K1) h = (h + 1) & ls->hmask;
    if (!b) continue;
    int64_t g0 = ls->bstart[b - 1], g1 = ls->bstart[b];
    uint64_t base = 0;
    for (int j = 0; j < ro->Rnk; j++) base |= ((key >> ro->Rkeep[j]) & 15) << ro->Rkeep_dst[j];
    for (int x = 0; x < ro->Rnfree; x++) base |= ((key >> ro->Rfree_gbit[x]) & 1023) << ro->Rfree_out[x];
    w.base = base; w.rv = fact == 1 ? R->val[i] : vmul(R->val[i], fact);
    if (!ro->Rnch) { emit_group(&w, g0, par0); continue; }
    unsigned rem0[MAXG];
    for (int x = 0; x < ro->Rnchg; x++) rem0[x] = w.rem[x] = (unsigned)(key >> ro->Rch_gbit[x]) & 1023;
    if (g1 - g0 > scan_limit) { w.K1 = K1; w.g0 = g0; w.g1 = g1; read_choices(&w, 0, 0, par0); continue; }
    c->tests += g1 - g0;
    for (int64_t g = g0; g < g1; g++) {                              // the list's choices, tried against the entry's groups
      uint64_t G = ls->gkey[g]; int par = par0, fits = 1;
      for (int x = 0; x < ro->Rnchg; x++) w.rem[x] = rem0[x];
      for (int k = 0; k < ro->Rnch; k++) {
        unsigned X = (unsigned)(G >> ro->Rch_bit[k]) & 1023, r = w.rem[ro->Rch_grp[k]];
        if (X & ~r) { fits = 0; break; }
        par ^= cross_par(r, X); w.rem[ro->Rch_grp[k]] = r ^ X;
      }
      if (fits) emit_group(&w, g, par);
    }
  }
}


// ---- the program, prepared once ---------------------------------------------------------------------------
typedef struct {
  int64_t L, M, nplan, nbatch;
  int32_t *A, *B, *last, *pid, *uses[2];
  int8_t *scalar;                                       // a leaf without indices
  Plan *plan;
  int64_t *order, *bend;                                // products batch by batch; the end of every batch
  int8_t *bwin;                                         // the batch ends a window
} Prog;

static uint64_t bytes_hash(const void *p, size_t n, uint64_t h) {
  const unsigned char *s = p;
  for (size_t j = 0; j < n; j++) h = (h ^ s[j]) * 0x100000001B3ULL;
  return h ^ (h >> 29);
}
void c7j_release(Prog *g) {
  if (!g) return;
  free(g->A); free(g->B); free(g->last); free(g->pid); free(g->uses[0]); free(g->uses[1]); free(g->plan); free(g->order); free(g->bend); free(g->bwin); free(g->scalar); free(g);
}
// The plans of all products, how often a node is listed in the same way, and the schedule.  error: 0, or
// 1 out of memory, 3 a wrong description, 4 a wrong shape, 5 more groups or indices than this file holds,
// 6 a join key of more than 62 bits.
Prog *c7j_prepare(int64_t L, int64_t M, const int32_t *A, const int32_t *B, const int64_t *off, const int16_t *desc, const int8_t *shape, const int32_t *last, int32_t *error) {
  static int ready;
  if (!ready) { subsets_init(); ready = 1; }
  Prog *g = calloc(1, sizeof(Prog));
  *error = 1;
  if (!g) return NULL;
  int64_t n = L + 1 + M, W = MAXG + 2;
  g->L = L; g->M = M;
  g->A = malloc((M + 1) * 4); g->B = malloc((M + 1) * 4); g->last = malloc(n * 4); g->pid = malloc((M + 1) * 4);
  g->uses[0] = malloc((M + 1) * 4); g->uses[1] = malloc((M + 1) * 4); g->order = malloc((M + 1) * 8); g->scalar = malloc(L + 1);
  uint64_t cap = 1024;
  while (cap < 4 * (uint64_t)M + 16) cap <<= 1;
  int64_t *slot = calloc(cap, 8), *rep = NULL; int64_t plan_cap = 1024, nplan = 0;
  g->plan = malloc(plan_cap * sizeof(Plan)); rep = malloc(plan_cap * 8);
  if (!g->A || !g->B || !g->last || !g->pid || !g->uses[0] || !g->uses[1] || !g->order || !g->scalar || !slot || !g->plan || !rep) { free(slot); free(rep); c7j_release(g); return NULL; }
  memcpy(g->A, A, M * 4); memcpy(g->B, B, M * 4); memcpy(g->last, last, n * 4);
  for (int64_t k = 0; k <= L; k++) g->scalar[k] = (shape[W * k] == 0 && shape[W * k + MAXG + 1] == 0);
  // products with the same description and shapes share a plan
  int err = 0;
  for (int64_t m = 0; m < M && !err; m++) {
    const int8_t *sa = shape + W * A[m], *sb = shape + W * B[m]; const int16_t *d = desc + off[m]; size_t len = (size_t)(off[m + 1] - off[m]) * 2;
    uint64_t h = bytes_hash(d, len, bytes_hash(sb, W, bytes_hash(sa, W, 1469598103934665603ULL))) & (cap - 1);
    int64_t found = -1;
    for (; slot[h]; h = (h + 1) & (cap - 1)) {
      int64_t k = slot[h] - 1, o = rep[k];
      if (off[o + 1] - off[o] == off[m + 1] - off[m] && !memcmp(desc + off[o], d, len) && !memcmp(shape + W * A[o], sa, W) && !memcmp(shape + W * B[o], sb, W)) { found = k; break; }
    }
    if (found < 0) {
      if (nplan == plan_cap) {
        plan_cap *= 2;
        Plan *p2 = realloc(g->plan, plan_cap * sizeof(Plan)); int64_t *r2 = realloc(rep, plan_cap * 8);
        if (p2) g->plan = p2;
        if (r2) rep = r2;
        if (!p2 || !r2) { err = 1; break; }
      }
      Join q; Plan *pl = &g->plan[nplan];
      memset(pl, 0, sizeof *pl);
      err = join_parse(&q, sa, sb, shape + W * (L + 1 + m), d);
      if (!err) err = make_role(&pl->role[0], &q, 0);
      if (!err) err = make_role(&pl->role[1], &q, 1);
      if (err) break;
      pl->scalar = (shape[W * (L + 1 + m)] == 0 && shape[W * (L + 1 + m) + MAXG + 1] == 0);
      pl->fact = 1;
      for (int f = 0; f < q.nf; f++) if (q.f[f].type == 2) for (int c = 2; c <= q.f[f].c; c++) pl->fact *= c;
      rep[nplan] = m; found = nplan++; slot[h] = found + 1;
    }
    g->pid[m] = (int32_t)found;
  }
  g->nplan = nplan;
  // the ways of listing (the same LSpec: the same list), then how many products could share each list
  if (!err) {
    memset(slot, 0, cap * 8);
    int32_t nsig = 0;
    int64_t *sigrep = malloc((2 * nplan + 1) * 8);
    if (!sigrep) err = 1;
    for (int64_t k = 0; k < 2 * nplan && !err; k++) {
      Role *ro = &g->plan[k / 2].role[k % 2];
      uint64_t h = bytes_hash(&ro->L, sizeof(LSpec), 1469598103934665603ULL) & (cap - 1);
      int32_t found = -1;
      for (; slot[h]; h = (h + 1) & (cap - 1)) { int64_t o = sigrep[slot[h] - 1]; if (!memcmp(&g->plan[o / 2].role[o % 2].L, &ro->L, sizeof(LSpec))) { found = (int32_t)(slot[h] - 1); break; } }
      if (found < 0) { sigrep[nsig] = k; found = nsig++; slot[h] = found + 1; }
      ro->sig = found;
    }
    free(sigrep);
  }
  if (!err) {
    uint64_t *ukey = malloc(cap * 8); int32_t *ucount = calloc(cap, 4);
    if (!ukey || !ucount) err = 1;
    else {
      memset(slot, 0, cap * 8);
      for (int pass = 0; pass < 2; pass++) for (int64_t m = 0; m < M; m++) for (int s = 0; s < 2; s++) {
        uint64_t key = ((uint64_t)(s ? B[m] : A[m]) << 24) | (uint64_t)g->plan[g->pid[m]].role[s].sig, h = (key * GOLD) >> (64 - __builtin_ctzll(cap));
        while (slot[h] && ukey[h] != key) h = (h + 1) & (cap - 1);
        if (pass == 0) { slot[h] = 1; ukey[h] = key; ucount[h]++; } else g->uses[s][m] = ucount[h];
      }
    }
    free(ukey); free(ucount);
  }
  free(slot); free(rep);
  // the schedule: windows of consecutive products; inside a window, a product comes after its factors
  if (!err) {
    int64_t nb = 0, bcap = 16 + 16 * (M / WINDOW + 1);
    g->bend = malloc(bcap * 8); g->bwin = malloc(bcap);
    int32_t *level = malloc((WINDOW + 1) * 4);
    if (!g->bend || !g->bwin || !level) err = 1;
    for (int64_t w0 = 0; w0 < M && !err; w0 += WINDOW) {
      int64_t w1 = w0 + WINDOW < M ? w0 + WINDOW : M; int top = 0;
      for (int64_t m = w0; m < w1; m++) {
        int lv = 0; int64_t a = (int64_t)A[m] - (L + 1), b = (int64_t)B[m] - (L + 1);
        if (a >= w0 && level[a - w0] + 1 > lv) lv = level[a - w0] + 1;
        if (b >= w0 && level[b - w0] + 1 > lv) lv = level[b - w0] + 1;
        level[m - w0] = lv; if (lv > top) top = lv;
      }
      int64_t at = w0;
      for (int lv = 0; lv <= top; lv++) {
        for (int64_t m = w0; m < w1; m++) if (level[m - w0] == lv) g->order[at++] = m;
        if (nb == bcap) { bcap *= 2; int64_t *e2 = realloc(g->bend, bcap * 8); int8_t *w2 = realloc(g->bwin, bcap); if (e2) g->bend = e2; if (w2) g->bwin = w2; if (!e2 || !w2) { err = 1; break; } }
        g->bend[nb] = at; g->bwin[nb++] = (lv == top);
      }
    }
    free(level);
    g->nbatch = nb;
  }
  *error = err;
  if (err) { c7j_release(g); return NULL; }
  return g;
}

// ---- a run ------------------------------------------------------------------------------------------------
typedef struct {
  const Prog *g; T *t; V *out; V unit;
  double list_cost; int64_t list_max;
  _Atomic int64_t next; int64_t hi;
  pthread_mutex_t mu; pthread_cond_t cv_work, cv_done;
  int batch, done, stop, nthreads, rows; _Atomic int err;
  Ctx *ctx;
} Run;
typedef struct { Run *run; int id; } Arg;

static void product(Run *run, Ctx *c, int64_t m) {
  const Prog *g = run->g;
  int64_t id = g->L + 1 + m;
  T *A = &run->t[g->A[m]], *B = &run->t[g->B[m]], *O = &run->t[id];
  O->n = 0; O->key = NULL; O->val = NULL; O->block = NULL; O->lists = NULL;
  run->out[id] = 0;
  if (A->n == 0 || B->n == 0) return;
  const Plan *pl = &g->plan[g->pid[m]];
  // which side is listed: the cheaper of listing A (shared by all products that list it so) and reading B, or the reverse
  double recA = (double)A->n * (double)pl->role[0].Lchoices, recB = (double)B->n * (double)pl->role[1].Lchoices;
  double costA = run->list_cost * recA / g->uses[0][m] + (double)B->n, costB = run->list_cost * recB / g->uses[1][m] + (double)A->n;
  if (recA > (double)run->list_max) costA = INFINITY;
  if (recB > (double)run->list_max) costB = INFINITY;
  if (costA == INFINITY && costB == INFINITY) { c->err = 7; return; }
  int s = costA <= costB ? 0 : 1;
  const Role *ro = &pl->role[s];
  T *Lt = s ? B : A, *Rt = s ? A : B;
  List *ls;
  if (g->uses[s][m] == 1) ls = list_build(c, Lt, ro, 0);
  else {
    while (atomic_flag_test_and_set_explicit(&Lt->lock, memory_order_acquire)) sched_yield();
    for (ls = Lt->lists; ls && ls->sig != ro->sig; ls = ls->next);
    if (!ls) { ls = list_build(c, Lt, ro, 1); if (ls) { ls->next = Lt->lists; Lt->lists = ls; } }
    atomic_flag_clear_explicit(&Lt->lock, memory_order_release);
  }
  if (!ls) return;
  if (!ls->nrec) return;
  V fact;
#ifdef FLOATING
  fact = (V)pl->fact;
#else
  fact = pl->fact % P;
#endif
  uint64_t want = (uint64_t)(Rt->n < ls->nrec ? Rt->n : ls->nrec);
  acc_begin(c, pl->scalar ? 1 : (want > 2048 ? 2048 : want));
  if (c->err) return;
  int rows = !pl->scalar && run->rows && ls->ncol <= ARENA_COLS && arena_begin(c, ro, ls);
  read_side(c, ro, Rt, ls, pl->scalar, fact);
  if (c->err) { c->arena_on = 0; return; }
  if (rows) {
    if (!c->flushed) { if (arena_finish(c, ls, O)) c->err = 1; return; }
    if (arena_flush(c, ls)) { c->err = 1; return; }
    c->arena_on = 0;
  }
  if (pl->scalar) {
#ifdef FLOATING
    int keep = vsize(c->acc) > TOL * c->acc_size;
#else
    int keep = c->acc != 0;
#endif
    if (!keep) return;
    run->out[id] = c->acc;
    if (g->last[id] == id) return;                                  // a value that no product reads
    O->block = malloc(8 + sizeof(V));
    if (!O->block) { c->err = 1; return; }
    O->key = O->block; O->val = (V *)((char *)O->block + 8); O->key[0] = 0; O->val[0] = c->acc; O->n = 1;
    c->entries++;
    return;
  }
#ifdef FLOATING
#define KEEP(e) (vsize((e)->val) > TOL * (e)->size)
#else
#define KEEP(e) ((e)->val != 0)
#endif
  int64_t n = 0;
  for (uint64_t j = 0; j < c->nused; j++) if (KEEP(&c->slot[c->used[j]])) n++;
  if (!n) return;
  O->block = malloc(n * (8 + sizeof(V)));
  if (!O->block) { c->err = 1; return; }
  O->key = O->block; O->val = (V *)((char *)O->block + 8 * n);
  int64_t k = 0;
  for (uint64_t j = 0; j < c->nused; j++) { const Slot *e = &c->slot[c->used[j]]; if (KEEP(e)) { O->key[k] = e->key; O->val[k] = e->val; k++; } }
  O->n = n;
  c->entries += n; if (n > c->largest) c->largest = n;
}

static void work(Run *run, Ctx *c) {
  for (;;) {
    int64_t i = atomic_fetch_add(&run->next, 1);
    if (i >= run->hi) return;
    if (c->err || atomic_load(&run->err)) continue;
    product(run, c, run->g->order[i]);
    if (c->err) atomic_store(&run->err, c->err);
  }
}
static void *worker(void *arg_) {
  Arg *arg = arg_; Run *run = arg->run; Ctx *c = &run->ctx[arg->id];
  int seen = 0;
  pthread_mutex_lock(&run->mu);
  for (;;) {
    while (!run->stop && run->batch == seen) pthread_cond_wait(&run->cv_work, &run->mu);
    if (run->stop) break;
    seen = run->batch;
    pthread_mutex_unlock(&run->mu);
    work(run, c);
    pthread_mutex_lock(&run->mu);
    run->done++;
    pthread_cond_signal(&run->cv_done);
  }
  pthread_mutex_unlock(&run->mu);
  return NULL;
}
static void drop(T *t, int64_t *alive) {
  lists_free(t);
  if (t->block) { *alive -= t->n; free(t->block); t->block = NULL; t->key = NULL; t->val = NULL; t->n = 0; }
}

// start[k]..start[k+1]: the entries of leaf k (node k + 1).  info: matches, entries made, largest tensor, most
// entries alive at once, entries read, choices of a list tried, choices of an entry looked up, records listed,
// lists made.  Environment: C7J_NO_ROWS (sums in the hash table only), C7J_SCAN (see scan_factor).  Returns 0, or 1 out of memory, 7 a tensor too large to list, 8 a tensor of more than 2^31 entries.
int c7j_run(const Prog *g, const int64_t *start, const uint64_t *key, const void *vals, int64_t p, void *out_, int64_t *info, int32_t nthreads, double list_cost) {
  int64_t L = g->L, M = g->M, n = L + 1 + M, alive = 0, most = 0;
  Run run; memset(&run, 0, sizeof run);
  if (nthreads < 1) nthreads = 1;
  if (nthreads > 256) nthreads = 256;
  P = p; Pinv = p ? 1.0 / (double)p : 0;
  run.rows = !getenv("C7J_NO_ROWS");
  if (getenv("C7J_SCAN")) scan_factor = atof(getenv("C7J_SCAN"));
  run.g = g; run.out = (V *)out_; run.nthreads = nthreads; run.list_cost = list_cost > 0 ? list_cost : 4.0; run.list_max = (int64_t)1 << 30;
  run.t = calloc(n, sizeof(T)); run.ctx = calloc(nthreads, sizeof(Ctx));
  pthread_t *th = calloc(nthreads, sizeof(pthread_t)); Arg *arg = calloc(nthreads, sizeof(Arg));
  if (!run.t || !run.ctx || !th || !arg) { free(run.t); free(run.ctx); free(th); free(arg); return 1; }
  static uint64_t eps_key = 0x3FF; static V eps_val;
  eps_val = 1;
  run.t[0].n = 1; run.t[0].key = &eps_key; run.t[0].val = &eps_val;
  for (int64_t k = 0; k < L; k++) {
    T *x = &run.t[k + 1];
    x->n = start[k + 1] - start[k]; x->key = (uint64_t *)key + start[k]; x->val = (V *)vals + start[k];
    run.out[k + 1] = (g->scalar[k + 1] && x->n) ? x->val[0] : 0;
  }
  run.out[0] = 0;
  pthread_mutex_init(&run.mu, NULL); pthread_cond_init(&run.cv_work, NULL); pthread_cond_init(&run.cv_done, NULL);
  int started = 0;
  for (int k = 1; k < nthreads; k++) { arg[k].run = &run; arg[k].id = k; if (pthread_create(&th[k], NULL, worker, &arg[k])) break; started++; }
  int64_t lo = 0, wlo = 0;
  for (int64_t b = 0; b < g->nbatch && !atomic_load(&run.err); b++) {
    int64_t hi = g->bend[b];
    atomic_store(&run.next, lo); run.hi = hi;
    if (started && hi - lo >= 8) {
      pthread_mutex_lock(&run.mu); run.batch++; run.done = 0; pthread_cond_broadcast(&run.cv_work); pthread_mutex_unlock(&run.mu);
      work(&run, &run.ctx[0]);
      pthread_mutex_lock(&run.mu);
      while (run.done < started) pthread_cond_wait(&run.cv_done, &run.mu);
      pthread_mutex_unlock(&run.mu);
    } else work(&run, &run.ctx[0]);
    lo = hi;
    if (g->bwin[b]) {                                                // the end of a window: what nobody reads any more goes
      for (int64_t i = wlo; i < hi; i++) alive += run.t[L + 1 + g->order[i]].n;
      if (alive > most) most = alive;
      for (int64_t i = wlo; i < hi; i++) {
        int64_t m = g->order[i], id = L + 1 + m;
        if (g->last[g->A[m]] == id) drop(&run.t[g->A[m]], &alive);
        if (g->last[g->B[m]] == id) drop(&run.t[g->B[m]], &alive);
        if (g->last[id] == id) drop(&run.t[id], &alive);
      }
      wlo = hi;
    }
  }
  pthread_mutex_lock(&run.mu); run.stop = 1; pthread_cond_broadcast(&run.cv_work); pthread_mutex_unlock(&run.mu);
  for (int k = 1; k <= started; k++) pthread_join(th[k], NULL);
  pthread_mutex_destroy(&run.mu); pthread_cond_destroy(&run.cv_work); pthread_cond_destroy(&run.cv_done);
  for (int64_t k = 0; k < n; k++) { lists_free(&run.t[k]); free(run.t[k].block); }
  memset(info, 0, 9 * 8);
  info[3] = most;
  for (int k = 0; k < nthreads; k++) {
    Ctx *c = &run.ctx[k];
    info[0] += c->matches; info[1] += c->entries; if (c->largest > info[2]) info[2] = c->largest;
    info[4] += c->reads; info[5] += c->tests; info[6] += c->probes; info[7] += c->listed; info[8] += c->nlists;
    free(c->rows.s); free(c->arena); free(arena_keys_t); arena_keys_t = NULL; arena_keys_cap = 0;
    free(c->slot); free(c->tmp); free(c->used); free(c->ra); free(c->rb); free(c->lblock);
  }
  int err = atomic_load(&run.err);
  free(run.t); free(run.ctx); free(th); free(arg);
  return err;
}
