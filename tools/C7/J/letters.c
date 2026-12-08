// One covariant derivative of a tensor field whose components are truncated power series (C7/J/engine.py,
// floating.py), modulo a prime below 2^31, in real doubles (-DREAL) or in complex doubles (-DCOMPLEX).
//
// A row is a component: its indices four bits each in a key (the first index lowest), and its series to
// degree n (count[n] coefficients).  The result has the derivative index first and is valid to degree n - 1:
//     (D_c T)_{..a..} = d_c T_{..a..} - sum over the indices, Gamma^d_{c a} T_{..d..}.
// Every term is added straight to its row of the result (found through a hash table), so nothing is listed
// and sorted.  The last r indices can be form slots kept sorted, one row for every set of values: a
// connection term on one of them is put back in order with the sign of that, and dropped if a value repeats.
// In floating point every coefficient of a row keeps the size of what was added to make it (the sum of the
// absolute values of all the products that make it, coefficient by coefficient: the Taylor orders of a series can differ by many
// powers of ten, so one size per row would compare a coefficient with the sizes of other orders).  A coefficient
// whose terms cancelled to rounding noise (1e-12 of its size) is set to zero, and a row with no coefficient left
// is dropped.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(COMPLEX)
#include <complex.h>
typedef double complex V;
#define FLOATING 1
#define ABS1(z) (fabs(creal(z)) + fabs(cimag(z)))
#elif defined(REAL)
typedef double V;
#define FLOATING 1
#define ABS1(z) fabs(z)
#else
typedef int64_t V;
#endif

// The working memory belongs to the calling thread (letters of different kinds are made at the same time):
// one block per thread, reached through a pointer.
typedef struct {
  int64_t P; double Pinv;
  int64_t *okey; V *odata; double *osize; int64_t ocap, dcap, on, m1;      // the result; dcap: numbers odata (and osize) hold
  int64_t *hkey, *hrow; int64_t hcap, halloc;                              // key -> row; hcap slots of halloc are in use
  V *tmp; int64_t tmp_cap;
  double *tsz; int64_t tsz_cap;                                            // floating point: the size of the terms of tmp
  double *ax; int64_t ax_cap;                                              // floating point: |x| of the row being derived
  double tol;                                                              // floating point: a coefficient at most tol x its size is zero
} State;
static __thread State *state_of_thread;
static State *state(void) { if (!state_of_thread) state_of_thread = calloc(1, sizeof(State)); return state_of_thread; }
#define P (S->P)
#define Pinv (S->Pinv)
#define okey (S->okey)
#define odata (S->odata)
#define osize (S->osize)
#define ocap (S->ocap)
#define dcap (S->dcap)
#define on (S->on)
#define m1 (S->m1)
#define hkey (S->hkey)
#define hrow (S->hrow)
#define hcap (S->hcap)
#define tmp (S->tmp)
#define tmp_cap (S->tmp_cap)
static inline V vmul_(const State *S, V a, V b) {
#ifdef FLOATING
  (void)S;
  return a * b;
#else
  uint64_t x = (uint64_t)a * (uint64_t)b, q = (uint64_t)((double)x * Pinv);
  int64_t r = (int64_t)(x - q * (uint64_t)P);
  return r < 0 ? r + P : (r >= P ? r - P : r);
#endif
}
#define vmul(a, b) vmul_(S, a, b)

static int64_t row_of(State *S, int64_t key) {                             // the row of the result with this key, made if new
  uint64_t h = ((uint64_t)key * 0x9E3779B97F4A7C15ULL) >> (64 - __builtin_ctzll(hcap));
  for (;;) {
    if (hrow[h] < 0) break;
    if (hkey[h] == key) return hrow[h];
    h = (h + 1) & (hcap - 1);
  }
  if (on == ocap) {
    int64_t cap = ocap ? 2 * ocap : 1024;
    okey = realloc(okey, cap * 8);
    if (!okey) return -1;
    ocap = cap;
  }
  if ((on + 1) * m1 > dcap) {
    int64_t cap = 2 * (on + 1) * m1 + 1024;
    odata = realloc(odata, cap * sizeof(V));
    if (!odata) return -1;
#ifdef FLOATING
    osize = realloc(osize, cap * sizeof(double));
    if (!osize) return -1;
#endif
    dcap = cap;
  }
  okey[on] = key; memset(odata + on * m1, 0, m1 * sizeof(V));
#ifdef FLOATING
  memset(osize + on * m1, 0, m1 * sizeof(double));
#endif
  hkey[h] = key; hrow[h] = on++;
  if (2 * on > hcap) {                                           // a larger table
    int64_t cap = 2 * hcap;
    if (cap > S->halloc) {
      free(hkey); free(hrow);
      hkey = malloc(cap * 8); hrow = malloc(cap * 8);
      if (!hkey || !hrow) { free(hkey); free(hrow); hkey = hrow = NULL; S->halloc = 0; return -1; }
      S->halloc = cap;
    }
    hcap = cap;
    for (int64_t j = 0; j < cap; j++) hrow[j] = -1;
    for (int64_t j = 0; j < on; j++) {
      uint64_t g = ((uint64_t)okey[j] * 0x9E3779B97F4A7C15ULL) >> (64 - __builtin_ctzll(hcap));
      while (hrow[g] >= 0) g = (g + 1) & (hcap - 1);
      hkey[g] = okey[j]; hrow[g] = j;
    }
  }
  return on - 1;
}

// row += sign * tmp, with the size of what is added, coefficient by coefficient (floating point): |tmp|, or
// with `terms` the sizes of all the products that made tmp (S->tsz)
static inline void add_tmp(State *S, int64_t row, int negative, int terms) {
  V *o = odata + row * m1; const V *w = tmp; const int64_t len = m1;
#ifdef FLOATING
  double *sz = osize + row * m1;
  if (terms) for (int64_t k = 0; k < len; k++) sz[k] += S->tsz[k];
  else for (int64_t k = 0; k < len; k++) sz[k] += ABS1(w[k]);
  if (negative) for (int64_t k = 0; k < len; k++) o[k] -= w[k];
  else for (int64_t k = 0; k < len; k++) o[k] += w[k];
#else
  (void)terms;
  for (int64_t k = 0; k < len; k++) {
    int64_t s = negative ? o[k] - w[k] : o[k] + w[k];
    o[k] = s < 0 ? s + P : (s >= P ? s - P : s);
  }
#endif
}

// keys [nrows], data [nrows, count[n]]; count: coefficients to each degree; deg: degree of every monomial;
// poff, pk: for monomial j, pk[poff[j] + i] is the place of monomial i times monomial j.
// act[c]: the series variable of coordinate c or -1; its derivative reads doff[v]..doff[v + 1] of (dsrc, ddst, dfac).
// Connection: for direction c and index value d, goff[10 c + d]..goff[10 c + d + 1] of (ga: the new value a,
// gs: the series Gamma^d_ca as a row of gdata [*, glen]); gnzoff, gnz: the nonzero coefficients of each series.
// directions: bit c set to compute the derivative in direction c.
// tol (floating point): c7j_fetch sets a coefficient to zero when it is at most tol times its size.
// Returns the number of rows of the result (fetch them with c7j_fetch), or -1.
int64_t c7j_covariant(int64_t nrows, const int64_t *keys, const void *data_, int rank, int r, int n, const int64_t *count, const int8_t *deg,
                      const int64_t *poff, const int32_t *pk, const int32_t *act, const int64_t *doff, const int32_t *dsrc, const int32_t *ddst,
                      const int32_t *dfac, const int64_t *goff, const int32_t *ga, const int32_t *gs, const void *gdata_, int64_t glen,
                      const int64_t *gnzoff, const int32_t *gnz, int64_t p, int directions, double tol) {
  const V *data = (const V *)data_, *gdata = (const V *)gdata_;
  int64_t min = count[n];
  State *S = state();
  if (!S) return -1;
  P = p; Pinv = p ? 1.0 / (double)p : 0; S->tol = tol;
  m1 = count[n - 1]; on = 0;
  int64_t want = 1024;                                             // a table for this call: it grows with the result
  while (want < 4 * nrows) want <<= 1;
  if (want > S->halloc) {
    free(hkey); free(hrow);
    hkey = malloc(want * 8); hrow = malloc(want * 8);
    if (!hkey || !hrow) { free(hkey); free(hrow); hkey = hrow = NULL; S->halloc = 0; return -1; }
    S->halloc = want;
  }
  hcap = want;
  for (int64_t j = 0; j < hcap; j++) hrow[j] = -1;
  if (m1 > tmp_cap) { free(tmp); tmp = malloc(m1 * sizeof(V)); if (!tmp) { tmp_cap = 0; return -1; } tmp_cap = m1; }
#ifdef FLOATING
  if (m1 > S->tsz_cap) { free(S->tsz); S->tsz = malloc(m1 * sizeof(double)); if (!S->tsz) { S->tsz_cap = 0; return -1; } S->tsz_cap = m1; }
  if (min > S->ax_cap) { free(S->ax); S->ax = malloc(min * sizeof(double)); if (!S->ax) { S->ax_cap = 0; return -1; } S->ax_cap = min; }
#endif

  V *const w = tmp; const int64_t len = m1;                        // the series being made
  int base = rank - r;
  for (int64_t row = 0; row < nrows; row++) {
    const V *x = data + row * min;
#ifdef FLOATING
    double *ax = S->ax;
    for (int64_t t = 0; t < min; t++) ax[t] = ABS1(x[t]);
#endif
    int64_t key = keys[row];
    for (int c = 0; c < 10; c++) {
      if (!(directions >> c & 1)) continue;                      // only the derivative directions asked for
      if (act[c] >= 0) {                                         // d_c
        int v = act[c]; int any = 0;
        memset(w, 0, len * sizeof(V));
        for (int64_t t = doff[v]; t < doff[v + 1]; t++) {
          if (dsrc[t] >= min) break;                             // sorted by source: beyond the degree kept
          V xv = x[dsrc[t]];
          if (xv != 0) {
#ifdef FLOATING
            w[ddst[t]] = xv * dfac[t];
#else
            w[ddst[t]] = vmul(xv, dfac[t]);
#endif
            any = 1;
          }
        }
        if (any) { int64_t o = row_of(S, (key << 4) | c); if (o < 0) return -1; add_tmp(S, o, 0, 0); }
      }
      for (int i = 0; i < rank; i++) {                           // - Gamma^d_{c a} T_{.. d ..} on index i
        int d = (int)((key >> (4 * i)) & 15);
        for (int64_t e = goff[10 * c + d]; e < goff[10 * c + d + 1]; e++) {
          int a = ga[e], negative = 1;
          int64_t target;
          if (i < base) target = (key & ~((int64_t)15 << (4 * i))) | ((int64_t)a << (4 * i));
          else {                                                 // a sorted form slot: a goes to its place among the others
            int q = i - base, j = 0, clash = 0, others[8], no = 0;
            for (int m = 0; m < r; m++) if (m != q) { int o = (int)((key >> (4 * (base + m))) & 15); others[no++] = o; if (o == a) clash = 1; if (o < a) j++; }
            if (clash) continue;
            target = key & (((int64_t)1 << (4 * base)) - 1);
            for (int m = 0; m < r; m++) {
              int value = m < j ? others[m] : (m == j ? a : others[m - 1]);
              target |= (int64_t)value << (4 * (base + m));
            }
            if ((q - j) & 1) negative = 0;                      // minus times minus
          }
          const V *g = gdata + (int64_t)gs[e] * glen;
          memset(w, 0, len * sizeof(V));
#ifdef FLOATING
          double *ws = S->tsz;
          memset(ws, 0, len * sizeof(double));
#endif
          for (int64_t z = gnzoff[gs[e]]; z < gnzoff[gs[e] + 1]; z++) {
            int j = gnz[z];
            if (deg[j] > n - 1) break;                           // nonzero places are in ascending order
            V gj = g[j];
            int64_t lim = count[n - 1 - deg[j]];
            const int32_t *k = pk + poff[j];
#ifdef FLOATING
            double ag = ABS1(gj);
            for (int64_t t = 0; t < lim; t++) { w[k[t]] += x[t] * gj; ws[k[t]] += ax[t] * ag; }
#else
            for (int64_t t = 0; t < lim; t++)
              if (x[t]) { int64_t s = w[k[t]] + vmul(x[t], gj); w[k[t]] = s >= P ? s - P : s; }
#endif
          }
          int64_t o = row_of(S, (target << 4) | c);
          if (o < 0) return -1;
          add_tmp(S, o, negative, 1);
        }
      }
    }
  }
  return on;
}

// the rows of the last result that are not zero: keys [*], data [*, count[n - 1]], and in floating point
// size [*, count[n - 1]] (modulo p size is not touched); returns their number.  In floating point a
// coefficient that cancelled (at most tol, 1e-12, times its own size) is set to zero.
int64_t c7j_fetch(int64_t *keys, void *data_, double *size) {
  V *data = (V *)data_;
  State *S = state();
  if (!S) return 0;
  int64_t kept = 0;
  for (int64_t j = 0; j < on; j++) {
    V *o = odata + j * m1;
    int keep = 0;
#ifdef FLOATING
    const double *sz = osize + j * m1;
    for (int64_t k = 0; k < m1; k++) {
      if (ABS1(o[k]) > S->tol * sz[k]) keep = 1;
      else o[k] = 0;
    }
#else
    for (int64_t k = 0; k < m1; k++) if (o[k]) { keep = 1; break; }
#endif
    if (keep) {
      keys[kept] = okey[j]; memcpy(data + kept * m1, o, m1 * sizeof(V));
#ifdef FLOATING
      memcpy(size + kept * m1, sz, m1 * sizeof(double));
#endif
      kept++;
    }
  }
  return kept;
}

#ifdef FLOATING
// The product of two series to degree n: out[0..count[n]).  ynz: the nonzero places of y in ascending order
// (give the factor with fewer of them as y).
void c7j_mul(const void *x_, const void *y_, const int32_t *ynz, int64_t nynz, int n, const int64_t *count, const int8_t *deg,
             const int64_t *poff, const int32_t *pk, void *out_) {
  const V *x = (const V *)x_, *y = (const V *)y_; V *out = (V *)out_;
  memset(out, 0, count[n] * sizeof(V));
  for (int64_t z = 0; z < nynz; z++) {
    int j = ynz[z];
    if (deg[j] > n) break;
    V yj = y[j];
    int64_t lim = count[n - deg[j]];
    const int32_t *k = pk + poff[j];
    for (int64_t t = 0; t < lim; t++) if (x[t] != 0) out[k[t]] += x[t] * yj;
  }
}

// The same, and sz[0..count[n]): for every coefficient the sum of |x_i| |y_j| over the products that make it.
void c7j_mul_sized(const void *x_, const void *y_, const int32_t *ynz, int64_t nynz, int n, const int64_t *count, const int8_t *deg,
                   const int64_t *poff, const int32_t *pk, void *out_, double *sz) {
  const V *x = (const V *)x_, *y = (const V *)y_; V *out = (V *)out_;
  memset(out, 0, count[n] * sizeof(V));
  memset(sz, 0, count[n] * sizeof(double));
  for (int64_t z = 0; z < nynz; z++) {
    int j = ynz[z];
    if (deg[j] > n) break;
    V yj = y[j];
    double ay = ABS1(yj);
    int64_t lim = count[n - deg[j]];
    const int32_t *k = pk + poff[j];
    for (int64_t t = 0; t < lim; t++) if (x[t] != 0) { out[k[t]] += x[t] * yj; sz[k[t]] += ABS1(x[t]) * ay; }
  }
}
#endif
