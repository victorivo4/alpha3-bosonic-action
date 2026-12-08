// Cheapest way to contract one table term with dense tensors in d = 10 by pairwise merges.
// nodes: letters (open labels as bit masks; a label is a bit) and at most one epsilon node (index eps, or -1).
#include <stdint.h>
#include <math.h>
static double P10[11], C10[11], F[11];
static void init(void) { F[0] = 1; for (int i = 1; i <= 10; i++) F[i] = F[i - 1] * i;
  for (int i = 0; i <= 10; i++) { P10[i] = F[10] / F[10 - i]; C10[i] = F[10] / F[i] / F[10 - i]; } }
static double p10(int k) { static const double t[] = {1,1e1,1e2,1e3,1e4,1e5,1e6,1e7,1e8,1e9,1e10,1e11,1e12,1e13,1e14,1e15,1e16,1e17,1e18,1e19,1e20,1e21,1e22,1e23,1e24}; return t[k]; }
void best(int count, const int32_t *n, const uint32_t *mask, const int32_t *eps, double *cost, double *peak, int16_t *tree, double *mcost) {
  init();
  static double c[512], pk[512], mg[512]; static uint32_t op[512]; static int16_t sp[512];
  for (int t = 0; t < count; t++) {
    int nn = n[t]; const uint32_t *m = mask + 9 * t; int e = eps[t];
    uint32_t em = e >= 0 ? m[e] : 0; int full = (1 << nn) - 1;
    for (int S = 1; S <= full; S++) {
      int low = __builtin_ctz(S); int rest = S & (S - 1);
      op[S] = rest ? op[rest] ^ m[low] : m[low];
      int hasE = e >= 0 && (S >> e & 1);
      double size = hasE ? C10[__builtin_popcount(op[S] & em)] * p10(__builtin_popcount(op[S] & ~em)) : p10(__builtin_popcount(op[S]));
      if (!rest) { c[S] = 0; pk[S] = size; continue; }
      double bc = INFINITY, bp = 0, bm = 0; int ba = 0;
      for (int A = (S - 1) & S; A; A = (A - 1) & S) {
        if (!(A >> low & 1)) continue;                 // each split once
        int B = S ^ A; double mc;
        int ea = e >= 0 && (A >> e & 1), eb = e >= 0 && (B >> e & 1);
        if (!ea && !eb) mc = p10(__builtin_popcount(op[A] | op[B]));
        else { int X = ea ? A : B, Y = ea ? B : A;
          int u = __builtin_popcount(op[X] & em), cc = __builtin_popcount(op[X] & op[Y] & em);
          mc = F[10] / F[10 - u] / F[u - cc] * p10(__builtin_popcount((op[X] | op[Y]) & ~em)); }
        double tot = c[A] + c[B] + mc;
        if (tot < bc) { bc = tot; bp = fmax(pk[A], pk[B]); bm = mc; ba = A; }
      }
      c[S] = bc; pk[S] = fmax(bp, size); mg[S] = bm; sp[S] = ba;
    }
    cost[t] = c[full]; peak[t] = pk[full];
    int stack[32], top = 0, k = 0; stack[top++] = full;          // the merges of the best tree: (S, A) pairs, at most 8
    for (int j = 0; j < 16; j++) tree[16 * t + j] = 0;
    while (top) { int S = stack[--top]; if (!(S & (S - 1))) continue;
      tree[16 * t + 2 * k] = S; tree[16 * t + 2 * k + 1] = sp[S]; mcost[8 * t + k] = mg[S]; k++;
      stack[top++] = sp[S]; stack[top++] = S ^ sp[S]; }
  }
}
