// Exact evaluation of fully contracted v1 monomials on sparse point jets, modulo p < 2^31.
//
// A jet point is a set of sparse tensors (one per atom type); a nonzero is (packed index, value)
// with 4 bits per axis (derivative axes first, then letter slots; axis j in bits 4j..4j+3).
// A column is a list of letters (atom type + one label per axis) and optionally ten epsilon
// labels.  Its value is the sum over all assignments label -> 0..9 of the product of entries,
// times the Euclidean epsilon sign (eps_{0..9} = +1) when epsilon labels are present.
// The Wick factor of the epsilon terms (conventions/CONVENTIONS.md, section 2.5) is applied by the Python caller.
//
// Method: depth-first assignment letter by letter; for every (atom type, set of already bound
// axes) the nonzeros of a point are sorted by the bound part of their index, so each node only
// visits matching entries.  Epsilon labels are pruned as soon as two of them coincide.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct Entry { uint64_t idx; uint32_t val; };

struct Index {               // nonzeros of one (type, mask) sorted by idx & mask
  std::vector<uint64_t> key; // masked index
  std::vector<uint32_t> id;  // position in the point's entry list
};

struct Letter {
  int type, rank;
  int label[12];
  uint64_t bound_mask;       // axes whose label is bound before this letter
  int nfree;                 // axes that bind a new label here
  int free_axis[12], free_label[12];
  int ntie; int tie_a[12], tie_b[12];   // repeated labels inside the letter (first, later axis)
  int nbound; int bound_axis[12], bound_label[12];
};

struct Column {
  std::vector<Letter> letters;
  bool eps;
  int eps_label[10];
  bool is_eps_label[64];
};

struct PointData {
  const Entry* entries[16]; int count[16];
  std::map<std::pair<int, uint64_t>, Index> index;
  const Index& get(int type, uint64_t mask) {
    auto key = std::make_pair(type, mask);
    auto it = index.find(key);
    if (it != index.end()) return it->second;
    Index ix; int n = count[type];
    std::vector<uint32_t> order(n);
    for (int i = 0; i < n; i++) order[i] = i;
    const Entry* e = entries[type];
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
      uint64_t x = e[a].idx & mask, y = e[b].idx & mask; return x < y || (x == y && a < b); });
    ix.key.resize(n); ix.id = order;
    for (int i = 0; i < n; i++) ix.key[i] = e[order[i]].idx & mask;
    return index.emplace(key, std::move(ix)).first->second;
  }
};

struct Walker {
  uint32_t p; PointData* pt; const Column* col;
  int value[64];
  uint64_t total;
  void visit(size_t depth, uint64_t weight, uint32_t eps_used) {
    if (depth == col->letters.size()) {
      if (col->eps) {
        int inv = 0;
        for (int i = 0; i < 10; i++) for (int j = i + 1; j < 10; j++)
          if (value[col->eps_label[i]] > value[col->eps_label[j]]) inv++;
        if (inv & 1) weight = p - weight;
      }
      total += weight; if (total >= (uint64_t)p << 32) total %= p;
      return;
    }
    const Letter& L = col->letters[depth];
    uint64_t want = 0;
    for (int k = 0; k < L.nbound; k++) want |= (uint64_t)value[L.bound_label[k]] << (4 * L.bound_axis[k]);
    const Index& ix = pt->get(L.type, L.bound_mask);
    auto lo = std::lower_bound(ix.key.begin(), ix.key.end(), want);
    const Entry* e = pt->entries[L.type];
    for (size_t t = lo - ix.key.begin(); t < ix.key.size() && ix.key[t] == want; t++) {
      const Entry& en = e[ix.id[t]];
      bool ok = true;
      for (int k = 0; k < L.ntie && ok; k++)
        ok = ((en.idx >> (4 * L.tie_a[k])) & 15) == ((en.idx >> (4 * L.tie_b[k])) & 15);
      if (!ok) continue;
      uint32_t used = eps_used;
      for (int k = 0; k < L.nfree && ok; k++) {
        int v = (en.idx >> (4 * L.free_axis[k])) & 15, lab = L.free_label[k];
        value[lab] = v;
        if (col->is_eps_label[lab]) { if (used >> v & 1) ok = false; used |= 1u << v; }
      }
      if (!ok) continue;
      visit(depth + 1, weight * en.val % p, used);
    }
  }
};

}  // namespace

extern "C" {

// types: n_types; rank[t].
// points: offsets[(n_points*n_types)+1] into idx/val (entries of point n, type t contiguous).
// columns: col_off[n_cols+1] into a byte stream:  n_letters, then per letter: type, labels[rank];
//          then eps flag (0/1) and, if 1, ten labels.
// out[n_points*n_cols] row-major.
int c7_moneval(int n_points, int n_types, const int* rank,
               const int64_t* offsets, const uint64_t* idx, const uint32_t* val,
               int n_cols, const int64_t* col_off, const uint8_t* stream,
               uint32_t p, uint32_t* out) {
  std::vector<Column> cols(n_cols);
  for (int c = 0; c < n_cols; c++) {
    const uint8_t* s = stream + col_off[c];
    int n = *s++;
    Column& C = cols[c];
    std::memset(C.is_eps_label, 0, sizeof C.is_eps_label);
    std::vector<Letter> raw(n);
    for (int j = 0; j < n; j++) {
      raw[j].type = *s++; raw[j].rank = rank[raw[j].type];
      if (raw[j].type >= n_types || raw[j].rank > 12) return 1;
      for (int a = 0; a < raw[j].rank; a++) { raw[j].label[a] = *s++; if (raw[j].label[a] >= 64) return 2; }
    }
    C.eps = *s++;
    if (C.eps) for (int a = 0; a < 10; a++) { C.eps_label[a] = *s++; C.is_eps_label[C.eps_label[a]] = true; }
    // order: greedily take the letter sharing most labels with those already bound
    std::vector<bool> done(n, false); bool bound[64] = {false};
    for (int step = 0; step < n; step++) {
      int best = -1, score = -1;
      for (int j = 0; j < n; j++) if (!done[j]) {
        int sc = 0;
        for (int a = 0; a < raw[j].rank; a++) if (bound[raw[j].label[a]]) sc++;
        sc = sc * 16 + (12 - raw[j].rank);
        if (sc > score) { score = sc; best = j; }
      }
      Letter L = raw[best]; done[best] = true;
      L.bound_mask = 0; L.nfree = L.ntie = L.nbound = 0;
      for (int a = 0; a < L.rank; a++) {
        int lab = L.label[a];
        if (bound[lab]) {
          L.bound_mask |= (uint64_t)15 << (4 * a);
          L.bound_axis[L.nbound] = a; L.bound_label[L.nbound++] = lab;
        } else {
          int first = -1;
          for (int b = 0; b < a; b++) if (L.label[b] == lab) { first = b; break; }
          if (first >= 0) { L.tie_a[L.ntie] = first; L.tie_b[L.ntie++] = a; }
          else { L.free_axis[L.nfree] = a; L.free_label[L.nfree++] = lab; }
        }
      }
      for (int a = 0; a < L.rank; a++) bound[L.label[a]] = true;
      C.letters.push_back(L);
    }
  }
  for (int n = 0; n < n_points; n++) {
    PointData pt;
    std::vector<std::vector<Entry>> store(n_types);
    for (int t = 0; t < n_types; t++) {
      int64_t a = offsets[(int64_t)n * n_types + t], b = offsets[(int64_t)n * n_types + t + 1];
      store[t].resize(b - a);
      for (int64_t k = a; k < b; k++) store[t][k - a] = Entry{idx[k], val[k]};
      pt.entries[t] = store[t].data(); pt.count[t] = (int)(b - a);
    }
    Walker w; w.p = p; w.pt = &pt;
    for (int c = 0; c < n_cols; c++) {
      w.col = &cols[c]; w.total = 0;
      w.visit(0, 1 % p, 0);
      out[(int64_t)n * n_cols + c] = (uint32_t)(w.total % p);
    }
  }
  return 0;
}

}
