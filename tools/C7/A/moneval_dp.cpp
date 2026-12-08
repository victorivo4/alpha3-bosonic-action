// Exact evaluation of fully contracted v1 monomials on sparse point jets, modulo p < 2^31.
// Same interface and definition as moneval_kernel.cpp (the depth-first reference); this one
// merges partial sums, so its cost follows the number of distinct boundary states rather than
// the number of nonzero terms of the full contraction.
//
// Letters are processed in a fixed order.  After each letter the partial sums are indexed by
//   - the values of the open labels (bound by a processed letter, partner not yet processed),
//   - for epsilon columns, the set of values already used by epsilon labels (10 bits).
// The epsilon sign needs only that set: the ten epsilon positions are reordered once into
// processing order (a fixed sign), after which each new value contributes
// (-1)^(number of used values above it).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

namespace {

struct Entry { uint64_t idx; uint32_t val; };

struct Index {               // nonzeros of one (type, mask) sorted by idx & mask
  std::vector<uint64_t> key;
  std::vector<uint32_t> id;
  bool built = false;
};

struct Step {
  int type, rank, index_id;
  uint64_t bound_mask;
  int nbound, bound_axis[16], bound_pos[16];   // axis <- incoming open position
  int ntie, tie_a[16], tie_b[16];              // label repeated inside the letter
  int nnew, new_axis[16];                      // labels opened here (appended to the key)
  int neps, eps_axis[16];                      // epsilon labels, in axis order
  int nkeep, keep_pos[16];                     // incoming open positions that stay open
};

struct Column { std::vector<Step> steps; bool eps, negative, bad; };

struct State { uint64_t f; uint32_t mask; uint32_t val; };

inline bool state_less(const State& a, const State& b) { return a.f < b.f || (a.f == b.f && a.mask < b.mask); }

struct PointData {
  const Entry* entries[32]; int count[32];
  std::vector<Index> index;
  const Index& get(int id, int type, uint64_t mask) {
    Index& ix = index[id];
    if (ix.built) return ix;
    int n = count[type];
    const Entry* e = entries[type];
    ix.id.resize(n);
    for (int i = 0; i < n; i++) ix.id[i] = i;
    std::sort(ix.id.begin(), ix.id.end(), [&](uint32_t a, uint32_t b) {
      uint64_t x = e[a].idx & mask, y = e[b].idx & mask; return x < y || (x == y && a < b); });
    ix.key.resize(n);
    for (int i = 0; i < n; i++) ix.key[i] = e[ix.id[i]].idx & mask;
    ix.built = true;
    return ix;
  }
};

const size_t MAX_STATES = (size_t)1 << 27;

// returns 0 on success
int eval(const Column& C, PointData& pt, uint32_t p, std::vector<State>& cur, std::vector<State>& nxt,
         uint32_t* result) {
  cur.clear(); cur.push_back(State{0, 0, 1 % p});
  for (const Step& S : C.steps) {
    nxt.clear();
    const Index& ix = pt.get(S.index_id, S.type, S.bound_mask);
    const Entry* e = pt.entries[S.type];
    const size_t n = ix.key.size();
    if (!n) { *result = 0; return 0; }
    for (const State& st : cur) {
      uint64_t want = 0, kept = 0;
      for (int k = 0; k < S.nbound; k++) want |= ((st.f >> (4 * S.bound_pos[k])) & 15) << (4 * S.bound_axis[k]);
      for (int k = 0; k < S.nkeep; k++) kept |= ((st.f >> (4 * S.keep_pos[k])) & 15) << (4 * k);
      size_t t = S.nbound ? (size_t)(std::lower_bound(ix.key.begin(), ix.key.end(), want) - ix.key.begin()) : 0;
      for (; t < n && ix.key[t] == want; t++) {
        const Entry& en = e[ix.id[t]];
        bool ok = true;
        for (int k = 0; k < S.ntie && ok; k++)
          ok = ((en.idx >> (4 * S.tie_a[k])) & 15) == ((en.idx >> (4 * S.tie_b[k])) & 15);
        if (!ok) continue;
        uint32_t mask = st.mask; int inv = 0;
        for (int k = 0; k < S.neps; k++) {
          int v = (en.idx >> (4 * S.eps_axis[k])) & 15;
          if (mask >> v & 1) { ok = false; break; }
          inv += __builtin_popcount(mask >> (v + 1));
          mask |= 1u << v;
        }
        if (!ok) continue;
        uint64_t f = kept;
        for (int k = 0; k < S.nnew; k++) f |= ((en.idx >> (4 * S.new_axis[k])) & 15) << (4 * (S.nkeep + k));
        uint64_t w = (uint64_t)st.val * en.val % p;
        if ((inv & 1) && w) w = p - w;
        nxt.push_back(State{f, mask, (uint32_t)w});
      }
      if (nxt.size() > MAX_STATES) return 7;
    }
    if (nxt.empty()) { *result = 0; return 0; }
    if (nxt.size() > 1) std::sort(nxt.begin(), nxt.end(), state_less);
    cur.clear();
    size_t a = 0;
    while (a < nxt.size()) {
      size_t b = a; uint64_t sum = 0;
      while (b < nxt.size() && nxt[b].f == nxt[a].f && nxt[b].mask == nxt[a].mask) {
        sum += nxt[b].val; b++;
        if ((b - a) % 4 == 0) sum %= p;
      }
      sum %= p;
      if (sum) cur.push_back(State{nxt[a].f, nxt[a].mask, (uint32_t)sum});
      a = b;
    }
    if (cur.empty()) { *result = 0; return 0; }
  }
  uint64_t total = 0;
  for (const State& st : cur) { total += st.val; }
  total %= p;
  if (C.negative && total) total = p - total;
  *result = (uint32_t)total;
  return 0;
}

}  // namespace

extern "C" {

// Same arguments as c7_moneval in moneval_kernel.cpp.
int c7_moneval(int n_points, int n_types, const int* rank,
               const int64_t* offsets, const uint64_t* idx, const uint32_t* val,
               int n_cols, const int64_t* col_off, const uint8_t* stream,
               uint32_t p, uint32_t* out) {
  if (n_types > 32) return 3;
  std::vector<Column> cols(n_cols);
  std::map<std::pair<int, uint64_t>, int> index_ids;
  for (int c = 0; c < n_cols; c++) {
    const uint8_t* s = stream + col_off[c];
    int n = *s++;
    Column& C = cols[c];
    C.bad = false;
    struct Raw { int type, rank; int label[16]; };
    std::vector<Raw> raw(n);
    for (int j = 0; j < n; j++) {
      raw[j].type = *s++;
      if (raw[j].type >= n_types) return 1;
      raw[j].rank = rank[raw[j].type];
      if (raw[j].rank > 16) return 1;
      for (int a = 0; a < raw[j].rank; a++) { raw[j].label[a] = *s++; if (raw[j].label[a] >= 64) return 2; }
    }
    C.eps = *s++;
    bool is_eps[64]; std::memset(is_eps, 0, sizeof is_eps);
    int eps_label[10];
    if (C.eps) for (int a = 0; a < 10; a++) { eps_label[a] = *s++; is_eps[eps_label[a]] = true; }
    std::vector<bool> done(n, false);
    std::vector<int> open;                 // open labels, in key order
    std::vector<int> seq;                  // epsilon labels in processing order
    for (int step = 0; step < n; step++) {
      int best = -1; long best_score = 0;
      for (int j = 0; j < n; j++) if (!done[j]) {
        int closing = 0, opening = 0;
        for (int a = 0; a < raw[j].rank; a++) {
          int lab = raw[j].label[a];
          if (is_eps[lab]) continue;
          if (std::find(open.begin(), open.end(), lab) != open.end()) { closing++; continue; }
          int twice = 0;
          for (int b = 0; b < raw[j].rank; b++) if (raw[j].label[b] == lab) twice++;
          if (twice == 1) opening++;
        }
        // smallest boundary after the letter; then most labels closed; then first in the column
        long score = ((long)(open.size() - closing + opening) << 20) - ((long)closing << 8) + j;
        if (best < 0 || score < best_score) { best = j; best_score = score; }
      }
      const Raw& R = raw[best]; done[best] = true;
      Step S; std::memset(&S, 0, sizeof S);
      S.type = R.type; S.rank = R.rank;
      std::vector<bool> closed(open.size(), false);
      std::vector<int> opened;
      for (int a = 0; a < R.rank; a++) {
        int lab = R.label[a];
        int first = -1, twice = 0;
        for (int b = 0; b < R.rank; b++) if (R.label[b] == lab) { twice++; if (first < 0) first = b; }
        if (twice > 2) { C.bad = true; break; }
        if (twice == 2) {
          if (first != a) { S.tie_a[S.ntie] = first; S.tie_b[S.ntie++] = a; }
          continue;
        }
        if (is_eps[lab]) { S.eps_axis[S.neps++] = a; seq.push_back(lab); continue; }
        auto it = std::find(open.begin(), open.end(), lab);
        if (it != open.end()) {
          int q = (int)(it - open.begin());
          S.bound_mask |= (uint64_t)15 << (4 * a);
          S.bound_axis[S.nbound] = a; S.bound_pos[S.nbound++] = q; closed[q] = true;
        } else {
          S.new_axis[S.nnew++] = a; opened.push_back(lab);
        }
      }
      if (C.bad) break;
      std::vector<int> next;
      for (size_t q = 0; q < open.size(); q++) if (!closed[q]) { S.keep_pos[S.nkeep++] = (int)q; next.push_back(open[q]); }
      for (int lab : opened) next.push_back(lab);
      if (next.size() > 16) return 4;      // boundary too wide for the 64-bit key
      open.swap(next);
      auto key = std::make_pair(S.type, S.bound_mask);
      auto it = index_ids.find(key);
      if (it == index_ids.end()) it = index_ids.emplace(key, (int)index_ids.size()).first;
      S.index_id = it->second;
      C.steps.push_back(S);
    }
    C.negative = false;
    if (C.eps && !C.bad) {
      if (seq.size() != 10 || !open.empty()) { C.bad = true; continue; }
      int pos[10];
      for (int j = 0; j < 10; j++) {
        pos[j] = -1;
        for (int a = 0; a < 10; a++) if (eps_label[a] == seq[j]) pos[j] = a;
        if (pos[j] < 0) return 5;
      }
      int inv = 0;
      for (int a = 0; a < 10; a++) for (int b = a + 1; b < 10; b++) if (pos[a] > pos[b]) inv++;
      C.negative = inv & 1;
    } else if (!C.bad && !open.empty()) {
      C.bad = true;
    }
  }
  std::vector<State> cur, nxt;
  for (int n = 0; n < n_points; n++) {
    PointData pt;
    pt.index.assign(index_ids.size(), Index());
    std::vector<std::vector<Entry>> store(n_types);
    for (int t = 0; t < n_types; t++) {
      int64_t a = offsets[(int64_t)n * n_types + t], b = offsets[(int64_t)n * n_types + t + 1];
      store[t].resize(b - a);
      for (int64_t k = a; k < b; k++) store[t][k - a] = Entry{idx[k], val[k]};
      pt.entries[t] = store[t].data(); pt.count[t] = (int)(b - a);
    }
    for (int c = 0; c < n_cols; c++) {
      uint32_t r = 0;
      if (cols[c].bad) return 6;           // a label that does not occur exactly twice
      int err = eval(cols[c], pt, p, cur, nxt, &r);
      if (err) return err;
      out[(int64_t)n * n_cols + c] = r;
    }
  }
  return 0;
}

}
