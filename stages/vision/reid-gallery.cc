#include "stages/vision/reid-gallery.h"

#include "common/vpipe-format.h"

#include <algorithm>
#include <ostream>
#include <string_view>
#include <cmath>
#include <limits>
#include <numeric>

namespace vpipe {
namespace reid {

// ---- the assignment -------------------------------------------------------

std::vector<int>
hungarian(const std::vector<float>& cost, int rows, int cols, float forbid)
{
  std::vector<int> out((std::size_t)std::max(rows, 0), -1);
  if (rows <= 0 || cols <= 0) { return out; }
  // Square it: n = rows + cols, so a row may stay unmatched (a dummy
  // column of its own) and so may a column (a dummy row of its own), each
  // at forbid / 2 -- a pair is worth making exactly when its cost is
  // under `forbid`, and a forbidden pair (set far above) never is. The
  // classic O(n^3) shortest-augmenting-path form (potentials u, v;
  // e-maxx's), in double.
  const int n = rows + cols;
  const double alone = 0.5 * (double)forbid;
  const double never = 4.0 * std::max(1.0, (double)forbid) + 4.0;
  auto c = [&](int i, int j) -> double {
    if (i < rows && j < cols) {
      const double v = cost[(std::size_t)i * cols + j];
      return v >= (double)forbid ? never : v;
    }
    if (i < rows) { return j - cols == i ? alone : never; }  // row alone
    if (j < cols) { return j == i - rows ? alone : never; }  // col alone
    return 0.0;                                               // dummies
  };
  const double inf = std::numeric_limits<double>::infinity();
  std::vector<double> u((std::size_t)n + 1, 0.0), v((std::size_t)n + 1, 0.0);
  std::vector<int> p((std::size_t)n + 1, 0), way((std::size_t)n + 1, 0);
  for (int i = 1; i <= n; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<double> minv((std::size_t)n + 1, inf);
    std::vector<char> used((std::size_t)n + 1, 0);
    do {
      used[(std::size_t)j0] = 1;
      const int i0 = p[(std::size_t)j0];
      double delta = inf;
      int j1 = 0;
      for (int j = 1; j <= n; ++j) {
        if (used[(std::size_t)j]) { continue; }
        const double cur = c(i0 - 1, j - 1) - u[(std::size_t)i0] -
                           v[(std::size_t)j];
        if (cur < minv[(std::size_t)j]) {
          minv[(std::size_t)j] = cur;
          way[(std::size_t)j] = j0;
        }
        if (minv[(std::size_t)j] < delta) {
          delta = minv[(std::size_t)j];
          j1 = j;
        }
      }
      for (int j = 0; j <= n; ++j) {
        if (used[(std::size_t)j]) {
          u[(std::size_t)p[(std::size_t)j]] += delta;
          v[(std::size_t)j] -= delta;
        } else {
          minv[(std::size_t)j] -= delta;
        }
      }
      j0 = j1;
    } while (p[(std::size_t)j0] != 0);
    do {
      const int j1 = way[(std::size_t)j0];
      p[(std::size_t)j0] = p[(std::size_t)j1];
      j0 = j1;
    } while (j0 != 0);
  }
  for (int j = 1; j <= cols; ++j) {
    const int i = p[(std::size_t)j] - 1;
    if (i >= 0 && i < rows &&
        cost[(std::size_t)i * cols + (j - 1)] < forbid) {
      out[(std::size_t)i] = j - 1;
    }
  }
  return out;
}

// ---- the gallery ----------------------------------------------------------

Gallery::Gallery(int dim, GalleryOptions opt)
  : _dim(dim), _opt(opt)
{
  _opt.bank_size = std::max(1, _opt.bank_size);
  _opt.max_identities = std::max(1, _opt.max_identities);
}

void
Gallery::clear()
{
  _ids.clear();
  _tracks.clear();
  _next_id = 1;
  _frame = 0;
}

float
Gallery::best_(const Identity& who, const float* f) const
{
  float best = -2.0f;
  for (const auto& b : who.bank) {
    float d = 0.0f;
    for (int c = 0; c < _dim; ++c) { d += b[(std::size_t)c] * f[c]; }
    best = std::max(best, d);
  }
  return best;
}

void
Gallery::remember_(Identity& who, const float* f)
{
  if (!who.bank.empty() && best_(who, f) >= _opt.bank_novelty) { return; }
  if ((int)who.bank.size() >= _opt.bank_size) {
    who.bank.erase(who.bank.begin());   // the oldest leaves
  }
  who.bank.emplace_back(f, f + _dim);
}

Gallery::Identity*
Gallery::find_(std::int64_t id)
{
  for (auto& who : _ids) {
    if (who.id == id) { return &who; }
  }
  return nullptr;
}

std::vector<std::vector<float>>
Gallery::bank(std::int64_t id) const
{
  for (const auto& who : _ids) {
    if (who.id == id) { return who.bank; }
  }
  return {};
}

float
Gallery::similarity(std::int64_t id, const float* feat) const
{
  for (const auto& who : _ids) {
    if (who.id == id) { return best_(who, feat); }
  }
  return -2.0f;
}

void
Gallery::forget_()
{
  if (_opt.forget_after > 0) {
    std::erase_if(_ids, [&](const Identity& who) {
      return _frame - who.last_seen > _opt.forget_after;
    });
  }
  while ((int)_ids.size() > _opt.max_identities) {
    auto it = std::min_element(_ids.begin(), _ids.end(),
                               [](const Identity& a, const Identity& b) {
                                 return a.last_seen < b.last_seen;
                               });
    _ids.erase(it);
  }
  std::erase_if(_tracks, [&](const auto& kv) {
    return _frame - kv.second.last_seen > _opt.track_memory ||
           find_(kv.second.person_id) == nullptr;
  });
}

std::vector<Assignment>
Gallery::assign(const std::vector<Observation>& obs)
{
  ++_frame;
  const std::size_t n = obs.size();
  std::vector<Assignment> out(n);
  std::vector<char> done(n, 0);
  // 1. Known tracks keep their identity; where two boxes claim one, the
  //    closer in appearance keeps it and the other is matched below.
  std::unordered_map<std::int64_t, std::size_t> claimed;   // id -> box
  if (_opt.trust_tracks) {
    for (std::size_t i = 0; i < n; ++i) {
      if (obs[i].track_id < 0) { continue; }
      auto t = _tracks.find(obs[i].track_id);
      if (t == _tracks.end()) { continue; }
      Identity* who = find_(t->second.person_id);
      if (who == nullptr) { continue; }
      const float s = best_(*who, obs[i].feat);
      if (obs[i].may_update && s < _opt.switch_threshold) {
        // Someone else on this track now: the link is broken.
        _tracks.erase(t);
        out[i].track_broken = true;
        continue;
      }
      auto c = claimed.find(who->id);
      if (c != claimed.end()) {
        if (s <= out[c->second].similarity) { continue; }
        done[c->second] = 0;
        const bool broken = out[c->second].track_broken;
        out[c->second] = Assignment{};
        out[c->second].track_broken = broken;
      }
      claimed[who->id] = i;
      done[i] = 1;
      out[i].person_id = who->id;
      out[i].similarity = s;
      out[i].by_track = true;
    }
  }
  // 2. The rest against the identities not present yet, all at once.
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < n; ++i) {
    if (!done[i]) { rows.push_back(i); }
  }
  std::vector<std::size_t> cols;
  for (std::size_t k = 0; k < _ids.size(); ++k) {
    if (!claimed.count(_ids[k].id)) { cols.push_back(k); }
  }
  if (!rows.empty() && !cols.empty()) {
    const int R = (int)rows.size(), C = (int)cols.size();
    std::vector<float> cost((std::size_t)R * C);
    for (int r = 0; r < R; ++r) {
      for (int c = 0; c < C; ++c) {
        cost[(std::size_t)r * C + c] =
            1.0f - best_(_ids[cols[(std::size_t)c]], obs[rows[(std::size_t)r]]
                                                          .feat);
      }
    }
    // A pair at the threshold or past it is forbidden (cost >= forbid).
    const float forbid = 1.0f - _opt.match_threshold +
                         std::numeric_limits<float>::epsilon();
    const std::vector<int> m = hungarian(cost, R, C, forbid);
    for (int r = 0; r < R; ++r) {
      if (m[(std::size_t)r] < 0) { continue; }
      const std::size_t i = rows[(std::size_t)r];
      const Identity& who = _ids[cols[(std::size_t)m[(std::size_t)r]]];
      done[i] = 1;
      out[i].person_id = who.id;
      out[i].similarity = 1.0f - cost[(std::size_t)r * C +
                                      m[(std::size_t)r]];
    }
  }
  // 3. New identities for what is still unmatched and good enough.
  for (std::size_t i = 0; i < n; ++i) {
    if (done[i] || !obs[i].may_update) { continue; }
    Identity who;
    who.id = _next_id++;
    _ids.push_back(std::move(who));
    out[i].person_id = _ids.back().id;
    out[i].similarity = 1.0f;
    out[i].is_new = true;
    done[i] = 1;
  }
  // 4. What was named: seen now, its feature remembered where the crop is
  //    good, its track tied to it.
  for (std::size_t i = 0; i < n; ++i) {
    if (out[i].person_id < 0) { continue; }
    Identity* who = find_(out[i].person_id);
    who->last_seen = _frame;
    ++who->seen;
    if (obs[i].may_update) { remember_(*who, obs[i].feat); }
    out[i].name = who->name;
    if (obs[i].track_id >= 0) {
      _tracks[obs[i].track_id] = TrackEntry{who->id, _frame};
    }
  }
  // Tracks of boxes left unnamed are remembered as alive all the same.
  for (std::size_t i = 0; i < n; ++i) {
    if (out[i].person_id >= 0 || obs[i].track_id < 0) { continue; }
    auto t = _tracks.find(obs[i].track_id);
    if (t != _tracks.end()) { t->second.last_seen = _frame; }
  }
  forget_();
  return out;
}

// ---- persistence ----------------------------------------------------------

namespace {

constexpr char kB64[] =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

// A feature as base64 of its float32 values, little-endian (exact, and a
// fifth of the decimal text).
std::string
b64_of_(const std::vector<float>& f)
{
  const auto* b = reinterpret_cast<const unsigned char*>(f.data());
  const std::size_t n = f.size() * sizeof(float);
  std::string o;
  o.reserve((n + 2) / 3 * 4);
  for (std::size_t i = 0; i < n; i += 3) {
    const unsigned v = (unsigned)b[i] << 16 |
                       (i + 1 < n ? (unsigned)b[i + 1] << 8 : 0u) |
                       (i + 2 < n ? (unsigned)b[i + 2] : 0u);
    o += kB64[(v >> 18) & 63];
    o += kB64[(v >> 12) & 63];
    o += i + 1 < n ? kB64[(v >> 6) & 63] : '=';
    o += i + 2 < n ? kB64[v & 63] : '=';
  }
  return o;
}

bool
floats_of_b64_(std::string_view s, std::vector<float>* f)
{
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') { return c - 'A'; }
    if (c >= 'a' && c <= 'z') { return c - 'a' + 26; }
    if (c >= '0' && c <= '9') { return c - '0' + 52; }
    if (c == '+') { return 62; }
    if (c == '/') { return 63; }
    return -1;
  };
  const std::size_t want = f->size() * sizeof(float);
  auto* out = reinterpret_cast<unsigned char*>(f->data());
  std::size_t at = 0;
  unsigned acc = 0;
  int bits = 0;
  for (char c : s) {
    if (c == '=') { break; }
    const int v = val(c);
    if (v < 0) { return false; }
    acc = acc << 6 | (unsigned)v;
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      if (at >= want) { return false; }
      out[at++] = (unsigned char)((acc >> bits) & 0xFF);
    }
  }
  return at == want;
}

}  // namespace

FlexData
Gallery::identity_flex_(const Identity& who) const
{
  FlexData e = FlexData::make_object();
  auto eo = e.as_object();
  eo.insert("id", FlexData::make_int(who.id));
  if (!who.name.empty()) {
    eo.insert("name", FlexData::make_string(who.name));
  }
  eo.insert("seen", FlexData::make_uint(who.seen));
  FlexData bank = FlexData::make_array();
  auto ba = bank.as_array();
  for (const auto& f : who.bank) {
    ba.push_back(FlexData::make_string(b64_of_(f)));
  }
  eo.insert("bank", std::move(bank));
  return e;
}

FlexData
Gallery::to_flex() const
{
  FlexData d = FlexData::make_object();
  auto o = d.as_object();
  o.insert("format", FlexData::make_string("vpipe.reid-gallery/1"));
  o.insert("dim", FlexData::make_int(_dim));
  o.insert("next_id", FlexData::make_int(_next_id));
  FlexData ids = FlexData::make_array();
  auto ia = ids.as_array();
  for (const auto& who : _ids) { ia.push_back(identity_flex_(who)); }
  o.insert("identities", std::move(ids));
  return d;
}

bool
Gallery::write_json(std::ostream& out) const
{
  // One identity's text at a time: a full gallery's tree and text never
  // exist at once beside its bank.
  out << "{\"format\":\"vpipe.reid-gallery/1\",\"dim\":" << _dim
      << ",\"next_id\":" << _next_id << ",\"identities\":[";
  for (std::size_t i = 0; i < _ids.size(); ++i) {
    if (i > 0) { out << ",\n"; }
    out << identity_flex_(_ids[i]).to_json();
  }
  out << "]}\n";
  return (bool)out;
}

std::uint64_t
Gallery::bytes_for(int dim, const GalleryOptions& opt)
{
  // Every identity's full bank (a feature's vector and its header), its
  // record, and a track's entry each.
  const std::uint64_t feat = (std::uint64_t)dim * 4u + 32u;
  return (std::uint64_t)opt.max_identities *
         ((std::uint64_t)opt.bank_size * feat + 160u);
}

bool
Gallery::from_flex(const FlexData& d, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (!d.is_object()) { return fail("a gallery is a JSON object"); }
  auto o = d.as_object();
  if (!o.contains("format") ||
      o.at("format").as_string("") != "vpipe.reid-gallery/1") {
    return fail("not a vpipe.reid-gallery/1 gallery");
  }
  const int dim = o.contains("dim") ? (int)o.at("dim").as_int(0) : 0;
  if (dim != _dim) {
    return fail(fmt("the gallery's features are {} wide and this model's "
                    "{}: it was made by another model", dim, _dim)());
  }
  std::vector<Identity> ids;
  std::int64_t next = 1;
  if (o.contains("identities")) {
    const FlexData arr = o.at("identities");
    if (!arr.is_array()) { return fail("`identities` is not an array"); }
    auto av = arr.as_array();
    for (std::size_t i = 0; i < av.size(); ++i) {
      const FlexData e = av.at(i);
      if (!e.is_object()) { return fail("an identity is not an object"); }
      auto eo = e.as_object();
      Identity who;
      who.id = eo.contains("id") ? eo.at("id").as_int(0) : 0;
      if (who.id <= 0) { return fail("an identity has no positive `id`"); }
      for (const auto& w : ids) {
        if (w.id == who.id) {
          return fail(fmt("identity {} appears twice", who.id)());
        }
      }
      if (eo.contains("name")) {
        who.name = std::string(eo.at("name").as_string(""));
      }
      who.seen = eo.contains("seen") ? eo.at("seen").as_uint(0) : 0;
      if (eo.contains("bank")) {
        const FlexData bank = eo.at("bank");
        if (!bank.is_array()) {
          return fail(fmt("identity {}'s bank is not an array", who.id)());
        }
        auto ba = bank.as_array();
        for (std::size_t k = 0; k < ba.size(); ++k) {
          const FlexData v = ba.at(k);
          std::vector<float> f((std::size_t)_dim);
          if (v.is_string()) {
            if (!floats_of_b64_(v.as_string(""), &f)) {
              return fail(fmt("identity {}'s feature {} is not base64 of "
                              "{} float32s", who.id, k, _dim)());
            }
          } else if (v.is_array() && (int)v.as_array().size() == _dim) {
            auto va = v.as_array();
            for (int c = 0; c < _dim; ++c) {
              f[(std::size_t)c] = (float)va.at((std::size_t)c).as_real(0.0);
            }
          } else {
            return fail(fmt("identity {}'s feature {} is neither base64 nor "
                            "{} numbers", who.id, k, _dim)());
          }
          double s = 0.0;
          for (float x : f) { s += (double)x * x; }
          // A hand-edited or another tool's feature: normalized again.
          const float inv = (float)(1.0 / std::max(std::sqrt(s), 1e-12));
          for (float& x : f) { x *= inv; }
          who.bank.push_back(std::move(f));
        }
      }
      if ((int)who.bank.size() > _opt.bank_size) {
        who.bank.erase(who.bank.begin(),
                       who.bank.end() - _opt.bank_size);
      }
      next = std::max(next, who.id + 1);
      ids.push_back(std::move(who));
    }
  }
  if (o.contains("next_id")) {
    next = std::max(next, o.at("next_id").as_int(1));
  }
  // A file of more identities than this gallery keeps: its last ones
  // (identities are written oldest first), so the booking holds.
  if ((int)ids.size() > _opt.max_identities) {
    ids.erase(ids.begin(), ids.end() - _opt.max_identities);
  }
  _ids = std::move(ids);
  _tracks.clear();
  _next_id = next;
  _frame = 0;
  return true;
}

}  // namespace reid
}  // namespace vpipe
