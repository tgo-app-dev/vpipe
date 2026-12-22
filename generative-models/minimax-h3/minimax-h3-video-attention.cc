#include "generative-models/minimax-h3/minimax-h3-video-attention.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"

#include "common/vpipe-format.h"

#include <algorithm>
#include <cstring>

namespace vpipe {
namespace genai {
namespace minimax_h3 {

namespace {

bool
fail_(std::string* err, const std::string& what)
{
  if (err != nullptr) { *err = what; }
  return false;
}

// A non-negative integer out of a FlexData number.
bool
int_of_(const FlexData& v, int* out)
{
  if (v.is_int() || v.is_uint()) {
    const std::int64_t i = v.as_int(-1);
    if (i < 0 || i > (1 << 24)) { return false; }
    *out = (int)i;
    return true;
  }
  if (v.is_real()) {
    const double d = v.as_real(-1.0);
    if (d < 0.0 || d > (double)(1 << 24) || d != (double)(int)d) {
      return false;
    }
    *out = (int)d;
    return true;
  }
  return false;
}

}  // namespace

bool
VideoAttention::from_flex(const FlexData& fd, VideoAttention* out,
                          std::string* err)
{
  *out = VideoAttention{};
  if (fd.is_null()) { return true; }
  if (!fd.is_object()) {
    return fail_(err, "video_attention is not an object");
  }
  const FlexData o_fd = fd;
  auto o = o_fd.as_object();
  VideoAttention va;
  if (o.contains("chunks")) {
    if (!int_of_(o.at("chunks"), &va.chunks)) {
      return fail_(err, "video_attention.chunks is not a count");
    }
  }
  if (o.contains("guide")) {
    if (!int_of_(o.at("guide"), &va.guide)) {
      return fail_(err, "video_attention.guide is not a frame count");
    }
  }
  if (o.contains("map") && !o.at("map").is_null()) {
    const FlexData m_fd = o.at("map");
    if (!m_fd.is_array()) {
      return fail_(err, "video_attention.map is not an array of rows");
    }
    auto rows = m_fd.as_array();
    for (std::size_t i = 0; i < rows.size(); ++i) {
      const FlexData r_fd = rows[i];
      if (!r_fd.is_array()) {
        return fail_(err, fmt("video_attention.map row {} is not an "
                              "array", i)());
      }
      auto r = r_fd.as_array();
      std::vector<std::uint8_t> row;
      for (std::size_t j = 0; j < r.size(); ++j) {
        int v = 0;
        if (!int_of_(r[j], &v) || v > 1) {
          return fail_(err, fmt("video_attention.map[{}][{}] is not 0 or "
                                "1", i, j)());
        }
        row.push_back((std::uint8_t)v);
      }
      va.map.push_back(std::move(row));
    }
  }
  if (o.contains("chunk_frames") && !o.at("chunk_frames").is_null()) {
    const FlexData c_fd = o.at("chunk_frames");
    if (!c_fd.is_array()) {
      return fail_(err, "video_attention.chunk_frames is not an array");
    }
    auto a = c_fd.as_array();
    for (std::size_t i = 0; i < a.size(); ++i) {
      int v = 0;
      if (!int_of_(a[i], &v) || v < 1) {
        return fail_(err, fmt("video_attention.chunk_frames[{}] is not a "
                              "positive frame count", i)());
      }
      va.chunk_frames.push_back(v);
    }
  }
  // One spelling at a time, each whole.
  if (!va.map.empty() && (va.chunks > 0 || va.guide > 0)) {
    return fail_(err, "video_attention: give `map` or `chunks` (+ `guide`), "
                      "not both");
  }
  if (va.map.empty() && !va.chunk_frames.empty()) {
    return fail_(err, "video_attention.chunk_frames needs a `map`");
  }
  if (va.map.empty() && va.chunks == 0 && va.guide > 0) {
    return fail_(err, "video_attention.guide needs `chunks`");
  }
  if (va.chunks == 1) {
    return fail_(err, "video_attention.chunks is 1: one chunk is the "
                      "unmasked clip; leave it out");
  }
  const std::size_t n = va.map.size();
  for (std::size_t i = 0; i < n; ++i) {
    if (va.map[i].size() != n) {
      return fail_(err, fmt("video_attention.map is not square: row {} has "
                            "{} entries for {} rows", i, va.map[i].size(),
                            n)());
    }
    if (va.map[i][i] == 0) {
      return fail_(err, fmt("video_attention.map[{}][{}] is 0: a chunk "
                            "always attends itself", i, i)());
    }
  }
  if (o.contains("pins") && !o.at("pins").is_null()) {
    const FlexData p_fd = o.at("pins");
    const std::string pv =
        p_fd.is_string() ? std::string(p_fd.as_string()) : std::string();
    if (pv == "chunk") {
      va.pins_follow = true;
    } else if (pv != "all" && pv != "") {
      return fail_(err, "video_attention.pins is \"all\" (every frame "
                        "attends a pinned picture) or \"chunk\" (a pin "
                        "follows its frame's chunk)");
    }
  }
  if (!va.chunk_frames.empty() && va.chunk_frames.size() != n) {
    return fail_(err, fmt("video_attention.chunk_frames has {} lengths for "
                          "a {}-chunk map", va.chunk_frames.size(), n)());
  }
  *out = std::move(va);
  return true;
}

FlexData
VideoAttention::to_flex() const
{
  FlexData fd = FlexData::make_object();
  auto o = fd.as_object();
  if (pins_follow) {
    o.insert_or_assign("pins", FlexData::make_string("chunk"));
  }
  if (chunks > 0) {
    o.insert_or_assign("chunks", FlexData::make_int(chunks));
    o.insert_or_assign("guide", FlexData::make_int(guide));
  }
  if (!map.empty()) {
    FlexData m = FlexData::make_array();
    auto ma = m.as_array();
    for (const auto& row : map) {
      FlexData r = FlexData::make_array();
      auto ra = r.as_array();
      for (std::uint8_t v : row) { ra.push_back(FlexData::make_int(v)); }
      ma.push_back(std::move(r));
    }
    o.insert_or_assign("map", std::move(m));
    if (!chunk_frames.empty()) {
      FlexData c = FlexData::make_array();
      auto ca = c.as_array();
      for (int v : chunk_frames) { ca.push_back(FlexData::make_int(v)); }
      o.insert_or_assign("chunk_frames", std::move(c));
    }
  }
  return fd;
}

bool
VideoAttention::expand(int frames, std::vector<std::uint8_t>* table,
                       std::string* err) const
{
  table->clear();
  if (!active()) { return true; }
  if (frames <= 0) { return fail_(err, "video_attention: no video frames"); }
  const int n = chunks > 0 ? chunks : (int)map.size();
  if (n > frames) {
    return fail_(err, fmt("video_attention: {} chunks for a clip of {} "
                          "latent frames", n, frames)());
  }
  // Chunk starts, [n + 1].
  std::vector<int> start((std::size_t)n + 1, 0);
  if (!chunk_frames.empty()) {
    for (int k = 0; k < n; ++k) {
      start[(std::size_t)k + 1] = start[(std::size_t)k] +
                                  chunk_frames[(std::size_t)k];
    }
    if (start[(std::size_t)n] != frames) {
      return fail_(err, fmt("video_attention.chunk_frames add up to {} "
                            "latent frames and the clip has {}",
                            start[(std::size_t)n], frames)());
    }
  } else {
    for (int k = 0; k <= n; ++k) {
      start[(std::size_t)k] = (int)((long long)k * frames / n);
    }
  }
  const std::size_t F = (std::size_t)frames;
  table->assign(F * F, 0);
  auto set = [&](int q0, int q1, int k0, int k1) {
    for (int q = q0; q < q1; ++q) {
      std::uint8_t* row = table->data() + (std::size_t)q * F;
      for (int k = k0; k < k1; ++k) { row[k] = 1; }
    }
  };
  if (chunks > 0) {
    for (int k = 0; k < n; ++k) {
      const int a = start[(std::size_t)k], b = start[(std::size_t)k + 1];
      set(a, b, a, b);
      if (k == 0 || guide <= 0) { continue; }
      const int pa = start[(std::size_t)k - 1];
      if (guide > a - pa) {
        table->clear();
        return fail_(err, fmt("video_attention.guide is {} latent frames "
                              "and chunk {} has {}", guide, k - 1,
                              a - pa)());
      }
      // Both ways: the chunk reads its guide, the guide reads the chunk.
      set(a, b, a - guide, a);
      set(a - guide, a, a, b);
    }
    return true;
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      if (map[(std::size_t)i][(std::size_t)j] == 0) { continue; }
      set(start[(std::size_t)i], start[(std::size_t)i + 1],
          start[(std::size_t)j], start[(std::size_t)j + 1]);
    }
  }
  return true;
}

FrameMapSpans
build_frame_map_spans(int seq_len, int video_start, int tokens_per_frame,
                      int frames, const std::vector<std::uint8_t>& table,
                      int bq, int bk)
{
  FrameMapSpans out;
  if (seq_len <= 0 || bq <= 0 || bk <= 0) { return out; }
  const int nq = (seq_len + bq - 1) / bq;
  const int nk = (seq_len + bk - 1) / bk;
  const int tpf = tokens_per_frame;
  const int ve = video_start + frames * tpf;
  const std::size_t F = (std::size_t)frames;
  out.off.reserve((std::size_t)nq + 1);
  out.off.push_back(0);
  // A visited flag per key block, stamped with the query block.
  std::vector<int> stamp((std::size_t)nk, -1);
  std::vector<std::uint8_t> allowed(F, 0);
  std::vector<int> list;
  for (int q = 0; q < nq; ++q) {
    const int r0 = q * bq;
    const int r1 = std::min(seq_len, r0 + bq);
    list.clear();
    const bool all_video = r0 >= video_start && r1 <= ve && tpf > 0;
    if (!all_video) {
      for (int k = 0; k < nk; ++k) { out.blocks.push_back(k); }
      out.off.push_back((int)out.blocks.size());
      continue;
    }
    auto mark = [&](int k0, int k1) {   // key rows [k0, k1)
      if (k1 <= k0) { return; }
      for (int k = k0 / bk; k <= (k1 - 1) / bk; ++k) {
        if (stamp[(std::size_t)k] != q) {
          stamp[(std::size_t)k] = q;
          list.push_back(k);
        }
      }
    };
    // Every key that is not generated video.
    mark(0, video_start);
    mark(ve, seq_len);
    // The key frames any of this block's query frames attend.
    std::fill(allowed.begin(), allowed.end(), 0);
    const int qf0 = (r0 - video_start) / tpf;
    const int qf1 = (r1 - 1 - video_start) / tpf;
    for (int qf = qf0; qf <= qf1; ++qf) {
      const std::uint8_t* row = table.data() + (std::size_t)qf * F;
      for (std::size_t kf = 0; kf < F; ++kf) { allowed[kf] |= row[kf]; }
    }
    for (int kf = 0; kf < frames; ++kf) {
      if (allowed[(std::size_t)kf] == 0) { continue; }
      int kf1 = kf;
      while (kf1 + 1 < frames && allowed[(std::size_t)kf1 + 1] != 0) {
        ++kf1;
      }
      mark(video_start + kf * tpf, video_start + (kf1 + 1) * tpf);
      kf = kf1;
    }
    std::sort(list.begin(), list.end());
    out.blocks.insert(out.blocks.end(), list.begin(), list.end());
    out.off.push_back((int)out.blocks.size());
  }
  return out;
}

std::size_t
frame_map_bytes(const FrameMapSpans& spans, int frames, int pins)
{
  const std::size_t fa = (std::size_t)frames + (std::size_t)std::max(0, pins);
  auto pg = [](std::size_t b) {
    return (std::max<std::size_t>(b, 16) + 16383) / 16384 * 16384;
  };
  return pg(spans.off.size() * sizeof(int)) +
         pg(spans.blocks.size() * sizeof(int)) +
         pg(fa * fa);
}

int
pin_latent_frame(int pixel_frame, int frames)
{
  // The clip's own clock (kRopeFramesPerLatent): latent i holds pixel
  // frames [start i, start i + 1), 1 + 4 + 4 + 4 + 4 a chunk of five.
  int start = 0;
  for (int i = 0; i < frames; ++i) {
    const int next = start + kRopeFramesPerLatent[i % 5];
    if (pixel_frame < next) { return i; }
    start = next;
  }
  return std::max(0, frames - 1);
}

std::vector<std::uint8_t>
with_pins(const std::vector<std::uint8_t>& t, int frames,
          const std::vector<int>& pin_frames)
{
  const std::size_t F = (std::size_t)std::max(frames, 0);
  if (t.size() != F * F || pin_frames.empty()) { return t; }
  const std::size_t P = pin_frames.size(), A = F + P;
  // The frame each extended index stands for.
  std::vector<std::size_t> of(A);
  for (std::size_t i = 0; i < F; ++i) { of[i] = i; }
  for (std::size_t p = 0; p < P; ++p) {
    of[F + p] = (std::size_t)std::max(
        0, std::min(pin_frames[p], (int)F - 1));
  }
  std::vector<std::uint8_t> e(A * A, 0);
  for (std::size_t q = 0; q < A; ++q) {
    for (std::size_t k = 0; k < A; ++k) {
      e[q * A + k] = t[of[q] * F + of[k]];
    }
  }
  return e;
}

std::vector<std::uint8_t>
video_part(const std::vector<std::uint8_t>& t, int frames, int pins)
{
  const std::size_t F = (std::size_t)std::max(frames, 0);
  const std::size_t A = F + (std::size_t)std::max(pins, 0);
  if (t.size() != A * A) { return {}; }
  std::vector<std::uint8_t> v(F * F);
  for (std::size_t q = 0; q < F; ++q) {
    std::memcpy(v.data() + q * F, t.data() + q * A, F);
  }
  return v;
}

std::vector<MapRun>
map_runs(int frames, const std::vector<std::uint8_t>& t)
{
  std::vector<MapRun> runs;
  if (frames <= 0 || t.size() != (std::size_t)frames * frames) {
    return runs;
  }
  auto row = [&](int f) { return t.data() + (std::size_t)f * frames; };
  int f0 = 0;
  while (f0 < frames) {
    int f1 = f0 + 1;
    while (f1 < frames &&
           std::memcmp(row(f1), row(f0), (std::size_t)frames) == 0) {
      ++f1;
    }
    MapRun r;
    r.f0 = f0;
    r.f1 = f1;
    const std::uint8_t* a = row(f0);
    for (int k = 0; k < frames;) {
      if (a[k] == 0) { ++k; continue; }
      int e = k + 1;
      while (e < frames && a[e] != 0) { ++e; }
      r.keys.emplace_back(k, e);
      r.key_frames += e - k;
      k = e;
    }
    for (int k = 0; k < f0; ++k) { r.before += a[k] != 0 ? 1 : 0; }
    runs.push_back(std::move(r));
    f0 = f1;
  }
  return runs;
}

}  // namespace minimax_h3
}  // namespace genai
}  // namespace vpipe
