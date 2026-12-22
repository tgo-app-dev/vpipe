// MiniMax-H3's VIDEO TOKEN ATTENTION MAP (minimax-h3-video-attention.h):
// which generated latent frames attend which, every other row dense.
//
// Three layers, each against something independent of it:
//   - the map's spelling and its expansion, and the block list the
//     kernels walk, against brute force over every pair;
//   - both steel kernels' frame-map test (has_spans + 312) against a CPU
//     softmax over the allowed keys, an all-attended map against the
//     dense kernel bit for bit, and a dispatch cut in two bands (the
//     banded forward's) against the whole one bit for bit;
//   - the denoise loop on a synthetic DiT (no checkpoint): a map that
//     attends everything is the dense clip bit for bit, whole and banded;
//     a real map is the same banded and whole, and moves the clip.

#include "minitest.h"
#include "minimax-h3-synthetic.h"
#include "tp-pair-channel.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/session.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-denoise.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-video-attention.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"

#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using namespace vpipe::metal_compute;
namespace h3p = vpipe::genai::minimax_h3;

namespace {

namespace fs = std::filesystem;

std::vector<std::uint8_t>
expand_(const h3p::VideoAttention& va, int frames, std::string* err = nullptr)
{
  std::vector<std::uint8_t> t;
  std::string e;
  if (!va.expand(frames, &t, &e)) {
    if (err != nullptr) { *err = e; }
    t.clear();
  }
  return t;
}

h3p::VideoAttention
parse_(const char* json, std::string* err = nullptr)
{
  h3p::VideoAttention va;
  std::string e;
  if (!h3p::VideoAttention::from_flex(FlexData::from_json(json), &va, &e)) {
    if (err != nullptr) { *err = e; }
    return h3p::VideoAttention{};
  }
  return va;
}

bool
refused_(const char* json)
{
  std::string e;
  h3p::VideoAttention va;
  return !h3p::VideoAttention::from_flex(FlexData::from_json(json), &va, &e)
         && !e.empty();
}

// ---- the kernels ----------------------------------------------------

// The rows before the video: 8 of prompt, then room for two pinned
// pictures of a frame each (rows [kPinRow, kPinRow + 2 kTpf)) -- global
// rows unless an arm says they follow the map.
constexpr int kFrames = 25, kTpf = 16, kPinRow = 8, kText = 8 + 2 * kTpf;
constexpr int kHeads = 2, kDim = 128;
constexpr int kSeq = kText + kFrames * kTpf;

struct P {
  int B, H, D, qL, kL, gqa_factor;
  float scale;
  int NQ, NK, NQ_aligned, NK_aligned, qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

std::uint16_t
to_bf16_(float v)
{
  std::uint32_t u;
  std::memcpy(&u, &v, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float
from_bf16_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

double
rel_l2_(const std::vector<float>& a, const std::vector<float>& b)
{
  if (a.size() != b.size() || a.empty()) { return -1.0; }
  double d = 0.0, n = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    d += ((double)a[i] - b[i]) * ((double)a[i] - b[i]);
    n += (double)b[i] * b[i];
  }
  return n > 0.0 ? std::sqrt(d / n) : std::sqrt(d);
}

// Whether query row r attends key row c under `table` ([frames + pins]
// square: rows [kPinRow, + pins kTpf) the pinned frames past the video's).
bool
allows_(const std::vector<std::uint8_t>& table, int r, int c, int pins = 0)
{
  const int ve = kText + kFrames * kTpf;
  const int pe = kPinRow + pins * kTpf;
  auto frame = [&](int x) {
    if (x >= kText && x < ve) { return (x - kText) / kTpf; }
    if (x >= kPinRow && x < pe) { return kFrames + (x - kPinRow) / kTpf; }
    return -1;
  };
  const int qf = frame(r), kf = frame(c);
  if (qf < 0 || kf < 0) { return true; }
  return table[(std::size_t)qf * (std::size_t)(kFrames + pins) +
               (std::size_t)kf] != 0;
}

// q/k/v [seq, H, D] (bf16-rounded floats); the masked softmax in double.
std::vector<float>
reference_(const std::vector<float>& q, const std::vector<float>& k,
           const std::vector<float>& v,
           const std::vector<std::uint8_t>& table, int pins = 0)
{
  std::vector<float> o((std::size_t)kSeq * kHeads * kDim, 0.0f);
  const double sc = 1.0 / std::sqrt((double)kDim);
  std::vector<double> s((std::size_t)kSeq);
  for (int h = 0; h < kHeads; ++h) {
    for (int r = 0; r < kSeq; ++r) {
      double mx = -1e300;
      for (int c = 0; c < kSeq; ++c) {
        if (!allows_(table, r, c, pins)) {
          s[(std::size_t)c] = -1e300;
          continue;
        }
        double d = 0.0;
        for (int i = 0; i < kDim; ++i) {
          d += (double)q[((std::size_t)r * kHeads + h) * kDim + i] *
               (double)k[((std::size_t)c * kHeads + h) * kDim + i];
        }
        s[(std::size_t)c] = d * sc;
        mx = std::max(mx, d * sc);
      }
      double sum = 0.0;
      for (int c = 0; c < kSeq; ++c) {
        s[(std::size_t)c] = s[(std::size_t)c] <= -1e299
                                ? 0.0
                                : std::exp(s[(std::size_t)c] - mx);
        sum += s[(std::size_t)c];
      }
      for (int i = 0; i < kDim; ++i) {
        double a = 0.0;
        for (int c = 0; c < kSeq; ++c) {
          a += s[(std::size_t)c] *
               (double)v[((std::size_t)c * kHeads + h) * kDim + i];
        }
        o[((std::size_t)r * kHeads + h) * kDim + i] = (float)(a / sum);
      }
    }
  }
  return o;
}

struct Arm {
  bool ran = false;
  std::vector<float> out;
  std::size_t visited = 0, dense = 0;
};

// One attention on `lib`'s bd128 bf16 entry at bq x bk: masked by
// `table` (has_spans + the frame map), or dense where `table` is null.
// `bands` > 1 cuts the query rows into that many dispatches of whole
// query blocks, each binding the list and the map from its first row --
// the banded forward's way.
Arm
run_(MetalCompute* mc, ComputeLibrary& lib, const char* name, int bq, int bk,
     const std::vector<std::uint8_t>* table, const std::vector<float>& q,
     const std::vector<float>& k, const std::vector<float>& v, int bands = 1,
     int pins = 0)
{
  Arm a;
  if (!lib.valid()) { return a; }
  const bool masked = table != nullptr;
  const std::size_t n = (std::size_t)kHeads * kSeq * kDim;
  SharedBuffer qb = mc->make_shared_buffer(n * 2);
  SharedBuffer kb = mc->make_shared_buffer(n * 2);
  SharedBuffer vb = mc->make_shared_buffer(n * 2);
  SharedBuffer ob = mc->make_shared_buffer(n * 2);
  if (qb.empty() || kb.empty() || vb.empty() || ob.empty()) { return a; }
  auto pack = [&](const std::vector<float>& src, SharedBuffer& dst) {
    auto* o = static_cast<std::uint16_t*>(dst.contents());
    for (int h = 0; h < kHeads; ++h) {
      for (int s = 0; s < kSeq; ++s) {
        for (int c = 0; c < kDim; ++c) {
          o[((std::size_t)h * kSeq + s) * kDim + c] =
              to_bf16_(src[((std::size_t)s * kHeads + h) * kDim + c]);
        }
      }
    }
  };
  pack(q, qb); pack(k, kb); pack(v, vb);
  std::memset(ob.contents(), 0, ob.byte_size());

  h3p::FrameMapSpans bs;
  SharedBuffer off, blk, tab, bnd;
  if (masked) {
    bs = h3p::build_frame_map_spans(
        kSeq, kText, kTpf, kFrames,
        pins > 0 ? h3p::video_part(*table, kFrames, pins) : *table, bq, bk);
    off = mc->make_shared_buffer(bs.off.size() * 4);
    blk = mc->make_shared_buffer(std::max<std::size_t>(16,
                                                       bs.blocks.size() * 4));
    tab = mc->make_shared_buffer(table->size());
    bnd = mc->make_shared_buffer(16);
    if (off.empty() || blk.empty() || tab.empty() || bnd.empty()) {
      return a;
    }
    std::memcpy(off.contents(), bs.off.data(), bs.off.size() * 4);
    std::memcpy(blk.contents(), bs.blocks.data(), bs.blocks.size() * 4);
    std::memcpy(tab.contents(), table->data(), table->size());
    a.visited = bs.blocks.size();
  }
  const int NQ = (kSeq + bq - 1) / bq, NK = (kSeq + bk - 1) / bk;
  a.dense = (std::size_t)NQ * NK;
  if (!masked) { a.visited = a.dense; }

  // Bands of whole query blocks; the last takes the rest.
  const int per = std::max(1, NQ / std::max(1, bands));
  CommandStream cs = mc->make_command_stream();
  ComputeEncoder enc = cs.begin_compute();
  std::vector<SharedBuffer> keep;
  for (int qb0 = 0; qb0 < NQ; qb0 += per) {
    const int qb1 = (qb0 + per >= NQ || qb0 + 2 * per > NQ) ? NQ : qb0 + per;
    const int r0 = qb0 * bq;
    const int rows = std::min(kSeq, qb1 * bq) - r0;
    FunctionConstants fc;
    fc.set_bool(200, (rows % bq) == 0).set_bool(201, (kSeq % bk) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, masked).set_bool(312, masked)
        .set_bool(313, masked && pins > 0);
    ComputeFunction fn = lib.function(name, fc);
    if (!fn.valid()) { return a; }
    SharedBuffer pb = mc->make_shared_buffer(sizeof(P));
    if (pb.empty()) { return a; }
    auto* p = static_cast<P*>(pb.contents());
    p->B = 1; p->H = kHeads; p->D = kDim;
    p->qL = rows; p->kL = kSeq;
    p->gqa_factor = 1;
    p->scale = 1.0f / std::sqrt((float)kDim);
    p->NQ = (rows + bq - 1) / bq; p->NK = NK;
    p->NQ_aligned = rows / bq; p->NK_aligned = kSeq / bk;
    p->qL_rem = rows - p->NQ_aligned * bq;
    p->kL_rem = kSeq - p->NK_aligned * bk;
    p->qL_off = 0;
    const std::int64_t hm[3] = {(std::int64_t)kHeads * kSeq * kDim,
                                (std::int64_t)kSeq * kDim, kDim};
    for (int i = 0; i < 3; ++i) {
      p->Q_strides[i] = hm[i]; p->K_strides[i] = hm[i];
      p->V_strides[i] = hm[i]; p->O_strides[i] = hm[i];
    }
    enc.set_function(fn);
    enc.set_buffer(0, qb, (std::size_t)r0 * kDim * 2);
    enc.set_buffer(1, kb); enc.set_buffer(2, vb);
    enc.set_buffer(3, ob, (std::size_t)r0 * kDim * 2);
    enc.set_buffer(4, pb);
    if (masked) {
      const int sp[5] = {kText, kTpf, kFrames, 0, 0};
      enc.set_buffer(8, off, (std::size_t)qb0 * 4);
      enc.set_buffer(9, blk);
      enc.set_constant_bytes(10, sp, sizeof(sp));
      enc.set_buffer(11, bnd);
      enc.set_buffer(23, tab);
      enc.set_constant(24, r0);
      const int pin[2] = {kPinRow, pins};
      enc.set_constant_bytes(25, pin, sizeof(pin));
    }
    enc.dispatch({32 * (unsigned)(qb1 - qb0), 4 * (unsigned)kHeads, 1},
                 {32, 4, 1});
    keep.push_back(std::move(pb));
    if (qb1 == NQ) { break; }
  }
  enc.end();
  std::string cerr;
  if (!cs.commit().wait_ok(&cerr)) { return a; }
  const auto* o = static_cast<const std::uint16_t*>(ob.contents());
  a.out.resize((std::size_t)kSeq * kHeads * kDim);
  for (int h = 0; h < kHeads; ++h) {
    for (int s = 0; s < kSeq; ++s) {
      for (int c = 0; c < kDim; ++c) {
        a.out[((std::size_t)s * kHeads + h) * kDim + c] =
            from_bf16_(o[((std::size_t)h * kSeq + s) * kDim + c]);
      }
    }
  }
  a.ran = true;
  return a;
}

// ---- the synthetic DiT ----------------------------------------------

const int kLt = 13, kLh = 16, kLw = 16;     // 49 frames of 8 x 8 cells
const int kRpf = (kLh / 2) * (kLw / 2);

std::vector<float>
noise_(std::size_t n, std::uint64_t seed)
{
  std::vector<float> v(n);
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  for (float& x : v) { x = nd(g); }
  return v;
}

struct Rig {
  Session sess;
  MetalCompute* mc = nullptr;
  fs::path file;
  MetalMiniMaxH3Transformer::Config cfg;
  std::unique_ptr<MetalMiniMaxH3Transformer> model;
  SharedBuffer text;
  int naud = 0;
  h3p::PackedLayout L;
  std::vector<float> vnoise, anoise;

  bool
  load(const std::function<void(MetalMiniMaxH3Transformer::Config&)>& tweak =
           nullptr)
  {
    mc = sess.metal_compute();
    if (mc == nullptr) { return false; }
    file = fs::temp_directory_path() /
           ("vpipe-h3-vmap-" + std::to_string(::getpid()) + ".safetensors");
    std::string err;
    if (!h3_synthetic::write_synthetic_(file) ||
        !MetalMiniMaxH3Transformer::config_from_json(file.string(), cfg,
                                                     &err)) {
      std::printf("  %s\n", err.c_str());
      return false;
    }
    if (tweak) { tweak(cfg); }
    model = MetalMiniMaxH3Transformer::load(file.string(), mc, cfg, false,
                                            {});
    if (model == nullptr) { return false; }
    model->set_gemm_route(MetalMiniMaxH3Transformer::GemmRoute::kSteelBm32);
    naud = h3p::audio_latent_num_frames(4 * (kLt - 1) + 1);
    text = mc->make_shared_buffer((std::size_t)8 * cfg.text_dim * 2);
    const auto t = noise_((std::size_t)8 * cfg.text_dim, 1);
    for (std::size_t i = 0; i < t.size(); ++i) {
      static_cast<std::uint16_t*>(text.contents())[i] =
          genai::train::f32_to_bf16(t[i]);
    }
    if (!h3p::build_packed_sequence(std::vector<int>(8, h3p::kTextTag), kLt,
                                    kLh, kLw, naud, 2, 2,
                                    h3p::kAudioChannels, {}, &L)) {
      return false;
    }
    vnoise = noise_((std::size_t)kLt * kRpf * cfg.video_patch_elems(), 2);
    anoise = noise_((std::size_t)2 * naud * cfg.audio_channels, 3);
    return true;
  }
  ~Rig()
  {
    std::error_code ec;
    fs::remove(file, ec);
  }
  // PINNED PICTURES: the layout with a guide of one latent frame a pin
  // after the clip's own rows (generate-video's), their pictures noise,
  // and the layouts their releases run (plan_pin_releases).
  std::vector<PinHold> pins;
  std::vector<float> pics;
  std::vector<h3p::PackedLayout> held;
  std::vector<LayoutChange> changes;
  bool
  pin(const std::vector<PinHold>& ps)
  {
    pins = ps;
    auto pack = [&](const std::vector<h3p::Guide>& gs, h3p::PackedLayout* o) {
      return h3p::build_packed_sequence(std::vector<int>(8, h3p::kTextTag),
                                        kLt, kLh, kLw, naud, 2, 2,
                                        h3p::kAudioChannels, {}, o, gs);
    };
    std::vector<h3p::Guide> gs;
    for (const PinHold& p : ps) { gs.push_back({p.frame, 1, 0}); }
    if (!pack(gs, &L)) {
      std::printf("  the pinned layout did not pack\n");
      return false;
    }
    pics = noise_((std::size_t)ps.size() * kRpf * cfg.video_patch_elems(),
                  4);
    if (!plan_pin_releases(ps, {}, kRpf, L, pack, &held, &changes)) {
      std::printf("  the pins' releases did not pack\n");
      return false;
    }
    return true;
  }
  // Two Euler steps; the video out. `band` 0 whole, else the band rows.
  bool
  run(const h3p::VideoAttention& va, int band, std::vector<float>* out,
      std::string* err = nullptr)
  {
    if (band > 0) {
      ::setenv("VPIPE_H3_BAND_ROWS", std::to_string(band).c_str(), 1);
    } else {
      ::setenv("VPIPE_H3_BAND_ROWS", "0", 1);
    }
    std::string e;
    const bool ok = run_on(model.get(), va, out, &e);
    ::unsetenv("VPIPE_H3_BAND_ROWS");
    if (err != nullptr) { *err = e; }
    else if (!ok) { std::printf("  %s\n", e.c_str()); }
    return ok;
  }
  // The same two steps on `m` (this rig's model, or a rank of it), the
  // band as the environment already says: safe from two threads at once.
  bool
  run_on(MetalMiniMaxH3Transformer* m, const h3p::VideoAttention& va,
         std::vector<float>* out, std::string* err) const
  {
    std::vector<float> v = pics, a = anoise;
    v.insert(v.end(), vnoise.begin(), vnoise.end());
    DenoiseRequest q;
    q.dit = m;
    q.layout = &L;
    q.layout_changes = changes;
    q.pins = pins;
    q.text = &text;
    q.video = v.data();
    q.audio = a.data();
    q.video_grid_h = kLh / 2;
    q.video_grid_w = kLw / 2;
    q.video_sigmas = {1.0, 0.6, 0.0};
    q.audio_sigmas = {1.0, 0.6, 0.0};
    q.num_steps = 2;
    q.video_attention = va;
    const bool ok = denoise(q, err);
    *out = std::vector<float>(v.begin() + (std::ptrdiff_t)pics.size(),
                              v.end());
    return ok;
  }
};

bool
same_(const std::vector<float>& a, const std::vector<float>& b)
{
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

}  // namespace

TEST(minimax_h3_video_attention, it_is_listed)
{
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_VIDEO_ATTENTION) ==
              "minimax-h3-video-attention/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-video-attention/1"));
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_TENSOR_PARALLEL_VIDEO_ATTENTION)
              == "tensor-parallel-video-attention/1");
  EXPECT_TRUE(host_has_feature("tensor-parallel-video-attention/1"));
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_TENSOR_PARALLEL_SPARK_ATTN) ==
              "tensor-parallel-spark-attn/1");
  EXPECT_TRUE(host_has_feature("tensor-parallel-spark-attn/1"));
}

TEST(minimax_h3_video_attention, the_shorthand_is_chunks_sharing_guides)
{
  const h3p::VideoAttention va = parse_("{\"chunks\": 3, \"guide\": 2}");
  ASSERT_TRUE(va.active());
  const auto t = expand_(va, 13);   // chunks [0,4) [4,8) [8,13)
  ASSERT_TRUE(t.size() == 169);
  if (t.size() != 169) { return; }
  auto at = [&](int q, int k) { return t[(std::size_t)q * 13 + k] != 0; };
  int on = 0;
  for (int q = 0; q < 13; ++q) {
    for (int k = 0; k < 13; ++k) {
      const int cq = q < 4 ? 0 : (q < 8 ? 1 : 2);
      const int ck = k < 4 ? 0 : (k < 8 ? 1 : 2);
      bool want = cq == ck;
      // The guide of chunk c: the last 2 frames of chunk c - 1, both ways.
      if (cq == 1 && (k == 2 || k == 3)) { want = true; }
      if (ck == 1 && (q == 2 || q == 3)) { want = true; }
      if (cq == 2 && (k == 6 || k == 7)) { want = true; }
      if (ck == 2 && (q == 6 || q == 7)) { want = true; }
      EXPECT_TRUE(at(q, k) == want);
      on += at(q, k);
    }
  }
  std::printf("[vmap] 3 chunks + guide 2 over 13 frames: %d of 169 pairs\n",
              on);
  // Round trip through the beat.
  h3p::VideoAttention back;
  std::string e;
  ASSERT_TRUE(h3p::VideoAttention::from_flex(va.to_flex(), &back, &e));
  EXPECT_TRUE(expand_(back, 13) == t);
}

TEST(minimax_h3_video_attention, a_map_reaches_chunks_far_from_its_own)
{
  // Five chunks; the last also attends the first (a keyframe group).
  const h3p::VideoAttention va = parse_(
      "{\"map\": [[1,1,0,0,0],[1,1,1,0,0],[0,1,1,1,0],[0,0,1,1,1],"
      "[1,0,0,1,1]], \"chunk_frames\": [3,2,4,2,4]}");
  ASSERT_TRUE(va.active());
  const auto t = expand_(va, 15);
  ASSERT_TRUE(t.size() == 225);
  if (t.size() != 225) { return; }
  const int st[6] = {0, 3, 5, 9, 11, 15};
  auto chunk = [&](int f) { int c = 0; while (f >= st[c + 1]) { ++c; }
                            return c; };
  const int m[5][5] = {{1,1,0,0,0},{1,1,1,0,0},{0,1,1,1,0},{0,0,1,1,1},
                       {1,0,0,1,1}};
  for (int q = 0; q < 15; ++q) {
    for (int k = 0; k < 15; ++k) {
      EXPECT_TRUE((t[(std::size_t)q * 15 + k] != 0) ==
                  (m[chunk(q)][chunk(k)] != 0));
    }
  }
  // Equal runs when no lengths are given: 15 / 5.
  const auto u = expand_(parse_("{\"map\": [[1,0],[1,1]]}"), 7);
  ASSERT_TRUE(u.size() == 49);
  if (u.size() == 49) {
    EXPECT_TRUE(u[0 * 7 + 3] == 0 && u[3 * 7 + 0] == 1);   // [0,3) [3,7)
    EXPECT_TRUE(u[2 * 7 + 2] == 1 && u[2 * 7 + 3] == 0);
  }
}

TEST(minimax_h3_video_attention, a_malformed_map_is_refused_by_name)
{
  EXPECT_TRUE(refused_("{\"map\": [[1,0],[0,0]]}"));          // diagonal
  EXPECT_TRUE(refused_("{\"map\": [[1,0,1],[0,1]]}"));        // not square
  EXPECT_TRUE(refused_("{\"map\": [[1,2],[0,1]]}"));          // not 0/1
  EXPECT_TRUE(refused_("{\"chunks\": 2, \"map\": [[1]]}"));   // both
  EXPECT_TRUE(refused_("{\"guide\": 3}"));                    // no chunks
  EXPECT_TRUE(refused_("{\"chunks\": 1}"));
  EXPECT_TRUE(refused_("{\"chunk_frames\": [2, 3]}"));        // no map
  EXPECT_TRUE(refused_("{\"map\": [[1,0],[0,1]], \"chunk_frames\": [2]}"));
  EXPECT_TRUE(refused_("[1, 2]"));
  // Fits or not: lengths that do not add up, a guide past its chunk, more
  // chunks than frames.
  std::string e;
  EXPECT_TRUE(expand_(parse_("{\"map\": [[1,0],[0,1]], "
                             "\"chunk_frames\": [2, 3]}"), 6, &e).empty());
  EXPECT_TRUE(e.find("add up") != std::string::npos);
  EXPECT_TRUE(expand_(parse_("{\"chunks\": 3, \"guide\": 5}"), 12, &e)
                  .empty());
  EXPECT_TRUE(expand_(parse_("{\"chunks\": 9}"), 4, &e).empty());
  // Inactive is not an error.
  h3p::VideoAttention va;
  EXPECT_TRUE(h3p::VideoAttention::from_flex(FlexData::make_null(), &va,
                                             &e));
  EXPECT_TRUE(!va.active());
}

TEST(minimax_h3_video_attention, the_block_list_is_every_block_a_row_needs)
{
  const auto t = expand_(parse_(
      "{\"map\": [[1,1,0,0],[1,1,0,0],[0,0,1,0],[1,0,1,1]], "
      "\"chunk_frames\": [5,7,6,7]}"), kFrames);
  ASSERT_TRUE(!t.empty());
  if (t.empty()) { return; }
  for (int bq : {32, 64}) {
    const int bk = bq / 2;
    const h3p::FrameMapSpans sp = h3p::build_frame_map_spans(
        kSeq, kText, kTpf, kFrames, t, bq, bk);
    const int nq = (kSeq + bq - 1) / bq, nk = (kSeq + bk - 1) / bk;
    ASSERT_TRUE((int)sp.off.size() == nq + 1);
    bool exact = true;
    for (int q = 0; q < nq && exact; ++q) {
      std::set<int> want;
      for (int r = q * bq; r < std::min(kSeq, (q + 1) * bq); ++r) {
        for (int c = 0; c < kSeq; ++c) {
          if (allows_(t, r, c)) { want.insert(c / bk); }
        }
      }
      std::vector<int> got(sp.blocks.begin() + sp.off[(std::size_t)q],
                           sp.blocks.begin() + sp.off[(std::size_t)q + 1]);
      exact = std::vector<int>(want.begin(), want.end()) == got;
      if (!exact) { std::printf("  query block %d differs\n", q); }
    }
    EXPECT_TRUE(exact);
    std::printf("[vmap] %dx%d: %zu of %d key blocks\n", bq, bk,
                sp.blocks.size(), nq * nk);
    EXPECT_TRUE((int)sp.blocks.size() < nq * nk);
  }
}

TEST(minimax_h3_video_attention, both_kernels_mask_by_the_frame_map)
{
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  // Chunks with neighbours, and the last reading the first (a keyframe
  // group outside its own run): the frame map's reason to exist.
  const auto t = expand_(parse_(
      "{\"map\": [[1,1,0,0],[1,1,1,0],[0,1,1,0],[1,0,1,1]], "
      "\"chunk_frames\": [5,7,6,7]}"), kFrames);
  ASSERT_TRUE(!t.empty());
  if (t.empty()) { return; }
  const std::vector<std::uint8_t> all((std::size_t)kFrames * kFrames, 1);
  const std::size_t n = (std::size_t)kSeq * kHeads * kDim;
  std::vector<float> q(n), k(n), v(n);
  for (std::size_t i = 0; i < n; ++i) {
    q[i] = from_bf16_(to_bf16_(std::sin((float)i * 0.013f) * 0.5f));
    k[i] = from_bf16_(to_bf16_(std::cos((float)i * 0.017f) * 0.5f));
    v[i] = from_bf16_(to_bf16_(std::sin((float)i * 0.007f + 1.3f) * 0.5f));
  }
  const std::vector<float> want = reference_(q, k, v, t);
  const std::vector<float> want_dense = reference_(q, k, v, all);

  ComputeLibrary alu = mc->load_library("attn_steel");
  ComputeLibrary nax = mc->load_library("attn_steel_nax");
  struct K { ComputeLibrary* lib; const char* name; int bq, bk; };
  std::vector<K> ks = {{&alu, "attn_steel_h_bd128_bf16", 32, 16}};
  if (mc->supports_matrix_cores()) {
    ks.push_back({&nax, "attn_steel_nax_h_bd128_bf16", 64, 32});
  } else {
    std::printf("[vmap] no matrix cores -- NAX arm SKIPPED\n");
  }
  for (const K& kk : ks) {
    const Arm m = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, &t, q, k, v);
    const Arm m2 = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, &t, q, k, v, 3);
    const Arm d = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, nullptr, q, k, v);
    const Arm f = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, &all, q, k, v);
    ASSERT_TRUE(m.ran && m2.ran && d.ran && f.ran);
    if (!(m.ran && m2.ran && d.ran && f.ran)) { return; }
    const double r = rel_l2_(m.out, want);
    const double rd = rel_l2_(m.out, want_dense);
    std::printf("[vmap] %dx%d: masked %.3e from its reference (%.3e from "
                "dense), %zu of %zu key blocks; banded == whole %s; full "
                "map == dense %s\n", kk.bq, kk.bk, r, rd, m.visited, m.dense,
                same_(m2.out, m.out) ? "yes" : "NO",
                same_(f.out, d.out) ? "yes" : "NO");
    EXPECT_TRUE(r >= 0.0 && r < 0.01);
    EXPECT_TRUE(rd > 0.05);              // the mask does something
    EXPECT_TRUE(m.visited < m.dense);
    EXPECT_TRUE(same_(m2.out, m.out));
    EXPECT_TRUE(same_(f.out, d.out));
    // PINNED PICTURES FOLLOWING THEIR CHUNK: rows [kPinRow, + 2 kTpf) are
    // copies of latent frames 2 and 20 in the map -- masked as those
    // frames are, both as queries and as keys -- whole and in bands.
    const std::vector<std::uint8_t> tp = h3p::with_pins(t, kFrames, {2, 20});
    const std::vector<float> want_p = reference_(q, k, v, tp, 2);
    const Arm p = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, &tp, q, k, v, 1,
                       2);
    const Arm p3 = run_(mc, *kk.lib, kk.name, kk.bq, kk.bk, &tp, q, k, v, 3,
                        2);
    ASSERT_TRUE(p.ran && p3.ran);
    if (!(p.ran && p3.ran)) { return; }
    const double rp = rel_l2_(p.out, want_p);
    const double rpm = rel_l2_(p.out, want);
    std::printf("[vmap] %dx%d pins following: %.3e from their reference "
                "(%.3e from the pins attended by all); banded == whole %s\n",
                kk.bq, kk.bk, rp, rpm, same_(p3.out, p.out) ? "yes" : "NO");
    EXPECT_TRUE(rp >= 0.0 && rp < 0.01);
    EXPECT_TRUE(rpm > 0.01);             // the pins' mask does something
    EXPECT_TRUE(same_(p3.out, p.out));
  }
}

TEST(minimax_h3_video_attention, a_pin_is_a_copy_of_its_frame)
{
  // H3's clock: a chunk of five latents is 1 + 4 + 4 + 4 + 4 frames.
  EXPECT_TRUE(h3p::pin_latent_frame(0, 13) == 0);
  EXPECT_TRUE(h3p::pin_latent_frame(1, 13) == 1);
  EXPECT_TRUE(h3p::pin_latent_frame(4, 13) == 1);
  EXPECT_TRUE(h3p::pin_latent_frame(5, 13) == 2);
  EXPECT_TRUE(h3p::pin_latent_frame(16, 13) == 4);
  EXPECT_TRUE(h3p::pin_latent_frame(17, 13) == 5);
  EXPECT_TRUE(h3p::pin_latent_frame(18, 13) == 6);
  EXPECT_TRUE(h3p::pin_latent_frame(42, 13) == 12);
  EXPECT_TRUE(h3p::pin_latent_frame(99, 13) == 12);
  // The 15 s clip: 362 frames, 107 latents; frame 300 is latent 88.
  EXPECT_TRUE(h3p::pin_latent_frame(300, 107) == 88);
  EXPECT_TRUE(h3p::pin_latent_frame(361, 107) == 106);
  const auto t = expand_(parse_("{\"chunks\": 3, \"guide\": 1}"), 9);
  ASSERT_TRUE(t.size() == 81);
  const auto e = h3p::with_pins(t, 9, {1, 7});
  ASSERT_TRUE(e.size() == 121);
  bool rows = true, cols = true, pp = true;
  for (int f = 0; f < 9; ++f) {
    rows = rows && e[(std::size_t)9 * 11 + (std::size_t)f] == t[9 + (std::size_t)f];
    cols = cols && e[(std::size_t)f * 11 + 10] == t[(std::size_t)f * 9 + 7];
  }
  pp = e[(std::size_t)9 * 11 + 10] == t[1 * 9 + 7] &&
       e[(std::size_t)10 * 11 + 9] == t[7 * 9 + 1] &&
       e[(std::size_t)9 * 11 + 9] == 1;
  EXPECT_TRUE(rows && cols && pp);
  EXPECT_TRUE(h3p::video_part(e, 9, 2) == t);
  EXPECT_TRUE(h3p::with_pins(t, 9, {}) == t);
  // The spelling.
  EXPECT_TRUE(parse_("{\"chunks\": 2, \"pins\": \"chunk\"}").pins_follow);
  EXPECT_FALSE(parse_("{\"chunks\": 2, \"pins\": \"all\"}").pins_follow);
  EXPECT_TRUE(refused_("{\"chunks\": 2, \"pins\": \"some\"}"));
  const auto rt = parse_("{\"chunks\": 2, \"pins\": \"chunk\"}");
  h3p::VideoAttention back;
  std::string why;
  EXPECT_TRUE(h3p::VideoAttention::from_flex(rt.to_flex(), &back, &why) &&
              back.pins_follow && back.chunks == 2);
}

TEST(minimax_h3_video_attention, a_full_map_is_the_dense_clip)
{
  Rig rig;
  ASSERT_TRUE(rig.load());
  if (rig.model == nullptr) { return; }
  std::printf("[vmap] synthetic clip: %d rows, %d video\n", rig.L.seq_len,
              rig.L.num_video_rows);
  const h3p::VideoAttention none;
  const h3p::VideoAttention full = parse_("{\"map\": [[1,1],[1,1]]}");
  const h3p::VideoAttention chunks =
      parse_("{\"chunks\": 3, \"guide\": 2}");
  std::vector<float> d0, d1, f0, f1, c0, c1;
  ASSERT_TRUE(rig.run(none, 0, &d0));
  ASSERT_TRUE(rig.run(none, 128, &d1));
  ASSERT_TRUE(rig.run(full, 0, &f0));
  ASSERT_TRUE(rig.run(full, 128, &f1));
  ASSERT_TRUE(rig.run(chunks, 0, &c0));
  ASSERT_TRUE(rig.run(chunks, 128, &c1));
  const double moved = rel_l2_(c0, d0);
  std::printf("[vmap] dense banded == whole %s; full map == dense %s / %s; "
              "chunks banded == whole %s, %.3e from dense\n",
              same_(d1, d0) ? "yes" : "NO", same_(f0, d0) ? "yes" : "NO",
              same_(f1, d1) ? "yes" : "NO", same_(c1, c0) ? "yes" : "NO",
              moved);
  EXPECT_TRUE(same_(f0, d0));
  EXPECT_TRUE(same_(f1, d1));
  EXPECT_TRUE(same_(c1, c0));
  EXPECT_TRUE(moved > 1e-3);
  // A map that does not fit the clip fails, naming why.
  std::vector<float> x;
  std::string e;
  EXPECT_TRUE(!rig.run(parse_("{\"map\": [[1,0],[0,1]], "
                              "\"chunk_frames\": [3, 3]}"), 0, &x, &e));
  EXPECT_TRUE(e.find("add up") != std::string::npos);
}

// SOL-ATTN AND SPARK-ATTN UNDER A MAP: each evaluates only what the map
// covers -- a rectangular call a run of frames, over the rows outside the
// video and the frames the run may attend. Keeping every block, each is
// the map's own masked attention (to its merge's rounding), so the
// gather, the runs and the scatter are the map's; routed, it moves, and
// banded is the whole sequence bit for bit. What it holds is under what
// the plan books.
TEST(minimax_h3_video_attention, sol_and_spark_compose_with_a_map)
{
  Rig plain;
  ASSERT_TRUE(plain.load());
  if (plain.model == nullptr) { return; }
  std::vector<float> dense;
  ASSERT_TRUE(plain.run(h3p::VideoAttention{}, 0, &dense));
  // Chunks sharing guides (each run's keys one range), and a far
  // reference: the last chunk attends the first, not the one between (a
  // run whose keys are two ranges).
  for (const char* spec : {"{\"chunks\": 3, \"guide\": 2}",
                           "{\"map\": [[1,1,0],[1,1,1],[1,0,1]]}"}) {
    const h3p::VideoAttention chunks = parse_(spec);
    std::vector<float> masked;
    ASSERT_TRUE(plain.run(chunks, 0, &masked));
    std::vector<std::uint8_t> table;
    {
      std::string why;
      ASSERT_TRUE(chunks.expand(kLt, &table, &why));
    }
    std::printf("[vmap] map %s\n", spec);
    for (int method = 0; method < 2; ++method) {
      const char* name = method == 0 ? "sol" : "spark";
      for (int keep = 1; keep >= 0; --keep) {
        Rig rig;
        ASSERT_TRUE(rig.load([&](MetalMiniMaxH3Transformer::Config& c) {
          if (method == 0) {
            c.sol.enabled = true;
            c.sol.dense_layers = 0;
            c.sol.tau = keep ? -1e30f : 1.0f;
          } else {
            c.spark.enabled = true;
            c.spark.dense_layers = 0;
            c.spark.min_tokens = 0;
            c.spark.topk_ratio = keep ? 1.0f : 0.1f;
          }
        }));
        if (rig.model == nullptr) { return; }
        std::vector<float> w, b;
        std::string e;
        const bool ok_w = rig.run(chunks, 0, &w, &e);
        if (!ok_w) { std::printf("  %s\n", e.c_str()); }
        ASSERT_TRUE(ok_w);
        // Booked against held, at the whole sequence's geometry.
        const std::size_t booked = rig.model->video_map_sparse_scratch_bytes(
            rig.L.seq_len, 8, rig.L.video_start, kRpf, table);
        const std::size_t held = rig.model->sol_held_bytes();
        ASSERT_TRUE(rig.run(chunks, 128, &b));
        const double from_mask = rel_l2_(w, masked);
        const double from_dense = rel_l2_(w, dense);
        std::printf("[vmap] %s %s: %.3e from the map alone, %.3e from dense; "
                    "banded == whole %s; held %.2f MB, booked %.2f MB\n",
                    name, keep ? "keeping every block" : "routed", from_mask,
                    from_dense, same_(b, w) ? "yes" : "NO", held / 1048576.0,
                    booked / 1048576.0);
        EXPECT_TRUE(same_(b, w));
        EXPECT_TRUE(held <= booked + 2 * MetalSolAttention::pinned_bytes());
        EXPECT_TRUE(from_mask == from_mask);   // finite
        if (keep) {
          EXPECT_TRUE(from_mask < 1e-2);
          EXPECT_TRUE(from_dense > 10 * from_mask);
        } else {
          EXPECT_TRUE(from_mask > 1e-3 && from_mask < 0.5);
        }
      }
    }
  }
}

// PINS FOLLOWING THEIR CHUNK on the synthetic DiT: two pictures pinned
// at pixel frames 4 and 40 (latent frames 1 and 12, the first and last
// chunk of three). Under a map that attends everything a pin that
// follows its chunk is the pin attended by all, bit for bit; under the
// chunks it moves the clip; banded is whole bit for bit; a pin let go
// mid-run leaves the map with it; and Sol and Spark keeping every block
// are the map's own attention.
TEST(minimax_h3_video_attention, pins_follow_their_chunk)
{
  auto spec = [](const char* m, bool follow) {
    h3p::VideoAttention va = parse_(m);
    va.pins_follow = follow;
    return va;
  };
  const char* full = "{\"map\": [[1,1],[1,1]]}";
  const char* chunks = "{\"chunks\": 3, \"guide\": 2}";
  Rig r;
  ASSERT_TRUE(r.load());
  if (r.model == nullptr) { return; }
  ASSERT_TRUE(r.pin({{4, 0}, {40, 0}}));
  std::vector<float> fa, ff, ffb, ca, cf, cfb;
  ASSERT_TRUE(r.run(spec(full, false), 0, &fa));
  ASSERT_TRUE(r.run(spec(full, true), 0, &ff));
  ASSERT_TRUE(r.run(spec(full, true), 128, &ffb));
  ASSERT_TRUE(r.run(spec(chunks, false), 0, &ca));
  ASSERT_TRUE(r.run(spec(chunks, true), 0, &cf));
  ASSERT_TRUE(r.run(spec(chunks, true), 128, &cfb));
  const double moved = rel_l2_(cf, ca);
  std::printf("[vmap] pins: a full map following == attended by all %s / "
              "banded %s; chunks following %.3e from attended by all, "
              "banded == whole %s\n", same_(ff, fa) ? "yes" : "NO",
              same_(ffb, fa) ? "yes" : "NO", moved,
              same_(cfb, cf) ? "yes" : "NO");
  EXPECT_TRUE(same_(ff, fa));
  EXPECT_TRUE(same_(ffb, fa));
  EXPECT_TRUE(moved > 1e-4);
  EXPECT_TRUE(same_(cfb, cf));
  // The first pin let go after step 1 (of 2): the map follows the layout.
  {
    Rig g;
    ASSERT_TRUE(g.load());
    if (g.model == nullptr) { return; }
    ASSERT_TRUE(g.pin({{4, 1}, {40, 0}}));
    std::vector<float> lw, lb;
    ASSERT_TRUE(g.run(spec(chunks, true), 0, &lw));
    ASSERT_TRUE(g.run(spec(chunks, true), 128, &lb));
    const double from_held = rel_l2_(lw, cf);
    std::printf("[vmap] a pin let go: banded == whole %s, %.3e from held\n",
                same_(lb, lw) ? "yes" : "NO", from_held);
    EXPECT_TRUE(same_(lb, lw));
    EXPECT_TRUE(from_held > 0.0);
  }
  // Sol and Spark keeping every block: the map with its pins, to the
  // merge's rounding.
  for (int method = 0; method < 2; ++method) {
    Rig s;
    ASSERT_TRUE(s.load([&](MetalMiniMaxH3Transformer::Config& c) {
      if (method == 0) {
        c.sol.enabled = true;
        c.sol.dense_layers = 0;
        c.sol.tau = -1e30f;
      } else {
        c.spark.enabled = true;
        c.spark.dense_layers = 0;
        c.spark.min_tokens = 0;
        c.spark.topk_ratio = 1.0f;
      }
    }));
    if (s.model == nullptr) { return; }
    ASSERT_TRUE(s.pin({{4, 0}, {40, 0}}));
    std::vector<float> w, b;
    ASSERT_TRUE(s.run(spec(chunks, true), 0, &w));
    ASSERT_TRUE(s.run(spec(chunks, true), 128, &b));
    const double from_map = rel_l2_(w, cf);
    const double from_all = rel_l2_(w, ca);
    std::printf("[vmap] %s keeping every block with pins following: %.3e "
                "from the map, %.3e from the pins attended by all; banded "
                "== whole %s\n", method == 0 ? "sol" : "spark", from_map,
                from_all, same_(b, w) ? "yes" : "NO");
    EXPECT_TRUE(from_map < 1e-2);
    EXPECT_TRUE(from_all > 2 * from_map);
    EXPECT_TRUE(same_(b, w));
  }
}

// A SPLIT DiT RUNS THE MAP, SPARK-ATTN AND SOL UNDER IT. Two ranks of
// the synthetic DiT -- one head and 256 feed-forward rows each -- over an
// in-process link (tp-pair-channel.h), each running the denoise loop on
// its own thread, held to the unsplit model under the same arm: the map
// alone, Spark-Attn on the whole sequence, Spark and Sol composed with
// the map (routed), the map with pins following their chunk (Spark under
// it), whole and banded; on matrix cores Sage QK + int8 P*V beside each.
// Every one of them is per head -- a rank's heads attend, route and
// reblock as the unsplit model's same heads do -- so the ranks are
// BIT-IDENTICAL to each other, in step, and within two bf16 partial-sum
// roundings of the unsplit clip; and the arm moves the clip well past
// that (it engaged).
TEST(minimax_h3_video_attention, a_split_dit_runs_the_map_and_sparse_attention)
{
  using T = MetalMiniMaxH3Transformer;
  const h3p::VideoAttention chunks = parse_("{\"chunks\": 3, \"guide\": 2}");
  h3p::VideoAttention follow = chunks;
  follow.pins_follow = true;
  const h3p::VideoAttention none;
  enum Method { kDense, kSol, kSpark };
  struct SplitArm {
    const char* name;
    Method method;
    const h3p::VideoAttention* va;
    bool pins;
  };
  const SplitArm arms[] = {
      {"map alone", kDense, &chunks, false},
      {"spark, whole sequence", kSpark, &none, false},
      {"spark under the map", kSpark, &chunks, false},
      {"sol under the map", kSol, &chunks, false},
      {"map, pins following", kDense, &follow, true},
      {"spark, pins following", kSpark, &follow, true},
  };
  Session probe;
  MetalCompute* pmc = probe.metal_compute();
  if (pmc == nullptr) { return; }
  const bool mx = pmc->supports_matrix_cores();
  // The bar: the unsplit model rounds a block's attention and
  // feed-forward sums once, a split rounds two partials (MEASURED in the
  // log); routing on the rounded inputs may also flip a near tie.
  constexpr double kBar = 2e-2;
  for (int sage = 0; sage < (mx ? 2 : 1); ++sage) {
    for (const SplitArm& arm : arms) {
      auto tweak = [&](T::Config& c) {
        if (arm.method == kSol) {
          c.sol.enabled = true;
          c.sol.dense_layers = 0;
          c.sol.tau = 1.0f;
        } else if (arm.method == kSpark) {
          c.spark.enabled = true;
          c.spark.dense_layers = 0;
          c.spark.min_tokens = 0;
          c.spark.topk_ratio = 0.1f;
        }
        if (sage) {
          c.sage.enabled = true;
          c.sage.dense_layers = 0;
          c.sage.pv8 = true;
        }
      };
      // What the arm moves the clip by: the plain model, no method.
      Rig plain;
      ASSERT_TRUE(plain.load());
      if (plain.model == nullptr) { return; }
      Rig rig;
      ASSERT_TRUE(rig.load(tweak));
      if (rig.model == nullptr) { return; }
      if (arm.pins) {
        ASSERT_TRUE(plain.pin({{4, 0}, {40, 0}}));
        ASSERT_TRUE(rig.pin({{4, 0}, {40, 0}}));
      }
      std::unique_ptr<T> m[2];
      for (int r = 0; r < 2; ++r) {
        T::Config c = rig.cfg;
        c.tp = TpShare{};
        c.tp.rank = r;
        c.tp.ranks = 2;
        c.tp.n_heads = rig.cfg.n_heads;
        c.tp.n_ffn = rig.cfg.ffn;
        c.tp.head0 = r == 0 ? 0 : rig.cfg.n_heads / 2;
        c.tp.head1 = r == 0 ? rig.cfg.n_heads / 2 : rig.cfg.n_heads;
        c.tp.ffn0 = r == 0 ? 0 : rig.cfg.ffn / 2;
        c.tp.ffn1 = r == 0 ? rig.cfg.ffn / 2 : rig.cfg.ffn;
        m[r] = T::load(rig.file.string(), rig.mc, c, false, {});
        ASSERT_TRUE(m[r] != nullptr);
        if (m[r] == nullptr) { return; }
        m[r]->set_gemm_route(T::GemmRoute::kSteelBm32);
      }
      std::vector<float> split_whole;
      for (int band : {0, 128}) {
        std::vector<float> base, whole;
        // The map's own move against the plain clip (pins: following
        // against attended by all); a method's against the same map.
        const h3p::VideoAttention& bva =
            arm.method != kDense ? *arm.va : arm.pins ? chunks : none;
        ASSERT_TRUE(plain.run(bva, band, &base));
        ASSERT_TRUE(rig.run(*arm.va, band, &whole));
        auto link = std::make_shared<PairLink>();
        std::shared_ptr<PairChannel> ch[2];
        for (int r = 0; r < 2; ++r) {
          ch[r] = std::make_shared<PairChannel>(link, r);
          std::string err;
          const bool begun = m[r]->begin_tp_generation(ch[r], &err);
          if (!begun) { std::printf("  begin: %s\n", err.c_str()); }
          ASSERT_TRUE(begun);
        }
        // A rank's own floor (kTpMinBand) keeps a sequence this short
        // whole: a forced band count drops it to one query tile.
        ::setenv("VPIPE_H3_BAND_ROWS", std::to_string(band).c_str(), 1);
        if (band > 0) { ::setenv("VPIPE_H3_TP_BANDS", "8", 1); }
        std::vector<float> v[2];
        std::string err[2];
        bool ok[2] = {false, false};
        std::thread t1([&]() {
          ok[1] = rig.run_on(m[1].get(), *arm.va, &v[1], &err[1]);
        });
        ok[0] = rig.run_on(m[0].get(), *arm.va, &v[0], &err[0]);
        t1.join();
        ::unsetenv("VPIPE_H3_BAND_ROWS");
        ::unsetenv("VPIPE_H3_TP_BANDS");
        for (int r = 0; r < 2; ++r) {
          m[r]->end_tp_generation();
          if (!ok[r]) { std::printf("  rank %d: %s\n", r, err[r].c_str()); }
        }
        ASSERT_TRUE(ok[0] && ok[1]);
        const double d = rel_l2_(v[0], whole);
        const double moved = rel_l2_(whole, base);
        const int band0 = m[0]->last_band_rows();
        if (band == 0) { split_whole = v[0]; }
        std::printf("[vmap] split%s, %s, %s: rank 0 band %d; split vs "
                    "unsplit %.3e, the arm moves the clip %.3e; ranks %s, "
                    "%llu exchanges%s\n", sage ? " + sage pv8" : "",
                    arm.name, band > 0 ? "banded" : "whole", band0, d, moved,
                    same_(v[0], v[1]) ? "IDENTICAL" : "DIFFER",
                    (unsigned long long)ch[0]->exchanges.load(),
                    band == 0 ? ""
                    : same_(v[0], split_whole) ? "; == the whole split"
                                               : "; DIFFERS from the whole "
                                                 "split");
        EXPECT_TRUE(same_(v[0], v[1]));
        EXPECT_TRUE(ch[0]->out_of_step.load() == 0 &&
                    ch[1]->out_of_step.load() == 0 &&
                    link->mismatched.load() == 0);
        EXPECT_TRUE(ch[0]->exchanges.load() > 0);
        EXPECT_TRUE((band0 > 0) == (band > 0));
        EXPECT_TRUE(d < kBar);
        EXPECT_TRUE(moved > 5 * d);
        if (band > 0) { EXPECT_TRUE(same_(v[0], split_whole)); }
      }
    }
  }
  // WHY A HOST ASKS ITS PEER (tensor-parallel-video-attention/1): a rank
  // whose libvpipe predates the map ignores it and attends densely. The
  // pair stays in step -- as many exchanges, no error, and the two
  // ranks' clips alike, each reading the one sum -- and that clip is
  // neither the map's nor the dense one: half its heads masked.
  {
    Rig rig;
    ASSERT_TRUE(rig.load());
    if (rig.model == nullptr) { return; }
    std::unique_ptr<T> m[2];
    auto link = std::make_shared<PairLink>();
    std::shared_ptr<PairChannel> ch[2];
    for (int r = 0; r < 2; ++r) {
      T::Config c = rig.cfg;
      c.tp = TpShare{};
      c.tp.rank = r;
      c.tp.ranks = 2;
      c.tp.n_heads = rig.cfg.n_heads;
      c.tp.n_ffn = rig.cfg.ffn;
      c.tp.head0 = r == 0 ? 0 : rig.cfg.n_heads / 2;
      c.tp.head1 = r == 0 ? rig.cfg.n_heads / 2 : rig.cfg.n_heads;
      c.tp.ffn0 = r == 0 ? 0 : rig.cfg.ffn / 2;
      c.tp.ffn1 = r == 0 ? rig.cfg.ffn / 2 : rig.cfg.ffn;
      m[r] = T::load(rig.file.string(), rig.mc, c, false, {});
      ASSERT_TRUE(m[r] != nullptr);
      if (m[r] == nullptr) { return; }
      m[r]->set_gemm_route(T::GemmRoute::kSteelBm32);
      ch[r] = std::make_shared<PairChannel>(link, r);
      std::string err;
      ASSERT_TRUE(m[r]->begin_tp_generation(ch[r], &err));
    }
    ::setenv("VPIPE_H3_BAND_ROWS", "0", 1);
    std::vector<float> v[2];
    std::string err[2];
    bool ok[2] = {false, false};
    std::thread t1([&]() {
      ok[1] = rig.run_on(m[1].get(), none, &v[1], &err[1]);
    });
    ok[0] = rig.run_on(m[0].get(), chunks, &v[0], &err[0]);
    t1.join();
    ::unsetenv("VPIPE_H3_BAND_ROWS");
    for (int r = 0; r < 2; ++r) { m[r]->end_tp_generation(); }
    std::vector<float> mapped, dense;
    ASSERT_TRUE(rig.run(chunks, 0, &mapped));
    ASSERT_TRUE(rig.run(none, 0, &dense));
    const double from_map = rel_l2_(v[0], mapped);
    const double from_dense = rel_l2_(v[0], dense);
    std::printf("[vmap] split, rank 1 ignoring the map: both ran %s, in "
                "step %s, ranks %s; %.3e from the map's clip, %.3e from "
                "the dense one\n", ok[0] && ok[1] ? "yes" : "NO",
                ch[0]->out_of_step.load() + ch[1]->out_of_step.load() == 0
                    ? "yes" : "NO",
                same_(v[0], v[1]) ? "IDENTICAL" : "DIFFER", from_map,
                from_dense);
    EXPECT_TRUE(ok[0] && ok[1]);
    EXPECT_TRUE(ch[0]->out_of_step.load() == 0 &&
                ch[1]->out_of_step.load() == 0);
    EXPECT_TRUE(same_(v[0], v[1]));
    EXPECT_TRUE(from_map > kBar && from_dense > kBar);
  }
}

// SAGE UNDER THE MAP ON THE WHOLE SEQUENCE: the int8 QK, and the int8
// P*V on the video rows, through the whole sequence's int8 pipelines
// built masked -- the banded forward's arithmetic bit for bit, and not
// the map without Sage. Pins following their chunk too. Matrix cores.
TEST(minimax_h3_video_attention, sage_runs_under_the_map_whole)
{
  Session probe;
  MetalCompute* pmc = probe.metal_compute();
  if (pmc == nullptr || !pmc->supports_matrix_cores()) {
    std::printf("[vmap] no matrix cores -- Sage SKIPPED\n");
    return;
  }
  const h3p::VideoAttention chunks = parse_("{\"chunks\": 3, \"guide\": 2}");
  h3p::VideoAttention follow = chunks;
  follow.pins_follow = true;
  for (int pv8 = 0; pv8 < 2; ++pv8) {
    for (int pinned = 0; pinned < 2; ++pinned) {
      const h3p::VideoAttention& va = pinned ? follow : chunks;
      Rig plain;
      ASSERT_TRUE(plain.load());
      if (plain.model == nullptr) { return; }
      if (pinned) { ASSERT_TRUE(plain.pin({{4, 0}, {40, 0}})); }
      std::vector<float> m;
      ASSERT_TRUE(plain.run(va, 0, &m));
      Rig r;
      ASSERT_TRUE(r.load([&](MetalMiniMaxH3Transformer::Config& c) {
        c.sage.enabled = true;
        c.sage.dense_layers = 0;
        c.sage.pv8 = pv8 != 0;
      }));
      if (r.model == nullptr) { return; }
      if (pinned) { ASSERT_TRUE(r.pin({{4, 0}, {40, 0}})); }
      std::vector<float> w, b;
      ASSERT_TRUE(r.run(va, 0, &w));
      ASSERT_TRUE(r.run(va, 128, &b));
      const double moved = rel_l2_(w, m);
      std::printf("[vmap] sage%s%s: whole == banded %s (%.3e), %.3e from "
                  "the map without Sage\n", pv8 ? " + int8 P*V" : "",
                  pinned ? ", pins following" : "",
                  same_(w, b) ? "yes" : "NO", rel_l2_(w, b), moved);
      EXPECT_TRUE(same_(w, b));
      EXPECT_TRUE(moved > 0.0 && moved < 0.1);
    }
  }
}

// WHAT A MAP HOLDS, AGAINST WHAT THE PLAN BOOKS for it: the block list
// and frame table (video_map_bytes, at the pins the table carries), Sol's
// or Spark's calls a run (video_map_sparse_scratch_bytes) and Sage's own
// (sage_scratch_bytes(.., video_map)), whole and banded, pins attended
// by all and following their chunk. Then release_forward_scratch gives
// all of it back, and a forward after it is the forward before it bit for
// bit (its parameters written again, not read from a freed buffer).
TEST(minimax_h3_video_attention, a_map_holds_what_it_books)
{
  Session probe;
  MetalCompute* pmc = probe.metal_compute();
  if (pmc == nullptr) { return; }
  const bool mx = pmc->supports_matrix_cores();
  const h3p::VideoAttention chunks = parse_("{\"chunks\": 3, \"guide\": 2}");
  std::vector<std::uint8_t> table;
  {
    std::string why;
    ASSERT_TRUE(chunks.expand(kLt, &table, &why));
  }
  // 0 the map alone, 1 Sol, 2 Spark, 3 Sage (matrix cores), 4 Sage + P*V.
  for (int arm = 0; arm < 5; ++arm) {
    if (arm >= 3 && !mx) {
      std::printf("[vmap] booking: no matrix cores -- Sage SKIPPED\n");
      break;
    }
    for (int pinned = 0; pinned < 3; ++pinned) {
      for (int band : {0, 128}) {
        Rig r;
        ASSERT_TRUE(r.load([&](MetalMiniMaxH3Transformer::Config& c) {
          if (arm == 1) {
            c.sol.enabled = true;
            c.sol.dense_layers = 0;
            c.sol.tau = 1.0f;
          } else if (arm == 2) {
            c.spark.enabled = true;
            c.spark.dense_layers = 0;
            c.spark.min_tokens = 0;
            c.spark.topk_ratio = 0.1f;
          } else if (arm >= 3) {
            c.sage.enabled = true;
            c.sage.dense_layers = 0;
            c.sage.pv8 = arm == 4;
          }
        }));
        if (r.model == nullptr) { return; }
        // 0 no pins; 1 two pins attended by all; 2 following their chunk.
        h3p::VideoAttention va = chunks;
        va.pins_follow = pinned == 2;
        if (pinned > 0) { ASSERT_TRUE(r.pin({{4, 0}, {40, 0}})); }
        std::vector<float> first, again;
        ASSERT_TRUE(r.run(va, band, &first));
        ::setenv("VPIPE_H3_BAND_ROWS", std::to_string(band).c_str(), 1);
        const int seq = r.L.seq_len, vs = r.L.video_start;
        const std::size_t map_booked =
            MetalMiniMaxH3Transformer::video_map_bytes(
                seq, vs, kRpf, table, r.model->uses_nax_attention(),
                va.pins_follow ? (int)r.pins.size() : 0);
        const std::size_t sparse_booked =
            r.model->video_map_sparse_scratch_bytes(seq, 8, vs, kRpf, table);
        const std::size_t sage_booked =
            r.model->sage_scratch_bytes(seq, 8, true);
        ::unsetenv("VPIPE_H3_BAND_ROWS");
        const std::size_t map_held = r.model->video_map_held_bytes();
        const std::size_t sparse_held = r.model->sol_held_bytes();
        const std::size_t sage_held = r.model->sage_held_bytes();
        const std::size_t pinned_sol =
            2 * MetalSolAttention::pinned_bytes();
        std::printf("[vmap] booking: %s, %s, %s: map %zu / %zu B, "
                    "sparse %.2f / %.2f MB, sage %.2f / %.2f MB "
                    "(held / booked)\n",
                    arm == 0   ? "map alone"
                    : arm == 1 ? "sol"
                    : arm == 2 ? "spark"
                    : arm == 3 ? "sage"
                               : "sage + P*V",
                    pinned == 0   ? "no pins"
                    : pinned == 1 ? "pins attended by all"
                                  : "pins following",
                    band > 0 ? "banded" : "whole", map_held, map_booked,
                    sparse_held / 1048576.0, sparse_booked / 1048576.0,
                    sage_held / 1048576.0, sage_booked / 1048576.0);
        EXPECT_TRUE(map_held > 0);
        EXPECT_TRUE(map_held <= map_booked);
        EXPECT_TRUE(sparse_held <= sparse_booked + pinned_sol);
        if (arm == 1 || arm == 2) { EXPECT_TRUE(sparse_held > pinned_sol); }
        EXPECT_TRUE(sage_held <= sage_booked);
        // Whole, Sage is lent the dead attention windows (0 of its own,
        // 0 booked); banded, nothing.
        if (arm >= 3 && band > 0) { EXPECT_TRUE(sage_held > 0); }
        // Given back, then the same forward again.
        r.model->release_forward_scratch();
        EXPECT_TRUE(r.model->video_map_held_bytes() == 0);
        EXPECT_TRUE(r.model->sol_held_bytes() <= pinned_sol);
        EXPECT_TRUE(r.model->sage_held_bytes() == 0);
        // The small buffers just freed, taken and filled with garbage: a
        // forward reading a parameter buffer it did not write again reads
        // this, not the old contents a reused slot would still carry.
        std::vector<SharedBuffer> junk;
        for (std::size_t sz : {64, 128, 256, 512, 1024, 4096}) {
          for (int i = 0; i < 16; ++i) {
            junk.push_back(r.mc->make_shared_buffer(sz));
            std::memset(junk.back().contents(), 0x7f, sz);
          }
        }
        ASSERT_TRUE(r.run(va, band, &again));
        EXPECT_TRUE(same_(again, first));
        if (!same_(again, first)) {
          std::printf("  after release: %.3e from before\n",
                      rel_l2_(again, first));
        }
      }
    }
  }
}

// The masked kernel's cost with pins following their chunk, at a clip's
// scale: 8 heads over 40 latent frames of 510 rows, 3 chunks sharing 6,
// one pinned frame of 510 rows ahead of the video. Arms: the map alone
// (no 313), the same map with the pin's rows read as a frame (313).
// Opt-in: VPIPE_VMAP_BENCH=1. Prints ms a dispatch, best of 5.
TEST(minimax_h3_video_attention, pin_cost_bench)
{
  if (std::getenv("VPIPE_VMAP_BENCH") == nullptr) { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const bool nax = mc->supports_matrix_cores();
  ComputeLibrary lib = mc->load_library(nax ? "attn_steel_nax" : "attn_steel");
  const char* name = nax ? "attn_steel_nax_h_bd128_bf16"
                         : "attn_steel_h_bd128_bf16";
  const int bq = nax ? 64 : 32, bk = nax ? 32 : 16;
  const int H = 8, D = 128, F = 40, tpf = 510, pre = 32;
  const int ps = pre, vs = pre + tpf, seq = vs + F * tpf;
  const auto t = expand_(parse_("{\"chunks\": 3, \"guide\": 6}"), F);
  ASSERT_TRUE(!t.empty());
  const auto tp = h3p::with_pins(t, F, {30});
  const std::size_t n = (std::size_t)H * seq * D;
  SharedBuffer q = mc->make_shared_buffer(n * 2), k = mc->make_shared_buffer(n * 2),
               v = mc->make_shared_buffer(n * 2), o = mc->make_shared_buffer(n * 2);
  {
    auto* p = static_cast<std::uint16_t*>(q.contents());
    for (std::size_t i = 0; i < n; ++i) {
      p[i] = to_bf16_(std::sin((float)(i % 9973) * 0.013f) * 0.5f);
    }
    std::memcpy(k.contents(), q.contents(), n * 2);
    std::memcpy(v.contents(), q.contents(), n * 2);
  }
  const h3p::FrameMapSpans bs =
      h3p::build_frame_map_spans(seq, vs, tpf, F, t, bq, bk);
  SharedBuffer off = mc->make_shared_buffer(bs.off.size() * 4);
  SharedBuffer blk = mc->make_shared_buffer(bs.blocks.size() * 4);
  SharedBuffer bnd = mc->make_shared_buffer(16);
  std::memcpy(off.contents(), bs.off.data(), bs.off.size() * 4);
  std::memcpy(blk.contents(), bs.blocks.data(), bs.blocks.size() * 4);
  SharedBuffer pb = mc->make_shared_buffer(sizeof(P));
  auto* p = static_cast<P*>(pb.contents());
  p->B = 1; p->H = H; p->D = D; p->qL = seq; p->kL = seq; p->gqa_factor = 1;
  p->scale = 1.0f / std::sqrt((float)D);
  p->NQ = (seq + bq - 1) / bq; p->NK = (seq + bk - 1) / bk;
  p->NQ_aligned = seq / bq; p->NK_aligned = seq / bk;
  p->qL_rem = seq - p->NQ_aligned * bq; p->kL_rem = seq - p->NK_aligned * bk;
  p->qL_off = 0;
  const std::int64_t hm[3] = {(std::int64_t)H * seq * D, (std::int64_t)seq * D, D};
  for (int i = 0; i < 3; ++i) {
    p->Q_strides[i] = p->K_strides[i] = p->V_strides[i] = p->O_strides[i] = hm[i];
  }
  CommandStream cs = mc->make_command_stream();
  for (int arm = 0; arm < 2; ++arm) {
    const bool pins = arm == 1;
    const std::vector<std::uint8_t>& tab_v = pins ? tp : t;
    SharedBuffer tab = mc->make_shared_buffer(tab_v.size());
    std::memcpy(tab.contents(), tab_v.data(), tab_v.size());
    FunctionConstants fc;
    fc.set_bool(200, (seq % bq) == 0).set_bool(201, (seq % bk) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(303, true).set_bool(312, true).set_bool(313, pins);
    ComputeFunction fn = lib.function(name, fc);
    ASSERT_TRUE(fn.valid());
    if (!fn.valid()) { return; }
    double best = 1e30;
    for (int it = 0; it < 6; ++it) {
      ComputeEncoder enc = cs.begin_compute();
      enc.set_function(fn);
      enc.set_buffer(0, q); enc.set_buffer(1, k); enc.set_buffer(2, v);
      enc.set_buffer(3, o); enc.set_buffer(4, pb);
      const int sp[5] = {vs, tpf, F, 0, 0};
      enc.set_buffer(8, off); enc.set_buffer(9, blk);
      enc.set_constant_bytes(10, sp, sizeof(sp));
      enc.set_buffer(11, bnd); enc.set_buffer(23, tab);
      enc.set_constant(24, 0);
      const int pin[2] = {ps, pins ? 1 : 0};
      enc.set_constant_bytes(25, pin, sizeof(pin));
      enc.dispatch({32u * (unsigned)p->NQ, 4u * (unsigned)H, 1}, {32, 4, 1});
      enc.end();
      const auto t0 = std::chrono::steady_clock::now();
      std::string err;
      ASSERT_TRUE(cs.commit().wait_ok(&err));
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      if (it > 0) { best = std::min(best, ms); }
    }
    std::printf("[vmap] bench %s %d rows: %s %.2f ms\n", nax ? "nax" : "alu",
                seq, pins ? "pin following (313)" : "map alone      ", best);
  }
}
