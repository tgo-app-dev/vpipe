#include "generative-models/depth-pro-2/metal-depth-pro2.h"

#define ACCELERATE_NEW_LAPACK

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <set>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::RawTensor;

namespace {

constexpr const char* kKey = "depth-pro2/";
constexpr int kPre = 5;          // the cls token and four registers
constexpr int kHd = 64;          // the head dim
constexpr double kMaxAspect = 1.7778;   // the reference's MAX_ASPECT
constexpr int kFocalDim = 248;   // the focal head's width
constexpr int kFocalHeads = 4;

// SageAttention's int8 runs a call from this many query rows: under it the
// prologue (the key mean, Q and K quantized) costs more than the int8
// attention saves. VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS, read per call, moves it.
int
sage_min_rows_()
{
  if (const char* e = std::getenv("VPIPE_DEPTH_PRO2_SAGE_MIN_ROWS")) {
    return std::max(1, std::atoi(e));
  }
  return 2048;
}

// The matrix-core attention's tiles at head dim 64 (attend_'s).
constexpr int kNaxBq = 64, kNaxBk = 32;

// The steel flash-attention parameter block, as attn_steel.metal reads it.
struct SteelAttnParams {
  int B, H, D;
  int qL, kL;
  int gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

struct Preset {
  const char* name;
  std::vector<int> taps, cross;
};

const std::vector<Preset>&
presets_()
{
  static const std::vector<Preset> p = {
      {"vit_small_patch16_dinov3", {2, 5, 8, 11}, {5, 7, 9, 11}},
      {"vit_base_patch16_dinov3", {2, 5, 8, 11}, {5, 7, 9, 11}},
      {"vit_large_patch16_dinov3.lvd1689m",
       {5, 11, 17, 23},
       {9, 11, 13, 15, 17, 19, 21, 23}},
      {"vit_huge_plus_patch16_dinov3",
       {7, 15, 23, 31},
       {11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31}},
  };
  return p;
}

// A safetensors header (name -> {dtype, shape}), read off the file.
struct TensorShape {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t numel() const
  {
    std::uint64_t n = 1;
    for (auto d : shape) { n *= (std::uint64_t)d; }
    return n;
  }
};

bool
read_header_(const std::string& dir,
             std::vector<std::pair<std::string, TensorShape>>* out,
             std::string* err)
{
  const fs::path p = fs::path(dir) / "model.safetensors";
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    if (err != nullptr) {
      *err = fmt("depth-pro2: no model.safetensors under '{}'", dir)();
    }
    return false;
  }
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64u << 20)) {
    if (err != nullptr) { *err = "depth-pro2: a bad safetensors header"; }
    return false;
  }
  std::string js(n, '\0');
  in.read(js.data(), (std::streamsize)n);
  const FlexData fd = FlexData::from_json(js);
  if (!fd.is_object()) {
    if (err != nullptr) { *err = "depth-pro2: a bad safetensors header"; }
    return false;
  }
  const FlexData obj = fd;
  for (const auto& [k, v] : obj.as_object()) {
    if (k == "__metadata__" || !v.is_object()) { continue; }
    const auto o = v.as_object();
    TensorShape t;
    // at() hands back a FlexData; its views live only as long as it.
    if (o.contains("dtype")) {
      const FlexData d = o.at("dtype");
      t.dtype = std::string(d.as_string(""));
    }
    if (o.contains("shape")) {
      const FlexData sh = o.at("shape");
      if (sh.is_array()) {
        for (const auto& d : sh.as_array()) {
          t.shape.push_back((std::int64_t)d.as_real(0));
        }
      }
    }
    out->emplace_back(std::string(k), std::move(t));
  }
  return true;
}

const TensorShape*
find_(const std::vector<std::pair<std::string, TensorShape>>& h,
      const std::string& name)
{
  for (const auto& [k, v] : h) {
    if (k == name) { return &v; }
  }
  return nullptr;
}

int
count_blocks_(const std::vector<std::pair<std::string, TensorShape>>& h,
              const std::string& prefix)
{
  int n = 0;
  while (find_(h, fmt("{}blocks.{}.norm1.weight", prefix, n)()) != nullptr) {
    ++n;
  }
  return n;
}

// What a tensor is held as: the small ones (norms, layer scales, the
// prefix tokens, the head's last layer) in f32, a transposed conv's bias
// once per output pixel of its kernel, the focal head on the host in f32,
// everything else in f16.
// A buffer as the device allocates it: whole 16 KB pages (one that fits
// the small-buffer heap may cost less; booked as a page).
std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

std::uint64_t
held_tensor_bytes_(const std::string& name, const TensorShape& t,
                   const std::vector<std::pair<std::string, TensorShape>>& h)
{
  const std::uint64_t n = t.numel();
  auto ends = [&](const char* s) {
    const std::size_t l = std::strlen(s);
    return name.size() >= l && name.compare(name.size() - l, l, s) == 0;
  };
  if (name.rfind("head.", 0) == 0 && find_(h, "trunk.cls_token") != nullptr) {
    return n * 4u;   // the focal head, f32 on the host
  }
  if (name.find(".norm1.") != std::string::npos ||
      name.find(".norm2.") != std::string::npos || ends(".gamma_1") ||
      ends(".gamma_2") || ends("cls_token") || ends("reg_token") ||
      name.rfind("head.4.", 0) == 0) {
    return n * 4u;
  }
  // A transposed conv's bias, replicated over its k x k outputs.
  if (ends(".bias")) {
    const std::string w = name.substr(0, name.size() - 5) + ".weight";
    const TensorShape* ws = find_(h, w);
    const bool convt = name.rfind("encoder.reassemble.", 0) == 0 &&
                       ends(".1.bias") && ws != nullptr &&
                       ws->shape.size() == 4 && ws->shape[2] != 3;
    if (convt || name == "head.1.bias") {
      return n * (std::uint64_t)(ws->shape[2] * ws->shape[3]) * 2u;
    }
  }
  return n * 2u;
}

}  // namespace

// ---- configuration --------------------------------------------------------

bool
MetalDepthPro2::config_from_dir(const std::string& dir, Config* out,
                                std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  std::vector<std::pair<std::string, TensorShape>> h;
  if (!read_header_(dir, &h, err)) { return false; }
  Config c;
  if (find_(h, "trunk.cls_token") != nullptr &&
      find_(h, "head.proj.weight") != nullptr) {
    // THE FOCAL ESTIMATOR: a ViT-S trunk, its blocks fixed by the code.
    c.kind = Config::Kind::kFocal;
    c.preset = "vit_small_patch16_dinov3";
    c.dim = (int)find_(h, "trunk.cls_token")->shape.back();
    c.depth = count_blocks_(h, "trunk.");
    const TensorShape* f1 = find_(h, "trunk.blocks.0.mlp.fc1.weight");
    if (c.dim != 384 || c.depth != 12 || f1 == nullptr) {
      return fail(fmt("depth-pro2: '{}' looks like the focal estimator but "
                      "its trunk is not a ViT-S (dim {}, {} blocks)",
                      dir, c.dim, c.depth)());
    }
    c.ffn = (int)f1->shape[0];
    c.heads = c.dim / kHd;
    c.taps = {2, 5, 8, 11};
    c.cross = {5, 7, 9, 11};
    *out = c;
    return true;
  }
  const TensorShape* cls = find_(h, "encoder.cls_token");
  if (cls == nullptr || find_(h, "head.0.weight") == nullptr) {
    return fail(fmt("depth-pro2: '{}' holds neither a DepthPro2 depth "
                    "model nor its focal estimator", dir)());
  }
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) { return fail(fmt("depth-pro2: no config.json under '{}'",
                             dir)()); }
  const FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) {
    return fail("depth-pro2: config.json is not an object");
  }
  const auto o = fd.as_object();
  if (o.contains("backbone_preset")) {
    const FlexData b = o.at("backbone_preset");
    c.preset = std::string(b.as_string(""));
  }
  const Preset* p = nullptr;
  for (const Preset& q : presets_()) {
    if (c.preset == q.name) { p = &q; }
  }
  if (p == nullptr) {
    return fail(fmt("depth-pro2: backbone_preset '{}' is not one of the "
                    "four DINOv3 backbones this port runs", c.preset)());
  }
  if (o.contains("fov") && o.at("fov").as_bool(false)) {
    return fail("depth-pro2: a depth model with its focal head built in "
                "(fov true) is not a released layout");
  }
  auto ints = [&](const char* k, std::vector<int> d) {
    if (!o.contains(k) || !o.at(k).is_array()) { return d; }
    std::vector<int> v;
    const FlexData a = o.at(k);   // as_array() is a view into it
    for (const auto& e : a.as_array()) { v.push_back((int)e.as_real(0)); }
    return v;
  };
  c.taps = ints("reassembled_blocks", p->taps);
  c.cross = ints("cross_frame_blocks", p->cross);
  const std::vector<int> rd = ints("dims_reassemble", {});
  c.dec = o.contains("dim_decoder") ? (int)o.at("dim_decoder").as_real(0) : 0;
  c.dim = (int)cls->shape.back();
  c.depth = count_blocks_(h, "encoder.");
  c.heads = c.dim / kHd;
  c.swiglu = find_(h, "encoder.blocks.0.mlp.fc1_g.weight") != nullptr;
  const TensorShape* f1 = find_(h, c.swiglu ? "encoder.blocks.0.mlp.fc1_g."
                                              "weight"
                                            : "encoder.blocks.0.mlp.fc1."
                                              "weight");
  if (f1 == nullptr || rd.size() != 4 || c.taps.size() != 4 ||
      c.dec <= 0 || c.dim % kHd != 0 || c.dec % 64 != 0) {
    return fail("depth-pro2: the config or the tensors are not a "
                "DepthPro2 layout this port runs");
  }
  c.ffn = (int)f1->shape[0];
  for (int i = 0; i < 4; ++i) { c.reasm[(std::size_t)i] = rd[(std::size_t)i]; }
  for (int t : c.taps) {
    if (t < 0 || t >= c.depth) {
      return fail(fmt("depth-pro2: tapped block {} past the {} blocks", t,
                      c.depth)());
    }
  }
  for (int t : c.cross) {
    if (t < 0 || t >= c.depth) {
      return fail(fmt("depth-pro2: cross-frame block {} past the {} blocks",
                      t, c.depth)());
    }
  }
  *out = c;
  return true;
}

namespace {

// A ViT block's projection weight -- q|k|v, the attention's output, the
// MLP's -- by name: what an int8 tier holds in its layout. 0: not one; 1:
// a plain weight; 2: H+'s fc1_g (held stacked with fc1_x); 3: fc1_x.
int
block_proj_kind_(const std::string& k)
{
  if (k.find(".blocks.") == std::string::npos ||
      (k.rfind("encoder.", 0) != 0 && k.rfind("trunk.", 0) != 0)) {
    return 0;
  }
  auto ends = [&](const char* s) {
    const std::size_t l = std::strlen(s);
    return k.size() >= l && k.compare(k.size() - l, l, s) == 0;
  };
  if (ends(".attn.qkv.weight") || ends(".attn.proj.weight") ||
      ends(".mlp.fc1.weight") || ends(".mlp.fc2.weight")) {
    return 1;
  }
  if (ends(".mlp.fc1_g.weight")) { return 2; }
  if (ends(".mlp.fc1_x.weight")) { return 3; }
  return 0;
}

}  // namespace

std::uint64_t
MetalDepthPro2::weight_bytes(const std::string& dir, std::string* err)
{
  return weight_bytes(dir, -1, err);
}

std::uint64_t
MetalDepthPro2::weight_bytes(const std::string& dir, int i8_tier,
                             std::string* err)
{
  std::vector<std::pair<std::string, TensorShape>> h;
  if (!read_header_(dir, &h, err)) { return 0; }
  std::uint64_t b = 0;
  for (const auto& [k, t] : h) {
    if (k.find("rope") != std::string::npos) { continue; }
    const int pk = block_proj_kind_(k);
    if (pk != 0 && t.shape.size() == 2 &&
        relayvsr::held_group((int)t.shape[1], i8_tier) != 0) {
      // The layout: a stacked fc1 once, at both halves' rows.
      if (pk == 3) { continue; }
      const int N = (int)t.shape[0] * (pk == 2 ? 2 : 1);
      b += dev_bytes_(relayvsr::proj_bytes(N, (int)t.shape[1], i8_tier));
      continue;
    }
    const std::uint64_t n = held_tensor_bytes_(k, t, h);
    // The focal head is held on the host; the rest a device buffer each.
    const bool host = k.rfind("head.", 0) == 0 &&
                      find_(h, "trunk.cls_token") != nullptr;
    b += host ? n : dev_bytes_(n);
  }
  return b;
}

std::uint64_t
MetalDepthPro2::load_transient_bytes(const std::string& dir, std::string* err)
{
  return load_transient_bytes(dir, -1, err);
}

std::uint64_t
MetalDepthPro2::load_transient_bytes(const std::string& dir, int i8_tier,
                                     std::string* err)
{
  std::vector<std::pair<std::string, TensorShape>> h;
  if (!read_header_(dir, &h, err)) { return 0; }
  std::uint64_t most = 0;
  auto raw = [](const TensorShape& t) {
    return dev_bytes_(t.numel() * (t.dtype == "F32" ? 4u : 2u));
  };
  for (const auto& [k, t] : h) {
    std::uint64_t b = raw(t);
    const int pk = block_proj_kind_(k);
    const bool held = pk != 0 && t.shape.size() == 2 &&
                      relayvsr::held_group((int)t.shape[1], i8_tier) != 0;
    if (pk == 2) {
      // fc1_g with fc1_x: both halves read beside each other, the stack
      // beside them where it becomes a layout (else the stack is held).
      std::string x = k;
      x.replace(x.size() - 15, 15, ".mlp.fc1_x.weight");
      const TensorShape* o = find_(h, x);
      b += o != nullptr ? raw(*o) : 0;
      if (held) { b += dev_bytes_(t.numel() * 2u * 2u); }
    } else if (held && pk == 1) {
      b += dev_bytes_(t.numel() * 2u);   // the f16 weight beside its read
    }
    most = std::max(most, b);
  }
  return most;
}

std::array<int, 2>
MetalDepthPro2::fov_input_size(int h, int w)
{
  const int lo = std::min(h, w);
  const int shrt = std::max(32, std::min(512, lo / 32 * 32));
  const double s = (double)shrt / (double)lo;
  auto side = [&](int v) {
    return std::max(32, (int)std::nearbyint((double)v * s / 32.0) * 32);
  };
  return {side(h), side(w)};
}

namespace {

// The focal estimator's picture after the 16:9 crop, (h, w).
std::array<int, 2>
fov_crop_size_(int h, int w)
{
  const auto s = MetalDepthPro2::fov_input_size(h, w);
  const int lo = std::min(s[0], s[1]), hi = std::max(s[0], s[1]);
  if ((double)hi <= kMaxAspect * (double)lo) { return s; }
  const int keep =
      std::max(32, (int)(kMaxAspect * (double)lo) / 32 * 32);
  return s[1] > s[0] ? std::array<int, 2>{s[0], keep}
                     : std::array<int, 2>{keep, s[1]};
}

}  // namespace

// ---- the working set ------------------------------------------------------

namespace {

// One call's buffers, in bytes, for F frames on a gh x gw patch grid.
struct Plan {
  std::uint64_t x = 0, xs = 0, n = 0, qkv = 0, att = 0, y = 0, h = 0, hs = 0,
                taps = 0, tokens = 0, src = 0, out = 0;
  // the decoder, a frame at a time
  std::uint64_t e0 = 0, e1 = 0, e2 = 0, e3 = 0, g1 = 0, g2 = 0, m = 0,
                big = 0, hb = 0, h2 = 0;
  // the unbuffered rings, every cross-frame block's
  std::uint64_t rings = 0;
  // Each buffer as the device allocates it: whole 16 KB pages.
  static std::uint64_t pg(std::uint64_t b)
  {
    return (b + 16383u) / 16384u * 16384u;
  }
  std::uint64_t total() const
  {
    return pg(x) + pg(xs) + pg(n) + pg(qkv) + pg(att) + pg(y) + pg(h) +
           pg(hs) + 4u * pg(taps / 4u) + pg(tokens) + pg(src) + pg(out) +
           pg(e0) + pg(e1) + pg(e2) + pg(e3) + pg(g1) + pg(g2) +
           4u * pg(m) + 2u * pg(big) + pg(hb) + pg(h2) + rings;
  }
};

Plan
plan_(const MetalDepthPro2::Config& c, int F, int gh, int gw, bool cached,
      int window, int h, int w)
{
  Plan p;
  const std::uint64_t D = (std::uint64_t)c.dim;
  const std::uint64_t T = (std::uint64_t)gh * (std::uint64_t)gw;
  const std::uint64_t Fr = cached ? 1u : (std::uint64_t)F;
  const std::uint64_t R = Fr * (kPre + T);
  const std::uint64_t ffn = (std::uint64_t)c.ffn;
  p.x = R * D * 4u;
  const bool focal = c.kind == MetalDepthPro2::Config::Kind::kFocal;
  if (!focal && !cached && F > 1) { p.xs = (kPre + Fr * T) * D * 4u; }
  p.n = R * D * 2u;
  p.qkv = R * 3u * D * 2u;
  p.att = R * D * 2u;
  p.y = R * D * 2u;
  p.h = std::max(R * ffn * (c.swiglu ? 2u : 1u), Fr * T * 768u) * 2u;
  if (c.swiglu) { p.hs = R * ffn * 2u; }
  // The pictures as they arrive (f32 at most), every frame of the call.
  p.src = Fr * 3u * (std::uint64_t)h * (std::uint64_t)w * 4u;
  if (focal) {
    p.tokens = R * 4u * D * 4u;
    return p;
  }
  p.taps = 4u * Fr * T * D * 2u;
  p.out = Fr * (std::uint64_t)h * (std::uint64_t)w * 4u;
  const std::uint64_t dec = (std::uint64_t)c.dec;
  const std::uint64_t r0 = (std::uint64_t)c.reasm[0],
                      r1 = (std::uint64_t)c.reasm[1],
                      r2 = (std::uint64_t)c.reasm[2],
                      r3 = (std::uint64_t)c.reasm[3];
  p.e0 = 16u * T * dec * 2u;
  p.e1 = 4u * T * dec * 2u;
  p.e2 = T * dec * 2u;
  p.e3 = T / 4u * dec * 2u;
  p.g1 = T * std::max({r0, r1, r2, r3}) * 2u;
  p.g2 = std::max({16u * T * r0, 4u * T * r1, T / 4u * r3}) * 2u;
  p.m = 16u * T * dec * 2u;           // V, R, Tt, U at 1/4
  p.big = 64u * T * dec * 2u;         // A, X: a 2x deconv's rows at 1/4
  p.hb = 64u * T * (2u * dec) * 2u;   // head.1's rows at 1/2
  p.h2 = 256u * T * 32u * 2u;         // head.2 at full size
  if (cached) {
    // Every cross-frame block's rings, and the pooled prefix's normed rows
    // and q|k|v.
    const std::uint64_t W = (std::uint64_t)std::max(window, 1);
    const std::uint64_t ring = Plan::pg(W * kPre * D * 4u) +
                               Plan::pg(kPre * D * 4u) +
                               2u * Plan::pg((kPre + W * T) * D * 2u);
    p.rings = ring * (std::uint64_t)c.cross.size() +
              Plan::pg(kPre * D * 2u) + Plan::pg(kPre * 3u * D * 2u);
  }
  return p;
}

}  // namespace

std::uint64_t
MetalDepthPro2::scratch_bytes(const Config& cfg, int frames, int h, int w,
                              bool cached, int window)
{
  int gh, gw;
  if (cfg.kind == Config::Kind::kFocal) {
    const auto s = fov_crop_size_(h, w);
    h = s[0];
    w = s[1];
    gh = h / 16;
    gw = w / 16;
  } else {
    gh = (h + 31) / 32 * 2;
    gw = (w + 31) / 32 * 2;
  }
  const Plan p = plan_(cfg, std::max(frames, 1), gh, gw, cached, window, h,
                       w);
  // The rotary table of the grid.
  std::uint64_t b = p.total() + Plan::pg((std::uint64_t)gh * gw * 64u * 4u);
  const int T = gh * gw, Fr = cached ? 1 : std::max(frames, 1);
  if (cfg.i8_tier >= 0) {
    const int D = cfg.dim, Fh = cfg.ffn;
    const int M = Fr * (kPre + T);
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, M,
        {{3 * D, D}, {D, D}, {(cfg.swiglu ? 2 : 1) * Fh, D}, {D, Fh}});
  }
  if (cfg.sage_mode() > 0) {
    const auto e = attn_extent_(cfg, Fr, T, cached, window);
    if (e[0] > 0) {
      // Each buffer the prologue makes is a device allocation of its own:
      // a page apiece over the plan's figure.
      b += MetalSageAttention::scratch_bytes(
               cfg.dim / kHd, cfg.dim / kHd, e[0], e[1], kHd, kNaxBq, kNaxBk,
               cfg.sage_mode() == 2) +
           10u * 16384u;
    }
  }
  return b;
}

std::array<int, 2>
MetalDepthPro2::attn_extent_(const Config& cfg, int F, int T, bool cached,
                             int window)
{
  // Every attention call of a forward, (query rows, keys): a block over
  // one frame (L, L); a cross-frame block over a clip (5 + F T); an
  // unbuffered frame over its window (T, 5 + W T). Sage takes the ones
  // from sage_min_rows_() query rows; the most of those.
  const int L = kPre + T, lo = sage_min_rows_();
  std::array<int, 2> e{0, 0};
  auto take = [&](int q, int k) {
    if (q < lo) { return; }
    e[0] = std::max(e[0], q);
    e[1] = std::max(e[1], k);
  };
  take(L, L);
  const bool focal = cfg.kind == Config::Kind::kFocal;
  if (!focal && !cfg.cross.empty()) {
    if (cached) {
      take(T, kPre + std::max(window, 1) * T);
    } else if (F > 1) {
      take(kPre + F * T, kPre + F * T);
    }
  }
  return e;
}

// ---- the model's parts ----------------------------------------------------

struct MetalDepthPro2::Block {
  SharedBuffer n1w, n1b, n2w, n2b, g1, g2;          // f32
  // f16, or an int8 tier's layout (relayvsr::Proj)
  relayvsr::Proj qkv, proj, fc1, fc2;
};

struct MetalDepthPro2::Decoder {
  // The reassembly: the 1x1 projections, levels 0 and 1's transposed convs
  // as GEMM weights [(dy s + dx) Cout + c, Cin] (their bias once per
  // output pixel of the kernel), level 3's 3x3 stride-2 conv.
  SharedBuffer r_w[4], r_b[4], rt_w[2], rt_b[2], r3_w, r3_b;
  // The decoder: its four 3x3 input convs (no bias), each fusion's
  // residual units, 2x deconv (a GEMM weight [4 C, C], no bias) and 1x1.
  SharedBuffer conv_w[4];
  struct Res {
    SharedBuffer w1, b1, w2, b2;
  };
  Res res1[4], res2[4];
  SharedBuffer dec_w[4], out_w[4], out_b[4];
  // The head: 3x3, 2x transposed, 3x3 (+ relu), then 1x1 (f32).
  SharedBuffer h0_w, h0_b, h1_w, h1_b, h2_w, h2_b, h4_w, h4_b;
};

struct MetalDepthPro2::FocalHead {
  std::vector<float> tap_w[4], tap_b[4], proj_w, proj_b, query, prefix,
      norm_w, norm_b, out_w, out_b;
  struct Blk {
    std::vector<float> n1w, n1b, qkv_w, qkv_b, proj_w, proj_b, n2w, n2b,
        fc1_w, fc1_b, fc2_w, fc2_b;
  };
  Blk blk[2];
};

struct MetalDepthPro2::Scratch {
  int F = 0, gh = 0, gw = 0, h = 0, w = 0;
  bool cached = false;
  SharedBuffer x, xs, n, qkv, att, y, hid, hs, taps[4], tokens, src, out;
  SharedBuffer e[4], g1, g2, V, R, Tt, U, A, X, hb, h2, pn, pqkv;
  std::uint64_t bytes() const
  {
    std::uint64_t b = 0;
    for (const SharedBuffer* s :
         {&x, &xs, &n, &qkv, &att, &y, &hid, &hs, &taps[0], &taps[1],
          &taps[2], &taps[3], &tokens, &src, &out, &e[0], &e[1], &e[2],
          &e[3], &g1, &g2, &V, &R, &Tt, &U, &A, &X, &hb, &h2, &pn, &pqkv}) {
      b += s->byte_size();
    }
    return b;
  }
};

struct MetalDepthPro2::Cache::Ring {
  SharedBuffer pre, pooled, K, V;   // [W, 5, D] f32, [5, D] f32, [5 + W T, D]
};

MetalDepthPro2::Cache::Cache(int window) : _window(std::max(window, 1)) {}
MetalDepthPro2::Cache::~Cache() = default;

void
MetalDepthPro2::Cache::reset()
{
  _seen = 0;
  _gh = _gw = 0;
  _rings.clear();
}

MetalDepthPro2::~MetalDepthPro2() = default;

bool
MetalDepthPro2::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

int
MetalDepthPro2::i8_tier() const noexcept
{
  return _ops ? _ops->i8_tier() : -1;
}

long
MetalDepthPro2::i8_gemms() const noexcept
{
  return _ops ? _ops->i8_gemms() : 0;
}

long
MetalDepthPro2::dense_gemms() const noexcept
{
  return _ops ? _ops->dense_gemms() : 0;
}

std::uint64_t
MetalDepthPro2::held_bytes() const
{
  return _held;
}

std::uint64_t
MetalDepthPro2::scratch_held() const
{
  std::uint64_t b = _s ? _s->bytes() : 0;
  for (const Rope& r : _ropes) { b += r.tab.byte_size(); }
  if (_sage) { b += _sage->private_held(); }
  return b;
}

void
MetalDepthPro2::release_scratch()
{
  _s.reset();
  _ropes.clear();
  if (_ops) { _ops->release_i8(); }
  if (_sage) {
    // A new object: the old one's scratch goes with it (the kernels are
    // the session's, built once).
    bool fatal = false;
    _sage = MetalSageAttention::load_for_model(_mc, false, _sage_cfg,
                                               "depth-pro2", &fatal);
  }
}

// ---- loading --------------------------------------------------------------

namespace {

// A tensor's f32 values as a host vector (the small ones only).
bool
host_f32_(WeightSet& ws, MetalCompute* mc, const std::string& name,
          std::vector<float>* out)
{
  std::vector<std::int64_t> shape;
  return relayvsr::read_f32(ws, mc, name, out, &shape);
}

}  // namespace

std::unique_ptr<MetalDepthPro2>
MetalDepthPro2::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                     const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalDepthPro2> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("depth-pro2: no weights"); }
  auto m = std::unique_ptr<MetalDepthPro2>(new MetalDepthPro2());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  // The int8 tier BEFORE the projections load: a holding tier converts
  // each as it loads. Declined (no matrix cores, kernels missing): f16.
  if (cfg.i8_tier >= 0) { m->_ops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("depth_pro2");
  m->_lib_gemm = mc->load_library("dense_gemm");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_DEPTH_PRO2_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_gemm.valid() || !m->_lib_attn.valid()) {
    return fail("depth-pro2: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const metal_compute::ComputeLibrary* lib;
    const char* name;
  };
  const auto* L = &m->_lib;
  const auto* G = &m->_lib_gemm;
  const Want want[] = {
      {&m->_fn_patch[0], L, "dp2_patch_rows_u8"},
      {&m->_fn_patch[1], L, "dp2_patch_rows_f16"},
      {&m->_fn_patch[2], L, "dp2_patch_rows_f32"},
      {&m->_fn_embed, L, "dp2_embed"},
      {&m->_fn_ln, L, "dp2_ln"},
      {&m->_fn_rope, L, "dp2_rope"},
      {&m->_fn_gadd, L, "dp2_gated_add"},
      {&m->_fn_swiglu, L, "dp2_swiglu"},
      {&m->_fn_gelu, L, "dp2_gelu"},
      {&m->_fn_gather, L, "dp2_clip_gather"},
      {&m->_fn_scatter, L, "dp2_clip_scatter"},
      {&m->_fn_pool, L, "dp2_prefix_pool"},
      {&m->_fn_kv, L, "dp2_kv_store"},
      {&m->_fn_tap, L, "dp2_tap"},
      {&m->_fn_cols, L, "dp2_copy_cols_f32"},
      {&m->_fn_relu, L, "dp2_relu"},
      {&m->_fn_fuse, L, "dp2_fuse_in"},
      {&m->_fn_head, L, "dp2_head_out"},
      {&m->_cv_s1[0], G, "conv3x3_gemm_s1_bn128_f16"},
      {&m->_cv_s1[1], G, "conv3x3_gemm_s1_bn64_f16"},
      {&m->_cv_s1[2], G, "conv3x3_gemm_s1_bn32_f16"},
      {&m->_cv_relu[0], G, "conv3x3_gemm_s1_bn64_relu_f16"},
      {&m->_cv_relu[1], G, "conv3x3_gemm_s1_bn32_relu_f16"},
      {&m->_cv_add[0], G, "conv3x3_gemm_s1_bn64_add_f16"},
      {&m->_cv_add[1], G, "conv3x3_gemm_s1_bn32_add_f16"},
      {&m->_cv_s2, G, "conv3x3_gemm_s2p1_bn128_f16"},
      {&m->_cv_sh2[0], G, "conv3x3_gemm_shuf2_bn128_f16"},
      {&m->_cv_sh2[1], G, "conv3x3_gemm_shuf2_bn64_f16"},
      {&m->_cv_sh2[2], G, "conv3x3_gemm_shuf2_bn32_f16"},
      {&m->_cv_sh2_relu, G, "conv3x3_gemm_shuf2_bn32_relu_f16"},
      {&m->_cv_sh4[0], G, "conv3x3_gemm_shuf4_bn128_f16"},
      {&m->_cv_sh4[1], G, "conv3x3_gemm_shuf4_bn64_f16"},
  };
  for (const Want& wt : want) {
    *wt.fn = wt.lib->function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("depth-pro2: kernel '{}' did not load", wt.name)());
    }
  }
  // SageAttention, on the matrix-core attention only (its int8 QK has no
  // ALU kernel): load_for_model's answer, said once where declined.
  if (cfg.sage_attn && m->_nax) {
    m->_sage_cfg.enabled = true;
    m->_sage_cfg.pv8 = cfg.sage_pv8;
    m->_sage_cfg.pv8_all_rows = true;
    bool fatal = false;
    m->_sage = MetalSageAttention::load_for_model(mc, false, m->_sage_cfg,
                                                  "depth-pro2", &fatal);
    if (fatal) {
      return fail("depth-pro2: SageAttention's kernels did not load");
    }
  }
  // The attention's alignment variants (and their int8 twins where Sage
  // runs), built now so a missing one fails the load rather than a forward.
  const int modes = !m->_sage ? 1 : m->_sage->pv8_for(m->_sage_cfg) ? 3 : 2;
  for (int i = 0; i < 4 * modes; ++i) {
    if (m->attention_fn_((i & 2) != 0, (i & 1) != 0, i / 4) == nullptr) {
      return fail("depth-pro2: the head-dim-64 attention did not load");
    }
  }
  const bool focal = cfg.kind == Config::Kind::kFocal;
  if (!m->load_vit_(focal ? "trunk." : "encoder.", err)) { return nullptr; }
  if (focal ? !m->load_focal_head_(err) : !m->load_decoder_(err)) {
    return nullptr;
  }
  return m;
}

namespace {

// THE DERIVED ENTRIES this model keeps (cached in the set, so two loads of
// one checkpoint share them), each under its transform's name.
SharedBuffer
f32_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "f32/" + name, [&]() {
    std::vector<float> v;
    if (!host_f32_(ws, mc, name, &v)) { return SharedBuffer{}; }
    return relayvsr::upload_f32(mc, v);
  });
}

SharedBuffer
tap_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "tap/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r)) { return SharedBuffer{}; }
    return relayvsr::tap_major_elt(mc, r, false);
  });
}

// A stride == kernel transposed conv's weight [Cin, Cout, s, s] as the
// GEMM weight [(dy s + dx) Cout + c, Cin] its output pixels' rows take.
SharedBuffer
convt_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "convt/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r) || r.shape.size() != 4 ||
        r.shape[2] != r.shape[3]) {
      return SharedBuffer{};
    }
    const std::int64_t ci = r.shape[0], co = r.shape[1], s = r.shape[2];
    SharedBuffer b = mc->make_shared_buffer(
        (std::size_t)(ci * co * s * s) * 2u);
    if (b.empty()) { return b; }
    auto* o = static_cast<std::uint16_t*>(b.contents());
    for (std::int64_t i = 0; i < ci; ++i) {
      for (std::int64_t c = 0; c < co; ++c) {
        for (std::int64_t d = 0; d < s * s; ++d) {
          const float v = r.at((std::size_t)((i * co + c) * s * s + d));
          o[(std::size_t)((d * co + c) * ci + i)] = relayvsr::to_f16(v);
        }
      }
    }
    return b;
  });
}

// A transposed conv's bias, once per output pixel of its s x s kernel.
SharedBuffer
convt_bias_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name,
                  int s2)
{
  return ws.derived(std::string(kKey) + "convt/" + name, [&]() {
    std::vector<float> v;
    if (!host_f32_(ws, mc, name, &v)) { return SharedBuffer{}; }
    std::vector<float> r;
    r.reserve(v.size() * (std::size_t)s2);
    for (int d = 0; d < s2; ++d) { r.insert(r.end(), v.begin(), v.end()); }
    return relayvsr::upload_elt(mc, r, false);
  });
}

// Two tensors stacked along their first axis, in f16 (H+'s fc1_g | fc1_x).
SharedBuffer
stack_f16_(WeightSet& ws, MetalCompute* mc, const std::string& a,
           const std::string& b)
{
  {
    RawTensor ra, rb;
    if (!relayvsr::read_raw(ws, mc, a, &ra) ||
        !relayvsr::read_raw(ws, mc, b, &rb) || ra.n != rb.n) {
      return SharedBuffer{};
    }
    SharedBuffer o = mc->make_shared_buffer((std::size_t)(ra.n + rb.n) * 2u);
    if (o.empty()) { return o; }
    auto* p = static_cast<std::uint16_t*>(o.contents());
    for (std::size_t i = 0; i < ra.n; ++i) {
      p[i] = relayvsr::to_f16(ra.at(i));
    }
    for (std::size_t i = 0; i < rb.n; ++i) {
      p[ra.n + i] = relayvsr::to_f16(rb.at(i));
    }
    return o;
  }
}

SharedBuffer
stack_entry_(WeightSet& ws, MetalCompute* mc, const std::string& a,
             const std::string& b, const std::string& key)
{
  return ws.derived(std::string(kKey) + "stack/" + key,
                    [&]() { return stack_f16_(ws, mc, a, b); });
}

}  // namespace

bool
MetalDepthPro2::load_vit_(const std::string& pre, std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) {
      if (ok && err != nullptr) {
        *err = fmt("depth-pro2: tensor '{}' is missing or not its shape",
                   what)();
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, pre + n, false, kKey), pre + n);
  };
  auto f = [&](const std::string& n) {
    return keep(f32_entry_(w, mc, pre + n), pre + n);
  };
  // A block projection: its weight in f16, or the tier's layout (one
  // buffer, codes then scales), and its bias -- each a device buffer.
  auto held_proj = [&](const relayvsr::Proj& pr, const std::string& what) {
    if (!pr.valid()) {
      if (ok && err != nullptr) {
        *err = fmt("depth-pro2: tensor '{}' is missing or not its shape",
                   what)();
      }
      ok = false;
      return;
    }
    _held += dev_bytes_(pr.weight_bytes());
    if (!pr.b.empty()) { _held += dev_bytes_(pr.b.byte_size()); }
  };
  auto proj = [&](const std::string& wn, const std::string& bn, int N,
                  int K) {
    relayvsr::Proj pr = _ops->load_proj(
        w, pre + wn, bn.empty() ? std::string() : pre + bn, N, K, kKey);
    held_proj(pr, pre + wn);
    return pr;
  };
  _pe_w = t("patch_embed.proj.weight");
  _pe_b = t("patch_embed.proj.bias");
  _cls = f("cls_token");
  _reg = f("reg_token");
  _blocks.clear();
  for (int i = 0; i < _cfg.depth && ok; ++i) {
    auto b = std::make_unique<Block>();
    const std::string p = fmt("blocks.{}.", i)();
    b->n1w = f(p + "norm1.weight");
    b->n1b = f(p + "norm1.bias");
    b->n2w = f(p + "norm2.weight");
    b->n2b = f(p + "norm2.bias");
    b->g1 = f(p + "gamma_1");
    b->g2 = f(p + "gamma_2");
    const int D = _cfg.dim, Fh = _cfg.ffn;
    b->qkv = proj(p + "attn.qkv.weight", "", 3 * D, D);
    b->proj = proj(p + "attn.proj.weight", p + "attn.proj.bias", D, D);
    if (_cfg.swiglu) {
      const std::string m = pre + p + "mlp.";
      SharedBuffer bias = stack_entry_(w, mc, m + "fc1_g.bias",
                                       m + "fc1_x.bias", m + "fc1.bias");
      if (bias.empty()) {
        keep(SharedBuffer{}, m + "fc1_g/x.bias");
      } else {
        b->fc1 = _ops->make_proj(
            w, std::string(kKey) + "stack/" + m + "fc1.weight/", 2 * Fh, D,
            [&]() {
              return stack_f16_(w, mc, m + "fc1_g.weight",
                                m + "fc1_x.weight");
            },
            [&]() {
              return stack_entry_(w, mc, m + "fc1_g.weight",
                                  m + "fc1_x.weight", m + "fc1.weight");
            },
            std::move(bias));
        held_proj(b->fc1, m + "fc1_g/x.weight");
      }
    } else {
      b->fc1 = proj(p + "mlp.fc1.weight", p + "mlp.fc1.bias", Fh, D);
    }
    b->fc2 = proj(p + "mlp.fc2.weight", p + "mlp.fc2.bias", D, Fh);
    _blocks.push_back(std::move(b));
  }
  return ok;
}

bool
MetalDepthPro2::load_decoder_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) {
      if (ok && err != nullptr) {
        *err = fmt("depth-pro2: tensor '{}' is missing or not its shape",
                   what)();
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, n, false, kKey), n);
  };
  auto tap = [&](const std::string& n) {
    return keep(tap_entry_(w, mc, n), n);
  };
  _dec = std::make_unique<Decoder>();
  Decoder& d = *_dec;
  for (int i = 0; i < 4; ++i) {
    const std::string r = fmt("encoder.reassemble.{}.", i)();
    d.r_w[i] = t(r + "0.weight");
    d.r_b[i] = t(r + "0.bias");
    d.conv_w[i] = tap(fmt("decoder.convs.{}.weight", i)());
    const std::string fu = fmt("decoder.fusions.{}.", i)();
    for (int k = 1; k <= 2; ++k) {
      if (k == 1 && i == 3) { continue; }
      Decoder::Res& rs = k == 1 ? d.res1[i] : d.res2[i];
      const std::string p = fu + fmt("resnet{}.residual.", k)();
      rs.w1 = tap(p + "1.weight");
      rs.b1 = t(p + "1.bias");
      rs.w2 = tap(p + "3.weight");
      rs.b2 = t(p + "3.bias");
    }
    d.dec_w[i] = keep(convt_entry_(w, mc, fu + "deconv.weight"),
                      fu + "deconv.weight");
    d.out_w[i] = t(fu + "out_conv.weight");
    d.out_b[i] = t(fu + "out_conv.bias");
  }
  for (int i = 0; i < 2; ++i) {
    const std::string r = fmt("encoder.reassemble.{}.1.", i)();
    d.rt_w[i] = keep(convt_entry_(w, mc, r + "weight"), r + "weight");
    d.rt_b[i] = keep(convt_bias_entry_(w, mc, r + "bias", (4 - 2 * i) *
                                                         (4 - 2 * i)),
                     r + "bias");
  }
  d.r3_w = tap("encoder.reassemble.3.1.weight");
  d.r3_b = t("encoder.reassemble.3.1.bias");
  d.h0_w = tap("head.0.weight");
  d.h0_b = t("head.0.bias");
  d.h1_w = keep(convt_entry_(w, mc, "head.1.weight"), "head.1.weight");
  d.h1_b = keep(convt_bias_entry_(w, mc, "head.1.bias", 4), "head.1.bias");
  d.h2_w = tap("head.2.weight");
  d.h2_b = t("head.2.bias");
  d.h4_w = keep(f32_entry_(w, mc, "head.4.weight"), "head.4.weight");
  d.h4_b = keep(f32_entry_(w, mc, "head.4.bias"), "head.4.bias");
  return ok;
}

bool
MetalDepthPro2::load_focal_head_(std::string* err)
{
  WeightSet& w = *_ws;
  _fh = std::make_unique<FocalHead>();
  FocalHead& h = *_fh;
  bool ok = true;
  auto get = [&](const std::string& n, std::vector<float>* v) {
    if (!ok) { return; }
    if (!host_f32_(w, _mc, "head." + n, v) || v->empty()) {
      if (err != nullptr) {
        *err = fmt("depth-pro2: the focal head's '{}' is missing", n)();
      }
      ok = false;
      return;
    }
    _held += v->size() * 4u;
  };
  for (int i = 0; i < 4; ++i) {
    get(fmt("tap_norms.{}.weight", i)(), &h.tap_w[i]);
    get(fmt("tap_norms.{}.bias", i)(), &h.tap_b[i]);
  }
  get("proj.weight", &h.proj_w);
  get("proj.bias", &h.proj_b);
  get("query", &h.query);
  get("prefix_embed", &h.prefix);
  get("norm.weight", &h.norm_w);
  get("norm.bias", &h.norm_b);
  get("out.weight", &h.out_w);
  get("out.bias", &h.out_b);
  for (int i = 0; i < 2; ++i) {
    FocalHead::Blk& b = h.blk[i];
    const std::string p = fmt("blocks.{}.", i)();
    get(p + "norm1.weight", &b.n1w);
    get(p + "norm1.bias", &b.n1b);
    get(p + "attn.qkv.weight", &b.qkv_w);
    get(p + "attn.qkv.bias", &b.qkv_b);
    get(p + "attn.proj.weight", &b.proj_w);
    get(p + "attn.proj.bias", &b.proj_b);
    get(p + "norm2.weight", &b.n2w);
    get(p + "norm2.bias", &b.n2b);
    get(p + "mlp.fc1.weight", &b.fc1_w);
    get(p + "mlp.fc1.bias", &b.fc1_b);
    get(p + "mlp.fc2.weight", &b.fc2_w);
    get(p + "mlp.fc2.bias", &b.fc2_b);
  }
  if (ok && (h.proj_w.size() != (std::size_t)kFocalDim * 4u * 384u ||
             h.out_w.size() != 2u * kFocalDim ||
             h.blk[0].qkv_w.size() != 3u * kFocalDim * kFocalDim)) {
    if (err != nullptr) {
      *err = "depth-pro2: the focal head is not the released shape";
    }
    ok = false;
  }
  return ok;
}

// ---- the working set ------------------------------------------------------

bool
MetalDepthPro2::ensure_scratch_(int F, int gh, int gw, bool cached,
                                int window, int h, int w, std::string* err)
{
  if (_s && _s->F == F && _s->gh == gh && _s->gw == gw &&
      _s->cached == cached && _s->h == h && _s->w == w) {
    return true;
  }
  _s.reset();
  const Plan p = plan_(_cfg, F, gh, gw, cached, window, h, w);
  auto s = std::make_unique<Scratch>();
  s->F = F;
  s->gh = gh;
  s->gw = gw;
  s->h = h;
  s->w = w;
  s->cached = cached;
  bool ok = true;
  auto mk = [&](SharedBuffer* b, std::uint64_t bytes) {
    if (bytes == 0 || !ok) { return; }
    *b = _mc->make_shared_buffer((std::size_t)bytes);
    if (b->empty()) { ok = false; }
  };
  mk(&s->x, p.x);
  mk(&s->xs, p.xs);
  mk(&s->n, p.n);
  mk(&s->qkv, p.qkv);
  mk(&s->att, p.att);
  mk(&s->y, p.y);
  mk(&s->hid, p.h);
  mk(&s->hs, p.hs);
  for (int k = 0; k < 4; ++k) { mk(&s->taps[k], p.taps / 4u); }
  mk(&s->tokens, p.tokens);
  mk(&s->src, p.src);
  mk(&s->out, p.out);
  mk(&s->e[0], p.e0);
  mk(&s->e[1], p.e1);
  mk(&s->e[2], p.e2);
  mk(&s->e[3], p.e3);
  mk(&s->g1, p.g1);
  mk(&s->g2, p.g2);
  for (SharedBuffer* b : {&s->V, &s->R, &s->Tt, &s->U}) { mk(b, p.m); }
  mk(&s->A, p.big);
  mk(&s->X, p.big);
  mk(&s->hb, p.hb);
  mk(&s->h2, p.h2);
  if (cached) {
    mk(&s->pn, (std::uint64_t)kPre * _cfg.dim * 2u);
    mk(&s->pqkv, (std::uint64_t)kPre * 3u * _cfg.dim * 2u);
  }
  if (!ok) {
    if (err != nullptr) {
      *err = "depth-pro2: the working set did not allocate";
    }
    return false;
  }
  _s = std::move(s);
  return true;
}

const SharedBuffer&
MetalDepthPro2::rope_table_(int gh, int gw)
{
  for (const Rope& r : _ropes) {
    if (r.gh == gh && r.gw == gw) { return r.tab; }
  }
  // DINOv3's rotary embedding as timm builds it (normalize_coords "max"):
  // coordinates (i + 0.5) / max(gh, gw) * 2 - 1, periods 100^(2 i / 32),
  // angle 2 pi c / period, the 16 row frequencies then the 16 column
  // ones -- every step in f32, as torch computes it.
  const int T = gh * gw;
  std::vector<float> tab((std::size_t)T * 64u);
  float period[16];
  for (int i = 0; i < 16; ++i) {
    period[i] = (float)std::pow(100.0, 2.0 * i / 32.0);
  }
  const float g = (float)std::max(gh, gw);
  const float tp = (float)(2.0 * std::numbers::pi);
  for (int py = 0; py < gh; ++py) {
    for (int px = 0; px < gw; ++px) {
      const float cy = ((float)py + 0.5f) / g * 2.0f - 1.0f;
      const float cx = ((float)px + 0.5f) / g * 2.0f - 1.0f;
      float* row = tab.data() + (std::size_t)(py * gw + px) * 64u;
      for (int j = 0; j < 32; ++j) {
        const float c = j < 16 ? cy : cx;
        const float a = tp * c / period[j & 15];
        row[j] = std::cos(a);
        row[32 + j] = std::sin(a);
      }
    }
  }
  _ropes.push_back({gh, gw, relayvsr::upload_f32(_mc, tab)});
  return _ropes.back().tab;
}

const ComputeFunction*
MetalDepthPro2::attention_fn_(bool aq, bool ak, int i8)
{
  const int i = 4 * i8 + (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, i8 >= 1);
    MetalSageAttention::pv8_constants(fc, i8 >= 2);
    _fn_attn[i] = _lib_attn.function(
        _nax ? "attn_steel_nax_h_bd64" : "attn_steel_h_bd64", fc);
    _have_attn[i] = _fn_attn[i].valid();
    if (!_have_attn[i]) { return nullptr; }
  }
  return &_fn_attn[i];
}

// ---- the encoder ----------------------------------------------------------

void
MetalDepthPro2::attend_(ComputeEncoder& enc, const SharedBuffer& q,
                        std::size_t q_off, const SharedBuffer& k,
                        std::size_t k_off, const SharedBuffer& v,
                        std::size_t v_off, std::int64_t q_batch,
                        std::int64_t q_row, std::int64_t kv_batch,
                        std::int64_t kv_row, const SharedBuffer& o, int B,
                        int qL, int kL)
{
  const int D = _cfg.dim, H = D / kHd;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = kHd;
  p.qL = qL;
  p.kL = kL;
  p.gqa_factor = 1;
  p.scale = 1.0f / std::sqrt((float)kHd);
  p.NQ = (qL + bq - 1) / bq;
  p.NK = (kL + bk - 1) / bk;
  p.NQ_aligned = qL / bq;
  p.NK_aligned = kL / bk;
  p.qL_rem = qL - p.NQ_aligned * bq;
  p.kL_rem = kL - p.NK_aligned * bk;
  p.qL_off = 0;
  p.Q_strides[0] = q_batch;
  p.Q_strides[1] = kHd;
  p.Q_strides[2] = q_row;
  for (auto* st : {p.K_strides, p.V_strides}) {
    st[0] = kv_batch;
    st[1] = kHd;
    st[2] = kv_row;
  }
  p.O_strides[0] = (std::int64_t)qL * D;
  p.O_strides[1] = kHd;
  p.O_strides[2] = D;
  _flops.attention((long long)B * H, (long long)qL * kL, kHd);
  // SAGEATTENTION from sage_min_rows_() query rows: its prologue quantizes
  // ONE batch's Q and K (and V) as [1, H, rows, 64], so a batch of frames
  // runs a frame at a time -- each prologue then its attention, in order
  // on the encoder.
  if (_sage && _nax && qL >= sage_min_rows_()) {
    const bool want_pv8 = _sage->pv8_for(_sage_cfg);
    const ComputeFunction* fn8 =
        attention_fn_(qL % bq == 0, kL % bk == 0, want_pv8 ? 2 : 1);
    bool all = fn8 != nullptr;
    for (int f = 0; f < B && all; ++f) {
      const std::size_t qe = q_off / 2 + (std::size_t)f * q_batch;
      const std::size_t ke = k_off / 2 + (std::size_t)f * kv_batch;
      const std::size_t ve = v_off / 2 + (std::size_t)f * kv_batch;
      const MetalSageAttention::Operand qo{&q, qe, (int)q_row, kHd};
      const MetalSageAttention::Operand ko{&k, ke, (int)kv_row, kHd};
      const MetalSageAttention::Operand vo{&v, ve, (int)kv_row, kHd};
      std::string serr;
      if (!_sage->prepare(enc, qo, ko, H, H, qL, kL, kHd, bq, bk, _sage_cfg,
                          &serr, &vo) ||
          _sage->pv8_ready() != want_pv8) {
        // Nothing of this frame dispatched yet: it and the rest go dense
        // (sage_calls() says how many ran int8).
        all = false;
        if (f > 0) {
          // The frames from f on, densely.
          SteelAttnParams r = p;
          r.B = B - f;
          const ComputeFunction* fn =
              attention_fn_(qL % bq == 0, kL % bk == 0);
          if (fn == nullptr) { return; }
          enc.set_function(*fn);
          enc.set_buffer(0, q, qe * 2u);
          enc.set_buffer(1, k, ke * 2u);
          enc.set_buffer(2, v, ve * 2u);
          enc.set_buffer(3, o, (std::size_t)f * qL * D * 2u);
          enc.set_constant_bytes(4, &r, sizeof(r));
          enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H,
                        (unsigned)(B - f)},
                       {32, 4, 1});
          return;
        }
        break;
      }
      SteelAttnParams r = p;
      r.B = 1;
      enc.set_function(*fn8);
      enc.set_buffer(0, q, qe * 2u);
      enc.set_buffer(1, k, ke * 2u);
      enc.set_buffer(2, v, ve * 2u);
      enc.set_buffer(3, o, (std::size_t)f * qL * D * 2u);
      enc.set_constant_bytes(4, &r, sizeof(r));
      _sage->bind(enc);
      enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u},
                   {32, 4, 1});
      ++_sage_calls;
      if (want_pv8) { ++_sage_pv8_calls; }
    }
    if (all) { return; }
  }
  const ComputeFunction* fn = attention_fn_(qL % bq == 0, kL % bk == 0);
  if (fn == nullptr) { return; }
  enc.set_function(*fn);
  enc.set_buffer(0, q, q_off);
  enc.set_buffer(1, k, k_off);
  enc.set_buffer(2, v, v_off);
  enc.set_buffer(3, o, 0);
  enc.set_constant_bytes(4, &p, sizeof(p));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)B},
               {32, 4, 1});
}

bool
MetalDepthPro2::reserve_accel_(int F, int T, bool cached, int window,
                               std::string* err)
{
  // With no command buffer in flight: the int8 context's tuning of what
  // it met, then both scratches at this forward's largest shapes.
  _ops->tune_pending();
  const int D = _cfg.dim, Fh = _cfg.ffn;
  const int Fr = cached ? 1 : F;
  const int M = Fr * (kPre + T);
  if (_ops->i8_tier() >= 0) {
    // The activation at the deepest projection the int8 route takes; a
    // per-call weight (the accurate route: K >= 1024 where no layout is
    // held) at the largest such.
    const int tier = _ops->i8_tier();
    int ka = 0;
    std::int64_t wmax = 0;
    int wn = 0, wk = 0;
    const int n1 = (_cfg.swiglu ? 2 : 1) * Fh;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {3 * D, D}, {D, D}, {n1, D}, {D, Fh}}) {
      const bool held = relayvsr::held_group(k, tier) != 0;
      const bool acc = !held && k >= 1024;
      if (!held && !acc) { continue; }
      ka = std::max(ka, k);
      if (acc && (std::int64_t)n * k > wmax) {
        wmax = (std::int64_t)n * k;
        wn = n;
        wk = k;
      }
    }
    if (ka > 0 && !_ops->reserve_i8(M, ka, wn, wk)) {
      if (err != nullptr) {
        *err = "depth-pro2: the int8 GEMMs' scratch did not allocate";
      }
      return false;
    }
  }
  if (_sage) {
    const auto e = attn_extent_(_cfg, Fr, T, cached, window);
    std::string serr;
    _sage->reserve_pv8(_sage->pv8_for(_sage_cfg));
    if (e[0] > 0 &&
        !_sage->reserve(D / kHd, D / kHd, e[0], e[1], kHd, kNaxBq, kNaxBk,
                        _sage->pv8_for(_sage_cfg), &serr)) {
      if (err != nullptr) {
        *err = "depth-pro2: SageAttention's scratch did not allocate: " +
               serr;
      }
      return false;
    }
  }
  return true;
}

namespace {

void
ln_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
    std::size_t x_off, const SharedBuffer& w, const SharedBuffer& b,
    const SharedBuffer& out, int D, float eps, int rows)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, out, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, eps);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

void
gated_add_(ComputeEncoder& enc, const ComputeFunction& fn,
           const SharedBuffer& x, std::size_t x_off, const SharedBuffer& g,
           const SharedBuffer& y, int D, int per, int skip, int rows)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, g, 0);
  enc.set_buffer(2, y, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, per);
  enc.set_constant(5, skip);
  enc.set_constant(6, rows);
  enc.dispatch({(unsigned)D, (unsigned)rows, 1}, {64, 4, 1});
}

}  // namespace

void
MetalDepthPro2::mlp_(ComputeEncoder& enc, const Block& b, int rows,
                     const SharedBuffer& x, std::size_t x_off, int per,
                     int skip)
{
  const int D = _cfg.dim, Fh = _cfg.ffn;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  ln_(enc, _fn_ln, x, x_off, b.n2w, b.n2b, s.n, D, _cfg.eps, rows);
  if (_cfg.swiglu) {
    op.proj(enc, s.n, 0, b.fc1, s.hid, 0, rows);
    enc.set_function(_fn_swiglu);
    enc.set_buffer(0, s.hid, 0);
    enc.set_buffer(1, s.hs, 0);
    enc.set_constant(2, Fh);
    enc.set_constant(3, rows);
    enc.dispatch({(unsigned)Fh, (unsigned)rows, 1}, {64, 4, 1});
    op.proj(enc, s.hs, 0, b.fc2, s.y, 0, rows);
  } else {
    op.proj(enc, s.n, 0, b.fc1, s.hid, 0, rows);
    const unsigned n = (unsigned)rows * (unsigned)Fh;
    enc.set_function(_fn_gelu);
    enc.set_buffer(0, s.hid, 0);
    enc.set_constant(1, n);
    enc.dispatch({n, 1, 1}, {256, 1, 1});
    op.proj(enc, s.hid, 0, b.fc2, s.y, 0, rows);
  }
  gated_add_(enc, _fn_gadd, x, x_off, b.g2, s.y, D, per, skip, rows);
}

void
MetalDepthPro2::block_(ComputeEncoder& enc, const Block& b, int B, int L,
                       int T, const SharedBuffer& x, std::size_t x_off,
                       int skip)
{
  const int D = _cfg.dim, H = D / kHd;
  const int rows = B * L;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  ln_(enc, _fn_ln, x, x_off, b.n1w, b.n1b, s.n, D, _cfg.eps, rows);
  op.proj(enc, s.n, 0, b.qkv, s.qkv, 0, rows);
  enc.set_function(_fn_rope);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, rope_table_(s.gh, s.gw), 0);
  enc.set_constant(2, D);
  enc.set_constant(3, T);
  enc.set_constant(4, L);
  enc.set_constant(5, kPre);
  enc.set_constant(6, rows);
  enc.dispatch({32, 2u * (unsigned)H, (unsigned)rows}, {32, 2, 1});
  const std::int64_t row = 3 * (std::int64_t)D;
  attend_(enc, s.qkv, 0, s.qkv, (std::size_t)D * 2u, s.qkv,
          (std::size_t)D * 4u, (std::int64_t)L * row, row,
          (std::int64_t)L * row, row, s.att, B, L, L);
  op.proj(enc, s.att, 0, b.proj, s.y, 0, rows);
  gated_add_(enc, _fn_gadd, x, x_off, b.g1, s.y, D, L, skip, rows);
  mlp_(enc, b, rows, x, x_off, L, skip);
}

bool
MetalDepthPro2::ensure_rings_(Cache* c, int gh, int gw)
{
  if (c->_gh == gh && c->_gw == gw && !c->_rings.empty()) { return true; }
  c->reset();
  const std::size_t D = (std::size_t)_cfg.dim;
  const std::size_t W = (std::size_t)c->_window;
  const std::size_t L = kPre + W * (std::size_t)(gh * gw);
  for (std::size_t i = 0; i < _cfg.cross.size(); ++i) {
    auto r = std::make_unique<Cache::Ring>();
    r->pre = _mc->make_shared_buffer(W * kPre * D * 4u);
    r->pooled = _mc->make_shared_buffer(kPre * D * 4u);
    r->K = _mc->make_shared_buffer(L * D * 2u);
    r->V = _mc->make_shared_buffer(L * D * 2u);
    if (r->pre.empty() || r->pooled.empty() || r->K.empty() ||
        r->V.empty()) {
      c->reset();
      return false;
    }
    c->_rings.push_back(std::move(r));
  }
  c->_gh = gh;
  c->_gw = gw;
  return true;
}

void
MetalDepthPro2::cached_block_(ComputeEncoder& enc, const Block& b, int idx,
                              int T, Cache* c)
{
  // One frame's patches attend the pooled prefix and the last `window`
  // frames' patches (this one's included); its prefix keeps its input.
  const int D = _cfg.dim, H = D / kHd;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  Cache::Ring& r = *c->_rings[(std::size_t)idx];
  const int W = c->_window;
  const int slot = c->_seen % W;
  const int count = std::min(c->_seen + 1, W);
  const std::size_t px = (std::size_t)kPre * D * 4u;   // the patches' rows
  ln_(enc, _fn_ln, s.x, px, b.n1w, b.n1b, s.n, D, _cfg.eps, T);
  op.proj(enc, s.n, 0, b.qkv, s.qkv, 0, T);
  enc.set_function(_fn_rope);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, rope_table_(s.gh, s.gw), 0);
  enc.set_constant(2, D);
  enc.set_constant(3, T);
  enc.set_constant(4, T);
  enc.set_constant(5, 0);
  enc.set_constant(6, T);
  enc.dispatch({32, 2u * (unsigned)H, (unsigned)T}, {32, 2, 1});
  auto kv = [&](const SharedBuffer& src, int n, int row0) {
    enc.set_function(_fn_kv);
    enc.set_buffer(0, src, 0);
    enc.set_buffer(1, r.K, 0);
    enc.set_buffer(2, r.V, 0);
    enc.set_constant(3, D);
    enc.set_constant(4, n);
    enc.set_constant(5, row0);
    enc.dispatch({(unsigned)D, (unsigned)n, 1}, {64, 4, 1});
  };
  kv(s.qkv, T, kPre + slot * T);
  // The prefix ring and its mean over the frames it holds.
  enc.set_function(_fn_pool);
  enc.set_buffer(0, s.x, 0);
  enc.set_buffer(1, r.pre, 0);
  enc.set_buffer(2, r.pooled, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, slot);
  enc.set_constant(5, count);
  enc.dispatch({(unsigned)D, (unsigned)kPre, 1}, {64, 1, 1});
  ln_(enc, _fn_ln, r.pooled, 0, b.n1w, b.n1b, s.pn, D, _cfg.eps, kPre);
  op.proj(enc, s.pn, 0, b.qkv, s.pqkv, 0, kPre);
  kv(s.pqkv, kPre, 0);
  const std::int64_t row = 3 * (std::int64_t)D;
  const int kL = kPre + count * T;
  attend_(enc, s.qkv, 0, r.K, 0, r.V, 0, (std::int64_t)T * row, row,
          (std::int64_t)kL * D, D, s.att, 1, T, kL);
  op.proj(enc, s.att, 0, b.proj, s.y, 0, T);
  gated_add_(enc, _fn_gadd, s.x, px, b.g1, s.y, D, T, 0, T);
  mlp_(enc, b, T, s.x, px, T, 0);
}

void
MetalDepthPro2::encode_frames_(ComputeEncoder& enc,
                               const std::vector<Picture>& frames,
                               std::size_t first, std::size_t count, int h,
                               int w, int gh, int gw)
{
  // The pictures into the working set as they are, their 16 x 16 patches
  // (replicated past the edge, normalized) as rows, the patch embedding,
  // then each frame's cls token, registers and patches.
  Scratch& s = *_s;
  const int D = _cfg.dim, T = gh * gw;
  const std::size_t px = (std::size_t)3 * h * w;
  for (std::size_t i = 0; i < count; ++i) {
    const Picture& p = frames[first + i];
    const std::size_t es = p.kind == Picture::Kind::kU8   ? 1
                            : p.kind == Picture::Kind::kF16 ? 2
                                                            : 4;
    std::memcpy(static_cast<char*>(s.src.contents()) + i * px * es, p.data,
                px * es);
    const int kind = (int)p.kind;
    const int mode = p.kind == Picture::Kind::kU8 ? 0 : p.normalized ? 2 : 1;
    enc.set_function(_fn_patch[kind]);
    enc.set_buffer(0, s.src, i * px * es);
    enc.set_buffer(1, s.hid, i * (std::size_t)T * 768u * 2u);
    enc.set_constant(2, h);
    enc.set_constant(3, w);
    enc.set_constant(4, gw);
    enc.set_constant(5, mode);
    enc.set_constant(6, T);
    enc.dispatch({768, (unsigned)T, 1}, {256, 1, 1});
  }
  const int M = (int)count * T;
  _ops->gemm(enc, s.hid, 0, _pe_w, &_pe_b, s.y, 0, M, D, 768);
  enc.set_function(_fn_embed);
  enc.set_buffer(0, s.y, 0);
  enc.set_buffer(1, _cls, 0);
  enc.set_buffer(2, _reg, 0);
  enc.set_buffer(3, s.x, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, T);
  enc.set_constant(6, (int)count);
  enc.dispatch({(unsigned)D, (unsigned)(kPre + T), (unsigned)count},
               {64, 4, 1});
}

void
MetalDepthPro2::vit_(ComputeEncoder& enc, int F, int gh, int gw,
                     Cache* cache, bool focal_taps)
{
  const int D = _cfg.dim, T = gh * gw, L = kPre + T;
  Scratch& s = *_s;
  const std::set<int> cross(_cfg.cross.begin(), _cfg.cross.end());
  const bool focal = _cfg.kind == Config::Kind::kFocal;
  for (int i = 0; i < _cfg.depth; ++i) {
    const Block& b = *_blocks[(std::size_t)i];
    const bool is_cross = cross.count(i) != 0;
    if (focal) {
      // The focal trunk: each frame alone, a cross-frame block keeping
      // the prefix's input.
      block_(enc, b, F, L, T, s.x, 0, is_cross ? kPre : 0);
    } else if (!is_cross) {
      block_(enc, b, cache != nullptr ? 1 : F, L, T, s.x, 0, 0);
    } else if (cache != nullptr) {
      const int idx = (int)std::distance(
          _cfg.cross.begin(),
          std::find(_cfg.cross.begin(), _cfg.cross.end(), i));
      cached_block_(enc, b, idx, T, cache);
    } else if (F == 1) {
      block_(enc, b, 1, L, T, s.x, 0, kPre);
    } else {
      // The clip as one sequence: the frames' prefix tokens averaged, every
      // frame's patches; each frame keeps its own prefix.
      enc.set_function(_fn_gather);
      enc.set_buffer(0, s.x, 0);
      enc.set_buffer(1, s.xs, 0);
      enc.set_constant(2, D);
      enc.set_constant(3, T);
      enc.set_constant(4, F);
      enc.dispatch({(unsigned)D, (unsigned)(kPre + F * T), 1}, {64, 4, 1});
      block_(enc, b, 1, kPre + F * T, T, s.xs, 0, kPre);
      enc.set_function(_fn_scatter);
      enc.set_buffer(0, s.xs, 0);
      enc.set_buffer(1, s.x, 0);
      enc.set_constant(2, D);
      enc.set_constant(3, T);
      enc.set_constant(4, F);
      enc.dispatch({(unsigned)D, (unsigned)(F * T), 1}, {64, 4, 1});
    }
    const int Fr = cache != nullptr ? 1 : F;
    for (int k = 0; k < 4; ++k) {
      if (_cfg.taps[(std::size_t)k] != i) { continue; }
      if (focal_taps) {
        enc.set_function(_fn_cols);
        enc.set_buffer(0, s.x, 0);
        enc.set_buffer(1, s.tokens, 0);
        enc.set_constant(2, D);
        enc.set_constant(3, 4 * D);
        enc.set_constant(4, k * D);
        enc.set_constant(5, Fr * L);
        enc.dispatch({(unsigned)D, (unsigned)(Fr * L), 1}, {64, 4, 1});
      } else {
        enc.set_function(_fn_tap);
        enc.set_buffer(0, s.x, 0);
        enc.set_buffer(1, s.taps[k], 0);
        enc.set_constant(2, D);
        enc.set_constant(3, T);
        enc.set_constant(4, L);
        enc.set_constant(5, kPre);
        enc.set_constant(6, Fr * T);
        enc.dispatch({(unsigned)D, (unsigned)(Fr * T), 1}, {64, 4, 1});
      }
    }
  }
}

// ---- the decoder ----------------------------------------------------------

void
MetalDepthPro2::conv_(ComputeEncoder& enc, const ComputeFunction& fn, int bn,
                      const SharedBuffer& in, const SharedBuffer& w,
                      const SharedBuffer* b, const SharedBuffer& out,
                      const SharedBuffer* res, int H, int W, int Cin,
                      int Cout, int OH, int OW)
{
  enc.set_function(fn);
  enc.set_buffer(0, in, 0);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b != nullptr ? *b : w, 0);
  enc.set_buffer(3, out, 0);
  enc.set_constant(4, H);
  enc.set_constant(5, W);
  enc.set_constant(6, Cin);
  enc.set_constant(7, Cout);
  enc.set_constant(8, OH);
  enc.set_constant(9, OW);
  enc.set_constant(10, b != nullptr ? 1 : 0);
  enc.set_buffer(11, res != nullptr ? *res : in, 0);
  const unsigned m = (unsigned)((OH * OW + 63) / 64);
  enc.dispatch({(unsigned)((Cout + bn - 1) / bn) * 32u, m * 2u, 2},
               {32, 2, 2});
  _flops.gemm((long long)OH * OW, Cout, 9LL * Cin);
}

void
MetalDepthPro2::relu_(ComputeEncoder& enc, const SharedBuffer& x,
                      const SharedBuffer& out, std::size_t n)
{
  enc.set_function(_fn_relu);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, out, 0);
  enc.set_constant(2, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalDepthPro2::residual_(ComputeEncoder& enc, int which, int level,
                          const SharedBuffer& r, const SharedBuffer& res,
                          const SharedBuffer& out, int H, int W)
{
  const Decoder::Res& u =
      which == 1 ? _dec->res1[level] : _dec->res2[level];
  const int C = _cfg.dec;
  const bool b64 = C % 64 == 0;
  conv_(enc, _cv_relu[b64 ? 0 : 1], b64 ? 64 : 32, r, u.w1, &u.b1, _s->U,
        nullptr, H, W, C, C, H, W);
  conv_(enc, _cv_add[b64 ? 0 : 1], b64 ? 64 : 32, _s->U, u.w2, &u.b2, out,
        &res, H, W, C, C, H, W);
}

void
MetalDepthPro2::decode_frame_(ComputeEncoder& enc, int f, int gh, int gw,
                              int h, int w, std::size_t out_off)
{
  Scratch& s = *_s;
  const Decoder& d = *_dec;
  const relayvsr::Ops& op = *_ops;
  const int D = _cfg.dim, C = _cfg.dec, T = gh * gw;
  const std::size_t tap = (std::size_t)f * T * D * 2u;
  const auto& r = _cfg.reasm;
  auto pick = [&](const ComputeFunction* fns, int n, int cout) -> int {
    // The widest channel tile that divides Cout among the `n` offered
    // (128, 64, 32 in order).
    const int widths[3] = {128, 64, 32};
    const int first = 3 - n;
    for (int i = first; i < 3; ++i) {
      if (cout % widths[i] == 0) { return i - first; }
    }
    (void)fns;
    return n - 1;
  };
  auto bn_of = [](int n, int i) { return (n == 2 ? 64 : 128) >> i; };
  // THE PYRAMID. Level 3 (1/32): 1x1, then a stride-2 3x3.
  op.gemm(enc, s.taps[3], tap, d.r_w[3], &d.r_b[3], s.g1, 0, T, r[3], D);
  conv_(enc, _cv_s2, 128, s.g1, d.r3_w, &d.r3_b, s.g2, nullptr, gh, gw, r[3],
        r[3], gh / 2, gw / 2);
  {
    const int i = pick(_cv_s1, 3, C);
    conv_(enc, _cv_s1[i], bn_of(3, i), s.g2, d.conv_w[3], nullptr, s.e[3],
          nullptr, gh / 2, gw / 2, r[3], C, gh / 2, gw / 2);
  }
  // Level 2 (1/16): 1x1.
  op.gemm(enc, s.taps[2], tap, d.r_w[2], &d.r_b[2], s.g1, 0, T, r[2], D);
  {
    const int i = pick(_cv_s1, 3, C);
    conv_(enc, _cv_s1[i], bn_of(3, i), s.g1, d.conv_w[2], nullptr, s.e[2],
          nullptr, gh, gw, r[2], C, gh, gw);
  }
  // Level 1 (1/8): 1x1, the 2x transposed conv as a GEMM, read in place.
  op.gemm(enc, s.taps[1], tap, d.r_w[1], &d.r_b[1], s.g1, 0, T, r[1], D);
  op.gemm(enc, s.g1, 0, d.rt_w[1], &d.rt_b[1], s.g2, 0, T, 4 * r[1], r[1]);
  {
    const int i = pick(_cv_sh2, 3, C);
    conv_(enc, _cv_sh2[i], bn_of(3, i), s.g2, d.conv_w[1], nullptr, s.e[1],
          nullptr, gh, gw, r[1], C, 2 * gh, 2 * gw);
  }
  // Level 0 (1/4): 1x1, the 4x transposed conv, read in place.
  op.gemm(enc, s.taps[0], tap, d.r_w[0], &d.r_b[0], s.g1, 0, T, r[0], D);
  op.gemm(enc, s.g1, 0, d.rt_w[0], &d.rt_b[0], s.g2, 0, T, 16 * r[0],
          r[0]);
  {
    const int i = pick(_cv_sh4, 2, C);
    conv_(enc, _cv_sh4[i], bn_of(2, i), s.g2, d.conv_w[0], nullptr, s.e[0],
          nullptr, gh, gw, r[0], C, 4 * gh, 4 * gw);
  }
  // THE FUSIONS, coarse to fine. Each ends in its 2x deconv as a GEMM
  // (rows [H W, 4 C] = the 2x map's pixels in (dy, dx, c) order) and a 1x1
  // over those rows, so the 2x map stays shuffled until the next fusion
  // (or the head) reads it.
  auto up = [&](int lvl, int H, int W) {
    op.gemm(enc, s.V, 0, d.dec_w[lvl], nullptr, s.A, 0, H * W, 4 * C, C);
    op.gemm(enc, s.A, 0, d.out_w[lvl], &d.out_b[lvl], s.X, 0, 4 * H * W, C,
            C);
  };
  {
    const int H = gh / 2, W = gw / 2;
    relu_(enc, s.e[3], s.R, (std::size_t)H * W * C);
    residual_(enc, 2, 3, s.R, s.e[3], s.V, H, W);
    up(3, H, W);
  }
  for (int lvl = 2; lvl >= 0; --lvl) {
    const int H = gh << (2 - lvl), W = gw << (2 - lvl);
    enc.set_function(_fn_fuse);
    enc.set_buffer(0, s.X, 0);
    enc.set_buffer(1, s.e[lvl], 0);
    enc.set_buffer(2, s.V, 0);
    enc.set_buffer(3, s.R, 0);
    enc.set_constant(4, C);
    enc.set_constant(5, H);
    enc.set_constant(6, W);
    enc.dispatch({(unsigned)C, (unsigned)(H * W), 1}, {64, 4, 1});
    residual_(enc, 1, lvl, s.R, s.V, s.Tt, H, W);
    relu_(enc, s.Tt, s.R, (std::size_t)H * W * C);
    residual_(enc, 2, lvl, s.R, s.Tt, s.V, H, W);
    up(lvl, H, W);
  }
  // THE HEAD at 1/2: 3x3 to C / 2, the 2x transposed conv, 3x3 to 32 +
  // ReLU at full size, then 1x1 + ReLU cut to the picture.
  const int H0 = 4 * gh, W0 = 4 * gw, Ch = C / 2;
  {
    const int i = pick(_cv_sh2, 3, Ch);
    conv_(enc, _cv_sh2[i], bn_of(3, i), s.X, d.h0_w, &d.h0_b, s.A, nullptr,
          H0, W0, C, Ch, 2 * H0, 2 * W0);
  }
  op.gemm(enc, s.A, 0, d.h1_w, &d.h1_b, s.hb, 0, 4 * H0 * W0, 4 * Ch, Ch);
  conv_(enc, _cv_sh2_relu, 32, s.hb, d.h2_w, &d.h2_b, s.h2, nullptr,
        2 * H0, 2 * W0, Ch, 32, 4 * H0, 4 * W0);
  enc.set_function(_fn_head);
  enc.set_buffer(0, s.h2, 0);
  enc.set_buffer(1, d.h4_w, 0);
  enc.set_buffer(2, d.h4_b, 0);
  enc.set_buffer(3, s.out, out_off);
  enc.set_constant(4, 4 * W0);
  enc.set_constant(5, h);
  enc.set_constant(6, w);
  enc.dispatch({(unsigned)w, (unsigned)h, 1}, {32, 8, 1});
  _flops.gemm((long long)h * w, 1, 32);
}

bool
MetalDepthPro2::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) {
      *err = fmt("depth-pro2: {} failed: {}", what, ge)();
    }
    return false;
  }
  return true;
}

namespace {

std::vector<float>
f16_to_host_(const SharedBuffer& b, std::size_t n, std::size_t off = 0)
{
  std::vector<float> v(n);
  const auto* p = static_cast<const std::uint16_t*>(b.contents()) + off;
  for (std::size_t i = 0; i < n; ++i) { v[i] = relayvsr::from_f16(p[i]); }
  return v;
}

}  // namespace

bool
MetalDepthPro2::predict(const std::vector<Picture>& frames, int h, int w,
                        Cache* cache, std::vector<float>* out,
                        std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (_cfg.kind != Config::Kind::kDepth) {
    return fail("depth-pro2: predict() takes the depth model");
  }
  if (frames.empty() || h < 1 || w < 1) {
    return fail("depth-pro2: no picture");
  }
  const int gh = (h + 31) / 32 * 2, gw = (w + 31) / 32 * 2;
  const int T = gh * gw, D = _cfg.dim;
  const int F = (int)frames.size();
  if (cache != nullptr && !ensure_rings_(cache, gh, gw)) {
    return fail("depth-pro2: the video rings did not allocate");
  }
  if (!ensure_scratch_(F, gh, gw, cache != nullptr,
                       cache != nullptr ? cache->window() : 1, h, w, err)) {
    return false;
  }
  if (!reserve_accel_(F, T, cache != nullptr,
                      cache != nullptr ? cache->window() : 1, err)) {
    return false;
  }
  if (!_have_stream) {
    _stream = _mc->make_command_stream();
    _have_stream = true;
  }
  _flops.begin();
  Scratch& s = *_s;
  const std::size_t hw = (std::size_t)h * w;
  out->assign((std::size_t)F * hw, 0.0f);
  if (_debug != nullptr) {
    _debug->taps.assign(4, {});
    _debug->decoded.clear();
  }
  auto keep_taps = [&](int frames_in) {
    if (_debug == nullptr) { return; }
    for (int k = 0; k < 4; ++k) {
      const auto v = f16_to_host_(s.taps[k], (std::size_t)frames_in * T * D);
      _debug->taps[k].insert(_debug->taps[k].end(), v.begin(), v.end());
    }
  };
  auto keep_decoded = [&]() {
    if (_debug == nullptr || !_debug->decoded.empty()) { return; }
    // fusion 0's output, shuffled: row (y, x) of the 1/4 map holds the
    // 1/2 map's (2 y + dy, 2 x + dx) in (dy, dx, c) order.
    const int H = 4 * gh, W = 4 * gw, C = _cfg.dec;
    const auto v = f16_to_host_(s.X, (std::size_t)H * W * 4u * C);
    _debug->decoded.assign((std::size_t)4 * H * W * C, 0.0f);
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        for (int q = 0; q < 4; ++q) {
          const int oy = 2 * y + q / 2, ox = 2 * x + (q & 1);
          std::memcpy(&_debug->decoded[((std::size_t)oy * 2 * W + ox) * C],
                      &v[(((std::size_t)y * W + x) * 4 + q) * C],
                      (std::size_t)C * 4u);
        }
      }
    }
  };
  if (cache == nullptr) {
    // A CLIP: every frame through the encoder at once, then each frame's
    // decoder.
    {
      ComputeEncoder enc = _stream.begin_compute();
      encode_frames_(enc, frames, 0, (std::size_t)F, h, w, gh, gw);
      vit_(enc, F, gh, gw, nullptr, false);
      enc.end();
    }
    if (!commit_("the encoder", err)) { return false; }
    keep_taps(F);
    for (int f = 0; f < F; ++f) {
      ComputeEncoder enc = _stream.begin_compute();
      decode_frame_(enc, f, gh, gw, h, w, (std::size_t)f * hw * 4u);
      enc.end();
      if (!commit_("the decoder", err)) { return false; }
      if (f == 0) { keep_decoded(); }
    }
    std::memcpy(out->data(), s.out.contents(), (std::size_t)F * hw * 4u);
    return true;
  }
  // UNBUFFERED: a frame at a time through its rings.
  for (int f = 0; f < F; ++f) {
    {
      ComputeEncoder enc = _stream.begin_compute();
      encode_frames_(enc, frames, (std::size_t)f, 1, h, w, gh, gw);
      vit_(enc, 1, gh, gw, cache, false);
      decode_frame_(enc, 0, gh, gw, h, w, 0);
      enc.end();
    }
    if (!commit_("a frame", err)) {
      cache->reset();
      return false;
    }
    ++cache->_seen;
    keep_taps(1);
    if (f == 0) { keep_decoded(); }
    std::memcpy(out->data() + (std::size_t)f * hw, s.out.contents(),
                hw * 4u);
  }
  return true;
}

// ---- the focal estimator --------------------------------------------------

namespace {

// torch's antialiased bilinear resize of one axis (upsample_bilinear2d_aa,
// align_corners false): output i's taps over the input around its centre,
// a triangle filter widened by the scale when shrinking, normalized.
struct AaTaps {
  std::vector<int> first, count;
  std::vector<float> w;
  int width = 0;   // taps a row of `w`
};

AaTaps
aa_taps_(int in, int out)
{
  AaTaps t;
  const float scale = (float)in / (float)out;
  const float support = scale >= 1.0f ? scale : 1.0f;
  const float inv = scale >= 1.0f ? 1.0f / scale : 1.0f;
  t.width = (int)std::ceil(support) * 2 + 1;
  t.first.resize((std::size_t)out);
  t.count.resize((std::size_t)out);
  t.w.assign((std::size_t)out * t.width, 0.0f);
  for (int i = 0; i < out; ++i) {
    const float c = scale * ((float)i + 0.5f);
    const int lo = std::max((int)(c - support + 0.5f), 0);
    const int n = std::min((int)(c + support + 0.5f), in) - lo;
    float* w = t.w.data() + (std::size_t)i * t.width;
    float sum = 0.0f;
    for (int j = 0; j < n && j < t.width; ++j) {
      const float x = std::fabs(((float)(j + lo) - c + 0.5f) * inv);
      w[j] = x < 1.0f ? 1.0f - x : 0.0f;
      sum += w[j];
    }
    for (int j = 0; j < n && j < t.width; ++j) {
      w[j] = sum != 0.0f ? w[j] / sum : 0.0f;
    }
    t.first[(std::size_t)i] = lo;
    t.count[(std::size_t)i] = std::min(n, t.width);
  }
  return t;
}

// One normalized planar picture [3, h, w] resized to [3, oh, ow] (the
// width first, then the height, as torch's separable kernel runs), then
// the centred window [y0, y0 + ch) x [x0, x0 + cw) kept.
std::vector<float>
aa_resize_(const std::vector<float>& src, int h, int w, int oh, int ow,
           int y0, int x0, int ch, int cw)
{
  const AaTaps tx = aa_taps_(w, ow), ty = aa_taps_(h, oh);
  std::vector<float> mid((std::size_t)3 * h * ow);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      const float* row = src.data() + ((std::size_t)c * h + y) * w;
      float* o = mid.data() + ((std::size_t)c * h + y) * ow;
      for (int x = 0; x < ow; ++x) {
        const float* wt = tx.w.data() + (std::size_t)x * tx.width;
        float s = 0.0f;
        for (int j = 0; j < tx.count[(std::size_t)x]; ++j) {
          s += wt[j] * row[tx.first[(std::size_t)x] + j];
        }
        o[x] = s;
      }
    }
  }
  std::vector<float> out((std::size_t)3 * ch * cw);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < ch; ++y) {
      const int oy = y0 + y;
      const float* wt = ty.w.data() + (std::size_t)oy * ty.width;
      const int f = ty.first[(std::size_t)oy];
      for (int x = 0; x < cw; ++x) {
        float s = 0.0f;
        for (int j = 0; j < ty.count[(std::size_t)oy]; ++j) {
          s += wt[j] * mid[((std::size_t)c * h + f + j) * ow + x0 + x];
        }
        out[((std::size_t)c * ch + y) * cw + x] = s;
      }
    }
  }
  return out;
}

void
layer_norm_(const float* x, int n, const float* w, const float* b, float eps,
            float* out)
{
  double m = 0.0;
  for (int i = 0; i < n; ++i) { m += x[i]; }
  const float mean = (float)(m / n);
  double v = 0.0;
  for (int i = 0; i < n; ++i) {
    const double d = x[i] - mean;
    v += d * d;
  }
  const float r = 1.0f / std::sqrt((float)(v / n) + eps);
  for (int i = 0; i < n; ++i) { out[i] = (x[i] - mean) * r * w[i] + b[i]; }
}

// y [M, N] = x [M, K] W^T [K, N] + b, W stored [N, K].
void
linear_(const float* x, int M, int K, const std::vector<float>& W,
        const std::vector<float>& b, int N, float* y)
{
  for (int m = 0; m < M; ++m) {
    std::memcpy(y + (std::size_t)m * N, b.data(), (std::size_t)N * 4u);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, x, K,
              W.data(), K, 1.0f, y, N);
}

float
gelu_exact_(float x)
{
  return 0.5f * x * (1.0f + std::erf(x / (float)std::numbers::sqrt2));
}

}  // namespace

void
MetalDepthPro2::head_(const std::vector<float>& tokens, int F, int gh,
                      int gw, std::vector<float>* logits) const
{
  const FocalHead& fh = *_fh;
  const int D = _cfg.dim, L = kPre + gh * gw, E = kFocalDim;
  const int ph = (gh + 1) / 2, pw = (gw + 1) / 2;
  const int n = 1 + kPre + ph * pw;
  const int hd = E / kFocalHeads;
  logits->assign((std::size_t)F * 2u, 0.0f);
  // The 2-D sin-cos position of the pooled grid.
  std::vector<float> pos((std::size_t)ph * pw * E);
  {
    const int q = E / 4;
    std::vector<float> freq((std::size_t)q);
    for (int i = 0; i < q; ++i) {
      const float e = q > 1 ? 7.0f * (float)i / (float)(q - 1) : 0.0f;
      freq[(std::size_t)i] = (float)std::numbers::pi * std::exp2(e);
    }
    const float g = (float)std::max(ph, pw);
    for (int y = 0; y < ph; ++y) {
      for (int x = 0; x < pw; ++x) {
        const float cy = ((float)y + 0.5f - (float)ph / 2.0f) / g;
        const float cx = ((float)x + 0.5f - (float)pw / 2.0f) / g;
        float* p = pos.data() + ((std::size_t)y * pw + x) * E;
        for (int i = 0; i < q; ++i) {
          const float ay = cy * freq[(std::size_t)i];
          const float ax = cx * freq[(std::size_t)i];
          p[i] = std::sin(ay);
          p[q + i] = std::cos(ay);
          p[2 * q + i] = std::sin(ax);
          p[3 * q + i] = std::cos(ax);
        }
      }
    }
  }
  std::vector<float> normed((std::size_t)L * 4u * D), proj((std::size_t)L *
                                                          E);
  std::vector<float> x((std::size_t)n * E), t((std::size_t)n * E),
      qkv((std::size_t)n * 3u * E), att((std::size_t)n * E),
      hid((std::size_t)n * 4u * E), y((std::size_t)n * E), sc((std::size_t)n);
  for (int f = 0; f < F; ++f) {
    const float* tk = tokens.data() + (std::size_t)f * L * 4u * D;
    for (int r = 0; r < L; ++r) {
      for (int k = 0; k < 4; ++k) {
        layer_norm_(tk + ((std::size_t)r * 4u + k) * D, D,
                    fh.tap_w[k].data(), fh.tap_b[k].data(), 1e-5f,
                    normed.data() + ((std::size_t)r * 4u + k) * D);
      }
    }
    linear_(normed.data(), L, 4 * D, fh.proj_w, fh.proj_b, E, proj.data());
    // [query, prefix + its embedding, the patches pooled 2 x 2 + position]
    std::memcpy(x.data(), fh.query.data(), (std::size_t)E * 4u);
    for (int j = 0; j < kPre; ++j) {
      for (int c = 0; c < E; ++c) {
        x[(std::size_t)(1 + j) * E + c] =
            proj[(std::size_t)j * E + c] + fh.prefix[(std::size_t)j * E + c];
      }
    }
    for (int yy = 0; yy < ph; ++yy) {
      for (int xx = 0; xx < pw; ++xx) {
        float* o = x.data() + (std::size_t)(1 + kPre + yy * pw + xx) * E;
        const int y1 = std::min(2 * yy + 2, gh), x1 = std::min(2 * xx + 2,
                                                               gw);
        const float cnt = (float)((y1 - 2 * yy) * (x1 - 2 * xx));
        const float* p = pos.data() + ((std::size_t)yy * pw + xx) * E;
        for (int c = 0; c < E; ++c) {
          float s = 0.0f;
          for (int sy = 2 * yy; sy < y1; ++sy) {
            for (int sx = 2 * xx; sx < x1; ++sx) {
              s += proj[(std::size_t)(kPre + sy * gw + sx) * E + c];
            }
          }
          o[c] = s / cnt + p[c];
        }
      }
    }
    for (int bi = 0; bi < 2; ++bi) {
      const FocalHead::Blk& b = fh.blk[bi];
      for (int r = 0; r < n; ++r) {
        layer_norm_(x.data() + (std::size_t)r * E, E, b.n1w.data(),
                    b.n1b.data(), 1e-6f, t.data() + (std::size_t)r * E);
      }
      linear_(t.data(), n, E, b.qkv_w, b.qkv_b, 3 * E, qkv.data());
      const float scale = 1.0f / std::sqrt((float)hd);
      for (int hh = 0; hh < kFocalHeads; ++hh) {
        for (int i = 0; i < n; ++i) {
          const float* q = qkv.data() + (std::size_t)i * 3u * E + hh * hd;
          float mx = -INFINITY;
          for (int j = 0; j < n; ++j) {
            const float* k =
                qkv.data() + (std::size_t)j * 3u * E + E + hh * hd;
            float s = 0.0f;
            for (int c = 0; c < hd; ++c) { s += q[c] * k[c]; }
            sc[(std::size_t)j] = s * scale;
            mx = std::max(mx, sc[(std::size_t)j]);
          }
          float sum = 0.0f;
          for (int j = 0; j < n; ++j) {
            sc[(std::size_t)j] = std::exp(sc[(std::size_t)j] - mx);
            sum += sc[(std::size_t)j];
          }
          float* o = att.data() + (std::size_t)i * E + hh * hd;
          std::fill(o, o + hd, 0.0f);
          for (int j = 0; j < n; ++j) {
            const float* v =
                qkv.data() + (std::size_t)j * 3u * E + 2 * E + hh * hd;
            const float p = sc[(std::size_t)j] / sum;
            for (int c = 0; c < hd; ++c) { o[c] += p * v[c]; }
          }
        }
      }
      linear_(att.data(), n, E, b.proj_w, b.proj_b, E, y.data());
      for (std::size_t i = 0; i < x.size(); ++i) { x[i] += y[i]; }
      for (int r = 0; r < n; ++r) {
        layer_norm_(x.data() + (std::size_t)r * E, E, b.n2w.data(),
                    b.n2b.data(), 1e-6f, t.data() + (std::size_t)r * E);
      }
      linear_(t.data(), n, E, b.fc1_w, b.fc1_b, 4 * E, hid.data());
      for (float& v : hid) { v = gelu_exact_(v); }
      linear_(hid.data(), n, 4 * E, b.fc2_w, b.fc2_b, E, y.data());
      for (std::size_t i = 0; i < x.size(); ++i) { x[i] += y[i]; }
    }
    layer_norm_(x.data(), E, fh.norm_w.data(), fh.norm_b.data(), 1e-5f,
                t.data());
    for (int o = 0; o < 2; ++o) {
      float s = fh.out_b[(std::size_t)o];
      for (int c = 0; c < E; ++c) {
        s += t[(std::size_t)c] * fh.out_w[(std::size_t)o * E + c];
      }
      (*logits)[(std::size_t)f * 2u + o] = s;
    }
  }
}

bool
MetalDepthPro2::fov(const std::vector<Picture>& frames, int h, int w,
                    std::vector<std::array<float, 2>>* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (_cfg.kind != Config::Kind::kFocal) {
    return fail("depth-pro2: fov() takes the focal estimator");
  }
  if (frames.empty() || h < 1 || w < 1) {
    return fail("depth-pro2: no picture");
  }
  const auto in = fov_input_size(h, w);
  const auto cs = fov_crop_size_(h, w);
  const int ch = cs[0], cw = cs[1];
  const int y0 = (in[0] - ch) / 2, x0 = (in[1] - cw) / 2;
  const int gh = ch / 16, gw = cw / 16, T = gh * gw, L = kPre + T;
  const int F = (int)frames.size();
  // Each picture normalized and resized on the host (the bilinear resize is
  // the reference's own CPU arithmetic), then read as normalized f32.
  std::vector<std::vector<float>> rs((std::size_t)F);
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float sd[3] = {0.229f, 0.224f, 0.225f};
  for (int f = 0; f < F; ++f) {
    const Picture& p = frames[(std::size_t)f];
    std::vector<float> v((std::size_t)3 * h * w);
    for (std::size_t i = 0; i < v.size(); ++i) {
      float x = p.kind == Picture::Kind::kU8
                    ? (float)static_cast<const std::uint8_t*>(p.data)[i] /
                          255.0f
                : p.kind == Picture::Kind::kF16
                    ? relayvsr::from_f16(
                          static_cast<const std::uint16_t*>(p.data)[i])
                    : static_cast<const float*>(p.data)[i];
      if (!p.normalized) {
        const int c = (int)(i / ((std::size_t)h * w));
        x = (x - mean[c]) / sd[c];
      }
      v[i] = x;
    }
    rs[(std::size_t)f] = aa_resize_(v, h, w, in[0], in[1], y0, x0, ch, cw);
  }
  if (_debug != nullptr) {
    _debug->resized.clear();
    for (const auto& v : rs) {
      _debug->resized.insert(_debug->resized.end(), v.begin(), v.end());
    }
  }
  std::vector<Picture> pics((std::size_t)F);
  for (int f = 0; f < F; ++f) {
    pics[(std::size_t)f].data = rs[(std::size_t)f].data();
    pics[(std::size_t)f].kind = Picture::Kind::kF32;
    pics[(std::size_t)f].normalized = true;
  }
  if (!ensure_scratch_(F, gh, gw, false, 1, ch, cw, err)) { return false; }
  if (!reserve_accel_(F, gh * gw, false, 1, err)) { return false; }
  if (!_have_stream) {
    _stream = _mc->make_command_stream();
    _have_stream = true;
  }
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    encode_frames_(enc, pics, 0, (std::size_t)F, ch, cw, gh, gw);
    vit_(enc, F, gh, gw, nullptr, true);
    enc.end();
  }
  if (!commit_("the focal estimator", err)) { return false; }
  const std::size_t nt = (std::size_t)F * L * 4u * _cfg.dim;
  std::vector<float> tokens(nt);
  std::memcpy(tokens.data(), _s->tokens.contents(), nt * 4u);
  std::vector<float> logits;
  head_(tokens, F, gh, gw, &logits);
  if (_debug != nullptr) {
    _debug->tokens = tokens;
    _debug->logits = logits;
  }
  out->resize((std::size_t)F);
  const bool cropped = ch != in[0] || cw != in[1];
  for (int f = 0; f < F; ++f) {
    std::array<float, 2> a;
    for (int k = 0; k < 2; ++k) {
      const float l = logits[(std::size_t)f * 2u + k];
      a[(std::size_t)k] = 1.0f + 178.0f / (1.0f + std::exp(-l));
    }
    if (cropped) {
      // The angles of the crop carried to the whole picture.
      const double crh = (double)ch * h / in[0], crw = (double)cw * w / in[1];
      const float r0 = a[0] * (float)(std::numbers::pi / 180.0);
      const float r1 = a[1] * (float)(std::numbers::pi / 180.0);
      const float fx = (float)(crw / 2.0) / std::tan(r0 / 2.0f);
      const float fy = (float)(crh / 2.0) / std::tan(r1 / 2.0f);
      a[0] = 2.0f * std::atan(((float)w / 2.0f) / fx) *
             (float)(180.0 / std::numbers::pi);
      a[1] = 2.0f * std::atan(((float)h / 2.0f) / fy) *
             (float)(180.0 / std::numbers::pi);
    }
    (*out)[(std::size_t)f] = a;
  }
  return true;
}

float
MetalDepthPro2::median_focal_px(const std::vector<std::array<float, 2>>& fov,
                                int h, int w)
{
  if (fov.empty()) { return 0.0f; }
  // torch's median: the LOWER of the two middle values.
  auto med = [&](int k) {
    std::vector<float> v;
    for (const auto& a : fov) { v.push_back(a[(std::size_t)k]); }
    std::sort(v.begin(), v.end());
    return v[(v.size() - 1) / 2];
  };
  const float d2r = (float)(std::numbers::pi / 180.0);
  if (w < h) { return 0.5f * (float)w / std::tan(med(0) * d2r / 2.0f); }
  return 0.5f * (float)h / std::tan(med(1) * d2r / 2.0f);
}

}  // namespace genai
}  // namespace vpipe
