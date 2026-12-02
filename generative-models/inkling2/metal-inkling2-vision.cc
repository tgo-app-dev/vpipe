#include "generative-models/inkling2/metal-inkling2-vision.h"

#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/image-ops.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/perf-event.h"
#include "common/perf-scope.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <tuple>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

namespace fs = std::filesystem;

// Mirrors the vendored MLX steel `attention` AttnParams (attn_steel.metal).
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

// Pillow's 8-bit BICUBIC resize of planar u8 [3,sh,sw] -> [3,dh,dw] (the
// same pass pair as LFM3's tower): only for a picture past the bound.
void
resize_bicubic_u8_(const std::uint8_t* src, int sh, int sw,
                   std::uint8_t* dst, int dh, int dw)
{
  std::vector<int> bx, by;
  std::vector<float> wx, wy;
  const int kx = metal_compute::build_cubic_coeffs(
      sw, 0.0, dw, (double)sw / (double)dw, bx, wx);
  const int ky = metal_compute::build_cubic_coeffs(
      sh, 0.0, dh, (double)sh / (double)dh, by, wy);
  auto clip8 = [](float v) {
    return (std::uint8_t)std::min(255.0f, std::max(0.0f, std::round(v)));
  };
  std::vector<std::uint8_t> tmp((std::size_t)sh * dw);
  for (int c = 0; c < 3; ++c) {
    const std::uint8_t* s = src + (std::size_t)c * sh * sw;
    for (int y = 0; y < sh; ++y) {
      for (int x = 0; x < dw; ++x) {
        const float* w = &wx[(std::size_t)x * kx];
        const int x0 = bx[(std::size_t)x];
        float acc = 0.0f;
        for (int t = 0; t < kx && x0 + t < sw; ++t) {
          acc += w[t] * (float)s[(std::size_t)y * sw + x0 + t];
        }
        tmp[(std::size_t)y * dw + x] = clip8(acc);
      }
    }
    std::uint8_t* d = dst + (std::size_t)c * dh * dw;
    for (int y = 0; y < dh; ++y) {
      const float* w = &wy[(std::size_t)y * ky];
      const int y0 = by[(std::size_t)y];
      for (int x = 0; x < dw; ++x) {
        float acc = 0.0f;
        for (int t = 0; t < ky && y0 + t < sh; ++t) {
          acc += w[t] * (float)tmp[(std::size_t)(y0 + t) * dw + x];
        }
        d[(std::size_t)y * dw + x] = clip8(acc);
      }
    }
  }
}

std::string
lower_(std::string s)
{
  for (char& c : s) { c = (char)std::tolower((unsigned char)c); }
  return s;
}

// One axis of the position table's bilinear resample, as transformers'
// _interpolation_axis_taps_weights (half-pixel centres, border): taps
// t0, t1 and their weights for target index i of `size` over `side`.
void
axis_taps_(int i, int size, int side, int* t0, int* t1, float* w0,
           float* w1)
{
  const float src = ((float)i + 0.5f) * (float)side / (float)size - 0.5f;
  const float fl = std::floor(src);
  const int f = (int)fl;
  *t0 = std::clamp(f, 0, side - 1);
  *t1 = std::clamp(f + 1, 0, side - 1);
  *w0 = std::max(0.0f, 1.0f - std::fabs(src - fl));
  *w1 = std::max(0.0f, 1.0f - std::fabs(src - fl - 1.0f));
}

}  // namespace

bool
MetalInkling2VisionEncoder::Config::from_gguf(const GgufFile& g, Config* out,
                                              std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto arch = g.get_string("general.architecture");
  const auto vp = g.get_string("clip.vision.projector_type");
  if (!arch || *arch != "clip" || !vp || *vp != "inkling2v") {
    return fail("not an inkling2v mmproj");
  }
  Config c;
  auto gi = [&](const char* k, int d) {
    const auto v = g.get_int(k);
    return v ? (int)*v : d;
  };
  c.layers = gi("clip.vision.block_count", 0);
  c.hidden = gi("clip.vision.embedding_length", 0);
  c.ffn = gi("clip.vision.feed_forward_length", 0);
  c.n_heads = gi("clip.vision.attention.head_count", 0);
  c.patch = gi("clip.vision.patch_size", 0);
  c.merge = gi("clip.vision.spatial_merge_size", 2);
  c.out_hidden = gi("clip.vision.projection_dim", 0);
  if (const auto e = g.get_float("clip.vision.attention.layer_norm_epsilon")) {
    c.eps = (float)*e;
  }
  const auto mean = g.get_float_array("clip.vision.image_mean");
  const auto stdv = g.get_float_array("clip.vision.image_std");
  for (int i = 0; i < 3; ++i) {
    if (mean.size() == 3) { c.mean[i] = (float)mean[(std::size_t)i]; }
    if (stdv.size() == 3) { c.stdv[i] = (float)stdv[(std::size_t)i]; }
  }
  const GgufFile::Tensor* pe = g.tensor("v.position_embd.weight");
  const GgufFile::Tensor* m1 = g.tensor("mm.1.weight");
  if (pe == nullptr || pe->dims.size() < 2 || m1 == nullptr ||
      m1->dims.size() < 2) {
    return fail("no position table or projector");
  }
  const int side = (int)std::lround(std::sqrt((double)pe->dims[1]));
  if (side * side != (int)pe->dims[1]) {
    return fail("the position table is not square");
  }
  c.posemb_grid = side;
  c.proj_hidden = (int)m1->dims[1];
  if (c.layers <= 0 || c.hidden <= 0 || c.n_heads <= 0 || c.ffn <= 0 ||
      c.patch <= 0 || c.merge <= 0 || c.out_hidden <= 0 ||
      c.hidden % c.n_heads != 0 || c.head_dim() != 64) {
    return fail(fmt("unexpected sizes (hidden {}, heads {}, patch {})",
                    c.hidden, c.n_heads, c.patch)());
  }
  *out = c;
  return true;
}

std::string
MetalInkling2VisionEncoder::find_mmproj(const std::string& model)
{
  std::error_code ec;
  const fs::path dir = fs::is_directory(model, ec)
      ? fs::path(model) : fs::path(model).parent_path();
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const fs::path p = e.path();
    if (p.extension() != ".gguf") { continue; }
    if (lower_(p.filename().string()).find("mmproj") == std::string::npos) {
      continue;
    }
    auto g = GgufFile::open(p.string());
    if (!g) { continue; }
    const auto vp = g->get_string("clip.vision.projector_type");
    if (vp && *vp == "inkling2v") { found.push_back(p.string()); }
  }
  std::sort(found.begin(), found.end());
  // an unquantized projector first, else the first by name
  for (const auto& f : found) {
    const std::string n = lower_(fs::path(f).filename().string());
    if (n.find("f16") != std::string::npos ||
        n.find("f32") != std::string::npos) {
      return f;
    }
  }
  return found.empty() ? std::string() : found.front();
}

namespace {

// The matrices the tower runs its GEMMs on in f16 (load's f16()): held as
// f16 whatever 16- or 32-bit float the mmproj stores them in.
bool
held_as_f16_(const std::string& n)
{
  if (n == "v.patch_embd.weight" || n == "mm.1.weight" ||
      n == "mm.2.weight") {
    return true;
  }
  if (n.rfind("v.blk.", 0) != 0) { return false; }
  for (const char* s : {".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                        ".attn_out.weight", ".ffn_up.weight",
                        ".ffn_down.weight"}) {
    const std::size_t k = std::strlen(s);
    if (n.size() > k && n.compare(n.size() - k, k, s) == 0) { return true; }
  }
  return false;
}

}  // namespace

std::size_t
MetalInkling2VisionEncoder::weight_bytes(const std::string& mmproj)
{
  // What the tower HOLDS, not the file's size: a BF16 twin's matrices and
  // its F32 patch embedding are narrowed to f16 at load.
  auto g = GgufFile::open(mmproj);
  if (!g) { return 0; }
  std::size_t b = 0;
  for (const GgufFile::Tensor& t : g->tensors()) {
    const bool narrowed = (t.type == ggml::kBF16 || t.type == ggml::kF32) &&
                          held_as_f16_(t.name);
    b += narrowed ? (std::size_t)t.numel() * 2 : (std::size_t)t.nbytes;
  }
  return b;
}

std::unique_ptr<MetalInkling2VisionEncoder>
MetalInkling2VisionEncoder::load(std::shared_ptr<WeightSet> ws,
                                 const std::string& mmproj,
                                 metal_compute::MetalCompute* mc,
                                 std::string* err)
{
  auto fail = [&](std::string m)
      -> std::unique_ptr<MetalInkling2VisionEncoder> {
    if (err != nullptr) {
      *err = "MetalInkling2VisionEncoder: " + std::move(m);
    }
    return nullptr;
  };
  if (mc == nullptr || !mc->valid() || ws == nullptr) {
    return fail("no GPU or no weights");
  }
  auto g = GgufFile::open(mmproj);
  if (!g) { return fail("cannot open " + mmproj); }
  Config cfg;
  std::string why;
  if (!Config::from_gguf(*g, &cfg, &why)) { return fail(why); }

  auto m = std::unique_ptr<MetalInkling2VisionEncoder>(
      new MetalInkling2VisionEncoder());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_lib_dense = mc->load_library("dense_gemm");
  m->_lib_elt = mc->load_library("llm_elementwise");
  m->_lib_ink = mc->load_library("inkling2");
  m->_lib_attn = mc->load_library("attn_steel");
  m->_fn_gemm = m->_lib_dense.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_tokens = m->_lib_elt.function("transpose_abd_f16");
  m->_fn_embed = m->_lib_ink.function("ink_vis_embed");
  m->_fn_ln = m->_lib_ink.function("ink_vis_ln");
  m->_fn_heads = m->_lib_ink.function("ink_vis_heads");
  m->_fn_residual = m->_lib_ink.function("ink_vis_residual");
  m->_fn_gelu = m->_lib_ink.function("ink_vis_gelu");
  m->_fn_to_elt = m->_lib_ink.function("ink_to_elt");
  for (const auto* f :
       {&m->_fn_gemm, &m->_fn_tokens, &m->_fn_embed, &m->_fn_ln,
        &m->_fn_heads, &m->_fn_residual, &m->_fn_gelu, &m->_fn_to_elt}) {
    if (!f->valid()) { return fail("a kernel did not load"); }
  }
  if (!m->_lib_attn.valid()) { return fail("no steel attention"); }
  m->_attn_params = mc->make_shared_buffer(sizeof(SteelAttnParams));
  if (mc->supports_matrix_cores()) {
    if (std::getenv("VPIPE_INKLING2_VIS_NO_MMA2") == nullptr) {
      m->_lib_mma = mc->load_library("dense_gemm_mma");
      m->_fn_mma = m->_lib_mma.function("dense_gemm_mma_t_n128_f16");
      m->_fn_mma_deep =
          m->_lib_mma.function("dense_gemm_mma_t_n128x256_f16");
      m->_use_mma2 = m->_fn_mma.valid() && m->_fn_mma_deep.valid();
    }
    if (std::getenv("VPIPE_INKLING2_VIS_NO_NAX_ATTN") == nullptr) {
      m->_lib_attn_nax = mc->load_library("attn_steel_nax");
      m->_use_attn_nax = m->_lib_attn_nax.valid();
    }
  }

  // ---- weights, as the mmproj stores them ---------------------------
  const int C = cfg.hidden;
  auto typed = [&](const std::string& n, std::uint32_t type,
                   std::int64_t numel) -> SharedBuffer {
    const GgufFile::Tensor* t = g->tensor(n);
    if (t == nullptr || t->type != type || t->numel() != numel) {
      if (why.empty()) {
        why = n + ": missing, or not of the expected type and size";
      }
      return {};
    }
    SharedBuffer b =
        m->_ws->tensor(n, mc, WeightSet::Residency::Copied);
    if (b.empty() && why.empty()) { why = n + ": not read"; }
    m->_held += b.byte_size();
    return b;
  };
  auto f32 = [&](const std::string& n, std::int64_t numel) {
    return typed(n, ggml::kF32, numel);
  };
  // A tensor's values as f16, whatever 16- or 32-bit float the mmproj
  // stores: Unsloth's BF16 twin keeps the matrices BF16 and the patch
  // embedding F32, its F16 twin both F16. The tower runs its GEMMs in
  // f16, so a BF16 / F32 tensor is narrowed once, at load (exact for a
  // BF16 value within f16's range), into a buffer of its own.
  // False where a finite value is past f16's range (it would become an
  // inf without a word): such a file is refused, not run wrong.
  auto to_f16 = [](const SharedBuffer& raw, std::uint32_t type,
                   std::int64_t numel, std::uint16_t* out) {
    for (std::int64_t i = 0; i < numel; ++i) {
      float v;
      if (type == ggml::kBF16) {
        const std::uint32_t bits =
            (std::uint32_t)static_cast<const std::uint16_t*>(
                raw.contents())[i] << 16;
        std::memcpy(&v, &bits, 4);
      } else {
        v = static_cast<const float*>(raw.contents())[i];
      }
      const _Float16 h = (_Float16)v;
      if (std::isfinite(v) && !std::isfinite((float)h)) { return false; }
      std::memcpy(&out[i], &h, 2);
    }
    return true;
  };
  bool overflow = false;   // a narrowing's to_f16 refused a value
  auto f16 = [&](const std::string& n, std::int64_t N, std::int64_t K) {
    // The booking (weight_bytes) counts a narrowed matrix at f16 by its
    // name: one not in its list would be booked at the file's width.
    // Refused on ANY projector, so a new matrix missing from the list
    // fails every load, not only a BF16 twin's plan test.
    if (!held_as_f16_(n) && why.empty()) {
      why = n + ": not in held_as_f16_ (the booking)";
    }
    const GgufFile::Tensor* t = g->tensor(n);
    if (t == nullptr || t->numel() != N * K ||
        (t->type != ggml::kBF16 && t->type != ggml::kF32)) {
      return typed(n, ggml::kF16, N * K);
    }
    const std::uint32_t type = t->type;
    SharedBuffer b = m->_ws->derived("inkling2-vis/f16/" + n, [&]() {
      // Uncached: the source is consumed by the narrowing.
      SharedBuffer raw = m->_ws->read(n, mc, WeightSet::Residency::Copied);
      const std::size_t width = type == ggml::kF32 ? 4 : 2;
      if (raw.byte_size() < (std::size_t)(N * K) * width) {
        return SharedBuffer{};
      }
      SharedBuffer out = mc->make_shared_buffer((std::size_t)(N * K) * 2);
      if (out.empty()) { return SharedBuffer{}; }
      if (!to_f16(raw, type, N * K,
                  static_cast<std::uint16_t*>(out.contents()))) {
        overflow = true;
        return SharedBuffer{};
      }
      return out;
    });
    if (b.empty() && why.empty()) {
      why = n + (overflow ? ": a value past f16's range" : ": not read");
    }
    m->_held += b.byte_size();
    return b;
  };
  const std::int64_t P2 = (std::int64_t)3 * cfg.patch * cfg.patch;
  const std::int64_t G2 = (std::int64_t)cfg.posemb_grid * cfg.posemb_grid;
  m->_patch_w = f16("v.patch_embd.weight", C, P2);
  m->_pos = f32("v.position_embd.weight", G2 * C);
  m->_cls = f32("v.class_embd", C);
  m->_cls_pos = f32("v.class_position_embd.weight", C);
  m->_pre_w = f32("v.pre_ln.weight", C);
  m->_pre_b = f32("v.pre_ln.bias", C);
  const int S2 = cfg.merge * cfg.merge;
  m->_mm1 = f16("mm.1.weight", cfg.proj_hidden, (std::int64_t)S2 * C);
  m->_mm2 = f16("mm.2.weight", cfg.out_hidden, cfg.proj_hidden);
  m->_layers.resize((std::size_t)cfg.layers);
  for (int L = 0; L < cfg.layers; ++L) {
    const std::string p = "v.blk." + std::to_string(L) + ".";
    Layer& ly = m->_layers[(std::size_t)L];
    ly.ln1_w = f32(p + "ln1.weight", C);
    ly.ln1_b = f32(p + "ln1.bias", C);
    ly.ln2_w = f32(p + "ln2.weight", C);
    ly.ln2_b = f32(p + "ln2.bias", C);
    ly.ls1 = f32(p + "ls1.weight", C);
    ly.ls2 = f32(p + "ls2.weight", C);
    ly.q_b = f32(p + "attn_q.bias", C);
    ly.k_b = f32(p + "attn_k.bias", C);
    ly.v_b = f32(p + "attn_v.bias", C);
    ly.o_b = f32(p + "attn_out.bias", C);
    ly.o_w = f16(p + "attn_out.weight", C, C);
    ly.up_w = f16(p + "ffn_up.weight", cfg.ffn, C);
    ly.up_b = f32(p + "ffn_up.bias", cfg.ffn);
    ly.down_w = f16(p + "ffn_down.weight", C, cfg.ffn);
    ly.down_b = f32(p + "ffn_down.bias", C);
    // q | k | v fused into one [3C, C]: KEPT, so a derived entry, built
    // from the three read uncached (consumed)
    bool fine = true;
    for (const char* s : {"attn_q", "attn_k", "attn_v"}) {
      const GgufFile::Tensor* t = g->tensor(p + s + ".weight");
      fine = fine && t != nullptr &&
             (t->type == ggml::kF16 || t->type == ggml::kBF16 ||
              t->type == ggml::kF32) &&
             t->numel() == (std::int64_t)C * C;
    }
    if (!fine) {
      if (why.empty()) {
        why = p + "attn_q/k/v: not F16 / BF16 / F32 [C, C]";
      }
    } else {
      const std::size_t one = (std::size_t)C * C * 2;
      ly.qkv_w = m->_ws->derived(
          "inkling2-vis/f16/qkv/" + std::to_string(L), [&]() {
            SharedBuffer out = mc->make_shared_buffer(3 * one);
            if (out.empty()) { return SharedBuffer{}; }
            std::size_t at = 0;
            for (const char* s : {"attn_q", "attn_k", "attn_v"}) {
              const std::uint32_t type = g->tensor(p + s + ".weight")->type;
              SharedBuffer r = m->_ws->read(p + s + ".weight", mc,
                                            WeightSet::Residency::Copied);
              const std::size_t width = type == ggml::kF32 ? 4 : 2;
              if (r.byte_size() < one / 2 * width) { return SharedBuffer{}; }
              auto* dst = static_cast<std::uint8_t*>(out.contents()) + at;
              if (type == ggml::kF16) {
                std::memcpy(dst, r.contents(), one);
              } else {
                if (!to_f16(r, type, (std::int64_t)C * C,
                            reinterpret_cast<std::uint16_t*>(dst))) {
                  return SharedBuffer{};
                }
              }
              at += one;
            }
            return out;
          });
      if (ly.qkv_w.empty() && why.empty()) { why = p + "q|k|v: not built"; }
      m->_held += ly.qkv_w.byte_size();
    }
  }
  if (!why.empty()) { return fail(why); }
  return m;
}

void
MetalInkling2VisionEncoder::target_size(int H, int W, std::int64_t max_pixels,
                                        int* th, int* tw) const
{
  const int a = _cfg.cell();
  const std::int64_t bound =
      max_pixels > 0 ? std::min(max_pixels, _cfg.max_pixels) : _cfg.max_pixels;
  const std::int64_t ah = (std::int64_t)(H + a - 1) / a * a;
  const std::int64_t aw = (std::int64_t)(W + a - 1) / a * a;
  *th = H;
  *tw = W;
  if (ah * aw <= bound) { return; }
  // llama.cpp's calc_size_preserved_ratio past max_pixels
  const float beta =
      std::sqrt((float)H * (float)W / (float)bound);
  auto floor_by = [a](float v) {
    return (int)std::floor(v / (float)a) * a;
  };
  *th = std::max(a, floor_by((float)H / beta));
  *tw = std::max(a, floor_by((float)W / beta));
}

void
MetalInkling2VisionEncoder::preprocess(const std::uint8_t* rgb, int H, int W,
                                       std::int64_t max_pixels,
                                       std::vector<float>* px, int* h,
                                       int* w) const
{
  int th = 0, tw = 0;
  target_size(H, W, max_pixels, &th, &tw);
  std::vector<std::uint8_t> resized;
  const std::uint8_t* src = rgb;
  if (th != H || tw != W) {
    resized.resize((std::size_t)3 * th * tw);
    resize_bicubic_u8_(rgb, H, W, resized.data(), th, tw);
    src = resized.data();
  }
  const int a = _cfg.cell();
  const int ph = (th + a - 1) / a * a, pw = (tw + a - 1) / a * a;
  px->assign((std::size_t)3 * ph * pw, 0.0f);
  for (int c = 0; c < 3; ++c) {
    // the processor's fused rescale + normalise: (x - 255 mean) /
    // (255 std), the padding x = -1
    const float mu = _cfg.mean[c] * 255.0f, sd = _cfg.stdv[c] * 255.0f;
    const float pad = (-1.0f - mu) / sd;
    float* d = px->data() + (std::size_t)c * ph * pw;
    const std::uint8_t* s = src + (std::size_t)c * th * tw;
    for (int y = 0; y < ph; ++y) {
      for (int x = 0; x < pw; ++x) {
        d[(std::size_t)y * pw + x] =
            y < th && x < tw
                ? ((float)s[(std::size_t)y * tw + x] - mu) / sd
                : pad;
      }
    }
  }
  *h = ph;
  *w = pw;
}

LmVisionTower::Result
MetalInkling2VisionEncoder::encode(const std::uint8_t* rgb, int H, int W,
                                   std::int64_t max_pixels)
{
  if (rgb == nullptr || H <= 0 || W <= 0) { return {}; }
  std::vector<float> px;
  int h = 0, w = 0;
  preprocess(rgb, H, W, max_pixels, &px, &h, &w);
  return encode_normalized(px.data(), h, w);
}

std::size_t
MetalInkling2VisionEncoder::encode_scratch_bytes(const Config& c,
                                                 std::int64_t pixels)
{
  // the padded picture is at most the bound (a larger one is scaled to
  // whole cells within it), so at most px / patch^2 patches
  const std::int64_t px =
      pixels > 0 ? std::min(pixels, c.max_pixels) : c.max_pixels;
  const std::size_t N = (std::size_t)std::max<std::int64_t>(px, 0) /
                        ((std::size_t)c.patch * c.patch);
  const std::size_t n = N + 1;
  const std::size_t C = (std::size_t)c.hidden, F = (std::size_t)c.ffn;
  const std::size_t D = (std::size_t)c.head_dim();
  const std::size_t feat = (std::size_t)3 * c.patch * c.patch;
  const std::size_t tok = N / ((std::size_t)c.merge * c.merge);
  std::size_t e = 0;
  e += N * feat * 2;                    // the patches
  e += N * (16 + 16);                   // taps and weights
  e += n * (D / 2) * 2 * 4;             // the rope tables
  e += N * C * 2;                       // the patch embeddings
  e += n * C * 4;                       // the residual stream
  e += n * C * 2 * 2;                   // the normed rows, a projection
  e += n * 3 * C * 2;                   // q | k | v
  e += 4 * n * C * 2;                   // q, k, v, out head-major
  e += n * F * 2;                       // the MLP's activation
  e += N * C * 2;                       // the merger's input
  e += tok * ((std::size_t)c.proj_hidden + (std::size_t)c.out_hidden) * 2;
  return e;
}

LmVisionTower::Result
MetalInkling2VisionEncoder::encode_normalized(const float* px, int h, int w,
                                              std::vector<float>* vit_out,
                                              std::vector<float>* proj_out)
{
  PerfAuxScope _perf(_session, kPerfLaneLLM, kGvidLlmVision,
                     kPerfLlmVisionBegin, 1);
  const Config& c = _cfg;
  const int P = c.patch, M = c.merge, S2 = M * M;
  const int C = c.hidden, Hh = c.n_heads, D = c.head_dim(), F = c.ffn;
  const int unit = c.cell();
  Result res;
  if (px == nullptr || h <= 0 || w <= 0 || h % unit != 0 || w % unit != 0) {
    return res;
  }
  const int th = h / unit, tw = w / unit;   // the token grid
  const int gh = h / P, gw = w / P;         // the patch grid
  const int N = gh * gw;                    // patches
  const int n = N + 1;                      // with the class token
  const int ntok = N / S2;
  const int feat_dim = 3 * P * P;

  // Patches in merge order: row r = ((I tw + J) M + ki) M + kj is patch
  // (I M + ki, J M + kj); features (c, y, x), the mmproj's conv layout.
  // Its position-table taps, and RoPE angles: of the D / 2 pairs, pair
  // j < D / 4 turns at col * f_j, the rest at row * f_{j - D / 4},
  // positions from 1 (the class token, row 0, at 0).
  const std::size_t plane = (std::size_t)h * w;
  std::vector<_Float16> feat((std::size_t)N * feat_dim);
  std::vector<std::int32_t> idx((std::size_t)N * 4);
  std::vector<float> wt((std::size_t)N * 4);
  const int half = D / 2, quarter = D / 4;
  std::vector<float> cosb((std::size_t)n * half, 1.0f),
      sinb((std::size_t)n * half, 0.0f);
  std::vector<float> freq((std::size_t)quarter);
  for (int k = 0; k < quarter; ++k) {
    // base ** (arange(0, D/2, 2) / (D/2)) in f32, as the reference
    freq[(std::size_t)k] =
        1.0f / std::pow(c.rope_theta, (float)(2 * k) / (float)half);
  }
  const int G = c.posemb_grid;
  for (int r = 0; r < N; ++r) {
    const int blk = r / S2, k = r % S2;
    const int pi = (blk / tw) * M + k / M, pj = (blk % tw) * M + k % M;
    _Float16* fp = feat.data() + (std::size_t)r * feat_dim;
    int o = 0;
    for (int ch = 0; ch < 3; ++ch) {
      for (int y = 0; y < P; ++y) {
        const std::size_t row = (std::size_t)(pi * P + y) * w;
        for (int x = 0; x < P; ++x) {
          fp[o++] = (_Float16)px[(std::size_t)ch * plane + row +
                                 (std::size_t)(pj * P + x)];
        }
      }
    }
    int h0, h1, w0, w1;
    float hw0, hw1, ww0, ww1;
    axis_taps_(pi, gh, G, &h0, &h1, &hw0, &hw1);
    axis_taps_(pj, gw, G, &w0, &w1, &ww0, &ww1);
    std::int32_t* ip = idx.data() + (std::size_t)r * 4;
    float* wp = wt.data() + (std::size_t)r * 4;
    ip[0] = h0 * G + w0; wp[0] = hw0 * ww0;
    ip[1] = h0 * G + w1; wp[1] = hw0 * ww1;
    ip[2] = h1 * G + w0; wp[2] = hw1 * ww0;
    ip[3] = h1 * G + w1; wp[3] = hw1 * ww1;
    float* cr = cosb.data() + (std::size_t)(r + 1) * half;
    float* sr = sinb.data() + (std::size_t)(r + 1) * half;
    for (int j = 0; j < half; ++j) {
      const float a = j < quarter
          ? (float)(pj + 1) * freq[(std::size_t)j]
          : (float)(pi + 1) * freq[(std::size_t)(j - quarter)];
      cr[j] = std::cos(a);
      sr[j] = std::sin(a);
    }
  }

  auto buf = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  SharedBuffer featb = buf(feat.size() * 2);
  SharedBuffer idxb = buf(idx.size() * 4), wtb = buf(wt.size() * 4);
  SharedBuffer cosbuf = buf(cosb.size() * 4), sinbuf = buf(sinb.size() * 4);
  for (auto [dst, src, bytes] :
       {std::tuple{&featb, (const void*)feat.data(), feat.size() * 2},
        std::tuple{&idxb, (const void*)idx.data(), idx.size() * 4},
        std::tuple{&wtb, (const void*)wt.data(), wt.size() * 4},
        std::tuple{&cosbuf, (const void*)cosb.data(), cosb.size() * 4},
        std::tuple{&sinbuf, (const void*)sinb.data(), sinb.size() * 4}}) {
    if (dst->empty()) { return res; }
    std::memcpy(dst->contents(), src, bytes);
  }
  const std::size_t nC = (std::size_t)n * C;
  SharedBuffer pe = buf((std::size_t)N * C * 2);
  SharedBuffer x = buf(nC * 4);
  SharedBuffer hn = buf(nC * 2), o = buf(nC * 2);
  SharedBuffer qkv = buf(nC * 3 * 2);
  SharedBuffer qt = buf(nC * 2), kt = buf(nC * 2), vt = buf(nC * 2),
               at = buf(nC * 2);
  SharedBuffer act = buf((std::size_t)n * F * 2);
  SharedBuffer mi = buf((std::size_t)N * C * 2);
  SharedBuffer h1 = buf((std::size_t)ntok * c.proj_hidden * 2);
  SharedBuffer h2 = buf((std::size_t)ntok * c.out_hidden * 2);
  for (const SharedBuffer* b : {&pe, &x, &hn, &o, &qkv, &qt, &kt, &vt, &at,
                                &act, &mi, &h1, &h2}) {
    if (b->empty()) { return res; }
  }

  // Bidirectional attention over the class token and the patches: the
  // vendored MLX steel flash kernel (NAX on M5), head dim 64.
  const bool nax = _use_attn_nax;
  const int a_bq = nax ? 64 : 32, a_bk = nax ? 32 : 16;
  {
    auto* ap = static_cast<SteelAttnParams*>(_attn_params.contents());
    ap->B = 1; ap->H = Hh; ap->D = D; ap->qL = n; ap->kL = n;
    ap->gqa_factor = 1;
    ap->scale = 1.0f / std::sqrt((float)D);
    ap->NQ = (n + a_bq - 1) / a_bq; ap->NK = (n + a_bk - 1) / a_bk;
    ap->NQ_aligned = n / a_bq; ap->NK_aligned = n / a_bk;
    ap->qL_rem = n - ap->NQ_aligned * a_bq;
    ap->kL_rem = n - ap->NK_aligned * a_bk;
    ap->qL_off = 0;
    ap->Q_strides[0] = (std::int64_t)Hh * n * D;
    ap->Q_strides[1] = (std::int64_t)n * D; ap->Q_strides[2] = D;
    for (int i = 0; i < 3; ++i) {
      ap->K_strides[i] = ap->Q_strides[i];
      ap->V_strides[i] = ap->Q_strides[i];
      ap->O_strides[i] = ap->Q_strides[i];
    }
  }
  metal_compute::FunctionConstants fc;
  fc.set_bool(200, (n % a_bq) == 0).set_bool(201, (n % a_bk) == 0)
      .set_bool(300, false).set_bool(301, false).set_bool(302, false);
  const metal_compute::ComputeFunction fn_attn = nax
      ? _lib_attn_nax.function("attn_steel_nax_h_bd64", fc)
      : _lib_attn.function("attn_steel_h_bd64", fc);
  if (!fn_attn.valid()) { return res; }

  if (!_cs.valid()) { _cs = _mc->make_command_stream(); }
  metal_compute::CommandStream& stream = _cs;
  {
    ComputeEncoder enc = stream.begin_compute();
    // y [Mr, N] = xin [Mr, K] . wt[N, K]^T, f16
    auto gemm = [&](const SharedBuffer& xin, const SharedBuffer& wt,
                    const SharedBuffer& y, int Mr, int Nn, int K) {
      if (_use_mma2) {
        const bool deep = K >= 6144;
        const int BN = deep ? 256 : 128;
        enc.set_function(deep ? _fn_mma_deep : _fn_mma);
        enc.set_buffer(0, xin);
        enc.set_buffer(1, wt);
        enc.set_buffer(2, wt);          // bias slot unused (has_bias 0)
        enc.set_buffer(3, y);
        enc.set_constant(4, K);
        enc.set_constant(5, Nn);
        enc.set_constant(6, Mr);
        enc.set_constant(7, 0);
        enc.dispatch({(unsigned)(((Nn + BN - 1) / BN) * 256),
                      (unsigned)((Mr + 127) / 128), 1}, {256, 1, 1});
        return;
      }
      enc.set_function(_fn_gemm);
      enc.set_buffer(0, xin);
      enc.set_buffer(1, wt);
      enc.set_buffer(2, wt);
      enc.set_buffer(3, y);
      enc.set_constant(4, K);
      enc.set_constant(5, Nn);
      enc.set_constant(6, Mr);
      enc.set_constant(7, 0);
      enc.dispatch({(unsigned)(((Nn + 63) / 64) * 32),
                    (unsigned)(((Mr + 63) / 64) * 2), 2}, {32, 2, 2});
    };
    auto ln = [&](const SharedBuffer& wv, const SharedBuffer& bv,
                  bool to_x) {
      const int f32 = to_x ? 1 : 0;
      enc.set_function(_fn_ln);
      enc.set_buffer(0, x);
      enc.set_buffer(1, wv);
      enc.set_buffer(2, bv);
      enc.set_buffer(3, hn);
      enc.set_buffer(4, x);
      enc.set_constant(5, C);
      enc.set_constant(6, c.eps);
      enc.set_constant(7, f32);
      enc.dispatch({256u * (unsigned)n, 1, 1}, {256, 1, 1});
    };
    auto residual = [&](const SharedBuffer& bias, const SharedBuffer& lam) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, x);
      enc.set_buffer(1, o);
      enc.set_buffer(2, bias);
      enc.set_buffer(3, lam);
      enc.set_constant(4, C);
      enc.dispatch({(unsigned)C, (unsigned)n, 1}, {256, 1, 1});
    };
    auto gelu = [&](const SharedBuffer& y, const SharedBuffer* bias,
                    int rows, int cols) {
      const int hb = bias != nullptr ? 1 : 0;
      enc.set_function(_fn_gelu);
      enc.set_buffer(0, y);
      enc.set_buffer(1, bias != nullptr ? *bias : y);
      enc.set_constant(2, cols);
      enc.set_constant(3, hb);
      enc.dispatch({(unsigned)cols, (unsigned)rows, 1}, {256, 1, 1});
    };

    // the patch projection, the position table, the class token
    gemm(featb, _patch_w, pe, N, C, feat_dim);
    enc.set_function(_fn_embed);
    enc.set_buffer(0, pe);
    enc.set_buffer(1, _pos);
    enc.set_buffer(2, idxb);
    enc.set_buffer(3, wtb);
    enc.set_buffer(4, _cls);
    enc.set_buffer(5, _cls_pos);
    enc.set_buffer(6, x);
    enc.set_constant(7, C);
    enc.dispatch({(unsigned)C, (unsigned)n, 1}, {256, 1, 1});
    ln(_pre_w, _pre_b, true);

    for (int L = 0; L < c.layers; ++L) {
      const Layer& ly = _layers[(std::size_t)L];
      ln(ly.ln1_w, ly.ln1_b, false);
      gemm(hn, ly.qkv_w, qkv, n, 3 * C, C);
      enc.set_function(_fn_heads);
      enc.set_buffer(0, qkv);
      enc.set_buffer(1, ly.q_b);
      enc.set_buffer(2, ly.k_b);
      enc.set_buffer(3, ly.v_b);
      enc.set_buffer(4, cosbuf);
      enc.set_buffer(5, sinbuf);
      enc.set_buffer(6, qt);
      enc.set_buffer(7, kt);
      enc.set_buffer(8, vt);
      enc.set_constant(9, n);
      enc.set_constant(10, Hh);
      enc.set_constant(11, D);
      enc.dispatch({(unsigned)half, (unsigned)n, 3u * (unsigned)Hh},
                   {(unsigned)half, 1, 1});
      enc.set_function(fn_attn);
      enc.set_buffer(0, qt);
      enc.set_buffer(1, kt);
      enc.set_buffer(2, vt);
      enc.set_buffer(3, at);
      enc.set_buffer(4, _attn_params);
      enc.dispatch({32 * (unsigned)((n + a_bq - 1) / a_bq),
                    4 * (unsigned)Hh, 1}, {32, 4, 1});
      // [H, n, D] -> [n, H, D]
      enc.set_function(_fn_tokens);
      enc.set_buffer(0, at);
      enc.set_buffer(1, hn);
      enc.set_constant(2, Hh);
      enc.set_constant(3, n);
      enc.set_constant(4, D);
      enc.dispatch({(unsigned)D, (unsigned)n, (unsigned)Hh},
                   {(unsigned)D, 1, 1});
      gemm(hn, ly.o_w, o, n, C, C);
      residual(ly.o_b, ly.ls1);
      ln(ly.ln2_w, ly.ln2_b, false);
      gemm(hn, ly.up_w, act, n, F, C);
      gelu(act, &ly.up_b, n, F);
      gemm(act, ly.down_w, o, n, C, F);
      residual(ly.down_b, ly.ls2);
    }

    // the class token dropped; a cell's patches are adjacent rows, so
    // [N, C] IS [ntok, S2 C]
    {
      const int lds = C, ldo = C;
      enc.set_function(_fn_to_elt);
      enc.set_buffer(0, x, (std::size_t)C * 4);
      enc.set_buffer(1, mi);
      enc.set_constant(2, C);
      enc.set_constant(3, lds);
      enc.set_constant(4, ldo);
      enc.dispatch({(unsigned)C, (unsigned)N, 1}, {256, 1, 1});
    }
    gemm(mi, _mm1, h1, ntok, c.proj_hidden, S2 * C);
    gelu(h1, nullptr, ntok, c.proj_hidden);
    gemm(h1, _mm2, h2, ntok, c.out_hidden, c.proj_hidden);
  }
  std::string why;
  if (!stream.commit().wait_ok(&why)) {
    if (_session != nullptr) {
      _session->warn(fmt("MetalInkling2VisionEncoder: the encode failed on "
                         "the GPU ({})", why));
    }
    return res;
  }
  res.embeddings = std::move(h2);
  res.n_tokens = ntok;
  res.out_hidden = c.out_hidden;
  res.grid_h = th;
  res.grid_w = tw;
  if (vit_out != nullptr) {
    const auto* s = static_cast<const float*>(x.contents());
    vit_out->assign(s, s + nC);
  }
  if (proj_out != nullptr) {
    const auto* s = static_cast<const _Float16*>(res.embeddings.contents());
    proj_out->resize((std::size_t)ntok * c.out_hidden);
    for (std::size_t i = 0; i < proj_out->size(); ++i) {
      (*proj_out)[i] = (float)s[i];
    }
  }
  return res;
}

}  // namespace vpipe::genai
