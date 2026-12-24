#include "generative-models/muse-glimmer/metal-muse-glimmer-vision.h"

#include "generative-models/pil-resize.h"
#include "generative-models/shared/dit-flops.h"

#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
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
#include <set>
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

constexpr int kDP = 128;   // the head dim the attention runs at (96 padded)
constexpr float kDownScale = 64.0f;   // the last layer's down projection

std::string
lower_(std::string s)
{
  for (char& c : s) { c = (char)std::tolower((unsigned char)c); }
  return s;
}

bool
muse_projector_(const GgufFile& g)
{
  auto vp = g.get_string("clip.vision.projector_type");
  if (!vp) { vp = g.get_string("clip.projector_type"); }
  return vp && vp->rfind("muse-glimmer", 0) == 0;
}

// One axis of the position table's bilinear resample, as transformers'
// _interpolation_axis_taps_weights (half-pixel centres, padding "zeros":
// a tap off the table weighs 0), in f32: taps t0, t1 (clamped) and their
// weights for target index i of `size` over `side`.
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
  if (f < 0 || f > side - 1) { *w0 = 0.0f; }
  if (f + 1 < 0 || f + 1 > side - 1) { *w1 = 0.0f; }
}

// The matrices the tower runs its GEMMs on in f16 (load's f16()).
bool
held_as_f16_(const std::string& n)
{
  if (n == "mm.0.weight" || n == "mm.1.weight" || n == "mm.2.weight") {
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

// A 16- / 32-bit float tensor's values as f32.
bool
to_f32_(const void* raw, std::uint32_t type, std::int64_t numel, float* out)
{
  for (std::int64_t i = 0; i < numel; ++i) {
    if (type == ggml::kBF16) {
      const std::uint32_t bits =
          (std::uint32_t)static_cast<const std::uint16_t*>(raw)[i] << 16;
      std::memcpy(&out[i], &bits, 4);
    } else if (type == ggml::kF16) {
      out[i] = (float)static_cast<const _Float16*>(raw)[i];
    } else if (type == ggml::kF32) {
      out[i] = static_cast<const float*>(raw)[i];
    } else {
      return false;
    }
  }
  return true;
}

}  // namespace

bool
MetalMuseGlimmerVisionEncoder::Config::from_gguf(const GgufFile& g,
                                                 Config* out,
                                                 std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "clip" || !muse_projector_(g)) {
    return fail("not a muse-glimmer mmproj");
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
  const GgufFile::Tensor* m0 = g.tensor("mm.0.weight");
  const GgufFile::Tensor* m2 = g.tensor("mm.2.weight");
  if (pe == nullptr || pe->dims.size() < 2 || m0 == nullptr ||
      m0->dims.size() < 2 || m2 == nullptr || m2->dims.size() < 2) {
    return fail("no position table or projector");
  }
  const int side = (int)std::lround(std::sqrt((double)pe->dims[1]));
  if (side * side != (int)pe->dims[1]) {
    return fail("the position table is not square");
  }
  c.posemb_grid = side;
  // 1.0's projector (`muse-glimmer`) read the table at swapped axes and
  // took video unpooled (144 tokens a pair, 96 frames); 1.5's (and later)
  // at (row, col), pooled 2 x 2 (256, 600: its processor_config)
  {
    auto vp = g.get_string("clip.vision.projector_type");
    if (!vp) { vp = g.get_string("clip.projector_type"); }
    const bool v10 = vp && *vp == "muse-glimmer";
    c.ij_pos = !v10;
    // the A/B: 1 the swapped axes (1.0's read), 0 (row, col)
    if (const char* e = std::getenv("VPIPE_MUSE_VIS_SWAP_POS")) {
      c.ij_pos = std::atoi(e) == 0;
    }
    c.video_pool = v10 ? 1 : 2;
    c.video_max_tokens = v10 ? 144 : 256;
    c.video_max_frames = v10 ? 96 : 600;
  }
  // the window: the position table's side in patches (the reference's
  // pos_emb_height * patch_size pixels)
  c.window = side;
  c.proj_in = (int)m0->dims[0];
  c.proj_hidden = (int)m0->dims[1];
  if ((int)m2->dims[1] != c.out_hidden) {
    return fail("the projection's width is not projection_dim");
  }
  if (c.layers <= 0 || c.hidden <= 0 || c.n_heads <= 0 || c.ffn <= 0 ||
      c.patch <= 0 || c.merge <= 0 || c.out_hidden <= 0 ||
      c.hidden % c.n_heads != 0 || c.head_dim() > kDP ||
      c.head_dim() % 4 != 0 ||
      c.proj_in != c.merge * c.merge * c.hidden) {
    return fail(fmt("unexpected sizes (hidden {}, heads {}, patch {})",
                    c.hidden, c.n_heads, c.patch)());
  }
  *out = c;
  return true;
}

std::string
MetalMuseGlimmerVisionEncoder::find_mmproj(const std::string& model)
{
  std::error_code ec;
  const fs::path dir = fs::is_directory(model, ec)
      ? fs::path(model) : fs::path(model).parent_path();
  std::vector<std::string> found;
  for (const fs::path& d : {dir, dir.parent_path()}) {
    for (const auto& e : fs::directory_iterator(d, ec)) {
      const fs::path p = e.path();
      if (p.extension() != ".gguf") { continue; }
      const std::string n = lower_(p.filename().string());
      if (n.find("mmproj") == std::string::npos || n.rfind("._", 0) == 0) {
        continue;
      }
      auto g = GgufFile::open(p.string());
      if (g && muse_projector_(*g)) { found.push_back(p.string()); }
    }
    if (!found.empty()) { break; }
  }
  std::sort(found.begin(), found.end());
  for (const auto& f : found) {
    const std::string n = lower_(fs::path(f).filename().string());
    if (n.find("f16") != std::string::npos ||
        n.find("bf16") != std::string::npos ||
        n.find("f32") != std::string::npos) {
      return f;
    }
  }
  return found.empty() ? std::string() : found.front();
}

std::size_t
MetalMuseGlimmerVisionEncoder::weight_bytes(const std::string& mmproj)
{
  // What the tower HOLDS: the matrices at f16, the two patch slabs as one
  // f16 matrix (a still's) and side by side (a video pair's), the rest
  // (norms, biases, the position table) at f32.
  auto g = GgufFile::open(mmproj);
  if (!g) { return 0; }
  std::size_t b = 0;
  for (const GgufFile::Tensor& t : g->tensors()) {
    if (t.name == "v.patch_embd.weight.1") {
      // a video's pair weight: both slabs side by side at f16
      b += (std::size_t)t.numel() * 2 * 2;
      continue;
    }
    if (held_as_f16_(t.name) || t.name == "v.patch_embd.weight") {
      b += (std::size_t)t.numel() * 2;
    } else {
      b += (std::size_t)t.numel() * 4;
    }
  }
  // q | k | v fused, at f16 as the three were; the ones row, the last
  // layer's scaled bias and its scale
  const auto C = g->get_int("clip.vision.embedding_length");
  return b + (std::size_t)(C ? *C : 0) * 4 * 3;
}

std::unique_ptr<MetalMuseGlimmerVisionEncoder>
MetalMuseGlimmerVisionEncoder::load(std::shared_ptr<WeightSet> ws,
                                    const std::string& mmproj,
                                    metal_compute::MetalCompute* mc,
                                    std::string* err)
{
  auto fail = [&](std::string m)
      -> std::unique_ptr<MetalMuseGlimmerVisionEncoder> {
    if (err != nullptr) {
      *err = "MetalMuseGlimmerVisionEncoder: " + std::move(m);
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

  auto m = std::unique_ptr<MetalMuseGlimmerVisionEncoder>(
      new MetalMuseGlimmerVisionEncoder());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_lib_dense = mc->load_library("dense_gemm");
  m->_lib_ink = mc->load_library("inkling2");
  m->_lib_mg = mc->load_library("muse_glimmer");
  m->_lib_attn = mc->load_library("attn_steel");
  m->_fn_gemm = m->_lib_dense.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_ln = m->_lib_ink.function("ink_vis_ln");
  m->_fn_residual = m->_lib_ink.function("ink_vis_residual");
  m->_fn_gelu = m->_lib_ink.function("ink_vis_gelu");
  m->_fn_embed = m->_lib_mg.function("mgv_embed");
  m->_fn_heads = m->_lib_mg.function("mgv_heads");
  m->_fn_unheads = m->_lib_mg.function("mgv_unheads");
  m->_fn_shuffle = m->_lib_mg.function("mgv_pool_shuffle");
  m->_fn_rms = m->_lib_mg.function("mgv_rms");
  for (const auto* f :
       {&m->_fn_gemm, &m->_fn_ln, &m->_fn_residual, &m->_fn_gelu,
        &m->_fn_embed, &m->_fn_heads, &m->_fn_unheads, &m->_fn_shuffle,
        &m->_fn_rms}) {
    if (!f->valid()) { return fail("a kernel did not load"); }
  }
  if (!m->_lib_attn.valid()) { return fail("no steel attention"); }
  if (mc->supports_matrix_cores()) {
    if (std::getenv("VPIPE_MUSE_VIS_NO_MMA2") == nullptr) {
      m->_lib_mma = mc->load_library("dense_gemm_mma");
      m->_fn_mma = m->_lib_mma.function("dense_gemm_mma_t_n128_f16");
      m->_fn_mma_deep =
          m->_lib_mma.function("dense_gemm_mma_t_n128x256_f16");
      m->_use_mma2 = m->_fn_mma.valid() && m->_fn_mma_deep.valid();
    }
    if (std::getenv("VPIPE_MUSE_VIS_NO_NAX_ATTN") == nullptr) {
      m->_lib_attn_nax = mc->load_library("attn_steel_nax");
      m->_use_attn_nax = m->_lib_attn_nax.valid();
    }
  }
  for (int aq = 0; aq < 2; ++aq) {
    for (int ak = 0; ak < 2; ++ak) {
      metal_compute::FunctionConstants fc;
      fc.set_bool(200, aq != 0).set_bool(201, ak != 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false);
      m->_fn_attn[aq][ak] = m->_use_attn_nax
          ? m->_lib_attn_nax.function("attn_steel_nax_h_bd128", fc)
          : m->_lib_attn.function("attn_steel_h_bd128", fc);
      if (!m->_fn_attn[aq][ak].valid()) {
        return fail("the attention did not load");
      }
    }
  }

  // ---- weights -------------------------------------------------------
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
    SharedBuffer b = m->_ws->tensor(n, mc, WeightSet::Residency::Copied);
    if (b.empty() && why.empty()) { why = n + ": not read"; }
    m->_held += b.byte_size();
    return b;
  };
  auto f32 = [&](const std::string& n, std::int64_t numel) {
    return typed(n, ggml::kF32, numel);
  };
  // Tensors summed (several: the patch slabs) or concatenated by rows
  // (q | k | v), as f16 in one KEPT buffer (a derived entry), the sources
  // read uncached; false past f16's range (refused, not run wrong).
  auto build_f16 = [&](const std::string& key,
                       const std::vector<std::string>& names,
                       std::int64_t numel_each, bool sum,
                       float scale = 1.0f) -> SharedBuffer {
    for (const auto& n : names) {
      const GgufFile::Tensor* t = g->tensor(n);
      if (t == nullptr || t->numel() != numel_each ||
          (t->type != ggml::kBF16 && t->type != ggml::kF16 &&
           t->type != ggml::kF32)) {
        if (why.empty()) { why = n + ": missing, or not a float tensor"; }
        return {};
      }
    }
    bool overflow = false;
    const std::int64_t out_n = sum ? numel_each
                                   : numel_each * (std::int64_t)names.size();
    SharedBuffer b = m->_ws->derived("muse-vis/f16/" + key, [&]() {
      SharedBuffer out = mc->make_shared_buffer((std::size_t)out_n * 2);
      if (out.empty()) { return SharedBuffer{}; }
      std::vector<float> acc((std::size_t)numel_each, 0.0f), one;
      auto* dst = static_cast<_Float16*>(out.contents());
      for (std::size_t k = 0; k < names.size(); ++k) {
        const GgufFile::Tensor* t = g->tensor(names[k]);
        SharedBuffer raw =
            m->_ws->read(names[k], mc, WeightSet::Residency::Copied);
        if (raw.empty()) { return SharedBuffer{}; }
        one.resize((std::size_t)numel_each);
        if (!to_f32_(raw.contents(), t->type, numel_each, one.data())) {
          return SharedBuffer{};
        }
        if (sum) {
          for (std::int64_t i = 0; i < numel_each; ++i) {
            acc[(std::size_t)i] += one[(std::size_t)i];
          }
        } else {
          for (std::int64_t i = 0; i < numel_each; ++i) {
            const _Float16 h = (_Float16)(one[(std::size_t)i] * scale);
            if (!std::isfinite((float)h)) { overflow = true; }
            dst[(std::int64_t)k * numel_each + i] = h;
          }
        }
      }
      if (sum) {
        for (std::int64_t i = 0; i < numel_each; ++i) {
          const _Float16 h = (_Float16)acc[(std::size_t)i];
          if (!std::isfinite((float)h)) { overflow = true; }
          dst[i] = h;
        }
      }
      if (overflow) { return SharedBuffer{}; }
      return out;
    });
    if (b.empty() && why.empty()) {
      why = key + (overflow ? ": a value past f16's range" : ": not built");
    }
    m->_held += b.byte_size();
    return SharedBuffer(std::move(b));
  };
  auto f16 = [&](const std::string& n, std::int64_t numel) {
    return build_f16(n, {n}, numel, false);
  };
  const std::int64_t P2 = (std::int64_t)3 * cfg.patch * cfg.patch;
  const std::int64_t G2 = (std::int64_t)cfg.posemb_grid * cfg.posemb_grid;
  // the two temporal slabs summed: a still is its frame twice
  {
    std::vector<std::string> slabs = {"v.patch_embd.weight"};
    if (g->tensor("v.patch_embd.weight.1") != nullptr) {
      slabs.push_back("v.patch_embd.weight.1");
    }
    m->_patch_w = build_f16("patch", slabs, C * P2, true);
    // a video pair's: row c = [slab 0 row c | slab 1 row c]
    if (slabs.size() == 2 && !m->_patch_w.empty()) {
      bool ok = true;
      for (const auto& n : slabs) {
        const GgufFile::Tensor* t = g->tensor(n);
        ok = ok && t->numel() == C * P2 &&
             (t->type == ggml::kBF16 || t->type == ggml::kF16 ||
              t->type == ggml::kF32);
      }
      if (ok) {
        bool overflow = false;
        m->_patch_w2 = m->_ws->derived("muse-vis/f16/patch2", [&]() {
          SharedBuffer out =
              mc->make_shared_buffer((std::size_t)(2 * C * P2) * 2);
          if (out.empty()) { return SharedBuffer{}; }
          auto* dst = static_cast<_Float16*>(out.contents());
          std::vector<float> one((std::size_t)(C * P2));
          for (int k = 0; k < 2; ++k) {
            const GgufFile::Tensor* t = g->tensor(slabs[(std::size_t)k]);
            SharedBuffer raw = m->_ws->read(slabs[(std::size_t)k], mc,
                                            WeightSet::Residency::Copied);
            if (raw.empty() ||
                !to_f32_(raw.contents(), t->type, C * P2, one.data())) {
              return SharedBuffer{};
            }
            for (std::int64_t r = 0; r < C; ++r) {
              for (std::int64_t j = 0; j < P2; ++j) {
                const _Float16 h = (_Float16)one[(std::size_t)(r * P2 + j)];
                if (!std::isfinite((float)h)) { overflow = true; }
                dst[r * 2 * P2 + k * P2 + j] = h;
              }
            }
          }
          if (overflow) { return SharedBuffer{}; }
          return out;
        });
        if (m->_patch_w2.empty()) {
          why = "patch2: not built";
        } else {
          m->_held += m->_patch_w2.byte_size();
        }
      }
    }
  }
  m->_pos = f32("v.position_embd.weight", G2 * C);
  m->_pre_w = f32("v.pre_ln.weight", C);
  m->_pre_b = f32("v.pre_ln.bias", C);
  m->_post_w = f32("v.post_ln.weight", C);
  m->_post_b = f32("v.post_ln.bias", C);
  m->_mm0 = f16("mm.0.weight", (std::int64_t)cfg.proj_hidden * cfg.proj_in);
  m->_mm1 = f16("mm.1.weight",
                (std::int64_t)cfg.proj_hidden * cfg.proj_hidden);
  m->_mm2 = f16("mm.2.weight",
                (std::int64_t)cfg.out_hidden * cfg.proj_hidden);
  m->_ones = mc->make_shared_buffer((std::size_t)C * 4);
  if (m->_ones.empty()) { return fail("out of memory"); }
  m->_held += (std::size_t)C * 4;
  for (int i = 0; i < C; ++i) {
    static_cast<float*>(m->_ones.contents())[i] = 1.0f;
  }
  m->_layers.resize((std::size_t)cfg.layers);
  for (int L = 0; L < cfg.layers && why.empty(); ++L) {
    const std::string p = "v.blk." + std::to_string(L) + ".";
    Layer& ly = m->_layers[(std::size_t)L];
    ly.ln1_w = f32(p + "ln1.weight", C);
    ly.ln1_b = f32(p + "ln1.bias", C);
    ly.ln2_w = f32(p + "ln2.weight", C);
    ly.ln2_b = f32(p + "ln2.bias", C);
    ly.q_b = f32(p + "attn_q.bias", C);
    ly.k_b = f32(p + "attn_k.bias", C);
    ly.v_b = f32(p + "attn_v.bias", C);
    ly.o_b = f32(p + "attn_out.bias", C);
    ly.o_w = f16(p + "attn_out.weight", (std::int64_t)C * C);
    ly.up_w = f16(p + "ffn_up.weight", (std::int64_t)cfg.ffn * C);
    ly.up_b = f32(p + "ffn_up.bias", cfg.ffn);
    // The last layer's feed-forward writes values past f16's range (1.9e5
    // on real pictures, every picture): its down projection runs at a
    // 64th, the bias with it, and the residual takes it back x 64.
    const bool last = L == cfg.layers - 1;
    const float ds = last ? 1.0f / kDownScale : 1.0f;
    ly.down_w = last
        ? build_f16(p + "ffn_down.weight/64", {p + "ffn_down.weight"},
                    (std::int64_t)C * cfg.ffn, false, ds)
        : f16(p + "ffn_down.weight", (std::int64_t)C * cfg.ffn);
    ly.down_b = f32(p + "ffn_down.bias", C);
    if (last && !ly.down_b.empty()) {
      ly.down_b_s = mc->make_shared_buffer((std::size_t)C * 4);
      ly.lam = mc->make_shared_buffer((std::size_t)C * 4);
      if (ly.down_b_s.empty() || ly.lam.empty()) {
        return fail("out of memory");
      }
      const auto* b = static_cast<const float*>(ly.down_b.contents());
      for (int i = 0; i < C; ++i) {
        static_cast<float*>(ly.down_b_s.contents())[i] = b[i] * ds;
        static_cast<float*>(ly.lam.contents())[i] = kDownScale;
      }
      m->_held += 2 * (std::size_t)C * 4;
    }
    ly.qkv_w = build_f16(
        "qkv/" + std::to_string(L),
        {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"},
        (std::int64_t)C * C, false);
  }
  if (!why.empty()) { return fail(why); }
  return m;
}

void
MetalMuseGlimmerVisionEncoder::target_size(int H, int W,
                                           std::int64_t max_tokens, int* th,
                                           int* tw) const
{
  // smart_resize(patch_size * merge_size, max_tokens)
  const std::int64_t cap = max_tokens > 0
      ? std::min<std::int64_t>(max_tokens, _cfg.max_tokens) : _cfg.max_tokens;
  grid_size_(H, W, cap, _cfg.cell(), th, tw);
}

void
MetalMuseGlimmerVisionEncoder::video_target_size(int H, int W,
                                                 std::int64_t max_tokens,
                                                 int* th, int* tw) const
{
  // the video processor's get_aspect_ratio_preserving_size(patch_size *
  // merge_size * pool, max_video_frame_tokens): as many tokens as the
  // caller asks (the processor takes any cap)
  const std::int64_t cap =
      max_tokens > 0 ? max_tokens : (std::int64_t)_cfg.video_max_tokens;
  grid_size_(H, W, cap, _cfg.video_cell(), th, tw);
}

void
MetalMuseGlimmerVisionEncoder::grid_size_(int H, int W, std::int64_t cap,
                                          int a, int* th, int* tw) const
{
  // in double as the processors' Python
  double ih = (double)H / a, iw = (double)W / a;
  const double ratio = ih > 0 ? iw / ih : 1.0;
  if (ih * iw > (double)cap) {
    ih = std::pow((double)cap / ratio, 0.5);
    iw = ih * ratio;
  }
  std::set<std::pair<long, long>> cand;
  for (long y : {(long)std::floor(ih), (long)std::ceil(ih)}) {
    for (long x : {(long)std::floor(iw), (long)std::ceil(iw)}) {
      if (y >= 1 && x >= 1 && y * x <= cap) { cand.insert({y, x}); }
    }
  }
  if (cand.empty()) {
    cand.insert({std::max(1L, std::lround(ih)), std::max(1L, std::lround(iw))});
  }
  // min by |gh / gw - H / W|; on a tie the reference's min keeps the first
  // of its set's iteration order -- equal distances need equal aspects,
  // so any is the same picture shape up to one cell
  const double want = (double)H / (double)W;
  std::pair<long, long> best = *cand.begin();
  double bd = std::fabs((double)best.first / best.second - want);
  for (const auto& c : cand) {
    const double d = std::fabs((double)c.first / c.second - want);
    if (d < bd) {
      bd = d;
      best = c;
    }
  }
  *th = (int)best.first * a;
  *tw = (int)best.second * a;
}

void
MetalMuseGlimmerVisionEncoder::resize_u8(const std::uint8_t* rgb, int h,
                                         int w, std::uint8_t* out, int oh,
                                         int ow)
{
  // torchvision's antialiased bicubic on u8 (ATen's separable uint8
  // path): the Keys kernel at a = -0.5 over a support of 2 x scale,
  // weights in double, normalized, as int16 at the most bits a pass's
  // largest weight fits (<= 22); each output (sum + half) >> bits,
  // clamped; horizontal first, then vertical, a pass skipped where its
  // side does not change.
  struct Taps {
    std::vector<int> start, size;
    std::vector<std::int32_t> wt;   // [out, max taps]
    int maxt = 0, bits = 0;
  };
  auto filter = [](double x) {
    const double a = -0.5;
    x = std::fabs(x);
    if (x < 1.0) { return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0; }
    if (x < 2.0) { return ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a; }
    return 0.0;
  };
  auto taps = [&](int in, int outn) {
    Taps t;
    const double scale = (double)in / (double)outn;
    const double support = (scale >= 1.0 ? scale : 1.0) * 2.0;
    const double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    std::vector<std::vector<double>> ws((std::size_t)outn);
    double wmax = 0.0;
    t.start.resize((std::size_t)outn);
    t.size.resize((std::size_t)outn);
    for (int i = 0; i < outn; ++i) {
      const double center = scale * (i + 0.5);
      const int xmin = std::max((int)(center - support + 0.5), 0);
      const int xsize = std::min((int)(center + support + 0.5), in) - xmin;
      std::vector<double>& v = ws[(std::size_t)i];
      double tot = 0.0;
      for (int j = 0; j < xsize; ++j) {
        const double f = filter((j + xmin - center + 0.5) * inv);
        v.push_back(f);
        tot += f;
      }
      if (tot != 0.0) {
        for (double& f : v) { f /= tot; }
      }
      for (double f : v) { wmax = std::max(wmax, f); }
      t.start[(std::size_t)i] = xmin;
      t.size[(std::size_t)i] = xsize;
      t.maxt = std::max(t.maxt, xsize);
    }
    int p = 0;
    for (; p < 22; ++p) {
      if ((int)(0.5 + wmax * (double)(1 << (p + 1))) >= (1 << 15)) { break; }
    }
    t.bits = p;
    t.wt.assign((std::size_t)outn * t.maxt, 0);
    for (int i = 0; i < outn; ++i) {
      const auto& v = ws[(std::size_t)i];
      for (std::size_t j = 0; j < v.size(); ++j) {
        const double f = v[j];
        t.wt[(std::size_t)i * t.maxt + j] =
            f < 0 ? (int)(-0.5 + f * (double)(1 << p))
                  : (int)(0.5 + f * (double)(1 << p));
      }
    }
    return t;
  };
  auto clamp8 = [](std::int64_t v) {
    return (std::uint8_t)std::min<std::int64_t>(std::max<std::int64_t>(v, 0),
                                                255);
  };
  // Horizontal: [3, h, w] -> [3, h, ow].
  std::vector<std::uint8_t> mid((std::size_t)3 * h * ow);
  if (w == ow) {
    std::memcpy(mid.data(), rgb, mid.size());
  } else {
    const Taps t = taps(w, ow);
    const std::int64_t half = (std::int64_t)1 << (t.bits - 1);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        const std::uint8_t* src = rgb + ((std::size_t)c * h + y) * w;
        std::uint8_t* dst = &mid[((std::size_t)c * h + y) * ow];
        for (int i = 0; i < ow; ++i) {
          std::int64_t acc = half;
          const std::int32_t* wt = &t.wt[(std::size_t)i * t.maxt];
          const int s0 = t.start[(std::size_t)i];
          for (int j = 0; j < t.size[(std::size_t)i]; ++j) {
            acc += (std::int64_t)wt[j] * src[s0 + j];
          }
          dst[i] = clamp8(acc >> t.bits);
        }
      }
    }
  }
  // Vertical: [3, h, ow] -> [3, oh, ow].
  if (h == oh) {
    std::memcpy(out, mid.data(), mid.size());
    return;
  }
  const Taps t = taps(h, oh);
  const std::int64_t half = (std::int64_t)1 << (t.bits - 1);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < oh; ++i) {
      const std::int32_t* wt = &t.wt[(std::size_t)i * t.maxt];
      const int s0 = t.start[(std::size_t)i];
      std::uint8_t* dst = out + ((std::size_t)c * oh + i) * ow;
      for (int x = 0; x < ow; ++x) {
        std::int64_t acc = half;
        for (int j = 0; j < t.size[(std::size_t)i]; ++j) {
          acc += (std::int64_t)wt[j] *
                 mid[((std::size_t)c * h + s0 + j) * ow + x];
        }
        dst[x] = clamp8(acc >> t.bits);
      }
    }
  }
}

void
MetalMuseGlimmerVisionEncoder::preprocess(const std::uint8_t* rgb, int H,
                                          int W, std::int64_t max_tokens,
                                          std::vector<float>* px, int* h,
                                          int* w) const
{
  int th = 0, tw = 0;
  target_size(H, W, max_tokens, &th, &tw);
  std::vector<std::uint8_t> resized;
  const std::uint8_t* src = rgb;
  if (th != H || tw != W) {
    resized.resize((std::size_t)3 * th * tw);
    resize_u8(rgb, H, W, resized.data(), th, tw);
    src = resized.data();
  }
  px->resize((std::size_t)3 * th * tw);
  for (int c = 0; c < 3; ++c) {
    // the processor: x / 255 (f32), then (x - mean) / std
    const float mu = _cfg.mean[c], sd = _cfg.stdv[c];
    const std::size_t plane = (std::size_t)th * tw;
    for (std::size_t i = 0; i < plane; ++i) {
      const float v = (float)src[(std::size_t)c * plane + i] *
                      (float)(1.0 / 255.0);
      (*px)[(std::size_t)c * plane + i] = (v - mu) / sd;
    }
  }
  *h = th;
  *w = tw;
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::encode(const std::uint8_t* rgb, int H, int W,
                                      std::int64_t max_pixels)
{
  if (rgb == nullptr || H <= 0 || W <= 0) { return {}; }
  const std::int64_t cell = (std::int64_t)_cfg.cell() * _cfg.cell();
  const std::int64_t tokens =
      max_pixels > 0 ? std::max<std::int64_t>(1, max_pixels / cell) : 0;
  std::vector<float> px;
  int h = 0, w = 0;
  preprocess(rgb, H, W, tokens, &px, &h, &w);
  return encode_normalized(px.data(), h, w);
}

namespace {

// The device memory one forward allocates: N patches in `groups` groups
// (a still: 1), t LM tokens out, `feat` features a patch, `Q` patches a
// merged slot averages (the video pool's side squared).
std::size_t
forward_scratch_(const MetalMuseGlimmerVisionEncoder::Config& c,
                 std::size_t N, std::size_t t, std::size_t feat,
                 std::size_t Q, std::size_t groups)
{
  const std::size_t S2 = (std::size_t)c.merge * c.merge;
  const std::size_t C = (std::size_t)c.hidden, F = (std::size_t)c.ffn;
  const std::size_t half = (std::size_t)c.head_dim() / 2;
  const std::size_t H = (std::size_t)c.n_heads;
  // windows: at most one a window of a group's patches, plus edge
  // windows; and a full span a group
  const std::size_t n = N / std::max<std::size_t>(groups, 1);
  const std::size_t wins = groups *
      (n / ((std::size_t)c.window * c.window) +
       2 * (std::size_t)std::sqrt((double)n) / (std::size_t)c.window + 4) +
      groups;
  auto pg = [](std::size_t b) { return (b + 16383) / 16384 * 16384; };
  std::size_t e = 0;
  e += pg(N * feat * 2);                  // the patches
  e += pg(N * 16) * 2;                    // taps and weights
  e += pg(N * half * 4) * 2;              // the rope tables
  e += pg(t * S2 * Q * 4);                // the merge's row table
  e += pg((wins + 1) * sizeof(SteelAttnParams));
  e += pg(N * C * 2);                     // the patch embeddings
  e += pg(N * C * 4);                     // the residual stream
  e += pg(N * C * 2) * 2;                 // the normed rows, a projection
  e += pg(N * 3 * C * 2);                 // q | k | v
  e += pg(H * N * kDP * 2) * 4;           // q, k, v, out head-major
  e += pg(N * F * 2);                     // the MLP's activation
  e += pg(t * S2 * C * 2);                // the adapter's input
  e += pg(t * (std::size_t)c.proj_hidden * 2) * 2;
  e += pg(t * (std::size_t)c.out_hidden * 2);
  // the device's own rounding of ~20 buffers past their pages (MEASURED
  // 0.2 MB at 165 tokens), and the command buffer's argument tables
  return e + ((std::size_t)1 << 20);
}

}  // namespace

std::size_t
MetalMuseGlimmerVisionEncoder::encode_scratch_bytes(const Config& c,
                                                    std::int64_t tokens)
{
  const std::int64_t t =
      tokens > 0 ? std::min<std::int64_t>(tokens, c.max_tokens)
                 : c.max_tokens;
  const std::size_t S2 = (std::size_t)c.merge * c.merge;
  return forward_scratch_(c, (std::size_t)t * S2, (std::size_t)t,
                          (std::size_t)3 * c.patch * c.patch, 1, 1);
}

std::size_t
MetalMuseGlimmerVisionEncoder::video_scratch_bytes(const Config& c,
                                                   std::int64_t tokens)
{
  // a chunk of whole pairs, at most kVideoChunkPatches patches (a pair
  // larger than that runs alone) and never more than the clip holds, and
  // every token's output; the groups' tables at the most pairs a chunk
  // could hold (a token a pair)
  const std::size_t S2 = (std::size_t)c.merge * c.merge;
  const std::size_t Q = (std::size_t)c.video_pool * c.video_pool;
  const std::size_t per_tok = S2 * Q;   // patches a token
  const std::size_t pair = (std::size_t)c.video_max_tokens * per_tok;
  const std::size_t clip =
      (std::size_t)std::max<std::int64_t>(tokens, 1) * per_tok;
  const std::size_t N =
      std::min(std::max(pair, (std::size_t)kVideoChunkPatches), clip);
  const std::size_t groups = std::max<std::size_t>(1, N / per_tok);
  auto pg = [](std::size_t b) { return (b + 16383) / 16384 * 16384; };
  return forward_scratch_(c, N, N / per_tok,
                          (std::size_t)6 * c.patch * c.patch, Q, groups) +
         pg((std::size_t)std::max<std::int64_t>(tokens, 0) *
            (std::size_t)c.out_hidden * 2);
}

std::vector<int>
MetalMuseGlimmerVisionEncoder::sample_frames(int total, double src_fps,
                                             double fps, int max_frames)
{
  // SGLang's sample_frame_indices: n = int(total * fps / src_fps),
  // within [2, max_frames] and total, rounded down to an even count;
  // torch.linspace(0, total - 1, n, float64).long()
  std::vector<int> out;
  if (total <= 0) { return out; }
  if (src_fps <= 0) { src_fps = 24.0; }
  if (fps <= 0) { fps = 2.0; }
  int n = (int)((double)total * fps / src_fps);
  n = std::min(std::max(2, n), std::min(max_frames, total));
  n = std::max(2, n / 2 * 2);
  n = std::min(n, total);
  // torch's linspace: start + i step for the first half, end - (n - 1 -
  // i) step for the rest
  const double end = (double)(total - 1);
  const double step = n > 1 ? end / (double)(n - 1) : 0.0;
  for (int i = 0; i < n; ++i) {
    const double v = i < n / 2 ? step * (double)i
                               : end - step * (double)(n - 1 - i);
    out.push_back((int)v);
  }
  return out;
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::encode_video(const std::uint8_t* frames,
                                            int T, int H, int W,
                                            std::int64_t max_tokens,
                                            int* groups)
{
  // The video processor: an even count (the last frame repeated), every
  // frame resized with Pillow's LANCZOS to the pair's size, x / 255,
  // normalised -- a chunk of pairs at a time, so the host holds one
  // chunk's floats, not the clip's
  if (frames == nullptr || T <= 0 || H <= 0 || W <= 0) { return {}; }
  int th = 0, tw = 0;
  video_target_size(H, W, max_tokens, &th, &tw);
  const std::size_t src = (std::size_t)3 * H * W;
  const std::size_t dst = (std::size_t)3 * th * tw;
  std::vector<std::uint8_t> rs(dst);
  auto fill = [&](int f0, int nf, float* out) {
    for (int k = 0; k < nf; ++k) {
      const int t = std::min(f0 + k, T - 1);
      const std::uint8_t* f = frames + (std::size_t)t * src;
      const std::uint8_t* q = f;
      if (th != H || tw != W) {
        // planar, a channel at a time (Pillow resamples each band alike)
        for (int ch = 0; ch < 3; ++ch) {
          pil_resize_u8(f + (std::size_t)ch * H * W, 1, H, W,
                        rs.data() + (std::size_t)ch * th * tw, th, tw,
                        PilFilter::kLanczos);
        }
        q = rs.data();
      }
      float* o = out + (std::size_t)k * dst;
      const std::size_t plane = (std::size_t)th * tw;
      for (int ch = 0; ch < 3; ++ch) {
        const float m = _cfg.mean[ch], sd = _cfg.stdv[ch];
        for (std::size_t i = 0; i < plane; ++i) {
          const float v = (float)q[(std::size_t)ch * plane + i] / 255.0f;
          o[(std::size_t)ch * plane + i] = (v - m) / sd;
        }
      }
    }
  };
  return video_chunks_(T + (T % 2), th, tw, fill, nullptr, nullptr,
                       groups);
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::encode_video_normalized(
    const float* px, int T, int h, int w, std::vector<float>* vit_out,
    std::vector<float>* proj_out, int* groups)
{
  if (px == nullptr || T < 2 || T % 2 != 0) {
    if (groups != nullptr) { *groups = 0; }
    return {};
  }
  const std::size_t frame = (std::size_t)3 * h * w;
  auto fill = [&](int f0, int nf, float* out) {
    std::memcpy(out, px + (std::size_t)f0 * frame,
                (std::size_t)nf * frame * sizeof(float));
  };
  return video_chunks_(T, h, w, fill, vit_out, proj_out, groups);
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::video_chunks_(
    int T, int h, int w,
    const std::function<void(int, int, float*)>& fill,
    std::vector<float>* vit_out, std::vector<float>* proj_out, int* groups)
{
  // Whole pairs a chunk, at most kVideoChunkPatches patches (SGLang's
  // bound; each pair attends only to itself, so the chunks change no
  // arithmetic), every chunk's tokens into one output.
  const Config& c = _cfg;
  Result res;
  if (groups != nullptr) { *groups = 0; }
  const int unit = c.video_cell();
  if (T < 2 || T % 2 != 0 || h <= 0 || w <= 0 || h % unit != 0 ||
      w % unit != 0 || _patch_w2.empty()) {
    return res;
  }
  const int Gn = T / 2;
  const int n = (h / c.patch) * (w / c.patch);
  const int per = std::max(1, kVideoChunkPatches / std::max(n, 1));
  const int tpg = (h / unit) * (w / unit);
  const std::size_t row_b = (std::size_t)c.out_hidden * 2;
  SharedBuffer out =
      _mc->make_shared_buffer((std::size_t)Gn * tpg * row_b);
  if (out.empty()) { return res; }
  if (vit_out != nullptr) { vit_out->clear(); }
  if (proj_out != nullptr) { proj_out->clear(); }
  const std::size_t frame = (std::size_t)3 * h * w;
  std::vector<float> px((std::size_t)2 * std::min(per, Gn) * frame);
  for (int g0 = 0; g0 < Gn; g0 += per) {
    const int gn = std::min(per, Gn - g0);
    fill(2 * g0, 2 * gn, px.data());
    std::vector<float> v, p;
    Result r = run_(px.data(), 2 * gn, h, w, true,
                    vit_out != nullptr ? &v : nullptr,
                    proj_out != nullptr ? &p : nullptr);
    if (r.embeddings.empty() || r.n_tokens != gn * tpg) { return {}; }
    std::memcpy(static_cast<char*>(out.contents()) +
                    (std::size_t)g0 * tpg * row_b,
                r.embeddings.contents(), (std::size_t)r.n_tokens * row_b);
    if (vit_out != nullptr) {
      vit_out->insert(vit_out->end(), v.begin(), v.end());
    }
    if (proj_out != nullptr) {
      proj_out->insert(proj_out->end(), p.begin(), p.end());
    }
    res.grid_h = r.grid_h;
    res.grid_w = r.grid_w;
  }
  res.embeddings = std::move(out);
  res.n_tokens = Gn * tpg;
  res.out_hidden = c.out_hidden;
  if (groups != nullptr) { *groups = Gn; }
  return res;
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::encode_normalized(const float* px, int h,
                                                 int w,
                                                 std::vector<float>* vit_out,
                                                 std::vector<float>* proj_out)
{
  return run_(px, 1, h, w, false, vit_out, proj_out);
}

LmVisionTower::Result
MetalMuseGlimmerVisionEncoder::run_(const float* px, int T, int h, int w,
                                    bool video, std::vector<float>* vit_out,
                                    std::vector<float>* proj_out)
{
  PerfAuxScope _perf(_session, kPerfLaneLLM, kGvidLlmVision,
                     kPerfLlmVisionBegin, 1);
  const Config& c = _cfg;
  const int P = c.patch, M = c.merge, S2 = M * M;
  const int C = c.hidden, Hh = c.n_heads, D = c.head_dim(), F = c.ffn;
  const int pf = video ? c.video_pool : 1;
  const int unit = c.cell() * pf;
  Result res;
  if (px == nullptr || h <= 0 || w <= 0 || h % unit != 0 || w % unit != 0 ||
      (video && (T < 2 || T % 2 != 0 || _patch_w2.empty())) ||
      (!video && T != 1)) {
    return res;
  }
  const int Gn = video ? T / 2 : 1;          // the groups (frame pairs)
  const int gh = h / P, gw = w / P;         // a group's patch grid
  const int n = gh * gw;
  const int N = Gn * n;
  const int th = h / unit, tw = w / unit;   // a group's token grid
  const int tpg = th * tw;                  // tokens a group
  const int ntok = Gn * tpg;
  const int Q = pf * pf;                    // patches a merged slot pools
  const int feat_dim = (video ? 6 : 3) * P * P;
  const int half = D / 2, quarter = D / 4;

  // The window order (get_vision_window_index), a group at a time:
  // windows of `window` patches' side in raster order, a window's patches
  // raster within it. row_of[g n + pi gw + pj] = the patch's row; fulls =
  // each group's [start, len) (its full layers' segment), spans = the
  // windows'.
  const int Wn = c.window;
  std::vector<int> order;   // row -> group-raster patch
  std::vector<std::pair<int, int>> spans, fulls;
  order.reserve((std::size_t)N);
  for (int g = 0; g < Gn; ++g) {
    fulls.emplace_back((int)order.size(), n);
    for (int wy = 0; wy < (gh + Wn - 1) / Wn; ++wy) {
      for (int wx = 0; wx < (gw + Wn - 1) / Wn; ++wx) {
        const int s = (int)order.size();
        for (int y = wy * Wn; y < std::min(gh, (wy + 1) * Wn); ++y) {
          for (int x = wx * Wn; x < std::min(gw, (wx + 1) * Wn); ++x) {
            order.push_back(g * n + y * gw + x);
          }
        }
        if ((int)order.size() > s) {
          spans.emplace_back(s, (int)order.size() - s);
        }
      }
    }
  }
  std::vector<int> row_of((std::size_t)N);
  for (int r = 0; r < N; ++r) {
    row_of[(std::size_t)order[(std::size_t)r]] = r;
  }

  // Patch features (t, c, y, x): a still's two temporal copies folded
  // into the summed slabs, (c, y, x); a pair's two frames side by side.
  // Position taps at the patch's (row, col) (1.5's ij encoding), or as
  // the 1.0 reference reads the table (grid_thw[:, [0, 2, 1]]: the raster
  // index split over a grid of gw rows of gh). RoPE angles: of the D / 2
  // angles, the first D / 4 at (col + 1) f_j, the rest (row + 1)
  // f_{j - D / 4}. Each group the same positions.
  const std::size_t plane = (std::size_t)h * w;
  const std::size_t frame = (std::size_t)3 * plane;
  std::vector<_Float16> feat((std::size_t)N * feat_dim);
  std::vector<std::int32_t> idx((std::size_t)N * 4);
  std::vector<float> wt((std::size_t)N * 4);
  std::vector<float> cosb((std::size_t)N * half), sinb((std::size_t)N * half);
  std::vector<float> freq((std::size_t)quarter);
  for (int k = 0; k < quarter; ++k) {
    freq[(std::size_t)k] =
        1.0f / std::pow(c.rope_theta, (float)(2 * k) / (float)half);
  }
  const int G = c.posemb_grid;
  for (int r = 0; r < N; ++r) {
    const int g = order[(std::size_t)r] / n;
    const int raster = order[(std::size_t)r] % n;
    const int pi = raster / gw, pj = raster % gw;
    _Float16* fp = feat.data() + (std::size_t)r * feat_dim;
    int o = 0;
    for (int t = 0; t < (video ? 2 : 1); ++t) {
      const float* fr = px + (std::size_t)(video ? 2 * g + t : 0) * frame;
      for (int ch = 0; ch < 3; ++ch) {
        for (int y = 0; y < P; ++y) {
          const std::size_t row = (std::size_t)(pi * P + y) * w;
          for (int x = 0; x < P; ++x) {
            fp[o++] = (_Float16)fr[(std::size_t)ch * plane + row +
                                   (std::size_t)(pj * P + x)];
          }
        }
      }
    }
    const int rr = c.ij_pos ? pi : raster / gh;
    const int cc = c.ij_pos ? pj : raster % gh;
    int h0, h1, w0, w1;
    float hw0, hw1, ww0, ww1;
    axis_taps_(rr, c.ij_pos ? gh : gw, G, &h0, &h1, &hw0, &hw1);
    axis_taps_(cc, c.ij_pos ? gw : gh, G, &w0, &w1, &ww0, &ww1);
    std::int32_t* ip = idx.data() + (std::size_t)r * 4;
    float* wp = wt.data() + (std::size_t)r * 4;
    ip[0] = h0 * G + w0; wp[0] = hw0 * ww0;
    ip[1] = h0 * G + w1; wp[1] = hw0 * ww1;
    ip[2] = h1 * G + w0; wp[2] = hw1 * ww0;
    ip[3] = h1 * G + w1; wp[3] = hw1 * ww1;
    float* cr = cosb.data() + (std::size_t)r * half;
    float* sr = sinb.data() + (std::size_t)r * half;
    for (int j = 0; j < half; ++j) {
      const float a = j < quarter
          ? (float)(pj + 1) * freq[(std::size_t)j]
          : (float)(pi + 1) * freq[(std::size_t)(j - quarter)];
      cr[j] = std::cos(a);
      sr[j] = std::sin(a);
    }
  }
  // the merge: a group's token (I, J)'s k-th slot the (pooled) patch
  // (2I + k / 2, 2J + k % 2); a pooled patch (a, b) the mean of the pf x
  // pf block of patches (pf a + u, pf b + v), u-major
  std::vector<std::int32_t> mrow((std::size_t)ntok * S2 * Q);
  for (int t = 0; t < ntok; ++t) {
    const int g = t / tpg, I = (t % tpg) / tw, J = (t % tpg) % tw;
    for (int k = 0; k < S2; ++k) {
      const int a = I * M + k / M, b = J * M + k % M;
      for (int q = 0; q < Q; ++q) {
        const int pi = a * pf + q / pf, pj = b * pf + q % pf;
        mrow[((std::size_t)t * S2 + k) * Q + q] =
            row_of[(std::size_t)(g * n + pi * gw + pj)];
      }
    }
  }

  auto buf = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  SharedBuffer featb = buf(feat.size() * 2);
  SharedBuffer idxb = buf(idx.size() * 4), wtb = buf(wt.size() * 4);
  SharedBuffer cosbuf = buf(cosb.size() * 4), sinbuf = buf(sinb.size() * 4);
  SharedBuffer mrowb = buf(mrow.size() * 4);
  for (auto [dst, src, bytes] :
       {std::tuple{&featb, (const void*)feat.data(), feat.size() * 2},
        std::tuple{&idxb, (const void*)idx.data(), idx.size() * 4},
        std::tuple{&wtb, (const void*)wt.data(), wt.size() * 4},
        std::tuple{&cosbuf, (const void*)cosb.data(), cosb.size() * 4},
        std::tuple{&sinbuf, (const void*)sinb.data(), sinb.size() * 4},
        std::tuple{&mrowb, (const void*)mrow.data(), mrow.size() * 4}}) {
    if (dst->empty()) { return res; }
    std::memcpy(dst->contents(), src, bytes);
  }
  const std::size_t nC = (std::size_t)N * C;
  const std::size_t hn_ = (std::size_t)Hh * N * kDP;
  SharedBuffer pe = buf(nC * 2);
  SharedBuffer x = buf(nC * 4);
  SharedBuffer hn = buf(nC * 2), o = buf(nC * 2);
  SharedBuffer qkv = buf(nC * 3 * 2);
  SharedBuffer qt = buf(hn_ * 2), kt = buf(hn_ * 2), vt = buf(hn_ * 2),
               at = buf(hn_ * 2);
  SharedBuffer act = buf((std::size_t)N * F * 2);
  SharedBuffer mi = buf((std::size_t)ntok * S2 * C * 2);
  SharedBuffer h1 = buf((std::size_t)ntok * c.proj_hidden * 2);
  SharedBuffer h2 = buf((std::size_t)ntok * c.proj_hidden * 2);
  SharedBuffer h3 = buf((std::size_t)ntok * c.out_hidden * 2);
  for (const SharedBuffer* b : {&pe, &x, &hn, &o, &qkv, &qt, &kt, &vt, &at,
                                &act, &mi, &h1, &h2, &h3}) {
    if (b->empty()) { return res; }
  }

  // The attention's spans: [0, Gn) each group whole, then each window.
  // One params block a span (a dispatch reads its own at run time).
  const bool nax = _use_attn_nax;
  const int a_bq = nax ? 64 : 32, a_bk = nax ? 32 : 16;
  std::vector<std::pair<int, int>> all = fulls;
  all.insert(all.end(), spans.begin(), spans.end());
  SharedBuffer apar = buf(all.size() * sizeof(SteelAttnParams));
  if (apar.empty()) { return res; }
  for (std::size_t i = 0; i < all.size(); ++i) {
    const int len = all[i].second;
    auto* ap = static_cast<SteelAttnParams*>(apar.contents()) + i;
    std::memset(ap, 0, sizeof(*ap));
    ap->B = 1; ap->H = Hh; ap->D = kDP; ap->qL = len; ap->kL = len;
    ap->gqa_factor = 1;
    ap->scale = 1.0f / std::sqrt((float)D);
    ap->NQ = (len + a_bq - 1) / a_bq; ap->NK = (len + a_bk - 1) / a_bk;
    ap->NQ_aligned = len / a_bq; ap->NK_aligned = len / a_bk;
    ap->qL_rem = len - ap->NQ_aligned * a_bq;
    ap->kL_rem = len - ap->NK_aligned * a_bk;
    ap->qL_off = 0;
    ap->Q_strides[0] = (std::int64_t)Hh * N * kDP;
    ap->Q_strides[1] = (std::int64_t)N * kDP; ap->Q_strides[2] = kDP;
    for (int k = 0; k < 3; ++k) {
      ap->K_strides[k] = ap->Q_strides[k];
      ap->V_strides[k] = ap->Q_strides[k];
      ap->O_strides[k] = ap->Q_strides[k];
    }
  }

  if (!_cs.valid()) { _cs = _mc->make_command_stream(); }
  metal_compute::CommandStream& stream = _cs;
  // The FLOP meter: each GEMM and attention counted at the model's widths
  // (the head's 96, not its padding), credited as the encode retires.
  GpuFlopsTally tally;
  tally.begin();
  {
    ComputeEncoder enc = stream.begin_compute();
    // y [Mr, N] = xin [Mr, K] . wt[N, K]^T, f16
    auto gemm = [&](const SharedBuffer& xin, const SharedBuffer& wtm,
                    const SharedBuffer& y, int Mr, int Nn, int K) {
      tally.gemm(Mr, Nn, K);
      if (_use_mma2) {
        const bool deep = K >= 6144;
        const int BN = deep ? 256 : 128;
        enc.set_function(deep ? _fn_mma_deep : _fn_mma);
        enc.set_buffer(0, xin);
        enc.set_buffer(1, wtm);
        enc.set_buffer(2, wtm);          // bias slot unused (has_bias 0)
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
      enc.set_buffer(1, wtm);
      enc.set_buffer(2, wtm);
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
      enc.dispatch({256u * (unsigned)N, 1, 1}, {256, 1, 1});
    };
    auto residual = [&](const SharedBuffer& bias,
                        const SharedBuffer* lam = nullptr) {
      enc.set_function(_fn_residual);
      enc.set_buffer(0, x);
      enc.set_buffer(1, o);
      enc.set_buffer(2, bias);
      enc.set_buffer(3, lam != nullptr ? *lam : _ones);
      enc.set_constant(4, C);
      enc.dispatch({(unsigned)C, (unsigned)N, 1}, {256, 1, 1});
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
    auto attend = [&](std::size_t span) {
      const int s0 = all[span].first, len = all[span].second;
      tally.attention(Hh, (long long)len * len, D);
      enc.set_function(_fn_attn[(len % a_bq) == 0][(len % a_bk) == 0]);
      const std::size_t off = (std::size_t)s0 * kDP * 2;
      enc.set_buffer(0, qt, off);
      enc.set_buffer(1, kt, off);
      enc.set_buffer(2, vt, off);
      enc.set_buffer(3, at, off);
      enc.set_buffer(4, apar, span * sizeof(SteelAttnParams));
      enc.dispatch({32 * (unsigned)((len + a_bq - 1) / a_bq),
                    4 * (unsigned)Hh, 1}, {32, 4, 1});
    };

    gemm(featb, video ? _patch_w2 : _patch_w, pe, N, C, feat_dim);
    enc.set_function(_fn_embed);
    enc.set_buffer(0, pe);
    enc.set_buffer(1, _pos);
    enc.set_buffer(2, idxb);
    enc.set_buffer(3, wtb);
    enc.set_buffer(4, x);
    enc.set_constant(5, C);
    enc.dispatch({(unsigned)C, (unsigned)N, 1}, {256, 1, 1});
    ln(_pre_w, _pre_b, true);

    for (int L = 0; L < c.layers; ++L) {
      const Layer& ly = _layers[(std::size_t)L];
      ln(ly.ln1_w, ly.ln1_b, false);
      gemm(hn, ly.qkv_w, qkv, N, 3 * C, C);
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
      enc.set_constant(9, N);
      enc.set_constant(10, Hh);
      enc.set_constant(11, D);
      enc.set_constant(12, kDP);
      enc.dispatch({(unsigned)(kDP / 2), (unsigned)N, 3u * (unsigned)Hh},
                   {(unsigned)(kDP / 2), 1, 1});
      if (c.full_layer(L)) {
        for (int s = 0; s < Gn; ++s) { attend((std::size_t)s); }
      } else {
        for (std::size_t s = (std::size_t)Gn; s < all.size(); ++s) {
          attend(s);
        }
      }
      enc.set_function(_fn_unheads);
      enc.set_buffer(0, at);
      enc.set_buffer(1, hn);
      enc.set_constant(2, N);
      enc.set_constant(3, Hh);
      enc.set_constant(4, D);
      enc.set_constant(5, kDP);
      enc.dispatch({(unsigned)D, (unsigned)N, (unsigned)Hh},
                   {(unsigned)D, 1, 1});
      gemm(hn, ly.o_w, o, N, C, C);
      residual(ly.o_b);
      ln(ly.ln2_w, ly.ln2_b, false);
      gemm(hn, ly.up_w, act, N, F, C);
      gelu(act, &ly.up_b, N, F);
      gemm(act, ly.down_w, o, N, C, F);
      if (!ly.lam.empty()) {
        residual(ly.down_b_s, &ly.lam);
      } else {
        residual(ly.down_b);
      }
    }

    // the post LayerNorm, then (a video) each pf x pf block averaged and
    // each 2 x 2 block side by side
    ln(_post_w, _post_b, false);
    enc.set_function(_fn_shuffle);
    enc.set_buffer(0, hn);
    enc.set_buffer(1, mrowb);
    enc.set_buffer(2, mi);
    enc.set_constant(3, C);
    enc.set_constant(4, S2);
    enc.set_constant(5, Q);
    enc.dispatch({(unsigned)C, (unsigned)ntok, 1}, {256, 1, 1});
    gemm(mi, _mm0, h1, ntok, c.proj_hidden, S2 * C);
    gelu(h1, nullptr, ntok, c.proj_hidden);
    gemm(h1, _mm1, h2, ntok, c.proj_hidden, c.proj_hidden);
    gelu(h2, nullptr, ntok, c.proj_hidden);
    gemm(h2, _mm2, h3, ntok, c.out_hidden, c.proj_hidden);
    enc.set_function(_fn_rms);
    enc.set_buffer(0, h3);
    enc.set_constant(1, c.out_hidden);
    enc.set_constant(2, c.out_eps);
    enc.dispatch({256u * (unsigned)ntok, 1, 1}, {256, 1, 1});
  }
  tally.flush(stream);
  std::string why;
  if (!stream.commit().wait_ok(&why)) {
    if (_session != nullptr) {
      _session->warn(fmt("MetalMuseGlimmerVisionEncoder: the encode failed "
                         "on the GPU ({})", why));
    }
    return res;
  }
  _flops.fetch_add(tally.flushed());
  res.embeddings = std::move(h3);
  res.n_tokens = ntok;
  res.out_hidden = c.out_hidden;
  res.grid_h = th;
  res.grid_w = tw;
  auto to_f32 = [](const SharedBuffer& b, std::size_t n,
                   std::vector<float>* out) {
    const auto* s = static_cast<const _Float16*>(b.contents());
    out->resize(n);
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = (float)s[i]; }
  };
  if (vit_out != nullptr) {
    to_f32(mi, (std::size_t)ntok * S2 * C, vit_out);
  }
  if (proj_out != nullptr) {
    to_f32(res.embeddings, (std::size_t)ntok * c.out_hidden, proj_out);
  }
  return res;
}

}  // namespace vpipe::genai
