#include "generative-models/inkling2/metal-inkling2-model.h"

#include "generative-models/inkling2/inkling2-types.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

constexpr int kTopKMax = 8;

std::int64_t
row_bytes_(std::uint32_t t, int K)
{
  return inkling2::row_bytes(t, K);
}

bool
readable_(std::uint32_t t)
{
  return inkling2::readable(t);
}

}  // namespace

bool
MetalInkling2Model::Config::from_gguf(const GgufFile& g, Config* out,
                                      std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = "Inkling 2 GGUF: " + std::move(m); }
    return false;
  };
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "inkling2_loop") {
    return fail("general.architecture is not inkling2_loop");
  }
  const std::string a = "inkling2_loop.";
  auto gi = [&](const char* k, std::int64_t d) {
    const auto v = g.get_int(a + k);
    return v ? *v : d;
  };
  auto gf = [&](const char* k, double d) {
    const auto v = g.get_float(a + k);
    return v ? *v : d;
  };
  auto uniform = [&](const char* k, int* v) {
    const auto arr = g.get_int_array(a + k);
    if (arr.empty()) {
      const auto s = g.get_int(a + k);
      if (!s) { return false; }
      *v = (int)*s;
      return true;
    }
    for (std::int64_t x : arr) {
      if (x != arr[0]) { return false; }
    }
    *v = (int)arr[0];
    return true;
  };
  Config c;
  c.n_layers = (int)gi("block_count", 0);
  c.hidden = (int)gi("embedding_length", 0);
  c.head_dim = (int)gi("attention.key_length", 0);
  c.n_experts = (int)gi("expert_count", 0);
  c.top_k = (int)gi("expert_used_count", 0);
  c.expert_inner = (int)gi("expert_feed_forward_length", 0);
  c.loop_start = (int)gi("loop.start", 0);
  c.loop_end = (int)gi("loop.end", 0);
  c.passes = (int)gi("loop.count", 0);
  c.gate_rank = (int)gi("loop.gate_rank", 0);
  c.vocab = (int)gi("vocab_size_unpadded", 0);
  c.window = (int)gi("attention.sliding_window", 0);
  c.extent = (int)gi("attention.relative_extent", 0);
  c.d_rel = (int)gi("attention.relative_length", 0);
  c.conv_k = (int)gi("shortconv.l_cache", 0);
  c.block = (int)gi("attn_res.block_size", 0);
  c.route_scale = (float)gf("expert_weights_scale", 1.0);
  c.gate_cap = (float)gf("activation.situ_beta", 0.0);
  c.up_cap = (float)gf("activation.situ_linear_beta", 0.0);
  c.logit_cap = (float)gf("final_logit_softcapping", 0.0);
  c.qk_clip = (float)gf("attention.qk_clip", 0.0);
  c.rel_clip = (float)gf("attention.relative_clip", 0.0);
  c.ls_alpha = (float)gf("attention.log_scale_alpha", 0.0);
  c.ls_floor = (int)gi("attention.log_scale_floor", 0);
  const std::int64_t ctx = gi("context_length", 0);
  if (ctx > 0) { c.max_seq = (int)std::min<std::int64_t>(ctx, 1 << 20); }
  if (!uniform("attention.head_count", &c.n_heads) ||
      !uniform("attention.head_count_kv", &c.n_kv_heads)) {
    return fail("per-layer head counts differ (not supported)");
  }
  if (g.get_bool(a + "loop.varying").value_or(false)) {
    return fail("a varying loop is not supported");
  }
  const auto pat = g.get_int_array(a + "attention.sliding_window_pattern");
  if ((int)pat.size() != c.n_layers) {
    return fail("sliding_window_pattern does not list every layer");
  }
  for (std::int64_t v : pat) { c.sliding.push_back(v != 0); }
  const std::int64_t kvl = gi("attention.key_length_swa", c.head_dim);
  if (c.n_layers <= 0 || c.hidden <= 0 || c.hidden % 32 != 0 ||
      c.hidden > 4096 || c.n_heads <= 0 || c.n_kv_heads <= 0 ||
      c.n_heads % c.n_kv_heads != 0 || c.n_heads / c.n_kv_heads > 4 ||
      c.vocab <= 0) {
    return fail("missing or inconsistent sizes");
  }
  if (c.head_dim != 128 || kvl != 128 ||
      gi("attention.value_length", 128) != 128) {
    return fail("head_dim " + std::to_string(c.head_dim) +
                " (the attention kernels are head_dim 128)");
  }
  if (c.conv_k != 4) {
    return fail("shortconv.l_cache " + std::to_string(c.conv_k) +
                " (the conv kernels are 4 taps)");
  }
  if (c.top_k <= 0 || c.top_k > kTopKMax || c.n_experts <= 0 ||
      c.n_experts > 256 || c.expert_inner % 32 != 0) {
    return fail("expert sizes outside what the kernels run");
  }
  if (c.passes < 2 || c.loop_start <= 0 || c.loop_end <= c.loop_start ||
      c.loop_end > c.n_layers || c.block <= 0 ||
      c.loop_start % c.block != 0 || c.loop_end % c.block != 0 ||
      c.gate_rank <= 0 || c.gate_rank > 64) {
    return fail("an unsupported loop");
  }
  // At most 4 blocks (+ the current state: ink_mix's 5 of 6), and a loop
  // of two blocks, the second the next pass's message bank.
  if (c.n_layers % c.block != 0 || c.n_layers / c.block > 4 ||
      c.loop_end - c.loop_start != 2 * c.block) {
    return fail("an unsupported block layout");
  }
  if (c.d_rel <= 0 || c.d_rel > 64 ||
      c.window <= 0 || c.extent <= 0 || c.gate_cap <= 0.0f ||
      c.up_cap <= 0.0f || c.qk_clip <= 0.0f || c.rel_clip <= 0.0f ||
      c.ls_floor <= 0) {
    return fail("unsupported dimensions");
  }
  *out = std::move(c);
  return true;
}

std::vector<MetalInkling2Model::Visit>
MetalInkling2Model::visits_of(const Config& c)
{
  std::vector<Visit> v;
  for (int L = 0; L < c.loop_start; ++L) { v.push_back({L, 0}); }
  for (int p = 0; p < c.passes; ++p) {
    for (int L = c.loop_start; L < c.loop_end; ++L) { v.push_back({L, p}); }
  }
  for (int L = c.loop_end; L < c.n_layers; ++L) { v.push_back({L, 0}); }
  return v;
}

std::size_t
MetalInkling2Model::run_bytes(const Config& c, std::int64_t kv_tokens,
                              int contexts)
{
  // ensure_scratch_'s buffers at a piece, term for term
  const std::size_t R = (std::size_t)kPieceRows;
  const std::size_t H = (std::size_t)c.hidden, D = (std::size_t)c.head_dim;
  const std::size_t nh = (std::size_t)c.n_heads;
  const std::size_t nkv = (std::size_t)c.n_kv_heads;
  const std::size_t qd = (std::size_t)c.qd(), kd = (std::size_t)c.kd();
  const std::size_t I = (std::size_t)c.expert_inner;
  const std::size_t ext = (std::size_t)std::max(c.window, c.extent);
  const std::size_t np = R * (std::size_t)c.top_k;
  const std::size_t E = (std::size_t)c.n_experts;
  const std::size_t maxt = (np + 31) / 32 + std::min(E, np);
  std::size_t per = 8 * H * 4 + 3 * 4 * H * 4;             // f32 states
  per += 6 * H * 2 + 4 * qd * 2 + 4 * kd * 2;              // T
  per += nh * (std::size_t)c.d_rel * 2 + nh * 2 + 2 * nkv * 4 * 2;
  per += nh * ext * 4;                                     // the table
  per += (std::size_t)c.top_k * 8 + 4 + 4 + 2 * 32;        // router, rows
  per += 2 * H * 2 + 64 * 2 + 2 * H * 2;                   // the gate
  per += (std::size_t)c.n_experts * 4;                     // router logits
  std::size_t b = R * per;
  // the attention's partials: a piece's rows a split each, or a decode's
  // 8 at its splits (a split at least 128 keys, about kv / 64 past 8K)
  {
    const std::int64_t kv = std::max<std::int64_t>(kv_tokens, 1);
    const std::int64_t sp =
        std::max<std::int64_t>(128, ((kv + 63) / 64 + 3) / 4 * 4);
    const std::size_t ns = (std::size_t)((kv + sp - 1) / sp);
    b += std::max(R, (std::size_t)8 * ns) * nh * (D + 2) * 4;
  }
  b += np * I * 2 + np * H * 4 + 64 * 4;          // act, part, order
  // the sort: counts, tiles' experts, rows / slots, 64-row items, gate|up
  b += 3 * E * 4 + maxt * 4 + 16 + maxt * 32 * 4 * 2 +
       ((np + 63) / 64 + std::min(E, np)) * 4 + maxt * 32 * I * 2;
  b += qd * H * 2;                                         // the widening
  b += 8 * (H * 2 + H * 4 + (std::size_t)c.vocab * 4);     // logits
  // the paged K/V: an attention layer a visit, at the doubling's capacity
  const std::size_t pt = (std::size_t)std::max(c.page_tokens, 1);
  const std::size_t pages =
      (std::size_t)((std::max<std::int64_t>(kv_tokens, 1) +
                     (std::int64_t)pt - 1) / (std::int64_t)pt);
  std::size_t cap = 1;
  while (cap < pages) { cap *= 2; }
  if (c.max_pages > 0) { cap = std::min(cap, (std::size_t)c.max_pages); }
  const std::size_t layer_page = pt * 2 * kd * 2;
  const std::size_t V = (std::size_t)c.visits();
  b += cap * layer_page * V + (cap / 2) * layer_page;
  b += cap * 3 * 4 * 8;                                    // page tables
  // each context's conv state (and its 4-byte recurrent placeholders)
  b += (std::size_t)std::max(contexts, 1) * V *
       ((std::size_t)(c.conv_k - 1) * (std::size_t)c.conv_dim() * 2 + 4);
  return b;
}

MetalInkling2Model::~MetalInkling2Model() = default;

metal_compute::CommandStream&
MetalInkling2Model::stream_()
{
  if (!_cs.valid()) { _cs = _mc->make_command_stream(); }
  return _cs;
}

std::unique_ptr<MetalInkling2Model>
MetalInkling2Model::load(std::shared_ptr<WeightSet> ws,
                         const std::string& gguf_path,
                         metal_compute::MetalCompute* mc, const Config& cfg,
                         std::string* err)
{
  auto fail = [&](std::string m) -> std::unique_ptr<MetalInkling2Model> {
    if (err != nullptr) { *err = "MetalInkling2Model: " + std::move(m); }
    return nullptr;
  };
  if (mc == nullptr || !mc->valid() || ws == nullptr) {
    return fail("no GPU or no weights");
  }
  if (cfg.page_tokens % 16 != 0) {
    return fail("page_tokens must be a multiple of 16");
  }
  if (cfg.hidden % 4 != 0 || cfg.hidden > 4096) {
    // the row kernels: four channels a thread, a row a threadgroup
    return fail("the hidden width must be a multiple of 4, at most 4096");
  }
  auto g = GgufFile::open(gguf_path);
  if (!g) { return fail("cannot open " + gguf_path); }
  auto m = std::unique_ptr<MetalInkling2Model>(new MetalInkling2Model());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);

  // ---- kernels -----------------------------------------------------
  m->_lib = mc->load_library("inkling2");
  m->_lib_elt = mc->load_library("llm_elementwise");
  m->_lib_dense = mc->load_library("dense_gemm");
  m->_fn_rms = m->_lib.function("ink_rms");
  m->_fn_mix = m->_lib.function("ink_mix");
  m->_fn_ctrl_prep = m->_lib.function("ink_ctrl_prep");
  m->_rt = std::min(1024u, (unsigned)((cfg.hidden / 4 + 31) / 32 * 32));
  m->_fn_ctrl_mix = m->_lib.function("ink_ctrl_mix");
  m->_fn_qr = m->_lib.function("ink_qr");
  m->_fn_kv = m->_lib.function("ink_kv");
  m->_fn_conv_state = m->_lib.function("ink_conv_state");
  m->_fn_post_conv = m->_lib.function("ink_post_conv");
  m->_fn_attn = m->_lib.function("ink_attn");
  m->_fn_attn_merge = m->_lib.function("ink_attn_merge");
  m->_fn_gate = m->_lib.function("ink_gate_mul");
  m->_fn_router = m->_lib.function("ink_router");
  m->_fn_combine = m->_lib.function("ink_combine");
  m->_fn_copy = m->_lib.function("ink_copy_f32");
  m->_fn_fill = m->_lib.function("ink_fill_i32");
  m->_fn_kv_write = m->_lib_elt.function("kv_write_paged_f16");
  m->_fn_hist = m->_lib_elt.function("moe_hist_i32");
  m->_fn_router_order = m->_lib.function("ink_router_order");
  m->_fn_sort_setup = m->_lib_elt.function("moe_sort_setup_i32");
  m->_fn_scatter = m->_lib_elt.function("moe_scatter_i32");
  m->_fn_gemm = m->_lib_dense.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_gemm32 = m->_lib_dense.function("dense_gemm_t_f16");
  for (const auto* f :
       {&m->_fn_rms, &m->_fn_mix,
        &m->_fn_ctrl_prep, &m->_fn_ctrl_mix, &m->_fn_qr, &m->_fn_kv,
        &m->_fn_conv_state,
        &m->_fn_post_conv, &m->_fn_attn, &m->_fn_attn_merge, &m->_fn_gate,
        &m->_fn_router, &m->_fn_combine, &m->_fn_copy, &m->_fn_fill,
        &m->_fn_kv_write, &m->_fn_hist, &m->_fn_sort_setup, &m->_fn_scatter,
        &m->_fn_router_order, &m->_fn_gemm, &m->_fn_gemm32}) {
    if (!f->valid()) { return fail("a kernel did not load"); }
  }
  if (mc->supports_matrix_cores()
      && std::getenv("VPIPE_INKLING2_NO_MMA2") == nullptr) {
    m->_lib_mma = mc->load_library("dense_gemm_mma");
    m->_fn_mma = m->_lib_mma.function("dense_gemm_mma_t_n128_f16");
    m->_fn_mma_deep = m->_lib_mma.function("dense_gemm_mma_t_n128x256_f16");
    m->_use_mma2 = m->_fn_mma.valid() && m->_fn_mma_deep.valid();
  }
  // a prefill piece's experts and attention on the matrix cores
  // (VPIPE_INKLING2_NO_NAX_MOE=1 / _NO_NAX_ATTN=1 keep the simdgroup
  // kernels)
  if (mc->supports_matrix_cores()) {
    m->_lib_nax = mc->load_library("inkling2_nax");
    if (m->_lib_nax.valid() && cfg.head_dim == 128 &&
        cfg.n_heads % 4 == 0 &&
        std::getenv("VPIPE_INKLING2_NO_NAX_ATTN") == nullptr) {
      m->_fn_attn_nax = m->_lib_nax.function("ink_attn_nax");
    }
    const char* n64 = std::getenv("VPIPE_INKLING2_NAX64");
    if (m->_lib_nax.valid() && (n64 == nullptr || std::atoi(n64) != 0)) {
      m->_fn_items = m->_lib_elt.function("moe_tile_items_i32");
    }
  }
  {
    const std::vector<std::uint64_t> t = ggml::gpu_iq_tables_native();
    m->_tab = mc->make_shared_buffer(t.size() * 8);
    if (m->_tab.empty()) { return fail("no memory for the IQ tables"); }
    std::memcpy(m->_tab.contents(), t.data(), t.size() * 8);
  }

  // ---- weights: each tensor as the file stores it ------------------
  const int H = cfg.hidden;
  std::string why;
  auto info = [&](const std::string& n) { return g->tensor(n); };
  auto raw = [&](const std::string& n) -> SharedBuffer {
    if (info(n) == nullptr) { return {}; }
    SharedBuffer b = m->_ws->tensor(n, mc, WeightSet::Residency::Copied);
    if (!b.empty()) { m->_weight_bytes += b.byte_size(); }
    return b;
  };
  // an f32 tensor of `numel` values
  auto f32 = [&](const std::string& n, std::int64_t numel) -> SharedBuffer {
    const GgufFile::Tensor* t = info(n);
    if (t == nullptr || t->type != ggml::kF32 || t->numel() != numel) {
      if (why.empty()) { why = n + ": not an f32 tensor of the expected size"; }
      return {};
    }
    return raw(n);
  };
  // a projection [K] -> [N] (ggml dims {K, N})
  auto lin = [&](const std::string& n, int N, int K, bool required) -> Lin {
    Lin l;
    const GgufFile::Tensor* t = info(n);
    if (t == nullptr) {
      if (required && why.empty()) { why = n + ": missing"; }
      return l;
    }
    if (t->dims.size() < 2 || t->dims[0] != K || t->dims[1] < N ||
        !readable_(t->type) || row_bytes_(t->type, K) < 0) {
      if (why.empty()) {
        why = n + ": an unexpected shape or type (" +
              std::string(ggml::name(t->type)) + ")";
      }
      return l;
    }
    l = m->specialize_(t->type, N, K, raw(n));
    if (!l.gemv[0].valid() && why.empty()) {
      why = n + ": its kernels did not build";
    }
    return l;
  };
  auto experts = [&](const std::string& n, int rows, int K,
                     bool up) -> Experts {
    Experts e;
    const GgufFile::Tensor* t = info(n + ".weight");
    if (t == nullptr || t->dims.size() != 3 || t->dims[0] != K ||
        t->dims[1] != rows || t->dims[2] != cfg.n_experts ||
        t->type == ggml::kF32 || t->type == ggml::kF16 ||
        t->type == ggml::kBF16 || !readable_(t->type)) {
      if (why.empty()) {
        why = n + ": an unexpected expert stack" +
              (t != nullptr ? std::string(" (") + ggml::name(t->type) + ")"
                            : std::string());
      }
      return e;
    }
    e.type = t->type;
    e.rows = rows;
    e.K = K;
    e.stride = (std::int64_t)rows * row_bytes_(t->type, K);
    e.w = raw(n + ".weight");
    if (info(n + ".scale") != nullptr) {
      e.scale = f32(n + ".scale", cfg.n_experts);
    }
    metal_compute::FunctionConstants fc;
    fc.set_uint(0, e.type);
    e.grouped = m->_lib.function(
        up ? "ink_grouped_situ" : "ink_grouped_down", fc);
    // the matrix cores' twin: 64-wide tiles of the output (gate|up's I,
    // down's H) over 64-deep K steps
    static const bool kNoNaxMoe =
        std::getenv("VPIPE_INKLING2_NO_NAX_MOE") != nullptr;
    const int nout = up ? rows / 2 : rows;
    if (m->_lib_nax.valid() && !kNoNaxMoe && nout % 64 == 0 &&
        K % 64 == 0) {
      e.grouped_nax = m->_lib_nax.function(
          up ? "ink_grouped_situ_nax" : "ink_grouped_down_nax", fc);
      if (m->_fn_items.valid()) {
        e.grouped_nax64 = m->_lib_nax.function(
            up ? "ink_grouped_situ_nax64" : "ink_grouped_down_nax64", fc);
      }
    }
    // NVFP4: the kernels that read a 16-value unit in two words and widen
    // two codes at once (ink_gather_*_nv_*), a lane set of 32, one feature
    // (gate|up) or two outputs (down) a set; VPIPE_INKLING2_EXPERTS_GENERIC
    // =1 keeps the generic ones (the A/B). Otherwise the generic kernels.
    static const bool kGeneric =
        std::getenv("VPIPE_INKLING2_EXPERTS_GENERIC") != nullptr;
    const std::string base = up ? "ink_gather_situ" : "ink_gather_down";
    std::string fn;
    if (e.type == ggml::kNVFP4 && K % 64 == 0 && !kGeneric) {
      e.nv = true;
      fn = base + (up ? "_nv_l32_r1" : "_nv_l32_r2");
      e.gather = m->_lib.function(fn);
      e.gather_ord = m->_lib.function(fn + "_ord");
      e.f = up ? 1 : 2;
    } else {
      // a lane set of 8 or 16 only where it divides the row: Q5_K's
      // decode is the cost and gains from it (2304-wide rows: 72 over
      // 8), Q8_0's is not and runs best on 32 lanes (36 over 32)
      int lpr = 32;
      for (const int c : {32, 16, 8}) {
        if ((K / 32) % c == 0) {
          lpr = c;
          break;
        }
      }
      fn = base + (lpr == 32 ? "" : "_l" + std::to_string(lpr));
      e.gather = m->_lib.function(fn, fc);
      e.gather_ord = m->_lib.function(fn + "_ord", fc);
      e.f = (32 / lpr) * 2;
    }
    if ((!e.gather.valid() || !e.gather_ord.valid() || !e.grouped.valid()) &&
        why.empty()) {
      why = n + ": its expert kernels (" + fn + ") did not build";
    }
    return e;
  };

  m->_embed = lin("token_embd.weight", cfg.vocab, H, true);
  {
    metal_compute::FunctionConstants fc;
    fc.set_uint(0, m->_embed.type);
    m->_fn_embed = m->_lib.function("ink_embed_norm", fc);
    if (!m->_fn_embed.valid() && why.empty()) {
      why = "the embedding kernel did not build";
    }
  }
  m->_output = lin("output.weight", cfg.vocab, H, true);
  m->_embed_norm = f32("token_embd_norm.weight", H);
  m->_output_norm = f32("output_norm.weight", H);
  m->_output_query = f32("output_res_query.weight", H);
  const int qd = cfg.qd(), kd = cfg.kd(), I = cfg.expert_inner;
  m->_layers.resize((std::size_t)cfg.n_layers);
  for (int L = 0; L < cfg.n_layers && why.empty(); ++L) {
    const std::string p = "blk." + std::to_string(L) + ".";
    Layer& ly = m->_layers[(std::size_t)L];
    ly.sliding = cfg.sliding[(std::size_t)L];
    const int ext = ly.sliding ? cfg.window : cfg.extent;
    ly.wq = lin(p + "attn_q.weight", qd, H, true);
    ly.wk = lin(p + "attn_k.weight", kd, H, true);
    ly.wv = lin(p + "attn_v.weight", kd, H, true);
    ly.wo = lin(p + "attn_output.weight", H, qd, true);
    ly.wgate = lin(p + "attn_gate.weight", qd, H, true);
    ly.wrel = lin(p + "attn_rel.weight", cfg.d_rel * cfg.n_heads, H, true);
    ly.wsink = lin(p + "attn_sink_proj.weight", cfg.n_heads, H, true);
    ly.q_clip = f32(p + "attn_q_clip.weight", (std::int64_t)qd);
    ly.rel_clip = f32(p + "attn_rel_clip.weight",
                      (std::int64_t)cfg.d_rel * cfg.n_heads);
    ly.rel_bias = f32(p + "attn_rel_bias.weight",
                      (std::int64_t)cfg.d_rel * ext);
    ly.k_conv = f32(p + "attn_k_conv.weight", (std::int64_t)kd * 4);
    ly.v_conv = f32(p + "attn_v_conv.weight", (std::int64_t)kd * 4);
    ly.attn_post_conv = f32(p + "attn_post_conv.weight", (std::int64_t)H * 4);
    ly.ffn_post_conv = f32(p + "ffn_post_conv.weight", (std::int64_t)H * 4);
    if (ly.sliding) {
      ly.attn_norm = f32(p + "attn_norm.weight", H);
    } else {
      ly.q_norm = f32(p + "attn_q_inp_norm.weight", H);
      ly.k_norm = f32(p + "attn_k_inp_norm.weight", H);
      ly.v_norm = f32(p + "attn_v_inp_norm.weight", H);
      ly.wkc = lin(p + "attn_k_conv_proj.weight", cfg.n_kv_heads * 4, H,
                   true);
      ly.wvc = lin(p + "attn_v_conv_proj.weight", cfg.n_kv_heads * 4, H,
                   true);
    }
    if (L > 0) {
      ly.attn_query = f32(p + "attn_res_query.weight",
                          (std::int64_t)H * (ly.sliding ? 1 : 3));
    }
    ly.ffn_query = f32(p + "ffn_res_query.weight", H);
    ly.ffn_norm = f32(p + "ffn_norm.weight", H);
    ly.router_lin = lin(p + "ffn_gate_inp.weight", cfg.n_experts, H, true);
    if (info(p + "exp_probs_b.bias") != nullptr) {
      ly.router_bias = f32(p + "exp_probs_b.bias", cfg.n_experts);
    } else {
      ly.router_bias = mc->make_shared_buffer((std::size_t)cfg.n_experts * 4);
      if (!ly.router_bias.empty()) {
        std::memset(ly.router_bias.contents(), 0,
                    (std::size_t)cfg.n_experts * 4);
      }
    }
    ly.gate_up = experts(p + "ffn_gate_up_exps", 2 * I, H, true);
    ly.down = experts(p + "ffn_down_exps", H, I, false);
    if (L >= cfg.loop_start && L < cfg.loop_end) {
      const char* kind[4] = {"q", "k", "v", "ffn"};
      const std::int64_t R = cfg.gate_rank;
      for (int j = 0; j < 4; ++j) {
        const std::string c = p + "loop_" + kind[j] + "_ctrl_";
        ly.ctrl_down[j] = lin(c + "down.weight", (int)R, 2 * H, true);
        ly.ctrl_forget[j] = lin(c + "forget.weight", H, (int)R, true);
        ly.ctrl_gain[j] = lin(c + "gain.weight", H, (int)R, true);
        if (ly.ctrl_down[j].valid() && ly.ctrl_forget[j].valid() &&
            ly.ctrl_gain[j].valid() && R % 32 == 0 && H % 32 == 0) {
          metal_compute::FunctionConstants fd, fo;
          fd.set_uint(0, ly.ctrl_down[j].type);
          ly.ctl_down[j] = m->_lib.function("ink_ctrl_down", fd);
          if (ly.ctrl_forget[j].type == ly.ctrl_gain[j].type) {
            fo.set_uint(0, ly.ctrl_forget[j].type);
            ly.ctl_out[j] = m->_lib.function("ink_ctrl_out", fo);
          }
        }
      }
      ly.msg_query = f32(p + "loop_msg_query.weight", (std::int64_t)H * 4);
    }
  }
  if (!why.empty()) { return fail(why); }
  for (const SharedBuffer* b :
       {&m->_embed_norm, &m->_output_norm, &m->_output_query}) {
    if (b->empty()) { return fail("a top-level tensor did not load"); }
  }
  // a few rows' projections of one type grouped into a dispatch
  if (std::getenv("VPIPE_INKLING2_NO_PROJ_GROUPS") == nullptr) {
    for (const Layer& ly : m->_layers) {
      for (const Lin* l : {&ly.wq, &ly.wgate, &ly.wrel, &ly.wsink, &ly.wk,
                           &ly.wv, &ly.wkc, &ly.wvc}) {
        if (!l->valid() || m->_gemvs.count(l->type) != 0) { continue; }
        metal_compute::FunctionConstants fc;
        fc.set_uint(0, l->type);
        std::array<metal_compute::ComputeFunction, 4> f;
        const char* rr[4] = {"1", "2", "4", "8"};
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
          f[(std::size_t)i] =
              m->_lib.function(std::string("ink_gemvs") + rr[i], fc);
          ok = ok && f[(std::size_t)i].valid();
        }
        if (ok) { m->_gemvs.emplace(l->type, std::move(f)); }
      }
    }
  }
  for (const Layer& ly : m->_layers) {
    if (!ly.wq.valid() || !ly.wk.valid() || !ly.wv.valid() ||
        !ly.wo.valid() || !ly.wgate.valid() || !ly.wrel.valid() ||
        !ly.wsink.valid() || ly.gate_up.w.empty() || ly.down.w.empty() ||
        !ly.router_lin.valid() || ly.ffn_query.empty()) {
      return fail("a layer's tensor did not load (out of memory?)");
    }
  }

  // ---- the context manager: a paged attention layer a visit, then a
  // linear layer a visit for its conv state (a 4-byte recurrent state
  // beside it: the manager refuses an empty one)
  const int V = cfg.visits();
  ContextManager::Spec cs;
  cs.metal = mc;
  cs.n_layers = 2 * V;
  cs.n_kv_heads = cfg.n_kv_heads;
  cs.head_dim = cfg.head_dim;
  cs.max_seq = cfg.max_seq;
  cs.page_tokens = cfg.page_tokens;
  cs.max_pages = (std::uint32_t)std::max(cfg.max_pages, 0);
  cs.is_linear_layer.assign((std::size_t)(2 * V), false);
  for (int i = V; i < 2 * V; ++i) {
    cs.is_linear_layer[(std::size_t)i] = true;
  }
  cs.ssm_conv_kernel = cfg.conv_k;
  cs.ssm_conv_dim = cfg.conv_dim();
  cs.ssm_num_k_heads = 1;
  cs.ssm_num_v_heads = 1;
  cs.ssm_k_head_dim = 1;
  cs.ssm_v_head_dim = 1;
  m->_ctx = std::make_unique<ContextManager>(cs, mc->session());
  return m;
}

bool
MetalInkling2Model::ensure_scratch_(int rows, int logit_rows, int segs,
                                    int splits)
{
  const Config& c = _cfg;
  const std::size_t H = (std::size_t)c.hidden, D = (std::size_t)c.head_dim;
  const std::size_t nh = (std::size_t)c.n_heads;
  const std::size_t nkv = (std::size_t)c.n_kv_heads;
  const std::size_t ext = (std::size_t)std::max(c.window, c.extent);
  auto buf = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  // the attention's split partials: this forward's rows times its splits
  // (a prefill's many rows take one split, a decode's few many)
  const std::size_t apart_need = (std::size_t)std::max(rows, 8) * nh *
                                 (std::size_t)std::max(splits, 1) *
                                 (D + 2) * 4;
  // at least 8 rows: the GEMV reads its whole row template
  rows = std::max(rows, 8);
  if (rows > _s.rows) {
    const std::size_t R = (std::size_t)rows;
    for (auto* b : {&_s.h, &_s.resid, &_s.b0, &_s.b6, &_s.b12, &_s.b12p,
                    &_s.outp, &_s.b18}) {
      *b = buf(R * H * 4);
    }
    for (auto* b : {&_s.mixo, &_s.msg, &_s.ctl}) { *b = buf(R * 4 * H * 4); }
    _s.xcat = buf(R * 2 * H * 2);
    _s.cg = buf(R * 64 * 2);
    _s.cf = buf(R * H * 2);
    _s.cgg = buf(R * H * 2);
    _s.rlog = buf(R * (std::size_t)c.n_experts * 4);
    for (auto* b : {&_s.xq, &_s.xk, &_s.xv, &_s.ao, &_s.yn, &_s.moe}) {
      *b = buf(R * H * 2);
    }
    for (auto* b : {&_s.q, &_s.gate, &_s.qa, &_s.o}) {
      *b = buf(R * (std::size_t)c.qd() * 2);
    }
    for (auto* b : {&_s.k, &_s.v, &_s.kn, &_s.vn}) {
      *b = buf(R * (std::size_t)c.kd() * 2);
    }
    _s.rel = buf(R * nh * (std::size_t)c.d_rel * 2);
    _s.sink = buf(R * nh * 2);
    _s.dk = buf(R * nkv * 4 * 2);
    _s.dv = buf(R * nkv * 4 * 2);
    _s.table = buf(R * nh * ext * 4);
    _s.idx = buf(R * (std::size_t)c.top_k * 4);
    _s.wt = buf(R * (std::size_t)c.top_k * 4);
    const std::size_t np = R * (std::size_t)c.top_k;
    _s.act = buf(np * (std::size_t)c.expert_inner * 2);
    _s.part = buf(np * H * 4);
    _s.porder = buf(64 * 4);
    const std::size_t E = (std::size_t)c.n_experts;
    const std::size_t maxt = (np + 31) / 32 + std::min(E, np);
    _s.hist = buf(E * 4);
    _s.boff = buf(E * 4);
    _s.curs = buf(E * 4);
    _s.t2e = buf(maxt * 4);
    _s.ntile = buf(16);
    _s.srow = buf(maxt * 32 * 4);
    _s.sdst = buf(maxt * 32 * 4);
    _s.gact = buf(maxt * 32 * (std::size_t)c.expert_inner * 2);
    _s.items = buf(((np + 63) / 64 + std::min(E, np)) * 4);
    _s.ids = buf(R * 4);
    _s.pos = buf(R * 4);
    _s.rinfo = buf(2 * R * 32);
    _s.rows = rows;
  }
  if (_s.apart.byte_size() < apart_need) {
    _s.apart = buf(apart_need);
    _s.splits = std::max(splits, _s.splits);
  }
  if (logit_rows > _s.logit_rows) {
    const std::size_t L = (std::size_t)std::max(logit_rows, 8);
    _s.lrows = buf(L * H * 2);
    _s.lmix = buf(L * H * 4);
    _s.lg = buf(L * (std::size_t)c.vocab * 4);
    _s.logit_rows = (int)L;
  }
  const std::size_t pgt = (std::size_t)std::max(segs, 1) *
                          (std::size_t)_ctx->max_pages() * 3 * 4;
  if (_s.pgt.byte_size() < pgt) { _s.pgt = buf(pgt); }
  if (_s.deq.empty()) {
    // the widest projection: q / gate [qd, H], o [H, qd]
    _s.deq = buf((std::size_t)c.qd() * H * 2);
  }
  _s.segs = std::max(segs, _s.segs);
  return !_s.h.empty() && !_s.table.empty() && !_s.part.empty() &&
         !_s.gact.empty() && !_s.lg.empty() && !_s.pgt.empty() &&
         !_s.apart.empty() && !_s.deq.empty();
}

void
MetalInkling2Model::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                          std::size_t xoff, const SharedBuffer& w,
                          const SharedBuffer& y, std::size_t yoff, int M,
                          int N, int K)
{
  if (_use_mma2 && M >= 64) {
    const bool deep = K >= 6144;
    const int BN = deep ? 256 : 128;
    enc.set_function(deep ? _fn_mma_deep : _fn_mma);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, w);
    enc.set_buffer(2, w);              // bias slot unused (has_bias 0)
    enc.set_buffer(3, y, yoff);
    enc.set_constant(4, K);
    enc.set_constant(5, N);
    enc.set_constant(6, M);
    enc.set_constant(7, 0);
    enc.dispatch({(unsigned)(((N + BN - 1) / BN) * 256),
                  (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
    return;
  }
  const bool wide = M >= 64;
  const int bm = wide ? 64 : 32, bn = wide ? 64 : 32;
  enc.set_function(wide ? _fn_gemm : _fn_gemm32);
  enc.set_buffer(0, x, xoff);
  enc.set_buffer(1, w);
  enc.set_buffer(2, w);                // bias slot unused (has_bias 0)
  enc.set_buffer(3, y, yoff);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 0);
  enc.dispatch({(unsigned)(((N + bn - 1) / bn) * 32),
                (unsigned)(((M + bm - 1) / bm) * 2), 2}, {32, 2, 2});
}

MetalInkling2Model::Lin
MetalInkling2Model::specialize_(std::uint32_t type, int N, int K,
                                SharedBuffer w) const
{
  Lin l;
  l.type = type;
  l.N = N;
  l.K = K;
  l.w = std::move(w);
  metal_compute::FunctionConstants fc;
  fc.set_uint(0, type);
  const char* rr[4] = {"1", "2", "4", "8"};
  bool ok = true;
  for (int i = 0; i < 4; ++i) {
    l.gemv[i] = _lib.function(std::string("ink_gemv") + rr[i], fc);
    l.gemv32[i] = _lib.function(std::string("ink_gemv") + rr[i] + "_f32", fc);
    ok = ok && l.gemv[i].valid() && l.gemv32[i].valid();
  }
  l.deq = _lib.function("ink_dequant", fc);
  if (!ok || !l.deq.valid()) { l.gemv[0] = {}; }   // the caller's refusal
  return l;
}

void
MetalInkling2Model::lin_(ComputeEncoder& enc, const Lin& w,
                         const SharedBuffer& x, std::size_t xoff,
                         const SharedBuffer& y, std::size_t yoff, int M)
{
  if (M <= 8) {
    // the few rows: the native GEMV, its weight read once for them all
    const float one = 1.0f, nocap = 0.0f;
    const int which = M <= 1 ? 0 : M <= 2 ? 1 : M <= 4 ? 2 : 3;
    enc.set_function(w.gemv[which]);
    enc.set_buffer(0, w.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, x, xoff);
    enc.set_buffer(3, y, yoff);
    enc.set_constant(4, w.type);
    enc.set_constant(5, w.K);
    enc.set_constant(6, w.N);
    enc.set_constant(7, M);
    enc.set_constant(8, w.K);
    enc.set_constant(9, w.N);
    enc.set_constant(10, one);
    enc.set_constant(11, nocap);
    enc.dispatch({32, (unsigned)(((w.N + 7) / 8) * 4), 1}, {32, 4, 1});
    return;
  }
  const SharedBuffer* wd = &w.w;
  if (w.type != ggml::kF16) {
    // widen into the scratch, then the dense GEMM
    enc.set_function(w.deq);
    enc.set_buffer(0, w.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, _s.deq);
    enc.set_constant(3, w.type);
    enc.set_constant(4, w.K);
    enc.set_constant(5, w.N);
    enc.dispatch({(unsigned)(w.K / 32), (unsigned)w.N, 1}, {32, 8, 1});
    wd = &_s.deq;
  }
  gemm_(enc, x, xoff, *wd, y, yoff, M, w.N, w.K);
}

bool
MetalInkling2Model::forward(std::span<const Segment> segs,
                            std::span<const std::int32_t> ids,
                            const std::vector<float>* emb, int logits_from,
                            std::vector<float>* logits,
                            std::vector<std::vector<float>>* visit_in)
{
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim, nh = c.n_heads, nkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd(), I = c.expert_inner, K8 = c.top_k;
  const int CD = c.conv_dim();
  if (segs.empty()) { return false; }
  int total = 0;
  for (const Segment& s : segs) {
    if (s.n <= 0 || s.row0 < 0) { return false; }
    total = std::max(total, s.row0 + s.n);
  }
  const bool from_emb = emb != nullptr;
  if (from_emb ? emb->size() < (std::size_t)total * H
               : ids.size() < (std::size_t)total) {
    return false;
  }
  if (logits != nullptr && (logits_from < 0 || logits_from >= total)) {
    return false;
  }
  const int nlog = logits != nullptr ? total - logits_from : 0;

  // ---- append every segment's rows; the page tables and row info -----
  struct Chunk { std::size_t page_off; int slot; int src_off; int cnt; };
  struct Plan {
    int p0 = 0, n_pages = 0;
    std::size_t pgt_int = 0;   // ints into _s.pgt
    std::vector<Chunk> chunks;
  };
  std::vector<Plan> plans(segs.size());
  int max_keys = 1;
  for (std::size_t i = 0; i < segs.size(); ++i) {
    const Segment& s = segs[i];
    Plan& pl = plans[i];
    pl.p0 = -1;
    for (int done = 0; done < s.n; ) {
      const int cnt =
          std::min(s.n - done, _ctx->next_append_capacity(s.cid));
      ContextManager::AppendSlot a = _ctx->append(s.cid, cnt);
      if (!a.valid()) { return false; }
      if (pl.p0 < 0) { pl.p0 = a.position; }
      pl.chunks.push_back({(std::size_t)a.page_id.v *
                               _ctx->page_stride_bytes(),
                           a.slot_offset, done, cnt});
      done += cnt;
    }
    max_keys = std::max(max_keys, pl.p0 + s.n);
  }
  // a split of keys a threadgroup: one for many rows (they already fill
  // the GPU), several for a decode's few -- a row's own, from its own key
  // count, so every row of a few splits its keys as a decode there would
  auto split_of = [&](int keys) {
    return total > 8 ? std::max(max_keys, 1)
                     : std::max(128, ((keys + 63) / 64 + 3) / 4 * 4);
  };
  int nsplit = 1;
  for (std::size_t i = 0; i < segs.size(); ++i) {
    for (int r = 0; r < segs[i].n; ++r) {
      const int keys = plans[i].p0 + r + 1, sp = split_of(keys);
      nsplit = std::max(nsplit, (keys + sp - 1) / sp);
    }
  }
  if (!ensure_scratch_(total, std::max(nlog, 1), (int)segs.size(), nsplit)) {
    return false;
  }
  // the drafter's contexts this forward feeds (old buffers kept alive
  // until it ends)
  std::vector<int> p0s(segs.size());
  for (std::size_t i = 0; i < segs.size(); ++i) { p0s[i] = plans[i].p0; }
  std::vector<SharedBuffer> dsp_keep;
  const bool dsp_on = _dsp != nullptr && dsp_prepare_(segs, p0s, &dsp_keep);
  // a verify keeps each row's conv state apart (one segment, <= 8 rows)
  const bool ring = _ring_rows > 0 && segs.size() == 1 && total <= 8 &&
                    !_cring.empty();
  {
    auto* pg = static_cast<std::int32_t*>(_s.pgt.contents());
    const std::size_t tbl = (std::size_t)_ctx->max_pages() * 3;
    auto* pos = static_cast<std::int32_t*>(_s.pos.contents());
    for (std::size_t i = 0; i < segs.size(); ++i) {
      Plan& pl = plans[i];
      pl.pgt_int = i * tbl;
      pl.n_pages = _ctx->fill_page_table(segs[i].cid, pg + pl.pgt_int);
      for (int r = 0; r < segs[i].n; ++r) {
        pos[segs[i].row0 + r] = pl.p0 + r;
      }
    }
    if (from_emb) {
      std::memcpy(_s.h.contents(), emb->data(),
                  (std::size_t)total * H * 4);
    } else {
      std::memcpy(_s.ids.contents(), ids.data(), (std::size_t)total * 4);
    }
  }
  // the attention rows' info, {page table, pages, position, first key}:
  // rows [0, total) for a full visit, [total, 2 total) a sliding one
  {
    auto* ri = static_cast<std::int32_t*>(_s.rinfo.contents());
    for (std::size_t i = 0; i < segs.size(); ++i) {
      for (int r = 0; r < segs[i].n; ++r) {
        const int row = segs[i].row0 + r;
        const int p = plans[i].p0 + r;
        const int sp = split_of(p + 1);
        for (int w = 0; w < 2; ++w) {
          std::int32_t* e = ri + ((std::size_t)w * total + row) * 8;
          e[0] = (int)plans[i].pgt_int;
          e[1] = plans[i].n_pages;
          e[2] = p;
          e[3] = w == 1 ? std::max(0, p - c.window + 1) : 0;
          e[4] = sp;
          e[5] = (p + 1 + sp - 1) / sp;
          e[6] = e[7] = 0;
        }
      }
    }
  }

  metal_compute::CommandStream& stream = stream_();
  ComputeEncoder enc = stream.begin_compute();
  const int page_tokens = _ctx->page_tokens();
  const std::int64_t page_stride =
      (std::int64_t)(_ctx->page_stride_bytes() / 2);   // elements

  // VPIPE_INKLING2_PROFILE=1: GPU time a section (each a commit and wait,
  // so the sum is above the unprofiled forward's)
  // (=N: a line every N forwards of a row count; 16 by default)
  static const bool kProf = std::getenv("VPIPE_INKLING2_PROFILE") != nullptr;
  static const long kProfEvery = [] {
    const char* e = std::getenv("VPIPE_INKLING2_PROFILE");
    const long n = e != nullptr ? std::atol(e) : 0;
    return n > 1 ? n : 16L;
  }();
  // one table a row count (a decode, a verify's rows, a prefill piece)
  struct ProfTable {
    std::vector<std::pair<const char*, double>> v;
    long forwards = 0;
  };
  static std::map<int, ProfTable> prof_by_rows;
  ProfTable& pt = prof_by_rows[total];
  auto& prof = pt.v;
  auto t_mark = std::chrono::steady_clock::now();
  auto mark = [&](const char* cat) {
    if (!kProf) { return; }
    enc.end();
    auto fence = stream.commit();
    fence.wait_ok(nullptr);
    const auto now = std::chrono::steady_clock::now();
    // the section's GPU time (a section is one command buffer here)
    const double d = fence.gpu_times().gpu_s * 1000.0;
    t_mark = now;
    bool found = false;
    for (auto& [k, v] : prof) {
      if (std::strcmp(k, cat) == 0) {
        v += d;
        found = true;
      }
    }
    if (!found) { prof.emplace_back(cat, d); }
    enc = stream.begin_compute();
  };
  // VPIPE_INKLING2_PROFILE_FINE=1 too: a mark after each kernel of a
  // visit's small ops (a commit and wait each)
  static const bool kFine =
      kProf && std::getenv("VPIPE_INKLING2_PROFILE_FINE") != nullptr;
  auto fmark = [&](const char* cat) {
    if (kFine) { mark(cat); }
  };

  auto copy = [&](const SharedBuffer& src, const SharedBuffer& dst) {
    const int n = total * H;
    enc.set_function(_fn_copy);
    enc.set_buffer(0, src);
    enc.set_buffer(1, dst);
    enc.set_constant(2, n);
    enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
  };
  // out[rows, nq, H] = the depth attention over `st` (the last the
  // current) with queries q (f32 [nq, H] at byte offset qoff)
  auto mix = [&](std::initializer_list<const SharedBuffer*> st,
                 const SharedBuffer& q, std::size_t qoff, int nq,
                 const SharedBuffer& out, std::size_t ooff, int rows,
                 std::size_t soff) {
    enc.set_function(_fn_mix);
    int i = 0;
    const SharedBuffer* last = nullptr;
    for (const SharedBuffer* s : st) {
      enc.set_buffer((unsigned)i++, *s, soff);
      last = s;
    }
    for (; i < 6; ++i) { enc.set_buffer((unsigned)i, *last, soff); }
    enc.set_buffer(6, q, qoff);
    enc.set_buffer(7, out, ooff);
    enc.set_constant(8, (int)st.size());
    enc.set_constant(9, nq);
    enc.set_constant(10, H);
    enc.set_constant(11, nq * H);
    enc.dispatch({_rt * (unsigned)rows, 1, 1}, {_rt, 1, 1});
  };
  // y T [rows, H] = rms(x) * w; x f32 at stride ldx
  auto rms = [&](const SharedBuffer& x, std::size_t xoff, int ldx,
                 const SharedBuffer& w, const SharedBuffer& y,
                 std::size_t yoff, int rows) {
    const int has_w = 1;
    enc.set_function(_fn_rms);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, w);
    enc.set_buffer(2, y, yoff);
    enc.set_constant(3, H);
    enc.set_constant(4, ldx);
    enc.set_constant(5, H);
    enc.set_constant(6, c.eps);
    enc.set_constant(7, has_w);
    enc.dispatch({_rt * (unsigned)rows, 1, 1}, {_rt, 1, 1});
  };
  // out f32 [rows, H] (stride 4H, slot j) = the message gate
  auto control = [&](const Layer& ly, int j, const SharedBuffer& cur,
                     std::size_t coff, int ldc, std::size_t moff,
                     std::size_t ooff) {
    if (total <= 8 && ly.ctl_down[j].valid() && ly.ctl_out[j].valid()) {
      // a few rows: two kernels (the norms in the down projection, the
      // forget / gain projections with the mix)
      const Lin& dn = ly.ctrl_down[j];
      const Lin& fg = ly.ctrl_forget[j];
      enc.set_function(ly.ctl_down[j]);
      enc.set_buffer(0, dn.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, cur, coff);
      enc.set_buffer(3, _s.msg, moff);
      enc.set_buffer(4, _s.cg);
      enc.set_constant(5, dn.type);
      enc.set_constant(6, H);
      enc.set_constant(7, ldc);
      enc.set_constant(8, 4 * H);
      enc.set_constant(9, total);
      enc.set_constant(10, dn.N);
      enc.dispatch({256u * (unsigned)dn.N, 1, 1}, {256, 1, 1});
      fmark("ctl.down");
      enc.set_function(ly.ctl_out[j]);
      enc.set_buffer(0, fg.w);
      enc.set_buffer(1, ly.ctrl_gain[j].w);
      enc.set_buffer(2, _tab);
      enc.set_buffer(3, _s.cg);
      enc.set_buffer(4, cur, coff);
      enc.set_buffer(5, _s.msg, moff);
      enc.set_buffer(6, _s.ctl, ooff);
      enc.set_constant(7, fg.type);
      enc.set_constant(8, H);
      enc.set_constant(9, fg.K);
      enc.set_constant(10, ldc);
      enc.set_constant(11, 4 * H);
      enc.set_constant(12, 4 * H);
      enc.set_constant(13, total);
      enc.dispatch({(unsigned)H, 1, 1}, {64, 1, 1});
      fmark("ctl.out");
      return;
    }
    enc.set_function(_fn_ctrl_prep);
    enc.set_buffer(0, cur, coff);
    enc.set_buffer(1, _s.msg, moff);
    enc.set_buffer(2, _s.xcat);
    enc.set_constant(3, H);
    enc.set_constant(4, ldc);
    enc.set_constant(5, 4 * H);
    enc.dispatch({_rt * (unsigned)total, 1, 1}, {_rt, 1, 1});
    fmark("ctl.prep");
    lin_(enc, ly.ctrl_down[j], _s.xcat, 0, _s.cg, 0, total);
    fmark("ctl.down");
    lin_(enc, ly.ctrl_forget[j], _s.cg, 0, _s.cf, 0, total);
    lin_(enc, ly.ctrl_gain[j], _s.cg, 0, _s.cgg, 0, total);
    fmark("ctl.forget+gain");
    enc.set_function(_fn_ctrl_mix);
    enc.set_buffer(0, cur, coff);
    enc.set_buffer(1, _s.msg, moff);
    enc.set_buffer(2, _s.cf);
    enc.set_buffer(3, _s.cgg);
    enc.set_buffer(4, _s.ctl, ooff);
    enc.set_constant(5, H);
    enc.set_constant(6, ldc);
    enc.set_constant(7, 4 * H);
    enc.set_constant(8, 4 * H);
    enc.dispatch({(unsigned)H, (unsigned)total, 1}, {256, 1, 1});
    fmark("ctl.mix");
  };
  int cur_vi = 0;   // the visit being encoded (the ring's slot)
  // where a conv reads its state it also writes the state after its rows
  // (VPIPE_INKLING2_NO_STATE_FOLD=1: ink_conv_state(_ring) after it): 1
  // into the context's state (a one-row segment), 2 the verify's ring
  static const bool kNoFold =
      std::getenv("VPIPE_INKLING2_NO_STATE_FOLD") != nullptr;
  auto bind_fold = [&](unsigned at, const SharedBuffer& st,
                       const Segment& s) -> int {
    const int smode = kNoFold ? 0 : ring ? 2 : (s.n == 1 ? 1 : 0);
    const std::size_t one = (std::size_t)3 * CD;   // halves
    const std::int64_t rstride = (std::int64_t)c.visits() *
                                 (std::int64_t)one;
    if (smode == 2) {
      enc.set_buffer(at, _cring, (std::size_t)cur_vi * one * 2);
    } else {
      enc.set_buffer(at, st);
    }
    enc.set_constant(at + 1, smode);
    enc.set_constant(at + 2, rstride);
    return smode;
  };
  auto conv_state = [&](const SharedBuffer& x, int C, int ldx,
                        const SharedBuffer& st, int coff, const Segment& s) {
    if (ring) {
      // the state after each row, into the ring; the context's state as
      // it was until commit_verify
      const std::size_t one = (std::size_t)3 * CD;   // halves
      const std::int64_t rstride = (std::int64_t)c.visits() *
                                   (std::int64_t)one;
      enc.set_function(_fn_conv_ring);
      enc.set_buffer(0, x);
      enc.set_buffer(1, st);
      enc.set_buffer(2, _cring, (std::size_t)cur_vi * one * 2);
      enc.set_constant(3, C);
      enc.set_constant(4, ldx);
      enc.set_constant(5, CD);
      enc.set_constant(6, coff);
      enc.set_constant(7, s.row0);
      enc.set_constant(8, rstride);
      enc.dispatch({(unsigned)C, (unsigned)s.n, 1}, {256, 1, 1});
      return;
    }
    enc.set_function(_fn_conv_state);
    enc.set_buffer(0, x);
    enc.set_buffer(1, st);
    enc.set_constant(2, C);
    enc.set_constant(3, ldx);
    enc.set_constant(4, CD);
    enc.set_constant(5, coff);
    enc.set_constant(6, s.row0);
    enc.set_constant(7, s.n);
    enc.dispatch({(unsigned)C, 1, 1}, {256, 1, 1});
  };
  auto post_conv = [&](const SharedBuffer& x, const SharedBuffer& w,
                       const SharedBuffer& st, int coff, const Segment& s,
                       const SharedBuffer* base, const SharedBuffer& out) {
    const int has_base = base != nullptr ? 1 : 0;
    enc.set_function(_fn_post_conv);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w);
    enc.set_buffer(2, st);
    enc.set_buffer(3, base != nullptr ? *base : out);
    enc.set_buffer(4, out);
    enc.set_constant(5, H);
    enc.set_constant(6, H);
    enc.set_constant(7, CD);
    enc.set_constant(8, coff);
    enc.set_constant(9, s.row0);
    enc.set_constant(10, has_base);
    const int smode = bind_fold(11, st, s);
    enc.dispatch({(unsigned)H, (unsigned)s.n, 1}, {256, 1, 1});
    return smode;
  };
  auto snapshot = [&](const SharedBuffer& src) {
    // commit what is encoded and read the stream's input of every row
    enc.end();
    stream.commit().wait_ok(nullptr);
    const auto* p = static_cast<const float*>(src.contents());
    visit_in->emplace_back(p, p + (std::size_t)total * H);
    enc = stream.begin_compute();
  };

  // tests: a buffer's first `n` values at byte offset `off`, f32 or T
  auto tap = [&](int vi, const char* name, const SharedBuffer& b,
                 std::size_t n, bool is_f32) {
    if (_dbg == nullptr || vi != _dbg_visit) { return; }
    enc.end();
    stream.commit().wait_ok(nullptr);
    std::vector<float> v(n);
    if (is_f32) {
      std::memcpy(v.data(), b.contents(), n * 4);
    } else {
      const auto* p = static_cast<const _Float16*>(b.contents());
      for (std::size_t i = 0; i < n; ++i) { v[i] = (float)p[i]; }
    }
    _dbg->emplace_back(name, std::move(v));
    enc = stream.begin_compute();
  };
  const std::size_t TR = (std::size_t)total;

  // ---- the embedding --------------------------------------------------
  if (!from_emb) {
    enc.set_function(_fn_embed);
    enc.set_buffer(0, _embed.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, _s.ids);
    enc.set_buffer(3, _embed_norm);
    enc.set_buffer(4, _s.h);
    enc.set_constant(5, _embed.type);
    enc.set_constant(6, H);
    enc.set_constant(7, c.eps);
    enc.dispatch({256u * (unsigned)total, 1, 1}, {256, 1, 1});
  }

  const std::vector<Visit> visits = visits_of(c);
  const int V = (int)visits.size();
  // The block states the depth attention sees: block i is the input of
  // layer i * block (of this pass). The loop's later passes restart at
  // block `pre` (the prelude's output) and take their messages from the
  // previous pass's block `pre + 1` (from_gguf: the loop is two blocks).
  const SharedBuffer* blk[4] = {&_s.b0, &_s.b6, &_s.b12, &_s.b18};
  const int nblk = c.n_layers / c.block;
  const int pre = c.loop_start / c.block;
  auto block_of = [&](int L) -> const SharedBuffer& {
    return *blk[L / c.block];
  };
  const std::size_t H4 = (std::size_t)H * 4;

  for (int vi = 0; vi < V; ++vi) {
    const int L = visits[(std::size_t)vi].layer;
    const int pass = visits[(std::size_t)vi].pass;
    const Layer& ly = _layers[(std::size_t)L];
    const bool sl = ly.sliding;
    const bool msgs = pass > 0;
    const bool boundary = L % c.block == 0;
    if (L == c.loop_start && pass > 0) {
      // the next pass: the previous pass's last block and output are the
      // bank its messages come from; it restarts from the prelude's output
      copy(_s.h, _s.outp);
      copy(*blk[pre + 1], _s.b12p);
      copy(*blk[pre], _s.h);
    }
    if (visit_in != nullptr) { snapshot(_s.h); }
    cur_vi = vi;
    if (dsp_on) {
      for (std::size_t k = 0; k + 1 < _dsp->taps.size(); ++k) {
        if (_dsp->taps[k] == vi) { dsp_tap_(enc, (int)k, total); }
      }
    }
    // the block states before this layer (b6 / b12 / b18 the inputs of
    // layers 6 / 12 / 18 of this pass)
    std::vector<const SharedBuffer*> st;
    {
      const int nb = std::min(L == 0 ? 0 : (L - 1) / c.block + 1, nblk);
      for (int i = 0; i < nb; ++i) { st.push_back(blk[i]); }
    }
    // ---- attention inputs -------------------------------------------
    const int nq = sl ? 1 : 3;
    const SharedBuffer* src = &_s.h;    // f32, stride ldsrc, slot step
    int ldsrc = H;
    std::size_t sstep = 0;
    if (L > 0) {
      enc.set_function(_fn_mix);
      std::vector<const SharedBuffer*> all = st;
      all.push_back(&_s.h);
      int i = 0;
      for (const SharedBuffer* s : all) { enc.set_buffer((unsigned)i++, *s); }
      for (; i < 6; ++i) { enc.set_buffer((unsigned)i, _s.h); }
      enc.set_buffer(6, ly.attn_query);
      enc.set_buffer(7, _s.mixo);
      enc.set_constant(8, (int)all.size());
      enc.set_constant(9, nq);
      enc.set_constant(10, H);
      enc.set_constant(11, 4 * H);
      enc.dispatch({_rt * (unsigned)total, 1, 1}, {_rt, 1, 1});
      src = &_s.mixo;
      ldsrc = 4 * H;
      sstep = sl ? 0 : H4;
      fmark("in.mix");
    }
    if (msgs) {
      // the messages: queries over the previous pass's last block and
      // output, [rows, 4, H] (q, k, v, ffn)
      mix({&_s.b12p, &_s.outp}, ly.msg_query, 0, 4, _s.msg, 0, total, 0);
      fmark("in.msg mix");
      for (int j = 0; j < 3; ++j) {
        control(ly, j, *src, (std::size_t)j * sstep, ldsrc,
                (std::size_t)j * H4, (std::size_t)j * H4);
      }
      src = &_s.ctl;
      ldsrc = 4 * H;
      sstep = H4;
    }
    if (sl) {
      rms(*src, 0, ldsrc, ly.attn_norm, _s.xq, 0, total);
      if (msgs) {
        rms(*src, sstep, ldsrc, ly.attn_norm, _s.xk, 0, total);
        rms(*src, 2 * sstep, ldsrc, ly.attn_norm, _s.xv, 0, total);
      }
    } else {
      rms(*src, 0, ldsrc, ly.q_norm, _s.xq, 0, total);
      rms(*src, sstep, ldsrc, ly.k_norm, _s.xk, 0, total);
      rms(*src, 2 * sstep, ldsrc, ly.v_norm, _s.xv, 0, total);
    }
    const SharedBuffer& xk = (sl && !msgs) ? _s.xq : _s.xk;
    const SharedBuffer& xv = (sl && !msgs) ? _s.xq : _s.xv;
    mark("mix/gate/norm in");
    tap(vi, "xq", _s.xq, TR * H, false);
    // ---- projections ----------------------------------------------
    {
      struct Pj {
        const Lin* l;
        const SharedBuffer* x;
        const SharedBuffer* y;
      };
      std::vector<Pj> pj = {{&ly.wq, &_s.xq, &_s.q},
                            {&ly.wgate, &_s.xq, &_s.gate},
                            {&ly.wrel, &_s.xq, &_s.rel},
                            {&ly.wsink, &_s.xq, &_s.sink},
                            {&ly.wk, &xk, &_s.k},
                            {&ly.wv, &xv, &_s.v}};
      if (!sl) {
        pj.push_back({&ly.wkc, &xk, &_s.dk});
        pj.push_back({&ly.wvc, &xv, &_s.dv});
      }
      std::vector<bool> done(pj.size(), false);
      for (std::size_t i = 0; i < pj.size(); ++i) {
        if (done[i]) { continue; }
        // the ones of its type (and K) after it, six at most, in a
        // dispatch where a few rows have the grouped GEMV
        std::vector<std::size_t> grp = {i};
        const auto g = _gemvs.find(pj[i].l->type);
        if (total <= 8 && !kFine && g != _gemvs.end()) {
          for (std::size_t j = i + 1; j < pj.size() && grp.size() < 6;
               ++j) {
            if (!done[j] && pj[j].l->type == pj[i].l->type &&
                pj[j].l->K == pj[i].l->K && pj[j].l->N % 2 == 0 &&
                pj[i].l->N % 2 == 0) {
              grp.push_back(j);
            }
          }
        }
        for (std::size_t j : grp) { done[j] = true; }
        if (grp.size() == 1) {
          lin_(enc, *pj[i].l, *pj[i].x, 0, *pj[i].y, 0, total);
          fmark(pj[i].l == &ly.wq ? "p.q" : "p.other");
          continue;
        }
        struct {
          int n_end[6];
          int ldx[6];
          int ldy[6];
          int nseg;
        } sg{};
        int n = 0;
        for (std::size_t k = 0; k < grp.size(); ++k) {
          const Lin& l = *pj[grp[k]].l;
          n += l.N;
          sg.n_end[k] = n;
          sg.ldx[k] = l.K;
          sg.ldy[k] = l.N;
          enc.set_buffer((unsigned)k, l.w);
          enc.set_buffer((unsigned)(6 + k), *pj[grp[k]].x);
          enc.set_buffer((unsigned)(12 + k), *pj[grp[k]].y);
        }
        for (std::size_t k = grp.size(); k < 6; ++k) {
          sg.n_end[k] = n;
          enc.set_buffer((unsigned)k, pj[i].l->w);
          enc.set_buffer((unsigned)(6 + k), *pj[i].x);
          enc.set_buffer((unsigned)(12 + k), *pj[i].y);
        }
        sg.nseg = (int)grp.size();
        const int which = total <= 1 ? 0 : total <= 2 ? 1
                        : total <= 4 ? 2 : 3;
        const int rr = 1 << which;
        enc.set_function(g->second[(std::size_t)which]);
        enc.set_buffer(18, _tab);
        enc.set_constant(19, pj[i].l->type);
        enc.set_constant(20, pj[i].l->K);
        enc.set_constant(21, total);
        enc.set_constant(22, sg);
        enc.dispatch({32, (unsigned)(((n + 7) / 8) * 4),
                      (unsigned)((total + rr - 1) / rr)}, {32, 4, 1});
      }
    }
    mark("projections");
    tap(vi, "q_raw", _s.q, TR * qd, false);
    tap(vi, "k_raw", _s.k, TR * kd, false);
    tap(vi, "v_raw", _s.v, TR * kd, false);
    // ---- queries, the relative bias table -----------------------------
    const int ext = sl ? c.window : c.extent;
    {
      const int use_tau = sl ? 0 : 1;
      const float fl = (float)c.ls_floor;
      enc.set_function(_fn_qr);
      enc.set_buffer(0, _s.q);
      enc.set_buffer(1, _s.rel);
      enc.set_buffer(2, ly.q_clip);
      enc.set_buffer(3, ly.rel_clip);
      enc.set_buffer(4, ly.rel_bias);
      enc.set_buffer(5, _s.pos);
      enc.set_buffer(6, _s.qa);
      enc.set_buffer(7, _s.table);
      enc.set_constant(8, nh);
      enc.set_constant(9, D);
      enc.set_constant(10, c.d_rel);
      enc.set_constant(11, ext);
      enc.set_constant(12, qd);
      enc.set_constant(13, nh * c.d_rel);
      enc.set_constant(14, c.qk_clip);
      enc.set_constant(15, c.rel_clip);
      enc.set_constant(16, use_tau);
      enc.set_constant(17, c.ls_alpha);
      enc.set_constant(18, fl);
      enc.dispatch({(unsigned)(nh * 128), (unsigned)total,
                    (unsigned)((ext + 255) / 256)}, {128, 1, 1});
    }
    mark("q / rel table");
    tap(vi, "qa", _s.qa, TR * qd, false);
    tap(vi, "table", _s.table, TR * nh * ext, true);
    tap(vi, "sink", _s.sink, TR * nh, false);
    // ---- keys and values: conv, clip / norm, into the pool -----------
    const int aslot = vi, cslot = V + vi;
    const SharedBuffer& kp = *_ctx->kpool(aslot);
    const SharedBuffer& vp = *_ctx->vpool(aslot);
    for (std::size_t i = 0; i < segs.size(); ++i) {
      const Segment& s = segs[i];
      const SharedBuffer* cst = _ctx->conv_state(s.cid, cslot);
      if (cst == nullptr) { return false; }
      bool folded = false;
      for (int kv = 0; kv < 2; ++kv) {
        const int has_dyn = sl ? 0 : 1, is_key = kv == 0 ? 1 : 0;
        enc.set_function(_fn_kv);
        enc.set_buffer(0, kv == 0 ? _s.k : _s.v);
        enc.set_buffer(1, kv == 0 ? _s.dk : _s.dv);
        enc.set_buffer(2, kv == 0 ? ly.k_conv : ly.v_conv);
        enc.set_buffer(3, *cst);
        enc.set_buffer(4, kv == 0 ? _s.kn : _s.vn);
        enc.set_constant(5, kd);
        enc.set_constant(6, D);
        enc.set_constant(7, kd);
        enc.set_constant(8, nkv * 4);
        enc.set_constant(9, CD);
        enc.set_constant(10, kv * kd);
        enc.set_constant(11, s.row0);
        enc.set_constant(12, total);
        enc.set_constant(13, has_dyn);
        enc.set_constant(14, is_key);
        enc.set_constant(15, c.qk_clip);
        folded = bind_fold(16, *cst, s) != 0;
        enc.dispatch({(unsigned)(nkv * D), (unsigned)s.n, 1},
                     {(unsigned)D, 1, 1});
      }
      if (!folded) {
        conv_state(_s.k, kd, kd, *cst, 0, s);
        conv_state(_s.v, kd, kd, *cst, kd, s);
      }
      for (const Chunk& ch : plans[i].chunks) {
        for (int kv = 0; kv < 2; ++kv) {
          enc.set_function(_fn_kv_write);
          enc.set_buffer(0, kv == 0 ? _s.kn : _s.vn);
          enc.set_buffer(1, kv == 0 ? kp : vp, ch.page_off);
          enc.set_constant(2, page_tokens);
          enc.set_constant(3, D);
          enc.set_constant(4, total);
          enc.set_constant(5, s.row0 + ch.src_off);
          enc.set_constant(6, ch.slot);
          enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)nkv},
                       {(unsigned)D, 1, 1});
        }
      }
    }
    mark("k / v conv + write");
    tap(vi, "kn", _s.kn, TR * kd, false);
    tap(vi, "vn", _s.vn, TR * kd, false);
    // ---- attention ---------------------------------------------------
    if (total > 8 && segs.size() == 1 && _fn_attn_nax.valid()) {
      // a prefill piece on the matrix cores: 16 rows of a head a
      // simdgroup, four heads a threadgroup
      const std::size_t roff = sl ? (std::size_t)total * 32 : 0;
      enc.set_function(_fn_attn_nax);
      enc.set_buffer(0, _s.qa);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, _s.pgt);
      enc.set_buffer(4, _s.rinfo, roff);
      enc.set_buffer(5, _s.table);
      enc.set_buffer(6, _s.sink);
      enc.set_buffer(7, _s.o);
      enc.set_constant(8, nh);
      enc.set_constant(9, nkv);
      enc.set_constant(10, ext);
      enc.set_constant(11, page_tokens);
      enc.set_constant(12, page_stride);
      enc.set_constant(13, nh);
      enc.set_constant(14, total);
      enc.dispatch({(unsigned)(nh / 4 * 128), (unsigned)((total + 15) / 16),
                    1}, {128, 1, 1});
    } else {
      enc.set_function(_fn_attn);
      enc.set_buffer(0, _s.qa);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, _s.pgt);
      const std::size_t roff = sl ? (std::size_t)total * 32 : 0;
      enc.set_buffer(4, _s.rinfo, roff);
      enc.set_buffer(5, _s.table);
      enc.set_buffer(6, _s.sink);
      enc.set_buffer(7, _s.o);
      enc.set_buffer(8, _s.apart);
      enc.set_constant(9, nh);
      enc.set_constant(10, nkv);
      enc.set_constant(11, ext);
      enc.set_constant(12, page_tokens);
      enc.set_constant(13, page_stride);
      enc.set_constant(15, nsplit);
      enc.set_constant(16, nh);
      enc.dispatch({(unsigned)(nkv * 128), (unsigned)total,
                    (unsigned)nsplit}, {128, 1, 1});
      if (nsplit > 1) {
        enc.set_function(_fn_attn_merge);
        enc.set_buffer(0, _s.apart);
        enc.set_buffer(1, _s.sink);
        enc.set_buffer(2, _s.o);
        enc.set_constant(3, nh);
        enc.set_constant(4, nsplit);
        enc.set_constant(5, nh);
        enc.set_buffer(6, _s.rinfo, roff);
        enc.dispatch({(unsigned)(nh * 32), (unsigned)total, 1}, {32, 1, 1});
      }
    }
    mark("attention");
    tap(vi, "attn", _s.o, TR * qd, false);
    enc.set_function(_fn_gate);
    enc.set_buffer(0, _s.o);
    enc.set_buffer(1, _s.gate);
    enc.set_constant(2, qd);
    enc.set_constant(3, qd);
    enc.set_constant(4, qd);
    enc.dispatch({(unsigned)qd, (unsigned)total, 1}, {256, 1, 1});
    lin_(enc, ly.wo, _s.o, 0, _s.ao, 0, total);
    mark("gate + o proj");
    tap(vi, "ao", _s.ao, TR * H, false);
    // ---- the attention's post conv; the residual block ----------------
    for (const Segment& s : segs) {
      const SharedBuffer* cst = _ctx->conv_state(s.cid, cslot);
      if (post_conv(_s.ao, ly.attn_post_conv, *cst, 2 * kd, s,
                    boundary ? nullptr : &_s.h, _s.resid) == 0) {
        conv_state(_s.ao, H, H, *cst, 2 * kd, s);
      }
      fmark("post.conv");
    }
    if (boundary) {
      copy(_s.h, block_of(L));
      st.push_back(&block_of(L));
    }
    // ---- the MoE input --------------------------------------------
    {
      std::vector<const SharedBuffer*> all = st;
      all.push_back(&_s.resid);
      enc.set_function(_fn_mix);
      int i = 0;
      for (const SharedBuffer* s : all) { enc.set_buffer((unsigned)i++, *s); }
      for (; i < 6; ++i) { enc.set_buffer((unsigned)i, _s.resid); }
      enc.set_buffer(6, ly.ffn_query);
      enc.set_buffer(7, _s.mixo);
      enc.set_constant(8, (int)all.size());
      enc.set_constant(9, 1);
      enc.set_constant(10, H);
      enc.set_constant(11, 4 * H);
      enc.dispatch({_rt * (unsigned)total, 1, 1}, {_rt, 1, 1});
      fmark("ffn.mix");
    }
    if (msgs) {
      control(ly, 3, _s.mixo, 0, 4 * H, 3 * H4, 0);
      rms(_s.ctl, 0, 4 * H, ly.ffn_norm, _s.yn, 0, total);
    } else {
      rms(_s.mixo, 0, 4 * H, ly.ffn_norm, _s.yn, 0, total);
    }
    mark("post conv + ffn mix/norm");
    tap(vi, "resid", _s.resid, TR * H, true);
    tap(vi, "yn", _s.yn, TR * H, false);
    // ---- the router -------------------------------------------------
    {
      // the logits f32 by the GEMV (its rows a block up to eight: a row's
      // sum is the same in any), then the pick
      const float one = 1.0f, nocap = 0.0f;
      const int E = c.n_experts;
      const int rw = total <= 1 ? 0 : total <= 2 ? 1 : total <= 4 ? 2 : 3;
      const int rr = 1 << rw;
      enc.set_function(ly.router_lin.gemv32[rw]);
      enc.set_buffer(0, ly.router_lin.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, _s.yn);
      enc.set_buffer(3, _s.rlog);
      enc.set_constant(4, ly.router_lin.type);
      enc.set_constant(5, H);
      enc.set_constant(6, E);
      enc.set_constant(7, total);
      enc.set_constant(8, H);
      enc.set_constant(9, E);
      enc.set_constant(10, one);
      enc.set_constant(11, nocap);
      enc.dispatch({32, (unsigned)(((E + 7) / 8) * 4),
                    (unsigned)((total + rr - 1) / rr)}, {32, 4, 1});
      fmark("router.gemv");
      // a few rows (2..8) in one threadgroup, which also sorts their
      // pairs by expert for the gathers below
      const bool few = total > 1 && total <= 8;
      enc.set_function(few ? _fn_router_order : _fn_router);
      enc.set_buffer(0, _s.rlog);
      enc.set_buffer(1, ly.router_bias);
      enc.set_buffer(2, _s.idx);
      enc.set_buffer(3, _s.wt);
      enc.set_constant(4, E);
      enc.set_constant(5, K8);
      enc.set_constant(6, c.route_scale);
      if (few) {
        enc.set_buffer(7, _s.porder);
        enc.dispatch({128u * (unsigned)total, 1, 1},
                     {128u * (unsigned)total, 1, 1});
      } else {
        enc.dispatch({128u * (unsigned)total, 1, 1}, {128, 1, 1});
      }
    }
    mark("router");
    // VPIPE_INKLING2_ROUTE_MARGINS=<m>: a diagnostic -- every row whose
    // 8th and 9th selection scores lie within m, by visit (stderr)
    static const float kMargins = [] {
      const char* e = std::getenv("VPIPE_INKLING2_ROUTE_MARGINS");
      return e != nullptr ? (float)std::atof(e) : 0.0f;
    }();
    if (kMargins > 0.0f) {
      enc.end();
      stream.commit().wait_ok(nullptr);
      const int E = c.n_experts;
      const auto* lg = static_cast<const float*>(_s.rlog.contents());
      const auto* bs = static_cast<const float*>(ly.router_bias.contents());
      for (int r = 0; r < total; ++r) {
        std::vector<float> sel((std::size_t)E);
        for (int e = 0; e < E; ++e) {
          sel[(std::size_t)e] =
              1.0f / (1.0f + std::exp(-lg[(std::size_t)r * E + e])) + bs[e];
        }
        std::vector<int> ord((std::size_t)E);
        for (int e = 0; e < E; ++e) { ord[(std::size_t)e] = e; }
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
          return sel[(std::size_t)a] > sel[(std::size_t)b];
        });
        const int e8 = ord[(std::size_t)K8 - 1], e9 = ord[(std::size_t)K8];
        const float m = sel[(std::size_t)e8] - sel[(std::size_t)e9];
        if (m < kMargins) {
          std::fprintf(stderr, "[inkling2.margin] rows %d visit %d row %d "
                       "in %d out %d margin %.2e\n", total, vi, r, e8, e9,
                       m);
        }
      }
      enc = stream.begin_compute();
    }
    // ---- the experts ---------------------------------------------------
    const int np = total * K8;
    const int s1 = ly.gate_up.scale.empty() ? 0 : 1;
    const int s2 = ly.down.scale.empty() ? 0 : 1;
    const SharedBuffer& sc1 = s1 ? ly.gate_up.scale : ly.router_bias;
    const SharedBuffer& sc2 = s2 ? ly.down.scale : ly.router_bias;
    const long cw1 = (long)ly.gate_up.stride, cw2 = (long)ly.down.stride;
    if (total <= 8) {
      // A few rows' pairs in expert order (ink_router_order's), so the
      // pairs of an expert run together and read its weights once from
      // memory; each pair's sums the same either way: a verify row is a
      // decode row.
      const bool ord = total > 1;
      // grid {32, y, pairs}, or {32 pairs, y, 1} in expert order
      auto pairs_grid = [&](const Experts& ex, int n) {
        const int F = 4 * ex.f;
        const unsigned y = (unsigned)(((n + F - 1) / F) * 4);
        if (ord) {
          return std::array<unsigned, 3>{32u * (unsigned)np, y, 1u};
        }
        return std::array<unsigned, 3>{32u, y, (unsigned)np};
      };
      auto gather_fn = [&](const Experts& ex)
          -> const metal_compute::ComputeFunction& {
        return ord ? ex.gather_ord : ex.gather;
      };
      enc.set_function(gather_fn(ly.gate_up));
      enc.set_buffer(0, ly.gate_up.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, _s.yn);
      enc.set_buffer(3, _s.act);
      enc.set_buffer(4, _s.idx);
      enc.set_buffer(5, sc1);
      enc.set_constant(6, H);
      enc.set_constant(7, I);
      enc.set_constant(8, K8);
      enc.set_constant(9, ly.gate_up.type);
      enc.set_constant(10, cw1);
      enc.set_constant(11, s1);
      enc.set_constant(12, c.gate_cap);
      enc.set_constant(13, c.up_cap);
      enc.set_constant(14, H);
      enc.set_buffer(15, _s.porder);
      {
        const auto gr = pairs_grid(ly.gate_up, I);
        enc.dispatch({gr[0], gr[1], gr[2]}, {32, 4, 1});
      }
      mark("experts gate|up");
      enc.set_function(gather_fn(ly.down));
      enc.set_buffer(0, ly.down.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, _s.act);
      enc.set_buffer(3, _s.part);
      enc.set_buffer(4, _s.idx);
      enc.set_buffer(5, sc2);
      enc.set_constant(6, I);
      enc.set_constant(7, H);
      enc.set_constant(8, ly.down.type);
      enc.set_constant(9, cw2);
      enc.set_constant(10, s2);
      enc.set_buffer(11, _s.porder);
      {
        const auto gr = pairs_grid(ly.down, H);
        enc.dispatch({gr[0], gr[1], gr[2]}, {32, 4, 1});
      }
    } else {
      const int E = c.n_experts;
      const int maxt = (np + 31) / 32 + std::min(E, np);
      const int npad = maxt * 32;
      auto fill = [&](const SharedBuffer& b, int v, int n) {
        enc.set_function(_fn_fill);
        enc.set_buffer(0, b);
        enc.set_constant(1, v);
        enc.set_constant(2, n);
        enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
      };
      fill(_s.hist, 0, E);
      fill(_s.srow, -1, npad);
      fill(_s.sdst, -1, npad);
      fill(_s.t2e, -1, maxt);
      enc.set_function(_fn_hist);
      enc.set_buffer(0, _s.idx);
      enc.set_buffer(1, _s.hist);
      enc.set_constant(2, np);
      enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
      const int maxm = 32;
      enc.set_function(_fn_sort_setup);
      enc.set_buffer(0, _s.hist);
      enc.set_buffer(1, _s.boff);
      enc.set_buffer(2, _s.t2e);
      enc.set_buffer(3, _s.curs);
      enc.set_buffer(4, _s.ntile);
      enc.set_constant(5, E);
      enc.set_constant(6, maxm);
      enc.set_constant(7, maxt);
      enc.dispatch({1, 1, 1}, {1, 1, 1});
      enc.set_function(_fn_scatter);
      enc.set_buffer(0, _s.idx);
      enc.set_buffer(1, _s.boff);
      enc.set_buffer(2, _s.curs);
      enc.set_buffer(3, _s.srow);
      enc.set_buffer(4, _s.sdst);
      enc.set_constant(5, np);
      enc.set_constant(6, K8);
      enc.dispatch({(unsigned)np, 1, 1}, {256, 1, 1});
      const bool nax = ly.gate_up.grouped_nax.valid() &&
                       ly.down.grouped_nax.valid();
      // 64-row work items: two of an expert's tiles a threadgroup
      const bool n64 = nax && ly.gate_up.grouped_nax64.valid() &&
                       ly.down.grouped_nax64.valid();
      const int maxi = (np + 63) / 64 + std::min(E, np);
      if (n64) {
        const int per = 2;
        enc.set_function(_fn_items);
        enc.set_buffer(0, _s.hist);
        enc.set_buffer(1, _s.boff);
        enc.set_buffer(2, _s.items);
        enc.set_constant(3, E);
        enc.set_constant(4, maxm);
        enc.set_constant(5, maxi);
        enc.set_constant(6, per);
        enc.dispatch({1, 1, 1}, {1, 1, 1});
      }
      enc.set_function(n64 ? ly.gate_up.grouped_nax64
                           : nax ? ly.gate_up.grouped_nax
                                 : ly.gate_up.grouped);
      enc.set_buffer(0, ly.gate_up.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, _s.yn);
      enc.set_buffer(3, _s.gact);
      enc.set_buffer(4, _s.srow);
      enc.set_buffer(5, _s.t2e);
      enc.set_buffer(6, sc1);
      enc.set_constant(7, H);
      enc.set_constant(8, I);
      enc.set_constant(9, ly.gate_up.type);
      enc.set_constant(10, cw1);
      enc.set_constant(11, s1);
      enc.set_constant(12, c.gate_cap);
      enc.set_constant(13, c.up_cap);
      enc.set_constant(14, H);
      if (n64) {
        enc.set_buffer(15, _s.items);
        enc.dispatch({(unsigned)(I / 64 * 32), (unsigned)(maxi * 8), 1},
                     {32, 8, 1});
      } else {
        enc.dispatch({nax ? (unsigned)(I / 64 * 32) : (unsigned)I,
                      (unsigned)(maxt * 2), 2}, {32, 2, 2});
      }
      enc.set_function(n64 ? ly.down.grouped_nax64
                           : nax ? ly.down.grouped_nax : ly.down.grouped);
      enc.set_buffer(0, ly.down.w);
      enc.set_buffer(1, _tab);
      enc.set_buffer(2, _s.gact);
      enc.set_buffer(3, _s.part);
      enc.set_buffer(4, _s.sdst);
      enc.set_buffer(5, _s.t2e);
      enc.set_buffer(6, sc2);
      enc.set_constant(7, I);
      enc.set_constant(8, H);
      enc.set_constant(9, ly.down.type);
      enc.set_constant(10, cw2);
      enc.set_constant(11, s2);
      if (n64) {
        enc.set_buffer(12, _s.items);
        enc.dispatch({(unsigned)(H / 64 * 32), (unsigned)(maxi * 8), 1},
                     {32, 8, 1});
      } else {
        enc.dispatch({nax ? (unsigned)(H / 64 * 32) : (unsigned)H,
                      (unsigned)(maxt * 2), 2}, {32, 2, 2});
      }
    }
    enc.set_function(_fn_combine);
    enc.set_buffer(0, _s.part);
    enc.set_buffer(1, _s.wt);
    enc.set_buffer(2, _s.moe);
    enc.set_constant(3, H);
    enc.set_constant(4, K8);
    enc.dispatch({(unsigned)H, (unsigned)total, 1}, {256, 1, 1});
    mark("experts");
    if (_dbg != nullptr && vi == _dbg_visit) {
      tap(vi, "wt", _s.wt, TR * K8, true);
      tap(vi, "moe", _s.moe, TR * H, false);
      enc.end();
      stream.commit().wait_ok(nullptr);
      const auto* ip = static_cast<const std::int32_t*>(_s.idx.contents());
      std::vector<float> v(TR * K8);
      for (std::size_t i = 0; i < v.size(); ++i) { v[i] = (float)ip[i]; }
      _dbg->emplace_back("idx", std::move(v));
      enc = stream.begin_compute();
    }
    // ---- the MoE's post conv: the next layer's input ------------------
    for (const Segment& s : segs) {
      const SharedBuffer* cst = _ctx->conv_state(s.cid, cslot);
      if (post_conv(_s.moe, ly.ffn_post_conv, *cst, 2 * kd + H, s,
                    &_s.resid, _s.h) == 0) {
        conv_state(_s.moe, H, H, *cst, 2 * kd + H, s);
      }
    }
    mark("moe post conv");
    tap(vi, "h_out", _s.h, TR * H, true);
    // keep the encoder's command buffers bounded
    if (vi + 1 < V && (vi % 8) == 7) {
      enc.end();
      stream.commit();
      enc = stream.begin_compute();
    }
  }

  // ---- the output: the depth attention over every block, the norm --
  {
    std::vector<const SharedBuffer*> all(blk, blk + nblk);
    all.push_back(&_s.h);
    const int rows = visit_in != nullptr ? total : nlog;
    const int r0 = visit_in != nullptr ? 0 : logits_from;
    if (rows > 0) {
      enc.set_function(_fn_mix);
      int i = 0;
      for (const SharedBuffer* s : all) {
        enc.set_buffer((unsigned)i++, *s, (std::size_t)r0 * H * 4);
      }
      for (; i < 6; ++i) { enc.set_buffer((unsigned)i, _s.h); }
      enc.set_buffer(6, _output_query);
      enc.set_buffer(7, visit_in != nullptr ? _s.mixo : _s.lmix);
      enc.set_constant(8, (int)all.size());
      enc.set_constant(9, 1);
      enc.set_constant(10, H);
      enc.set_constant(11, visit_in != nullptr ? 4 * H : H);
      enc.dispatch({_rt * (unsigned)rows, 1, 1}, {_rt, 1, 1});
      if (visit_in != nullptr) {
        // the final norm's output of every row (DSpark's last feature)
        enc.end();
        stream.commit().wait_ok(nullptr);
        std::vector<float> fin((std::size_t)total * H);
        const auto* mo = static_cast<const float*>(_s.mixo.contents());
        const auto* nw = static_cast<const float*>(_output_norm.contents());
        for (int r = 0; r < total; ++r) {
          const float* x = mo + (std::size_t)r * 4 * H;
          double ss = 0.0;
          for (int h = 0; h < H; ++h) { ss += (double)x[h] * x[h]; }
          const float inv = 1.0f / std::sqrt((float)(ss / H) + c.eps);
          for (int h = 0; h < H; ++h) {
            fin[(std::size_t)r * H + h] = nw[h] * (x[h] * inv);
          }
        }
        visit_in->push_back(std::move(fin));
        enc = stream.begin_compute();
        if (nlog > 0) {
          // the logits' rows: the mix again over their rows alone
          enc.set_function(_fn_mix);
          int j = 0;
          for (const SharedBuffer* s : all) {
            enc.set_buffer((unsigned)j++, *s,
                           (std::size_t)logits_from * H * 4);
          }
          for (; j < 6; ++j) { enc.set_buffer((unsigned)j, _s.h); }
          enc.set_buffer(6, _output_query);
          enc.set_buffer(7, _s.lmix);
          enc.set_constant(8, (int)all.size());
          enc.set_constant(9, 1);
          enc.set_constant(10, H);
          enc.set_constant(11, H);
          enc.dispatch({_rt * (unsigned)nlog, 1, 1}, {_rt, 1, 1});
        }
      }
    }
    if (nlog > 0) {
      rms(_s.lmix, 0, H, _output_norm, _s.lrows, 0, nlog);
      const float one = 1.0f;
      for (int at = 0; at < nlog; ) {
        const int R = std::min(8, nlog - at);
        const int which = R <= 1 ? 0 : R <= 2 ? 1 : R <= 4 ? 2 : 3;
        enc.set_function(_output.gemv32[which]);
        enc.set_buffer(0, _output.w);
        enc.set_buffer(1, _tab);
        enc.set_buffer(2, _s.lrows, (std::size_t)at * H * 2);
        enc.set_buffer(3, _s.lg, (std::size_t)at * c.vocab * 4);
        enc.set_constant(4, _output.type);
        enc.set_constant(5, H);
        enc.set_constant(6, c.vocab);
        enc.set_constant(7, R);
        enc.set_constant(8, H);
        enc.set_constant(9, c.vocab);
        enc.set_constant(10, one);
        enc.set_constant(11, c.logit_cap);
        enc.dispatch({32, (unsigned)(((c.vocab + 7) / 8) * 4), 1},
                     {32, 4, 1});
        at += R;
      }
    }
  }
  if (dsp_on) {
    // the final norm's output of every row (f32: the drafter's last
    // feature), then every row's features into the drafter's contexts
    std::vector<const SharedBuffer*> all(blk, blk + nblk);
    all.push_back(&_s.h);
    enc.set_function(_fn_mix);
    int i = 0;
    for (const SharedBuffer* sb : all) { enc.set_buffer((unsigned)i++, *sb); }
    for (; i < 6; ++i) { enc.set_buffer((unsigned)i, _s.h); }
    enc.set_buffer(6, _output_query);
    enc.set_buffer(7, _dmix);
    enc.set_constant(8, (int)all.size());
    enc.set_constant(9, 1);
    enc.set_constant(10, H);
    enc.set_constant(11, H);
    enc.dispatch({_rt * (unsigned)total, 1, 1}, {_rt, 1, 1});
    dsp_inject_(enc, segs, p0s, total);
    mark("dspark inject");
  }
  mark("output");
  enc.end();
  std::string why;
  if (!stream.commit().wait_ok(&why)) {
    if (const SessionContextIntf* sess = _mc->session()) {
      sess->warn(fmt("MetalInkling2Model: the forward failed on the GPU "
                     "({})", why));
    }
    return false;
  }
  if (kProf && ++pt.forwards % kProfEvery == 0) {
    const long prof_forwards = pt.forwards;
    double tot = 0.0;
    for (const auto& kv : prof) { tot += kv.second; }
    std::string line = fmt("MetalInkling2Model profile ({} rows, {} "
                           "forwards, ms a forward):", total,
                           prof_forwards)();
    for (const auto& [k, v] : prof) {
      line += fmt(" {} {:.2f} ({:.0f}%),", k, v / prof_forwards,
                  100.0 * v / std::max(tot, 1e-9))();
    }
    std::fprintf(stderr, "%s\n", line.c_str());
    prof.clear();
    pt.forwards = 0;
  }
  if (logits != nullptr) {
    const auto* lg = static_cast<const float*>(_s.lg.contents());
    logits->assign(lg, lg + (std::size_t)nlog * c.vocab);
  }
  return true;
}

bool
MetalInkling2Model::prefill(ContextId cid, std::span<const std::int32_t> ids,
                            const std::vector<float>* emb,
                            std::vector<float>* logits)
{
  const int n = emb != nullptr
      ? (int)(emb->size() / (std::size_t)_cfg.hidden) : (int)ids.size();
  if (n <= 0) { return false; }
  std::vector<float> piece_emb;
  for (int at = 0; at < n; at += kPieceRows) {
    const int k = std::min(kPieceRows, n - at);
    const bool last = at + k == n;
    Segment s{cid, 0, k};
    const std::vector<float>* e = nullptr;
    if (emb != nullptr) {
      if (at == 0 && k == n) {
        e = emb;
      } else {
        piece_emb.assign(emb->begin() + (long)at * _cfg.hidden,
                         emb->begin() + (long)(at + k) * _cfg.hidden);
        e = &piece_emb;
      }
    }
    const std::span<const std::int32_t> pid =
        emb != nullptr ? std::span<const std::int32_t>()
                       : ids.subspan((std::size_t)at, (std::size_t)k);
    if (!forward(std::span<const Segment>(&s, 1), pid, e,
                 last ? k - 1 : 0, last ? logits : nullptr)) {
      return false;
    }
  }
  return true;
}

std::vector<float>
MetalInkling2Model::embed_rows(std::span<const std::int32_t> ids)
{
  const int H = _cfg.hidden;
  const int n = (int)ids.size();
  if (n <= 0) { return {}; }
  for (std::int32_t id : ids) {
    if (id < 0 || id >= _cfg.vocab) { return {}; }
  }
  SharedBuffer idb = _mc->make_shared_buffer((std::size_t)n * 4);
  SharedBuffer out = _mc->make_shared_buffer((std::size_t)n * H * 4);
  if (idb.empty() || out.empty()) { return {}; }
  std::memcpy(idb.contents(), ids.data(), (std::size_t)n * 4);
  metal_compute::CommandStream& stream = stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    enc.set_function(_fn_embed);
    enc.set_buffer(0, _embed.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, idb);
    enc.set_buffer(3, _embed_norm);
    enc.set_buffer(4, out);
    enc.set_constant(5, _embed.type);
    enc.set_constant(6, H);
    enc.set_constant(7, _cfg.eps);
    enc.dispatch({256u * (unsigned)n, 1, 1}, {256, 1, 1});
  }
  if (!stream.commit().wait_ok(nullptr)) { return {}; }
  const auto* p = static_cast<const float*>(out.contents());
  return std::vector<float>(p, p + (std::size_t)n * H);
}

std::size_t
MetalInkling2Model::kv_bytes() const
{
  return _ctx != nullptr ? _ctx->resident_bytes() : 0;
}

}  // namespace vpipe::genai
