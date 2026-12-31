#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"

#include "generative-models/shared/dit-flops.h"

#include "generative-models/inkling2/inkling2-types.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/ggml-blocks.h"
#include "generative-models/shared/gguf-dflash.h"
#include "generative-models/model-loader.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

// The drafter's view of this model: its raw token rows and its raw head
// (no input norm, no logit scale or cap: the drafter was trained on the
// release's embed_tokens and lm_head modules as they are).
class MetalMuseGlimmerModel::Hooks final : public DFlashTarget {
public:
  explicit Hooks(MetalMuseGlimmerModel* m) : _m(m) {}
  int hidden() const override { return _m->_cfg.hidden; }
  int vocab() const override { return _m->_cfg.vocab; }
  void encode_embed(ComputeEncoder& enc, const SharedBuffer& ids,
                    std::size_t ids_off, const SharedBuffer& out,
                    int n) override
  {
    _m->encode_embed_raw_(enc, ids, ids_off, out, n);
  }
  void encode_head(ComputeEncoder& enc, const SharedBuffer& x,
                   std::size_t x_off, const SharedBuffer& logits,
                   int n) override
  {
    _m->encode_head_raw_(enc, x, x_off, logits, n);
  }

private:
  MetalMuseGlimmerModel* _m;
};

bool
MetalMuseGlimmerModel::Config::from_gguf(const GgufFile& g, Config* out,
                                         std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = "Muse Glimmer GGUF: " + std::move(m); }
    return false;
  };
  const auto arch = g.get_string("general.architecture");
  if (!arch || *arch != "muse-glimmer") {
    return fail("general.architecture is not muse-glimmer");
  }
  const std::string a = "muse-glimmer.";
  auto gi = [&](const char* k, std::int64_t d) {
    const auto v = g.get_int(a + k);
    return v ? *v : d;
  };
  auto gf = [&](const char* k, double d) {
    const auto v = g.get_float(a + k);
    return v ? *v : d;
  };
  Config c;
  c.n_layers = (int)gi("block_count", 0);
  c.hidden = (int)gi("embedding_length", 0);
  c.ffn = (int)gi("feed_forward_length", 0);
  c.n_heads = (int)gi("attention.head_count", 0);
  c.n_kv_heads = (int)gi("attention.head_count_kv", 0);
  c.head_dim = (int)gi("attention.key_length", 0);
  c.window = (int)gi("attention.sliding_window", 0);
  c.theta = (float)gf("rope.freq_base", 0.0);
  c.eps = (float)gf("attention.layer_norm_rms_epsilon", 1e-5);
  c.logit_cap = (float)gf("final_logit_softcapping", 0.0);
  c.logit_scale = (float)gf("logit_scale", 1.0);
  const std::int64_t ctx = gi("context_length", 0);
  if (ctx > 0) { c.max_seq = (int)std::min<std::int64_t>(ctx, 1 << 20); }
  if (const GgufFile::Tensor* t = g.tensor("token_embd.weight");
      t != nullptr && t->dims.size() == 2) {
    c.vocab = (int)t->dims[1];
  } else {
    return fail("no token_embd.weight");
  }
  const auto pat = g.get_int_array(a + "attention.sliding_window_pattern");
  if ((int)pat.size() != c.n_layers) {
    return fail("sliding_window_pattern does not list every layer");
  }
  for (std::int64_t v : pat) { c.sliding.push_back(v != 0); }
  if (c.n_layers <= 0 || c.hidden <= 0 || c.hidden % 256 != 0 ||
      c.n_heads <= 0 || c.n_kv_heads <= 0 ||
      c.n_heads % c.n_kv_heads != 0 || c.ffn <= 0 || c.ffn % 256 != 0) {
    return fail("missing or inconsistent sizes");
  }
  if (c.head_dim != 128 || gi("attention.value_length", 128) != 128) {
    return fail("head_dim " + std::to_string(c.head_dim) +
                " (the attention kernels are head_dim 128)");
  }
  if (c.window <= 0 || c.theta <= 0.0f) {
    return fail("no sliding_window or rope.freq_base");
  }
  *out = std::move(c);
  return true;
}

std::size_t
MetalMuseGlimmerModel::run_bytes(const Config& c, std::int64_t kv_tokens,
                                 int contexts, bool i8, int i8_tier,
                                 int draft_taps)
{
  (void)contexts;   // no per-context state but the K/V
  const std::size_t R = (std::size_t)kPieceRows;
  const std::size_t H = (std::size_t)c.hidden, F = (std::size_t)c.ffn;
  const std::size_t qd = (std::size_t)c.qd(), kd = (std::size_t)c.kd();
  const std::size_t D = (std::size_t)c.head_dim;
  std::size_t per = 4 * H + 2 * 2 * H;         // x, hn, o
  per += 4 * qd * 2 + 2 * kd * 2;              // q, g, at, og, k, v
  per += 2 * qd * 2 + 2 * kd * 2;              // qh, ah, kh, vh
  per += 2 * F * 2 + 8;                        // fg, fu, ids, pos
  per += 17 * 4 + 2 * 4;                       // tree, moves
  std::size_t b = R * per;
  b += (std::size_t)std::max(draft_taps, 0) * R * H * 2;   // _s.taps
  b += (std::size_t)std::max(draft_taps, 0) * R * 2 * 4;   // their moves
  b += F * H * 2;                                       // the widening
  if (i8) {
    // the activation codes and g64 scales at the widest K (and the
    // token tier's row scales), and on fast / token the widest weight
    // in the layout, converted per call (FastTierFor: a K past the
    // token kernels' reach runs fast -- none here)
    const std::size_t K = std::max(H, F);
    b += R * K + 2 * R * (K / 64) * 2 + R * 4;
    if (i8_tier != 0) {
      b += F * H + I8GemmContext::fast_scale_bytes((int)F, (int)H, 64);
    } else {
      b += I8GemmContext::forward_bytes_bound((int)R, (int)K, (int)F,
                                              (int)H, true) -
           (R * K + 2 * R * (K / 64) * 2);
    }
  }
  b += (std::size_t)kVerifyRows * (H * 2 + (std::size_t)c.vocab * 4);
  b += (std::size_t)kFewRows * c.n_heads * 32 * (D + 2) * 4;   // parts
  const std::size_t pt = (std::size_t)std::max(c.page_tokens, 1);
  const std::size_t pages =
      (std::size_t)((std::max<std::int64_t>(kv_tokens, 1) +
                     (std::int64_t)pt - 1) / (std::int64_t)pt);
  std::size_t cap = 1;
  while (cap < pages) { cap *= 2; }
  if (c.max_pages > 0) { cap = std::min(cap, (std::size_t)c.max_pages); }
  const std::size_t layer_page = pt * 2 * kd * 2;
  b += cap * layer_page * (std::size_t)c.n_layers + (cap / 2) * layer_page;
  // page tables: a segment each (a batched round's turns, at most one a
  // row), its own and a window a row, at most every page of the pool
  // the run books (a context cannot hold more)
  b += (std::size_t)kVerifyRows * (1 + (std::size_t)kFewRows) *
       (cap + 2) * 3 * 4;
  return b;
}

bool
MetalMuseGlimmerModel::is_muse_gguf(const std::string& path)
{
  const std::string f = find_gguf_in_dir(path);
  if (f.empty()) { return false; }
  const auto g = GgufFile::open(f);
  if (!g) { return false; }
  const auto a = g->get_string("general.architecture");
  return a && *a == "muse-glimmer";
}

std::size_t
MetalMuseGlimmerModel::q4u_bytes(int N, int K)
{
  // ops/muse_glimmer.metal q4r_row_bytes: codes, scales, d -- 16-aligned
  const std::size_t row =
      ((std::size_t)K / 2 + K / 16 + K / 64 + 15) / 16 * 16;
  return row * (std::size_t)N;
}

namespace {

// A Q4_K projection the model holds as q4u: 2-D, every row whole
// super-blocks, rows a multiple of the 4-row tile -- and not the token
// table (gathered, so as stored).
bool
q4u_eligible_(const GgufFile::Tensor& t)
{
  return t.type == ggml::kQ4_K && t.dims.size() >= 2 &&
         t.dims[0] % 512 == 0 && t.dims[1] % 4 == 0 &&
         t.name != "token_embd.weight";
}

}  // namespace

std::size_t
MetalMuseGlimmerModel::held_bytes(const GgufFile& g)
{
  std::size_t b = 0;
  for (const GgufFile::Tensor& t : g.tensors()) {
    b += q4u_eligible_(t) ? q4u_bytes((int)t.dims[1], (int)t.dims[0])
                          : (std::size_t)t.nbytes;
  }
  return b;
}

std::string
MetalMuseGlimmerModel::find_drafter(const std::string& path)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (path.empty()) { return {}; }
  if (fs::is_regular_file(path, ec)) {
    if (std::string d = dflash_gguf_file(path); !d.empty()) { return d; }
  }
  const std::string dir = fs::is_directory(path, ec)
      ? path : fs::path(path).parent_path().string();
  for (const std::string& at : {dir + "/dflash", dir}) {
    if (std::string d = dflash_gguf_file(at); !d.empty()) { return d; }
  }
  return {};
}

MetalMuseGlimmerModel::~MetalMuseGlimmerModel() = default;

metal_compute::CommandStream&
MetalMuseGlimmerModel::stream_()
{
  if (!_cs.valid()) { _cs = _mc->make_command_stream(); }
  return _cs;
}

std::unique_ptr<MetalMuseGlimmerModel>
MetalMuseGlimmerModel::load(std::shared_ptr<WeightSet> ws,
                            const std::string& gguf_path,
                            metal_compute::MetalCompute* mc,
                            const Config& cfg, std::string* err)
{
  auto fail = [&](std::string m) -> std::unique_ptr<MetalMuseGlimmerModel> {
    if (err != nullptr) { *err = "MetalMuseGlimmerModel: " + std::move(m); }
    return nullptr;
  };
  if (mc == nullptr || !mc->valid() || ws == nullptr) {
    return fail("no GPU or no weights");
  }
  if (cfg.page_tokens % 16 != 0) {
    return fail("page_tokens must be a multiple of 16");
  }
  auto g = GgufFile::open(gguf_path);
  if (!g) { return fail("cannot open " + gguf_path); }
  auto m =
      std::unique_ptr<MetalMuseGlimmerModel>(new MetalMuseGlimmerModel());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);

  // ---- kernels -----------------------------------------------------
  m->_lib = mc->load_library("muse_glimmer");
  m->_lib_elt = mc->load_library("llm_elementwise");
  m->_lib_dense = mc->load_library("dense_gemm");
  m->_lib_sdpa = mc->load_library("sdpa");
  m->_lib_attn = mc->load_library("attn_steel");
  m->_fn_rms = m->_lib.function("mg_rms");
  m->_fn_post_add = m->_lib.function("mg_post_add");
  m->_fn_post_add_rms = m->_lib.function("mg_post_add_rms");
  m->_fn_heads = m->_lib.function("mg_heads");
  m->_fn_gate = m->_lib.function("mg_gate");
  m->_fn_swiglu = m->_lib.function("mg_swiglu");
  m->_fn_to_elt = m->_lib.function("mg_to_elt");
  m->_fn_kv_write = m->_lib_elt.function("kv_write_paged_f16");
  m->_fn_dec_attn = m->_lib_sdpa.function("sdpa_paged_gqa_vec_f16");
  // (its 16-head entry: GQA 32 / 2 -- the 8-head one's threadgroup
  // slices would overflow)
  m->_fn_dec_kbl = m->_lib_sdpa.function("sdpa_paged_gqa_kbl128_g16_f16");
  // a draft tree's verify (optional: without it a round drafts a chain)
  m->_fn_dec_kbl_tree =
      m->_lib_sdpa.function("sdpa_paged_gqa_kbl128_g16_tree_f16");
  m->_fn_kv_move = m->_lib.function("mg_kv_move");
  m->_fn_row_move = m->_lib.function("mg_row_move");
  m->_fn_dec_merge = m->_lib_sdpa.function("sdpa_gqa_merge_f16");
  m->_fn_attn = m->_lib_attn.function("attn_steel_paged_bd128");
  m->_fn_attn_win = m->_lib_attn.function("attn_steel_paged_win_bd128");
  m->_fn_gemm = m->_lib_dense.function("dense_gemm_t_bm64bn64_f16");
  m->_fn_gemm32 = m->_lib_dense.function("dense_gemm_t_f16");
  m->_fn_q4u_pack = m->_lib.function("mg_q4u_pack");
  m->_fn_q4u_deq = m->_lib.function("mg_q4u_dequant");
  {
    const char* tile[3] = {"mg_q4u_m1_n4_k2_u2", "mg_q4u_m2_n4_k2_u2",
                           "mg_q4u_m4_n2_k2_u2"};
    for (int i = 0; i < 3; ++i) {
      m->_fn_q4u[i] = m->_lib.function(tile[i]);
      m->_fn_q4u32[i] = m->_lib.function(std::string(tile[i]) + "_f32");
      m->_fn_q4u_sw[i] = m->_lib.function(std::string(tile[i]) + "_swiglu");
      if (!m->_fn_q4u[i].valid() || !m->_fn_q4u32[i].valid() ||
          !m->_fn_q4u_sw[i].valid()) {
        return fail("a q4u GEMV kernel did not load");
      }
    }
  }
  for (const auto* f :
       {&m->_fn_rms, &m->_fn_post_add, &m->_fn_post_add_rms, &m->_fn_heads,
        &m->_fn_gate,
        &m->_fn_swiglu, &m->_fn_to_elt, &m->_fn_kv_write, &m->_fn_dec_attn,
        &m->_fn_dec_merge, &m->_fn_attn, &m->_fn_attn_win, &m->_fn_gemm,
        &m->_fn_gemm32, &m->_fn_q4u_pack, &m->_fn_q4u_deq,
        &m->_fn_dec_kbl}) {
    if (!f->valid()) { return fail("a kernel did not load"); }
  }
  if (mc->supports_matrix_cores()
      && std::getenv("VPIPE_MUSE_NO_MMA2") == nullptr) {
    m->_lib_mma = mc->load_library("dense_gemm_mma");
    m->_fn_mma = m->_lib_mma.function("dense_gemm_mma_t_n128_f16");
    m->_fn_mma_deep = m->_lib_mma.function("dense_gemm_mma_t_n128x256_f16");
    m->_fn_mma_tn2 =
        m->_lib_mma.function("dense_gemm_mma_t_n128x256_tn2_f16");
    m->_use_mma2 = m->_fn_mma.valid() && m->_fn_mma_deep.valid();
    m->_lib_nax = mc->load_library("qmv_nax_rows");
    bool all = m->_lib_nax.valid();
    const char* sks[5] = {"1", "2", "4", "8", "16"};
    for (int a = 0; a < 5 && all; ++a) {
      for (int r = 0; r < 2; ++r) {
        for (int f = 0; f < 2; ++f) {
          // the wide form (a group a thread, dequantized into the
          // operand) unless VPIPE_MUSE_NAX_WIDE=0 (the per-group form)
          static const bool kWide = [] {
            const char* e = std::getenv("VPIPE_MUSE_NAX_WIDE");
            return e == nullptr || std::atoi(e) != 0;
          }();
          const std::string n = std::string(kWide ? "qmv_nax_q4w_s"
                                                  : "qmv_nax_q4u_s") +
                                sks[a] +
                                (r ? "_r16" : "") + (f ? "_f32" : "");
          m->_fn_nq[a][r][f] = m->_lib_nax.function(n);
          all = all && m->_fn_nq[a][r][f].valid();
        }
      }
      static const bool kQ6 = [] {
        const char* e = std::getenv("VPIPE_MUSE_NAX_Q6K");
        return e == nullptr || std::atoi(e) != 0;
      }();
      for (int r = 0; r < 2 && kQ6; ++r) {
        for (int f = 0; f < 2; ++f) {
          m->_fn_nq6[a][r][f] = m->_lib_nax.function(
              std::string("qmv_nax_q6k_s") + sks[a] + (r ? "_r16" : "") +
              (f ? "_f32" : ""));
        }
      }
    }
    if (!all) { m->_fn_nq[0][0][0] = {}; }
  }
  {
    const std::vector<std::uint64_t> t = ggml::gpu_iq_tables_native();
    m->_tab = mc->make_shared_buffer(t.size() * 8);
    if (m->_tab.empty()) { return fail("no memory for the IQ tables"); }
    std::memcpy(m->_tab.contents(), t.data(), t.size() * 8);
  }
  {
    // torch: 1 / (base ** (arange(0, D, 2) / D)), in f32
    const int D = cfg.head_dim;
    m->_invf = mc->make_shared_buffer((std::size_t)D / 2 * 4);
    if (m->_invf.empty()) { return fail("no memory"); }
    auto* f = static_cast<float*>(m->_invf.contents());
    for (int i = 0; i < D / 2; ++i) {
      f[i] = 1.0f / std::pow(cfg.theta, (float)(2 * i) / (float)D);
    }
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
  auto f32 = [&](const std::string& n, std::int64_t numel) -> SharedBuffer {
    const GgufFile::Tensor* t = info(n);
    if (t == nullptr || t->type != ggml::kF32 || t->numel() != numel) {
      if (why.empty()) { why = n + ": not an f32 tensor of the expected size"; }
      return {};
    }
    return raw(n);
  };
  // A Q4_K projection repacked once (q4u), the file's blocks read
  // uncached and dropped: a derived entry the model keeps.
  metal_compute::CommandStream pack_cs = mc->make_command_stream();
  auto q4u = [&](const std::string& n, int N, int K) -> SharedBuffer {
    SharedBuffer b = m->_ws->derived(
        "muse-glimmer/q4u/" + n, [&]() -> SharedBuffer {
          SharedBuffer src =
              m->_ws->read(n, mc, WeightSet::Residency::Copied);
          SharedBuffer out = mc->make_shared_buffer(q4u_bytes(N, K));
          if (src.empty() || out.empty()) { return {}; }
          {
            ComputeEncoder enc = pack_cs.begin_compute();
            enc.set_function(m->_fn_q4u_pack);
            enc.set_buffer(0, src);
            enc.set_buffer(1, out);
            enc.set_constant(2, K);
            enc.set_constant(3, N);
            enc.dispatch({(unsigned)(K / 256), (unsigned)N, 1}, {1, 64, 1});
          }
          if (!pack_cs.commit().wait_ok()) { return {}; }
          return out;
        });
    if (!b.empty()) { m->_weight_bytes += b.byte_size(); }
    return b;
  };
  auto lin = [&](const std::string& n, int N, int K) -> Lin {
    Lin l;
    const GgufFile::Tensor* t = info(n);
    if (t == nullptr) {
      if (why.empty()) { why = n + ": missing"; }
      return l;
    }
    if (q4u_eligible_(*t) && t->dims[0] == K && t->dims[1] == N) {
      l.type = t->type;
      l.N = N;
      l.K = K;
      l.q4u = true;
      l.w = q4u(n, N, K);
      return l;
    }
    if (t->dims.size() < 2 || t->dims[0] != K || t->dims[1] != N ||
        !inkling2::readable(t->type) || inkling2::row_bytes(t->type, K) < 0
        || t->type == ggml::kNVFP4) {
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

  m->_embed = lin("token_embd.weight", cfg.vocab, H);
  {
    metal_compute::FunctionConstants fc;
    fc.set_uint(0, m->_embed.type);
    m->_fn_embed = m->_lib.function("mg_embed", fc);
    if (!m->_fn_embed.valid() && why.empty()) {
      why = "the embedding kernel did not build";
    }
  }
  m->_output = lin("output.weight", cfg.vocab, H);
  m->_output_norm = f32("output_norm.weight", H);
  const int qd = cfg.qd(), kd = cfg.kd(), F = cfg.ffn, D = cfg.head_dim;
  m->_layers.resize((std::size_t)cfg.n_layers);
  for (int L = 0; L < cfg.n_layers && why.empty(); ++L) {
    const std::string p = "blk." + std::to_string(L) + ".";
    Layer& ly = m->_layers[(std::size_t)L];
    ly.sliding = cfg.sliding[(std::size_t)L];
    ly.wq = lin(p + "attn_q.weight", qd, H);
    ly.wk = lin(p + "attn_k.weight", kd, H);
    ly.wv = lin(p + "attn_v.weight", kd, H);
    ly.wg = lin(p + "attn_gate.weight", qd, H);
    ly.wo = lin(p + "attn_output.weight", H, qd);
    ly.ffn_gate = lin(p + "ffn_gate.weight", F, H);
    ly.ffn_up = lin(p + "ffn_up.weight", F, H);
    ly.ffn_down = lin(p + "ffn_down.weight", H, F);
    ly.attn_norm = f32(p + "attn_norm.weight", H);
    ly.post_attn_norm = f32(p + "post_attention_norm.weight", H);
    ly.ffn_norm = f32(p + "ffn_norm.weight", H);
    ly.post_ffn_norm = f32(p + "post_ffw_norm.weight", H);
    ly.q_norm = f32(p + "attn_q_norm.weight", D);
    ly.k_norm = f32(p + "attn_k_norm.weight", D);
  }
  if (!why.empty()) { return fail(why); }
  for (const Layer& ly : m->_layers) {
    for (const Lin* l : {&ly.wq, &ly.wk, &ly.wv, &ly.wg, &ly.wo,
                         &ly.ffn_gate, &ly.ffn_up, &ly.ffn_down}) {
      if (!l->valid()) {
        return fail("a layer's tensor did not load (out of memory?)");
      }
    }
  }
  if (!m->_embed.valid() || !m->_output.valid() || m->_output_norm.empty()) {
    return fail("a top-level tensor did not load");
  }

  // ---- the context manager: every layer paged
  ContextManager::Spec cs;
  cs.metal = mc;
  cs.n_layers = cfg.n_layers;
  cs.n_kv_heads = cfg.n_kv_heads;
  cs.head_dim = cfg.head_dim;
  cs.max_seq = cfg.max_seq;
  cs.page_tokens = cfg.page_tokens;
  cs.max_pages = (std::uint32_t)std::max(cfg.max_pages, 0);
  m->_ctx = std::make_unique<ContextManager>(cs, mc->session());
  // the int8 prefill: off until asked (VPIPE_I8_GEMM, read by the
  // context, wins either way)
  m->set_i8_gemm(false);
  return m;
}

MetalMuseGlimmerModel::Lin
MetalMuseGlimmerModel::specialize_(std::uint32_t type, int N, int K,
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
    l.gemv[i] = _lib.function(std::string("mg_gemv") + rr[i], fc);
    l.gemv32[i] = _lib.function(std::string("mg_gemv") + rr[i] + "_f32", fc);
    ok = ok && l.gemv[i].valid() && l.gemv32[i].valid();
  }
  l.deq = _lib.function("mg_dequant", fc);
  if (!ok || !l.deq.valid()) { l.gemv[0] = {}; }   // the caller's refusal
  return l;
}

bool
MetalMuseGlimmerModel::ensure_scratch_(int rows, int logit_rows, int segs,
                                       int tbl_pages)
{
  const Config& c = _cfg;
  const std::size_t H = (std::size_t)c.hidden, F = (std::size_t)c.ffn;
  const std::size_t qd = (std::size_t)c.qd(), kd = (std::size_t)c.kd();
  const std::size_t D = (std::size_t)c.head_dim;
  auto buf = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  rows = std::max(rows, kFewRows);
  if (rows > _s.rows) {
    const std::size_t R = (std::size_t)rows;
    _s.x = buf(R * H * 4);
    _s.hn = buf(R * H * 2);
    _s.o = buf(R * H * 2);
    for (auto* b : {&_s.q, &_s.g, &_s.at, &_s.og, &_s.qh, &_s.ah}) {
      *b = buf(R * qd * 2);
    }
    for (auto* b : {&_s.k, &_s.v, &_s.kh, &_s.vh}) { *b = buf(R * kd * 2); }
    _s.fg = buf(R * F * 2);
    _s.fu = buf(R * F * 2);
    _s.ids = buf(R * 4);
    _s.pos = buf(R * 4);
    _s.tree = buf(R * 17 * 4);
    _s.moves = buf(R * 2 * 4);
    _s.taps = {};
    _s.rows = rows;
  }
  if (_dfl != nullptr && _s.taps.empty()) {
    _s.taps = buf(_tap_layers.size() * (std::size_t)_s.rows * H * 2);
  }
  logit_rows = std::max(logit_rows, 1);
  if (logit_rows > _s.logit_rows) {
    const std::size_t L = (std::size_t)std::min(logit_rows, kVerifyRows);
    _s.lrows = buf((std::size_t)logit_rows * H * 2);
    _s.lg = buf(L * (std::size_t)c.vocab * 4);
    _s.logit_rows = logit_rows;
  }
  if (_s.oacc.empty()) {
    // (a verify's rows in one dispatch: kFewRows rows' partials)
    const std::size_t parts = (std::size_t)kFewRows * c.n_heads * 32;
    _s.oacc = buf(parts * D * 4);
    _s.m = buf(parts * 4);
    _s.l = buf(parts * 4);
  }
  // the widening of a quantized projection: only a prefill piece's GEMMs
  // read it (a decode row's GEMVs read the blocks), so not before one
  if (rows > kVerifyRows && _s.deq.empty()) {
    _s.deq = buf(std::max(F * H, std::max(qd, kd) * H) * 2);
  }
  const std::size_t pgt = (std::size_t)std::max(segs, 1) *
                          (1 + (std::size_t)kFewRows) *
                          (std::size_t)std::max(tbl_pages, 1) * 3 * 4;
  if (_s.pgt.byte_size() < pgt) { _s.pgt = buf(pgt); }
  _s.segs = std::max(segs, _s.segs);
  return !_s.x.empty() && !_s.fg.empty() && !_s.fu.empty() &&
         (rows <= kVerifyRows || !_s.deq.empty()) && !_s.lg.empty() &&
         !_s.pgt.empty() &&
         (_dfl == nullptr || !_s.taps.empty());
}

void
MetalMuseGlimmerModel::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                             std::size_t xoff, const SharedBuffer& w,
                             const SharedBuffer& y, std::size_t yoff, int M,
                             int N, int K)
{
  if (_use_mma2 && M >= 64) {
    // The 128 x 128 tile at every depth: on an M5 Ultra a 2048-row
    // piece's projections ran 1.20x the 128 x 256 tile's rate (gate|up
    // and down alike); VPIPE_MUSE_MMA_DEEP_K=<K> takes 128 x 256 from K,
    // VPIPE_MUSE_MMA_TN2=1 the 128 x 512 software tile (the A/Bs).
    static const int kDeepK = [] {
      const char* e = std::getenv("VPIPE_MUSE_MMA_DEEP_K");
      return e != nullptr ? std::atoi(e) : 1 << 30;
    }();
    static const bool kTn2 = std::getenv("VPIPE_MUSE_MMA_TN2") != nullptr;
    const bool tn2 = kTn2 && _fn_mma_tn2.valid() && K < 12288;
    const bool deep = !tn2 && K >= kDeepK;
    const int BN = tn2 ? 512 : deep ? 256 : 128;
    enc.set_function(tn2 ? _fn_mma_tn2 : deep ? _fn_mma_deep : _fn_mma);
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

void
MetalMuseGlimmerModel::gemv_(ComputeEncoder& enc, const Lin& w,
                             const SharedBuffer& x, std::size_t xoff,
                             const SharedBuffer& y, std::size_t yoff, int M,
                             bool f32, float scale, float cap)
{
  if (w.q4u) {
    q4u_gemv_(enc, w, x, xoff, y, yoff, M, f32, scale, cap);
    return;
  }
  if (nax_q6k_gemv_(enc, w, x, xoff, y, yoff, M, f32, scale, cap)) {
    return;
  }
  const std::size_t ey = f32 ? 4 : 2;
  for (int r0 = 0; r0 < M; r0 += kGemvRows) {
    const int m = std::min(kGemvRows, M - r0);
    const int which = m <= 1 ? 0 : m <= 2 ? 1 : m <= 4 ? 2 : 3;
    enc.set_function(f32 ? w.gemv32[which] : w.gemv[which]);
    enc.set_buffer(0, w.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, x, xoff + (std::size_t)r0 * w.K * 2);
    enc.set_buffer(3, y, yoff + (std::size_t)r0 * w.N * ey);
    enc.set_constant(4, w.type);
    enc.set_constant(5, w.K);
    enc.set_constant(6, w.N);
    enc.set_constant(7, m);
    enc.set_constant(8, w.K);
    enc.set_constant(9, w.N);
    enc.set_constant(10, scale);
    enc.set_constant(11, cap);
    enc.dispatch({32, (unsigned)(((w.N + 15) / 16) * 4), 1}, {32, 4, 1});
  }
}

namespace {

// The q4u tile for M rows: 1, 2 or 4 rows (NR weight rows: 4, 4, 2).
inline int
q4u_tile_(int M)
{
  return M <= 1 ? 0 : M <= 2 ? 1 : 2;
}
constexpr int kQ4uRows[3] = {1, 2, 4};
constexpr int kQ4uNR[3] = {4, 4, 2};
constexpr int kQ4uKP = 2;

}  // namespace

// The q4u projections' few rows (a decode step, a batched step, a
// verify) on the matrix units wherever the GPU has them: flat in rows from
// 1 to 16 where the ALU tiles grow a row's FMAs. One row is ~6% slower
// (M5 Ultra, 512 tokens: 39.3 against 41.8 tok/s), 3-4 batched rows
// faster (104.5 / 131.0 against 94.4 / 115.0). ONE route whether a
// drafter is attached or not, and whatever the rows: a verify's rows must
// be the decode's, and a reply must not follow the drafter or the batch
// (at a near tie the two kernels' sums split). VPIPE_MUSE_NAX_ROWS=0 runs
// the ALU tiles (an A/B; a drafter then verifies on them too).
bool
MetalMuseGlimmerModel::nax_rows_() const
{
  if (!_fn_nq[0][0][0].valid()) { return false; }
  static const bool kOn = [] {
    const char* e = std::getenv("VPIPE_MUSE_NAX_ROWS");
    return e == nullptr || std::atoi(e) != 0;
  }();
  return kOn;
}

bool
MetalMuseGlimmerModel::nax_q6k_gemv_(ComputeEncoder& enc, const Lin& w,
                                     const SharedBuffer& x, std::size_t xoff,
                                     const SharedBuffer& y, std::size_t yoff,
                                     int M, bool f32, float scale, float cap)
{
  if (w.type == ggml::kQ6_K) { ++_q6k_seen; }
  if (w.type != ggml::kQ6_K || !nax_rows_() || w.K % 256 != 0 ||
      w.N % 4 != 0) {
    return false;
  }
  static const int kSk = [] {
    const char* e = std::getenv("VPIPE_MUSE_NAX_SK");
    const int v = e != nullptr ? std::atoi(e) : 0;
    return v == 1 ? 0 : v == 2 ? 1 : v == 4 ? 2 : v == 8 ? 3
         : v == 16 ? 4 : -1;
  }();
  const int sk = kSk >= 0 ? kSk : 4;
  if (!_fn_nq6[sk][0][f32 ? 1 : 0].valid() ||
      !_fn_nq6[sk][1][f32 ? 1 : 0].valid()) {
    return false;
  }
  const std::size_t ey = f32 ? 4 : 2;
  for (int r0 = 0; r0 < M; r0 += kFewRows) {
    const int m = std::min(kFewRows, M - r0);
    enc.set_function(_fn_nq6[sk][m > 8 ? 1 : 0][f32 ? 1 : 0]);
    enc.set_buffer(0, w.w);
    enc.set_buffer(3, x, xoff + (std::size_t)r0 * w.K * 2);
    enc.set_buffer(4, y, yoff + (std::size_t)r0 * w.N * ey);
    enc.set_constant(5, w.K);
    enc.set_constant(6, w.N);
    enc.set_constant(7, m);
    enc.set_constant(8, scale);
    enc.set_constant(9, cap);
    const unsigned t = 32u << sk;
    enc.dispatch({t, (unsigned)((w.N + 31) / 32), 1}, {t, 1, 1});
    ++_q6k_nax;
  }
  return true;
}

void
MetalMuseGlimmerModel::nax_gemv_(ComputeEncoder& enc, const Lin& w,
                                 const SharedBuffer& x, std::size_t xoff,
                                 const SharedBuffer& y, std::size_t yoff,
                                 int M, bool f32, float scale, float cap)
{
  // K split over SK simdgroups (VPIPE_MUSE_NAX_SK pins it)
  static const int kSk = [] {
    const char* e = std::getenv("VPIPE_MUSE_NAX_SK");
    const int v = e != nullptr ? std::atoi(e) : 0;
    return v == 1 ? 0 : v == 2 ? 1 : v == 4 ? 2 : v == 8 ? 3
         : v == 16 ? 4 : -1;
  }();
  const int sk = kSk >= 0 ? kSk : 4;
  if (M > kFewRows) {
    // a batched round's rows kFewRows at a time (a row's sums its own)
    const std::size_t ey = f32 ? 4 : 2;
    for (int r0 = 0; r0 < M; r0 += kFewRows) {
      nax_gemv_(enc, w, x, xoff + (std::size_t)r0 * w.K * 2, y,
                yoff + (std::size_t)r0 * w.N * ey,
                std::min(kFewRows, M - r0), f32, scale, cap);
    }
    return;
  }
  enc.set_function(_fn_nq[sk][M > 8 ? 1 : 0][f32 ? 1 : 0]);
  enc.set_buffer(0, w.w);
  enc.set_buffer(1, w.w);
  enc.set_buffer(2, w.w);
  enc.set_buffer(3, x, xoff);
  enc.set_buffer(4, y, yoff);
  enc.set_constant(5, w.K);
  enc.set_constant(6, w.N);
  enc.set_constant(7, M);
  enc.set_constant(8, scale);
  enc.set_constant(9, cap);
  const unsigned t = 32u << sk;
  enc.dispatch({t, (unsigned)((w.N + 31) / 32), 1}, {t, 1, 1});
}

void
MetalMuseGlimmerModel::q4u_gemv_(ComputeEncoder& enc, const Lin& w,
                                 const SharedBuffer& x, std::size_t xoff,
                                 const SharedBuffer& y, std::size_t yoff,
                                 int M, bool f32, float scale, float cap)
{
  if (nax_rows_()) {
    nax_gemv_(enc, w, x, xoff, y, yoff, M, f32, scale, cap);
    return;
  }
  const int t = q4u_tile_(M);
  enc.set_function(f32 ? _fn_q4u32[t] : _fn_q4u[t]);
  enc.set_buffer(0, w.w);
  enc.set_buffer(1, w.w);
  enc.set_buffer(2, x, xoff);
  enc.set_buffer(3, y, yoff);
  enc.set_constant(4, w.K);
  enc.set_constant(5, w.N);
  enc.set_constant(6, M);
  enc.set_constant(7, w.K);
  enc.set_constant(8, w.N);
  enc.set_constant(9, scale);
  enc.set_constant(10, cap);
  enc.dispatch({32u * kQ4uKP, (unsigned)(w.N / kQ4uNR[t]),
                (unsigned)((M + kQ4uRows[t] - 1) / kQ4uRows[t])},
               {32u * kQ4uKP, 1, 1});
}

void
MetalMuseGlimmerModel::q4u_swiglu_(ComputeEncoder& enc, const Lin& gate,
                                   const Lin& up, const SharedBuffer& x,
                                   const SharedBuffer& y, int M)
{
  const int t = q4u_tile_(M);
  const float one = 1.0f, zero = 0.0f;
  enc.set_function(_fn_q4u_sw[t]);
  enc.set_buffer(0, gate.w);
  enc.set_buffer(1, up.w);
  enc.set_buffer(2, x);
  enc.set_buffer(3, y);
  enc.set_constant(4, gate.K);
  enc.set_constant(5, gate.N);
  enc.set_constant(6, M);
  enc.set_constant(7, gate.K);
  enc.set_constant(8, gate.N);
  enc.set_constant(9, one);
  enc.set_constant(10, zero);
  enc.dispatch({32u * kQ4uKP, (unsigned)(gate.N / (kQ4uNR[t] / 2)),
                (unsigned)((M + kQ4uRows[t] - 1) / kQ4uRows[t])},
               {32u * kQ4uKP, 1, 1});
}

void
MetalMuseGlimmerModel::set_i8_gemm(bool on)
{
  if (_i8_want == (on ? 1 : 0)) { return; }
  _i8_want = on ? 1 : 0;
  auto i8 = std::make_unique<I8GemmContext>(_mc, on, false);
  _i8 = i8->enabled() ? std::move(i8) : nullptr;
  set_i8_tier(_i8_tier);
}

void
MetalMuseGlimmerModel::set_i8_tier(int tier)
{
  _i8_tier = tier >= 0 && tier <= 3 ? tier : 2;
  if (!_i8) { return; }
  using T = I8GemmContext::Tier;
  _i8->set_tier(_i8_tier == 0 ? T::kAccurate
                : _i8_tier == 1 ? T::kFast : T::kToken);
  _i8->set_token_rotation(_i8_tier == 2);
  _i8->set_token_k32(true);   // the 19968-deep down projection
}

bool
MetalMuseGlimmerModel::i8_gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                                std::size_t xoff, const SharedBuffer& wd,
                                const SharedBuffer& y, std::size_t yoff,
                                int M, int N, int K)
{
  if (!_i8 || xoff % 2 != 0 || yoff % 2 != 0) { return false; }
  if (_i8->tier() == I8GemmContext::Tier::kAccurate) {
    if (!_i8->gemm(enc, x, xoff / 2, wd, y, yoff / 2, M, N, K)) {
      return false;
    }
    ++_i8_gemms;
    return true;
  }
  const int gc = _i8->fast_group(K);
  if (gc <= 0 || !_i8->fast_accepts(M, N, K)) { return false; }
  const std::size_t cb = (std::size_t)N * (std::size_t)K;
  const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
  if (_i8f_codes.empty() || _i8f_codes.byte_size() < cb) {
    _i8f_codes = _mc->make_shared_buffer(cb);
  }
  if (_i8f_scales.empty() || _i8f_scales.byte_size() < sb) {
    _i8f_scales = _mc->make_shared_buffer(sb);
  }
  if (_i8f_codes.empty() || _i8f_scales.empty() ||
      !_i8->encode_quant_fast(enc, wd, _i8f_codes, _i8f_scales, gc, N, K)) {
    return false;
  }
  const SharedBuffer none;
  if (!_i8->gemm_fast(enc, x, xoff / 2, _i8f_codes, _i8f_scales, gc, none,
                      y, yoff / 2, M, N, K)) {
    return false;
  }
  ++_i8_gemms;
  return true;
}

void
MetalMuseGlimmerModel::lin_(ComputeEncoder& enc, const Lin& w,
                            const SharedBuffer& x, std::size_t xoff,
                            const SharedBuffer& y, std::size_t yoff, int M)
{
  if (M <= kFewRows || (_few && M <= kVerifyRows)) {
    gemv_(enc, w, x, xoff, y, yoff, M, false, 1.0f, 0.0f);
    return;
  }
  const SharedBuffer* wd = &w.w;
  if (w.q4u) {
    enc.set_function(_fn_q4u_deq);
    enc.set_buffer(0, w.w);
    enc.set_buffer(1, _s.deq);
    enc.set_constant(2, w.K);
    enc.set_constant(3, w.N);
    enc.dispatch({(unsigned)(w.K / 8), (unsigned)w.N, 1}, {64, 4, 1});
    wd = &_s.deq;
  } else if (w.type != ggml::kF16) {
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
  if (i8_gemm_(enc, x, xoff, *wd, y, yoff, M, w.N, w.K)) { return; }
  gemm_(enc, x, xoff, *wd, y, yoff, M, w.N, w.K);
}

void
MetalMuseGlimmerModel::encode_embed_raw_(ComputeEncoder& enc,
                                         const SharedBuffer& ids,
                                         std::size_t ids_off,
                                         const SharedBuffer& out, int n)
{
  const int zero = 0;
  const float eps = _cfg.eps;
  enc.set_function(_fn_embed);
  enc.set_buffer(0, _embed.w);
  enc.set_buffer(1, _tab);
  enc.set_buffer(2, ids, ids_off);
  enc.set_buffer(3, out);    // unused (no norm)
  enc.set_buffer(4, out);
  enc.set_constant(5, _embed.type);
  enc.set_constant(6, _cfg.hidden);
  enc.set_constant(7, zero);
  enc.set_constant(8, eps);
  enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
}

void
MetalMuseGlimmerModel::encode_head_raw_(ComputeEncoder& enc,
                                        const SharedBuffer& x,
                                        std::size_t x_off,
                                        const SharedBuffer& logits, int n)
{
  gemv_(enc, _output, x, x_off, logits, 0, n, false, 1.0f, 0.0f);
}

bool
MetalMuseGlimmerModel::forward(std::span<const Segment> segs,
                               std::span<const std::int32_t> ids,
                               const std::vector<float>* emb, int logits_from,
                               std::vector<float>* logits,
                               std::vector<std::vector<float>>* capture)
{
  return forward_(segs, ids, emb, logits_from, logits, capture, true);
}

bool
MetalMuseGlimmerModel::forward_(std::span<const Segment> segs,
                                std::span<const std::int32_t> ids,
                                const std::vector<float>* emb,
                                int logits_from, std::vector<float>* logits,
                                std::vector<std::vector<float>>* capture,
                                bool ingest)
{
  const Config& c = _cfg;
  const int H = c.hidden, D = c.head_dim, Hq = c.n_heads, Hkv = c.n_kv_heads;
  const int qd = c.qd(), kd = c.kd(), F = c.ffn;
  const int G = Hq / Hkv;
  if (segs.empty()) { return false; }
  using Clock = std::chrono::steady_clock;
  static const bool kProfile = std::getenv("VPIPE_MUSE_PROFILE") != nullptr;
  const auto t_in = Clock::now();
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
  // a page table's entries: the most pages a segment's context holds
  // once this forward's rows are appended (a fresh page each, a cut one)
  int maxp = 1;
  {
    const int pt = std::max(_cfg.page_tokens, 1);
    for (const Segment& s : segs) {
      maxp = std::max(maxp, _ctx->page_count_of(s.cid) +
                                (s.n + pt - 1) / pt + 1);
    }
  }
  if (!ensure_scratch_(total, nlog, (int)segs.size(), maxp)) {
    return false;
  }
  // A forward of few rows runs each one as a decode step does.
  bool few = total <= kVerifyRows;
  for (const Segment& s : segs) { few = few && s.n <= kFewRows; }
  _few = few;

  // ---- append every segment's rows; its page tables ---------------
  struct Chunk { std::size_t page_off; int slot; int src_off; int cnt; };
  struct Plan {
    int p0 = 0, n_pages = 0;
    std::size_t pgt_off = 0;           // bytes into _s.pgt
    int n_win[kFewRows] = {}, win_q[kFewRows] = {};
    std::vector<Chunk> chunks;
  };
  std::vector<Plan> plans(segs.size());
  const std::size_t tbl = (std::size_t)maxp * 3 * 4;
  auto* pg = static_cast<std::uint8_t*>(_s.pgt.contents());
  for (std::size_t i = 0; i < segs.size(); ++i) {
    const Segment& s = segs[i];
    Plan& pl = plans[i];
    pl.p0 = -1;
    for (int done = 0; done < s.n; ) {
      const int cnt =
          std::min(s.n - done, _ctx->next_append_capacity(s.cid));
      ContextManager::AppendSlot a = _ctx->append(s.cid, cnt);
      if (!a.valid()) {
        // give back what this forward appended
        for (std::size_t j = 0; j <= i; ++j) {
          const int got = j < i ? segs[j].n : done;
          if (got > 0) { _ctx->kv_rollback(segs[j].cid, got); }
        }
        return false;
      }
      if (pl.p0 < 0) { pl.p0 = a.position; }
      pl.chunks.push_back({(std::size_t)a.page_id.v *
                               _ctx->page_stride_bytes(),
                           a.slot_offset, done, cnt});
      done += cnt;
    }
  }
  auto* posp = static_cast<std::int32_t*>(_s.pos.contents());
  // a draft tree's rows: each at its depth, its ancestors' slots listed
  // (element offsets into a pool, as the tree kernel reads them)
  // (a chain's rows: depth = the row within its segment)
  const bool treed = !_tree_par.empty();
  std::vector<int> dep((std::size_t)total, 0);
  for (const Segment& s : segs) {
    for (int r = 0; r < s.n; ++r) { dep[(std::size_t)(s.row0 + r)] = r; }
  }
  if (treed) {
    auto* tr = static_cast<std::int32_t*>(_s.tree.contents());
    for (std::size_t i = 0; i < segs.size(); ++i) {
      const Segment& s = segs[i];
      const Plan& pl = plans[i];
      auto slot_of = [&](int x) -> std::int32_t {
        for (const Chunk& ch : pl.chunks) {
          if (x >= ch.src_off && x < ch.src_off + ch.cnt) {
            return (std::int32_t)(ch.page_off / 2 +
                                  (std::size_t)(ch.slot + x - ch.src_off) *
                                      (std::size_t)D);
          }
        }
        return 0;
      };
      for (int r = 0; r < s.n; ++r) {
        const int par = _tree_par[(std::size_t)(s.row0 + r)];
        dep[(std::size_t)(s.row0 + r)] =
            par < 0 ? 0 : dep[(std::size_t)(s.row0 + par)] + 1;
        std::int32_t* e = tr + (std::size_t)(s.row0 + r) * 17;
        const int d = dep[(std::size_t)(s.row0 + r)];
        e[0] = d;
        for (int x = r, j = d; j >= 0; --j) {
          e[1 + j] = slot_of(x);
          x = x > 0 ? _tree_par[(std::size_t)(s.row0 + x)] : 0;
        }
      }
    }
  }
  for (std::size_t i = 0; i < segs.size(); ++i) {
    Plan& pl = plans[i];
    const Segment& s = segs[i];
    for (int r = 0; r < s.n; ++r) {
      posp[s.row0 + r] = pl.p0 + dep[(std::size_t)(s.row0 + r)];
    }
    pl.pgt_off = i * (1 + (std::size_t)kFewRows) * tbl;
    auto* t = reinterpret_cast<std::int32_t*>(pg + pl.pgt_off);
    pl.n_pages = _ctx->fill_page_table(s.cid, t);
    if (s.n > kFewRows) { continue; }
    // A decode row's window: keys [wlo, q], the table and the row's
    // position shifted by wlo (the decode kernel reads a key's position
    // only as gstart + slot, so its [0, q'] is the window).
    for (int r = 0; r < s.n; ++r) {
      const int q = pl.p0 + dep[(std::size_t)(s.row0 + r)];
      const int wlo = std::max(0, q - c.window + 1);
      pl.win_q[r] = q - wlo;
      auto* w = reinterpret_cast<std::int32_t*>(pg + pl.pgt_off +
                                                (1 + (std::size_t)r) * tbl);
      int nw = 0;
      for (int p = 0; p < pl.n_pages; ++p) {
        if (t[p * 3 + 2] + t[p * 3 + 1] <= wlo) { continue; }
        w[nw * 3 + 0] = t[p * 3 + 0];
        w[nw * 3 + 1] = t[p * 3 + 1];
        w[nw * 3 + 2] = t[p * 3 + 2] - wlo;
        ++nw;
      }
      pl.n_win[r] = nw;
    }
  }
  if (from_emb) {
    std::memcpy(_s.x.contents(), emb->data(), (std::size_t)total * H * 4);
  } else {
    std::memcpy(_s.ids.contents(), ids.data(), (std::size_t)total * 4);
  }
  // The FLOP meter: the forward's GEMMs / GEMVs at its rows (2 rows N K a
  // linear, whatever route runs it) and its attention at the pairs each
  // row reads (a sliding layer's window, a global layer's prefix);
  // counted here, credited as its buffers retire (VPIPE_MUSE_NO_FLOPS=1:
  // neither, the A/B of the meter's own cost).
  static const bool kNoFlops = std::getenv("VPIPE_MUSE_NO_FLOPS") != nullptr &&
                               std::atoi(std::getenv("VPIPE_MUSE_NO_FLOPS"));
  _tally.begin();
  std::uint64_t head_flops = 0;
  if (!kNoFlops) {
    long long lin = 0, pairs_s = 0, pairs_g = 0;
    for (std::size_t i = 0; i < segs.size(); ++i) {
      for (int r = 0; r < segs[i].n; ++r) {
        const long long q =
            plans[i].p0 + dep[(std::size_t)(segs[i].row0 + r)];
        pairs_g += q + 1;
        pairs_s += std::min<long long>(q + 1, c.window);
      }
    }
    std::uint64_t f = 0;
    for (const Layer& ly : _layers) {
      for (const Lin* w : {&ly.wq, &ly.wk, &ly.wv, &ly.wg, &ly.wo,
                           &ly.ffn_gate, &ly.ffn_up, &ly.ffn_down}) {
        lin += (long long)w->N * w->K;
      }
      f += attention_flops(c.n_heads, ly.sliding ? pairs_s : pairs_g,
                           c.head_dim);
    }
    f += gemm_flops(total, 1, lin);
    _tally.add(f);
    head_flops = gemm_flops(nlog, _output.N, _output.K);
  }

  // The drafter: every segment feeds its own conversation's cache (the
  // drafter keeps one a conversation aside), at the segment's positions.
  // A segment starting at 0 starts its conversation over; one starting
  // later than what the drafter saw leaves holes, which cost acceptance
  // only (a branch of a context the drafter never followed).
  std::vector<int> feeds;
  if (_dfl != nullptr && ingest) {
    for (std::size_t i = 0; i < segs.size(); ++i) {
      if (plans[i].p0 == 0) {
        // owed to a conversation now starting over: dropped
        std::erase_if(_ing, [&](const Owed& o) {
          return o.cid.v == segs[i].cid.v;
        });
      }
      feeds.push_back((int)i);
    }
  }

  if (!few && _i8) { _i8->tune_pending(_mc); }
  const auto t_enc = Clock::now();
  metal_compute::CommandStream& stream = stream_();
  ComputeEncoder enc = stream.begin_compute();
  flush_ingest_(enc);   // (before this forward's taps overwrite them)
  // VPIPE_MUSE_PROFILE=2: a commit and wait at each section's end, the
  // time summed by section (shares, not a speed: the commits cost)
  static const bool kSect = [] {
    const char* e = std::getenv("VPIPE_MUSE_PROFILE");
    return e != nullptr && std::atoi(e) >= 2;
  }();
  enum Sect { kSqkv, kSheads, kSattn, kSo, kSnorm, kSgu, kSdown, kShead,
              kSn };
  double sect[kSn] = {};
  // VPIPE_MUSE_SKIP=<letters> (a timing study; the answers are wrong):
  // q q|k|v|gate, h heads + K/V, a attention, o out, n norms, g gate|up,
  // d down
  static const std::string kSkip = [] {
    const char* e = std::getenv("VPIPE_MUSE_SKIP");
    return std::string(e != nullptr ? e : "");
  }();
  auto skip = [&](char k) { return kSkip.find(k) != std::string::npos; };
  auto t_mark = Clock::now();
  auto mark = [&](int which) {
    if (!kSect) { return; }
    enc.end();
    stream.commit().wait();
    const auto now = Clock::now();
    sect[which] +=
        std::chrono::duration<double, std::milli>(now - t_mark).count();
    t_mark = now;
    enc = stream.begin_compute();
  };
  const unsigned rt = _rt;
  auto rms = [&](const SharedBuffer& xin, std::size_t xoff,
                 const SharedBuffer& wt, const SharedBuffer& y,
                 std::size_t yoff, int R, float eps) {
    const int one = 1;
    enc.set_function(_fn_rms);
    enc.set_buffer(0, xin, xoff);
    enc.set_buffer(1, wt);
    enc.set_buffer(2, y, yoff);
    enc.set_constant(3, H);
    enc.set_constant(4, eps);
    enc.set_constant(5, one);
    enc.dispatch({rt, (unsigned)R, 1}, {rt, 1, 1});
  };
  auto post_add = [&](const SharedBuffer& wt) {
    enc.set_function(_fn_post_add);
    enc.set_buffer(0, _s.x);
    enc.set_buffer(1, _s.o);
    enc.set_buffer(2, wt);
    enc.set_constant(3, H);
    enc.set_constant(4, c.post_eps);
    enc.dispatch({rt, (unsigned)total, 1}, {rt, 1, 1});
  };
  // post_add, then the next projection's input norm, in one dispatch
  static const bool kNoFuse = std::getenv("VPIPE_MUSE_NO_FUSE") != nullptr;
  auto post_add_rms = [&](const SharedBuffer& wt, const SharedBuffer& w2) {
    if (kNoFuse) {
      post_add(wt);
      rms(_s.x, 0, w2, _s.hn, 0, total, c.eps);
      return;
    }
    enc.set_function(_fn_post_add_rms);
    enc.set_buffer(0, _s.x);
    enc.set_buffer(1, _s.o);
    enc.set_buffer(2, wt);
    enc.set_buffer(3, w2);
    enc.set_buffer(4, _s.hn);
    enc.set_constant(5, H);
    enc.set_constant(6, c.post_eps);
    enc.set_constant(7, c.eps);
    enc.dispatch({rt, (unsigned)total, 1}, {rt, 1, 1});
  };
  // rows [row0, row0 + n) of src (row stride ld) into heads
  auto heads = [&](const SharedBuffer& src, const SharedBuffer& dst,
                   std::size_t dst_off, const SharedBuffer* w, int ld,
                   int row0, int n, int nh, bool rope, bool hm) {
    const int norm = w != nullptr ? 1 : 0, ro = rope ? 1 : 0;
    const int h_m = hm ? 1 : 0, col = 0;
    enc.set_function(_fn_heads);
    enc.set_buffer(0, src);
    enc.set_buffer(1, dst, dst_off);
    enc.set_buffer(2, w != nullptr ? *w : _invf);
    enc.set_buffer(3, _s.pos);
    enc.set_buffer(4, _invf);
    enc.set_constant(5, ld);
    enc.set_constant(6, col);
    enc.set_constant(7, row0);
    enc.set_constant(8, n);
    enc.set_constant(9, nh);
    enc.set_constant(10, norm);
    enc.set_constant(11, ro);
    enc.set_constant(12, h_m);
    enc.set_constant(13, c.eps);
    enc.dispatch({32, (unsigned)n, (unsigned)nh}, {32, 1, 1});
  };
  auto kv_write = [&](const SharedBuffer& src, const SharedBuffer& pool,
                      const Chunk& ch, int src_row) {
    enc.set_function(_fn_kv_write);
    enc.set_buffer(0, src);
    enc.set_buffer(1, pool, ch.page_off);
    enc.set_constant(2, _ctx->page_tokens());
    enc.set_constant(3, D);
    enc.set_constant(4, total);
    enc.set_constant(5, src_row);
    enc.set_constant(6, ch.slot);
    enc.dispatch({(unsigned)D, (unsigned)ch.cnt, (unsigned)Hkv},
                 {(unsigned)D, 1, 1});
  };
  const float scale = 1.0f / std::sqrt((float)D);
  const int page_tokens = _ctx->page_tokens();
  std::vector<int> tap_slot((std::size_t)c.n_layers, -1);
  for (std::size_t j = 0; _dfl != nullptr && j < _tap_layers.size(); ++j) {
    const int L = _tap_layers[j];
    if (L >= 0 && L < c.n_layers) { tap_slot[(std::size_t)L] = (int)j; }
  }

  if (!from_emb) {
    const int one = 1;
    enc.set_function(_fn_embed);
    enc.set_buffer(0, _embed.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, _s.ids);
    enc.set_buffer(3, _s.x);
    enc.set_buffer(4, _s.hn);    // unused (normed)
    enc.set_constant(5, _embed.type);
    enc.set_constant(6, H);
    enc.set_constant(7, one);
    enc.set_constant(8, c.eps);
    enc.dispatch({256, (unsigned)total, 1}, {256, 1, 1});
  }

  for (int L = 0; L < c.n_layers; ++L) {
    const Layer& ly = _layers[(std::size_t)L];
    mark(kSnorm);
    // (layer 0's input norm; later layers' came with the last post_add)
    if (!skip('n') && L == 0) {
      rms(_s.x, 0, ly.attn_norm, _s.hn, 0, total, c.eps);
    }
    mark(kSnorm);
    // A decode step's or a verify's q / k / v / gate GEMVs side by side
    // (independent: one input, four outputs); VPIPE_MUSE_CONCURRENT=0
    // in turn (the A/B). The same kernels, so the same sums.
    static const bool kConc = [] {
      const char* e = std::getenv("VPIPE_MUSE_CONCURRENT");
      return e == nullptr || std::atoi(e) != 0;
    }();
    if (!skip('q')) {
      auto cs = enc.concurrent_scope(kConc && few);
      lin_(enc, ly.wq, _s.hn, 0, _s.q, 0, total);
      lin_(enc, ly.wk, _s.hn, 0, _s.k, 0, total);
      lin_(enc, ly.wv, _s.hn, 0, _s.v, 0, total);
      lin_(enc, ly.wg, _s.hn, 0, _s.g, 0, total);
    }
    mark(kSqkv);
    // k normed (and rotated on a sliding layer), v as is, head-major
    const SharedBuffer& kp = *_ctx->kpool(L);
    const SharedBuffer& vp = *_ctx->vpool(L);
    if (!skip('h')) {
      {
        auto cs = enc.concurrent_scope(kConc && few);
        heads(_s.k, _s.kh, 0, &ly.k_norm, kd, 0, total, Hkv, ly.sliding,
              true);
        heads(_s.v, _s.vh, 0, nullptr, kd, 0, total, Hkv, false, true);
      }
      auto cs = enc.concurrent_scope(kConc && few);
      for (std::size_t i = 0; i < segs.size(); ++i) {
        for (const Chunk& ch : plans[i].chunks) {
          kv_write(_s.kh, kp, ch, segs[i].row0 + ch.src_off);
          kv_write(_s.vh, vp, ch, segs[i].row0 + ch.src_off);
        }
      }
    }
    mark(kSheads);
    for (std::size_t i = 0; i < segs.size() && !skip('a'); ++i) {
      const Segment& s = segs[i];
      const Plan& pl = plans[i];
      if (s.n <= kFewRows) {
        // each row a decode step: its q row-major, the decode kernel at
        // its own position and split
        heads(_s.q, _s.qh, (std::size_t)s.row0 * qd * 2, &ly.q_norm, qd,
              s.row0, s.n, Hq, ly.sliding, false);
        // Rows sharing a split and a page table go in one dispatch (the
        // kernels take rows along z; each row's arithmetic is its own
        // dispatch's): every global layer's, and a sliding layer's while
        // the context is inside the window (no row's table shifted).
        // VPIPE_MUSE_ATTN_ROWS=0 a row a dispatch (the A/B).
        static const bool kRows = [] {
          const char* e = std::getenv("VPIPE_MUSE_ATTN_ROWS");
          return e == nullptr || std::atoi(e) != 0;
        }();
        auto depth = [&](int rr) { return dep[(std::size_t)(s.row0 + rr)]; };
        for (int r = 0; r < s.n; ) {
          const int qpos = ly.sliding ? pl.win_q[r] : pl.p0 + depth(r);
          const int keys = qpos + 1;
          static const int kKeys = [] {
            const char* e = std::getenv("VPIPE_MUSE_ATTN_KEYS");
            return e != nullptr ? std::max(16, std::atoi(e)) : 64;
          }();
          // the key-across-lanes form (sdpa_paged_gqa_kbl128): one
          // cross-lane sum a 32-key block, not a key; VPIPE_MUSE_ATTN=vec
          // the A/B
          static const bool kKbl = [] {
            const char* e = std::getenv("VPIPE_MUSE_ATTN");
            return e == nullptr || std::string(e) != "vec";
          }();
          const int split = std::clamp(keys / kKeys, 1, 32);
          int nr = 1;
          if (treed) {
            // rows of one split and one table (a sliding row's unshifted)
            // go together, each at its depth
            const bool shifted = ly.sliding && pl.p0 + depth(r) >= c.window;
            while (kRows && !shifted && r + nr < s.n &&
                   std::clamp((pl.p0 + depth(r + nr) + 1) / kKeys, 1, 32) ==
                       split &&
                   (!ly.sliding || pl.p0 + depth(r + nr) < c.window)) {
              ++nr;
            }
          } else {
            while (kRows && r + nr < s.n &&
                   std::clamp((qpos + nr + 1) / kKeys, 1, 32) == split &&
                   (!ly.sliding || pl.p0 + r + nr < c.window)) {
              ++nr;
            }
          }
          const int npg = ly.sliding ? pl.n_win[r] : pl.n_pages;
          const std::size_t toff =
              pl.pgt_off + (ly.sliding ? (1 + (std::size_t)r) * tbl : 0);
          const std::size_t row_b = (std::size_t)(s.row0 + r) * qd * 2;
          enc.set_function(treed ? _fn_dec_kbl_tree
                                 : kKbl ? _fn_dec_kbl : _fn_dec_attn);
          if (treed) {
            enc.set_buffer(15, _s.tree,
                           (std::size_t)(s.row0 + r) * 17 * 4);
          }
          enc.set_buffer(0, _s.qh, row_b);
          enc.set_buffer(1, kp);
          enc.set_buffer(2, vp);
          enc.set_buffer(3, _s.oacc);
          enc.set_buffer(4, _s.m);
          enc.set_buffer(5, _s.l);
          enc.set_constant(6, scale);
          enc.set_constant(7, D);
          enc.set_constant(8, Hq);
          enc.set_constant(9, Hkv);
          // (a tree's rows: the depth-0 row's position in this table)
          const int q_off = treed ? qpos - depth(r) : qpos;
          enc.set_constant(10, q_off);
          enc.set_constant(11, page_tokens);
          enc.set_constant(12, npg);
          enc.set_buffer(13, _s.pgt, toff);
          enc.set_constant(14, split);
          enc.dispatch({32, (unsigned)Hq, (unsigned)(split * nr)},
                       {32, (unsigned)G, 1});
          const int hq_rows = Hq * nr;
          enc.set_function(_fn_dec_merge);
          enc.set_buffer(0, _s.oacc);
          enc.set_buffer(1, _s.m);
          enc.set_buffer(2, _s.l);
          enc.set_buffer(3, _s.at, row_b);
          enc.set_constant(4, D);
          enc.set_constant(5, split);
          enc.set_constant(6, hq_rows);
          enc.dispatch({(unsigned)(hq_rows * D), 1, 1}, {256, 1, 1});
          r += nr;
        }
        const int hm = 0;
        enc.set_function(_fn_gate);
        enc.set_buffer(0, _s.at, (std::size_t)s.row0 * qd * 2);
        enc.set_buffer(1, _s.g, (std::size_t)s.row0 * qd * 2);
        enc.set_buffer(2, _s.og, (std::size_t)s.row0 * qd * 2);
        enc.set_constant(3, Hq);
        enc.set_constant(4, s.n);
        enc.set_constant(5, hm);
        enc.dispatch({(unsigned)qd, (unsigned)s.n, 1}, {256, 1, 1});
        continue;
      }
      heads(_s.q, _s.qh, 0, &ly.q_norm, qd, s.row0, s.n, Hq, ly.sliding,
            true);
      enc.set_function(ly.sliding ? _fn_attn_win : _fn_attn);
      enc.set_buffer(0, _s.qh);
      enc.set_buffer(1, kp);
      enc.set_buffer(2, vp);
      enc.set_buffer(3, _s.ah);
      enc.set_constant(4, scale);
      enc.set_constant(5, D);
      enc.set_constant(6, Hq);
      enc.set_constant(7, Hkv);
      enc.set_constant(8, s.n);
      enc.set_constant(9, pl.p0);
      enc.set_constant(10, page_tokens);
      enc.set_constant(11, pl.n_pages);
      enc.set_buffer(12, _s.pgt, pl.pgt_off);
      enc.set_constant(13, c.window);
      enc.dispatch({(unsigned)(32 * ((s.n + 31) / 32)),
                    (unsigned)(4 * Hq), 1}, {32, 4, 1});
      const int hm = 1;
      enc.set_function(_fn_gate);
      enc.set_buffer(0, _s.ah);
      enc.set_buffer(1, _s.g, (std::size_t)s.row0 * qd * 2);
      enc.set_buffer(2, _s.og, (std::size_t)s.row0 * qd * 2);
      enc.set_constant(3, Hq);
      enc.set_constant(4, s.n);
      enc.set_constant(5, hm);
      enc.dispatch({(unsigned)qd, (unsigned)s.n, 1}, {256, 1, 1});
    }
    mark(kSattn);
    if (!skip('o')) { lin_(enc, ly.wo, _s.og, 0, _s.o, 0, total); }
    mark(kSo);
    if (!skip('n')) { post_add_rms(ly.post_attn_norm, ly.ffn_norm); }
    mark(kSnorm);
    if (skip('g')) {
    } else if (few && ly.ffn_gate.q4u && ly.ffn_up.q4u &&
               !nax_rows_()) {
      // gate and up in one GEMV, the SwiGLU in its epilogue
      q4u_swiglu_(enc, ly.ffn_gate, ly.ffn_up, _s.hn, _s.fg, total);
    } else {
      {
        auto cs = enc.concurrent_scope(kConc && few);
        lin_(enc, ly.ffn_gate, _s.hn, 0, _s.fg, 0, total);
        lin_(enc, ly.ffn_up, _s.hn, 0, _s.fu, 0, total);
      }
      const int n = total * F;
      enc.set_function(_fn_swiglu);
      enc.set_buffer(0, _s.fg);
      enc.set_buffer(1, _s.fu);
      enc.set_buffer(2, _s.fg);
      enc.set_constant(3, n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    }
    mark(kSgu);
    if (!skip('d')) { lin_(enc, ly.ffn_down, _s.fg, 0, _s.o, 0, total); }
    mark(kSdown);
    if (!skip('n')) {
      if (L + 1 < c.n_layers) {
        post_add_rms(ly.post_ffn_norm, _layers[(std::size_t)L + 1].attn_norm);
      } else {
        post_add(ly.post_ffn_norm);
      }
    }
    if (const int j = tap_slot[(std::size_t)L]; j >= 0) {
      enc.set_function(_fn_to_elt);
      enc.set_buffer(0, _s.x);
      enc.set_buffer(1, _s.taps, (std::size_t)j * total * H * 2);
      enc.set_constant(2, H);
      enc.dispatch({(unsigned)H, (unsigned)total, 1}, {256, 1, 1});
    }
    if (capture != nullptr) {
      enc.end();
      flush_flops_(stream);
      if (!stream.commit().wait_ok()) { return false; }
      const auto* xs = static_cast<const float*>(_s.x.contents());
      capture->emplace_back(xs, xs + (std::size_t)total * H);
      enc = stream.begin_compute();
    }
  }
  _tap_rows = _dfl != nullptr ? total : 0;
  for (int fi : feeds) {
    const Segment& s = segs[(std::size_t)fi];
    dfl_select_(s.cid, plans[(std::size_t)fi].p0 == 0);
    _dfl->encode_ingest(enc, _s.taps, total, s.row0, s.n,
                        plans[(std::size_t)fi].p0);
    _dfl_known.insert(s.cid.v);
  }
  if (nlog > 0) {
    rms(_s.x, (std::size_t)logits_from * H * 4, _output_norm, _s.lrows, 0,
        nlog, c.eps);
  }
  const auto t_gpu0 = Clock::now();
  if (logits != nullptr) {
    logits->resize((std::size_t)nlog * c.vocab);
  }
  mark(kSnorm);
  // The head in pieces of kVerifyRows rows (its f32 logits scratch).
  for (int r0 = 0; r0 < nlog; r0 += kVerifyRows) {
    const int m = std::min(kVerifyRows, nlog - r0);
    gemv_(enc, _output, _s.lrows, (std::size_t)r0 * H * 2, _s.lg, 0, m,
          true, c.logit_scale, c.logit_cap);
    if (head_flops > 0) {
      _tally.add(gemm_flops(m, _output.N, _output.K));
    }
    if (r0 + m < nlog) {
      enc.end();
      flush_flops_(stream);
      if (!stream.commit().wait_ok()) { return false; }
      const auto* lg = static_cast<const float*>(_s.lg.contents());
      std::memcpy(logits->data() + (std::size_t)r0 * c.vocab, lg,
                  (std::size_t)m * c.vocab * 4);
      enc = stream.begin_compute();
    }
  }
  mark(kShead);
  enc.end();
  flush_flops_(stream);
  std::string why;
  if (!stream.commit().wait_ok(&why)) {
    if (const SessionContextIntf* sess = _mc->session()) {
      sess->warn(fmt("MetalMuseGlimmerModel: the forward failed on the GPU "
                     "({})", why));
    }
    return false;
  }
  const auto t_done = Clock::now();
  if (nlog > 0) {
    const int r0 = (nlog - 1) / kVerifyRows * kVerifyRows;
    const auto* lg = static_cast<const float*>(_s.lg.contents());
    std::memcpy(logits->data() + (std::size_t)r0 * c.vocab, lg,
                (std::size_t)(nlog - r0) * c.vocab * 4);
  }
  if (kProfile) {
    auto ms = [](Clock::duration d) {
      return std::chrono::duration<double, std::milli>(d).count();
    };
    std::fprintf(stderr, "MetalMuseGlimmerModel: %d rows in %zu segments "
                 "(%s) | host %.2f ms, encode %.2f, GPU %.2f | Q6_K %d, "
                 "on the matrix units %d\n", total,
                 segs.size(), few ? "decode rows" : "prefill",
                 ms(t_enc - t_in), ms(t_gpu0 - t_enc), ms(t_done - t_gpu0),
                 _q6k_seen, _q6k_nax);
    _q6k_seen = _q6k_nax = 0;
    if (kSect) {
      std::fprintf(stderr, "  sections ms: q|k|v|gate %.2f, heads + K/V "
                   "%.2f, attention %.2f, o %.2f, norms %.2f, gate|up "
                   "%.2f, down %.2f, head %.2f\n", sect[kSqkv],
                   sect[kSheads], sect[kSattn], sect[kSo], sect[kSnorm],
                   sect[kSgu], sect[kSdown], sect[kShead]);
    }
  }
  return true;
}

void
MetalMuseGlimmerModel::flush_flops_(metal_compute::CommandStream& stream)
{
  // the drafter's work encoded into this buffer rides the same flush
  if (_dfl != nullptr) { _tally.add(_dfl->take_flops()); }
  _tally.flush(stream);
}

bool
MetalMuseGlimmerModel::prefill(ContextId cid,
                               std::span<const std::int32_t> ids,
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
MetalMuseGlimmerModel::embed_rows(std::span<const std::int32_t> ids)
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
    const int one = 1;
    enc.set_function(_fn_embed);
    enc.set_buffer(0, _embed.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, idb);
    enc.set_buffer(3, out);
    enc.set_buffer(4, out);   // unused (normed)
    enc.set_constant(5, _embed.type);
    enc.set_constant(6, H);
    enc.set_constant(7, one);
    enc.set_constant(8, _cfg.eps);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  }
  if (!stream.commit().wait_ok()) { return {}; }
  const auto* f = static_cast<const float*>(out.contents());
  return std::vector<float>(f, f + (std::size_t)n * H);
}

std::size_t
MetalMuseGlimmerModel::kv_bytes() const
{
  return _ctx != nullptr ? _ctx->resident_bytes() : 0;
}

double
MetalMuseGlimmerModel::bench_gemv(int which, int R, int iters)
{
  if (!ensure_scratch_(kFewRows, 1, 1)) { return -1.0; }
  const Layer& ly = _layers[0];
  const Lin& w = which == 0 ? ly.ffn_gate : which == 1 ? ly.ffn_down : ly.wq;
  metal_compute::CommandStream& stream = stream_();
  const auto t0 = std::chrono::steady_clock::now();
  {
    ComputeEncoder enc = stream.begin_compute();
    for (int i = 0; i < iters; ++i) {
      gemv_(enc, w, which == 1 ? _s.fg : _s.hn, 0,
            which == 1 ? _s.o : _s.fu, 0, R, false, 1.0f, 0.0f);
    }
  }
  if (!stream.commit().wait_ok()) { return -1.0; }
  return std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
}

// ---- DFlash 2 ---------------------------------------------------------

bool
MetalMuseGlimmerModel::attach_drafter(std::unique_ptr<MetalDFlashDrafter> d,
                                      std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (d == nullptr) {
    detach_drafter();
    return true;
  }
  const DFlashConfig& dc = d->config();
  if (dc.hidden != _cfg.hidden || dc.vocab != _cfg.vocab) {
    return fail("the drafter's width or vocabulary is not this model's");
  }
  if (d->options().target_bf16) {
    return fail("the drafter must be loaded for an f16 target");
  }
  for (int L : dc.target_layer_ids) {
    if (L < 0 || L >= _cfg.n_layers) {
      return fail("a drafter target layer past the model's");
    }
  }
  _dfl = std::move(d);
  _tap_layers = dc.target_layer_ids;
  _hooks = std::make_unique<Hooks>(this);
  _dfl_cid = {};
  _dfl_known.clear();
  _s.taps = {};
  if (_dids.empty()) {
    _dids = _mc->make_shared_buffer(64 * 4);
    _dout = _mc->make_shared_buffer(64 * 4);
  }
  return !_dids.empty() && !_dout.empty();
}

void
MetalMuseGlimmerModel::detach_drafter()
{
  _dfl.reset();
  _hooks.reset();
  _tap_layers.clear();
  _dfl_cid = {};
  _dfl_known.clear();
  _ing.clear();
  _s.taps = {};
}

DFlashTarget*
MetalMuseGlimmerModel::dflash_target() noexcept
{
  if (_hooks == nullptr) { _hooks = std::make_unique<Hooks>(this); }
  return _hooks.get();
}

bool
MetalMuseGlimmerModel::drafter_ready(ContextId cid) const
{
  return _dfl != nullptr && cid.valid() && _dfl_known.count(cid.v) > 0;
}

void
MetalMuseGlimmerModel::dfl_select_(ContextId cid, bool fresh)
{
  if (!_dfl_cid.valid() || _dfl_cid.v != cid.v) {
    _dfl->select_context(cid.v);
    _dfl_cid = cid;
  }
  if (fresh) { _dfl->reset(); }
}

bool
MetalMuseGlimmerModel::draft(ContextId cid, std::int32_t anchor, int L,
                             std::vector<std::int32_t>* drafts)
{
  if (!drafter_ready(cid) || L < 2 || L > _dfl->config().block_size ||
      L > 64) {
    return false;
  }
  _dfl->fill_block_ids(static_cast<std::int32_t*>(_dids.contents()), anchor,
                       L);
  metal_compute::CommandStream& stream = stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    flush_ingest_(enc);
    dfl_select_(cid, false);
    _dfl->encode_draft(enc, *_hooks, _dids, L, _ctx->seq_len_of(cid), _dout,
                       0);
  }
  flush_flops_(stream);
  if (!stream.commit().wait_ok()) {
    _dfl_known.erase(cid.v);
    return false;
  }
  const auto* o = static_cast<const std::int32_t*>(_dout.contents());
  drafts->assign(o, o + (L - 1));
  return true;
}

bool
MetalMuseGlimmerModel::verify(ContextId cid,
                              std::span<const std::int32_t> ids,
                              std::vector<float>* logits)
{
  const int n = (int)ids.size();
  if (n <= 0 || n > kFewRows) { return false; }
  const Segment s{cid, 0, n};
  return forward_(std::span<const Segment>(&s, 1), ids, nullptr, 0, logits,
                  nullptr, false);
}

bool
MetalMuseGlimmerModel::commit_verify(ContextId cid, int rows, int keep)
{
  return commit_at(cid, rows, 0, rows, keep);
}

bool
MetalMuseGlimmerModel::commit_at(ContextId cid, int tap_rows, int row0,
                                 int rows, int keep)
{
  if (keep < 0 || keep > rows) { return false; }
  if (keep < rows) { _ctx->kv_rollback(cid, rows - keep); }
  if (keep == 0 || _dfl == nullptr || !drafter_ready(cid) ||
      _tap_rows != tap_rows) {
    return true;
  }
  const int pos = _ctx->seq_len_of(cid) - keep;
  // fed with the next command buffer (VPIPE_MUSE_INGEST_NOW=1: its own,
  // waited for -- the A/B), ahead of anything that writes the taps
  _ing.push_back(Owed{cid, tap_rows, row0, keep, pos});
  static const bool kNow = std::getenv("VPIPE_MUSE_INGEST_NOW") != nullptr;
  if (!kNow) { return true; }
  metal_compute::CommandStream& stream = stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    flush_ingest_(enc);
  }
  flush_flops_(stream);
  if (!stream.commit().wait_ok()) {
    _dfl_known.erase(cid.v);
    return false;
  }
  return true;
}

bool
MetalMuseGlimmerModel::verify_tree(std::span<const Segment> segs,
                                   std::span<const std::int32_t> ids,
                                   std::span<const int> parent,
                                   std::vector<float>* logits)
{
  if (!_fn_dec_kbl_tree.valid() || !_fn_kv_move.valid() ||
      !_fn_row_move.valid() || segs.empty()) {
    return false;
  }
  int total = 0;
  for (const Segment& s : segs) {
    if (s.n <= 0 || s.n > kFewRows) { return false; }
    total = std::max(total, s.row0 + s.n);
  }
  if (total > kVerifyRows || (int)parent.size() < total) { return false; }
  for (const Segment& s : segs) {
    if (parent[(std::size_t)s.row0] != -1) { return false; }
    for (int r = 1; r < s.n; ++r) {
      const int p = parent[(std::size_t)(s.row0 + r)];
      if (p < 0 || p >= r) { return false; }
    }
  }
  _tree_par.assign(parent.begin(), parent.begin() + total);
  const bool ok = forward_(segs, ids, nullptr, 0, logits, nullptr, false);
  _tree_par.clear();
  return ok;
}

bool
MetalMuseGlimmerModel::commit_path(ContextId cid, int tap_rows, int row0,
                                   int rows, std::span<const int> path)
{
  const int keep = (int)path.size();
  if (keep <= 0 || keep > rows || path[0] != 0) { return false; }
  bool moved = false;
  for (int j = 0; j < keep; ++j) {
    if (path[(std::size_t)j] < j || path[(std::size_t)j] >= rows ||
        (j > 0 && path[(std::size_t)j] <= path[(std::size_t)(j - 1)])) {
      return false;
    }
    moved = moved || path[(std::size_t)j] != j;
  }
  if (moved) {
    // the kept rows' slots, found before the rollback gives them back
    const int D = _cfg.head_dim, p0 = _ctx->seq_len_of(cid) - rows;
    std::vector<std::int32_t> tbl(
        (std::size_t)std::max(1, _ctx->page_count_of(cid)) * 3);
    const int np = _ctx->fill_page_table(cid, tbl.data());
    auto slot_of = [&](int pos) -> std::int32_t {
      for (int p = 0; p < np; ++p) {
        const int g = tbl[(std::size_t)p * 3 + 2];
        if (pos >= g && pos < g + tbl[(std::size_t)p * 3 + 1]) {
          return (std::int32_t)((std::size_t)tbl[(std::size_t)p * 3] *
                                    (_ctx->page_stride_bytes() / 2) +
                                (std::size_t)(pos - g) * (std::size_t)D);
        }
      }
      return -1;
    };
    // each segment's moves in a region of their own (from its first
    // row): a round commits its segments without waiting, so one
    // segment's list must not be rewritten before the GPU has read it
    if (row0 < 0 || row0 + rows > _s.rows) { return false; }
    const std::size_t mv_off = (std::size_t)row0 * 2 * 4;
    auto* mv = reinterpret_cast<std::int32_t*>(
        static_cast<std::uint8_t*>(_s.moves.contents()) + mv_off);
    int n = 0;
    std::vector<std::int32_t> rmv;
    for (int j = 1; j < keep; ++j) {
      if (path[(std::size_t)j] == j) { continue; }
      const std::int32_t a = slot_of(p0 + path[(std::size_t)j]);
      const std::int32_t b = slot_of(p0 + j);
      if (a < 0 || b < 0) { return false; }
      mv[2 * n] = a;
      mv[2 * n + 1] = b;
      rmv.push_back(row0 + path[(std::size_t)j]);
      rmv.push_back(row0 + j);
      ++n;
    }
    metal_compute::CommandStream& stream = stream_();
    {
      ComputeEncoder enc = stream.begin_compute();
      const int Hkv = _cfg.n_kv_heads, pt = _ctx->page_tokens();
      const unsigned tg = (unsigned)std::min(D, 256);
      for (int L = 0; L < _cfg.n_layers; ++L) {
        for (const SharedBuffer* pool : {_ctx->kpool(L), _ctx->vpool(L)}) {
          enc.set_function(_fn_kv_move);
          enc.set_buffer(0, *pool);
          enc.set_buffer(1, _s.moves, mv_off);
          enc.set_constant(2, n);
          enc.set_constant(3, D);
          enc.set_constant(4, pt);
          enc.dispatch({(unsigned)D, (unsigned)Hkv, 1}, {tg, 1, 1});
        }
      }
      if (_dfl != nullptr && !_s.taps.empty() && _tap_rows == tap_rows) {
        // each tap layer's rows [nT][tap_rows][H]: the moves a layer
        const int H = _cfg.hidden;
        // (a region a segment, as the K/V moves': 2 ints a row a layer)
        const std::size_t nT = _tap_layers.size();
        const std::size_t need = (std::size_t)_s.rows * 2 * nT * 4;
        if (_s.tmoves.empty() || _s.tmoves.byte_size() < need) {
          _s.tmoves = _mc->make_shared_buffer(need);
        }
        const std::size_t tm_off = (std::size_t)row0 * 2 * nT * 4;
        auto* tm = reinterpret_cast<std::int32_t*>(
            static_cast<std::uint8_t*>(_s.tmoves.contents()) + tm_off);
        for (std::size_t t = 0; t < _tap_layers.size(); ++t) {
          for (std::size_t i = 0; i < rmv.size(); ++i) {
            tm[t * rmv.size() + i] =
                (std::int32_t)(t * (std::size_t)tap_rows) + rmv[i];
          }
        }
        enc.set_function(_fn_row_move);
        enc.set_buffer(0, _s.taps);
        enc.set_buffer(1, _s.tmoves, tm_off);
        const int nm = n * (int)_tap_layers.size();
        enc.set_constant(2, nm);
        enc.set_constant(3, H);
        enc.dispatch({(unsigned)H, 1, 1}, {256, 1, 1});
      }
    }
    (void)stream.commit();   // in order with what the stream runs next
  }
  return commit_at(cid, tap_rows, row0, rows, keep);
}

bool
MetalMuseGlimmerModel::verify_many(std::span<const Segment> segs,
                                   std::span<const std::int32_t> ids,
                                   std::vector<float>* logits)
{
  return forward_(segs, ids, nullptr, 0, logits, nullptr, false);
}

bool
MetalMuseGlimmerModel::draft_many(std::span<const DraftReq> reqs)
{
  if (_dfl == nullptr || reqs.empty()) { return false; }
  int out = 0;
  for (const DraftReq& r : reqs) {
    if (!drafter_ready(r.cid) || r.L < 2 ||
        r.L > _dfl->config().block_size || r.L > 64 ||
        r.drafts == nullptr) {
      return false;
    }
    out += r.L;
  }
  while (_dids_many.size() < reqs.size()) {
    _dids_many.push_back(_mc->make_shared_buffer(64 * 4));
    if (_dids_many.back().empty()) { return false; }
  }
  if ((int)(_dout.byte_size() / 4) < out) {
    _dout = _mc->make_shared_buffer((std::size_t)out * 4);
    if (_dout.empty()) { return false; }
  }
  // Every conversation's block in ONE drafter forward (the projections
  // read once for every row; each block's attention over its own cache)
  // where the caches are all held and the rows fit; else a forward each.
  // VPIPE_DFLASH_DRAFT_MANY=0 drafts a forward each (an A/B).
  static const bool kMany = [] {
    const char* e = std::getenv("VPIPE_DFLASH_DRAFT_MANY");
    return e == nullptr || std::atoi(e) != 0;
  }();
  bool many = kMany && reqs.size() > 1 && out <= _dfl->max_rows() &&
              (int)reqs.size() <= _dfl->max_contexts() + 1;
  if (many && (_dcat.empty() ||
               (int)(_dcat.byte_size() / 4) < _dfl->max_rows())) {
    _dcat = _mc->make_shared_buffer((std::size_t)_dfl->max_rows() * 4);
    many = !_dcat.empty();
  }
  metal_compute::CommandStream& stream = stream_();
  {
    ComputeEncoder enc = stream.begin_compute();
    flush_ingest_(enc);
    if (many) {
      // (each cache selected once, so every key is current or kept)
      for (const DraftReq& r : reqs) { dfl_select_(r.cid, false); }
      auto* ids = static_cast<std::int32_t*>(_dcat.contents());
      std::vector<MetalDFlashDrafter::DraftSeg> segs;
      int off = 0;
      for (const DraftReq& r : reqs) {
        _dfl->fill_block_ids(ids + off, r.anchor, r.L);
        segs.push_back({r.cid.v, r.L, _ctx->seq_len_of(r.cid), off});
        off += r.L;
      }
      many = _dfl->encode_draft_many(enc, *_hooks, _dcat, segs, _dout);
    }
    // each request's candidates: its block's rows 1.. in one forward; a
    // forward each leaves the last request's at row 0
    _draft_cand.assign(reqs.size(), -1);
    for (std::size_t i = 0, off = 0; i < reqs.size(); ++i) {
      _draft_cand[i] = many ? (int)off + 1
                            : i + 1 == reqs.size() ? 0 : -1;
      off += (std::size_t)reqs[i].L;
    }
    if (!many) {
      int off = 0;
      for (std::size_t i = 0; i < reqs.size(); ++i) {
        const DraftReq& r = reqs[i];
        _dfl->fill_block_ids(
            static_cast<std::int32_t*>(_dids_many[i].contents()), r.anchor,
            r.L);
        dfl_select_(r.cid, false);
        _dfl->encode_draft(enc, *_hooks, _dids_many[i], r.L,
                           _ctx->seq_len_of(r.cid), _dout, off);
        off += r.L;
      }
    }
  }
  flush_flops_(stream);
  if (!stream.commit().wait_ok()) {
    for (const DraftReq& r : reqs) { _dfl_known.erase(r.cid.v); }
    return false;
  }
  const auto* o = static_cast<const std::int32_t*>(_dout.contents());
  int off = 0;
  for (const DraftReq& r : reqs) {
    r.drafts->assign(o + off, o + off + (r.L - 1));
    off += r.L;
  }
  return true;
}

void
MetalMuseGlimmerModel::flush_ingest_(ComputeEncoder& enc)
{
  if (_ing.empty()) { return; }
  std::vector<Owed> owed;
  owed.swap(_ing);
  if (_dfl == nullptr) { return; }
  for (const Owed& o : owed) {
    if (!drafter_ready(o.cid)) { continue; }
    dfl_select_(o.cid, false);
    _dfl->encode_ingest(enc, _s.taps, o.tap_rows, o.row0, o.keep, o.pos);
  }
}

void
MetalMuseGlimmerModel::drop_context(ContextId cid)
{
  _dfl_known.erase(cid.v);
  std::erase_if(_ing, [&](const Owed& o) { return o.cid.v == cid.v; });
  if (_dfl != nullptr) { _dfl->drop_context(cid.v); }
  if (_dfl_cid.valid() && _dfl_cid.v == cid.v) { _dfl_cid = {}; }
}

}  // namespace vpipe::genai
