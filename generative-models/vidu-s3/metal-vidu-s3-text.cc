#include "generative-models/vidu-s3/metal-vidu-s3-text.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/safetensors-ranges.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <unordered_map>

namespace vpipe {
namespace genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::ComputeLibrary;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace fs = std::filesystem;

namespace {

// vidu_s3.metal's ViduRowParams.
struct RowP {
  int  rows, h;
  long ldx, ldy;
  int  sel_row0 = 0;
  long s_ld = 0;
};

// The query tile sdpa_full_mma reads past the last row of the last head
// (its MMAF_BQ): the queries' buffer carries that many rows more.
constexpr int kQueryPad = 32;

int
int_or_(const FlexData::ConstObjectView& o, const char* k, int dflt)
{
  return o.contains(k) ? (int)o.at(k).as_int() : dflt;
}

double
real_or_(const FlexData::ConstObjectView& o, const char* k, double dflt)
{
  if (!o.contains(k)) { return dflt; }
  const FlexData v = o.at(k);
  return v.is_null() ? dflt : v.as_real();
}

}  // namespace

struct MetalViduS3TextEncoder::Impl {
  MetalCompute* mc = nullptr;
  ComputeLibrary lib_s, lib_rope, lib_sdpa, lib_elt;
  ComputeFunction rms_scale, gate_res, rope, attn, transpose, geglu;
  CommandStream stream;
  std::string pre;                  // "model.encoder." or "encoder."
  std::unique_ptr<SafetensorsRanges> rows;
  std::string embed;
  int embed_esz = 2;
  std::string embed_dtype;
  struct Layer {
    relayvsr::Proj q, k, v, o, gate, up, down;
    SharedBuffer n_attn, n_attn_post, n_ffn, n_ffn_post;   // f32 1 + w
  };
  std::vector<Layer> layers;
  SharedBuffer n_final;
  // Work buffers, grown to the longest text.
  int cap = 0;
  SharedBuffer x, xn, q, k, v, qh, kh, vh, att, ao, o, g, u, d, cos, sin;
};

// ---- config ------------------------------------------------------------

bool
MetalViduS3TextEncoder::config_from_dir(const std::string& dir, Config* cfg,
                                        std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  std::ifstream f(fs::path(dir) / "config.json");
  if (!f) { return fail(fmt("t5gemma: no config.json in '{}'", dir)()); }
  const FlexData top = FlexData::from_json(f);
  if (!top.is_object()) { return fail("t5gemma: config.json unreadable"); }
  const auto to = top.as_object();
  const FlexData mod = to.contains("encoder") ? to.at("encoder") : top;
  if (!mod.is_object()) { return fail("t5gemma: no encoder config"); }
  const auto o = mod.as_object();
  for (const char* k : {"hidden_size", "intermediate_size",
                        "num_hidden_layers", "num_attention_heads",
                        "num_key_value_heads", "head_dim"}) {
    if (!o.contains(k)) {
      return fail(fmt("t5gemma: the encoder config has no '{}'", k)());
    }
  }
  Config c;
  c.vocab = int_or_(o, "vocab_size", c.vocab);
  c.hidden = (int)o.at("hidden_size").as_int();
  c.ffn = (int)o.at("intermediate_size").as_int();
  c.layers = (int)o.at("num_hidden_layers").as_int();
  c.heads = (int)o.at("num_attention_heads").as_int();
  c.kv_heads = (int)o.at("num_key_value_heads").as_int();
  c.head_dim = (int)o.at("head_dim").as_int();
  const double qpas = real_or_(o, "query_pre_attn_scalar", c.head_dim);
  c.qscale = (float)(1.0 / std::sqrt(qpas));
  double theta = real_or_(o, "rope_theta", 10000.0);
  if (o.contains("rope_parameters") && o.at("rope_parameters").is_object()) {
    const FlexData rp = o.at("rope_parameters");
    const auto ro = rp.as_object();
    theta = real_or_(ro, "rope_theta", theta);
    if (ro.contains("rope_type") &&
        ro.at("rope_type").as_string() != "default") {
      return fail("t5gemma: only the default rotary embedding is ported");
    }
  }
  c.rope_theta = theta;
  if (o.contains("hidden_activation") &&
      o.at("hidden_activation").as_string() != "gelu_pytorch_tanh") {
    return fail("t5gemma: only the gelu_pytorch_tanh feed-forward is "
                "ported");
  }
  if (o.contains("attention_bias") && o.at("attention_bias").as_bool()) {
    return fail("t5gemma: attention biases are not ported");
  }
  const double eps = real_or_(o, "rms_norm_eps", 1e-6);
  if (std::fabs(eps - 1e-6) > 1e-12) {
    return fail("t5gemma: the norms' eps is not 1e-6");
  }
  c.sliding = int_or_(o, "sliding_window", 4096);
  c.any_sliding = false;
  if (o.contains("layer_types")) {
    const FlexData lt = o.at("layer_types");
    for (const auto& v : lt.as_array()) {
      if (v.as_string() == "sliding_attention") { c.any_sliding = true; }
    }
  } else {
    c.any_sliding = c.layers > 0;   // Gemma-2's alternation
  }
  if (c.hidden <= 0 || c.layers <= 0 || c.heads <= 0 || c.kv_heads <= 0 ||
      c.heads % c.kv_heads != 0 || c.head_dim % 64 != 0 ||
      c.head_dim > 512 || c.hidden % 256 != 0 || c.ffn % 256 != 0) {
    return fail("t5gemma: an encoder shape this port does not run");
  }
  *cfg = c;
  return true;
}

// ---- load --------------------------------------------------------------

MetalViduS3TextEncoder::~MetalViduS3TextEncoder() = default;

std::unique_ptr<MetalViduS3TextEncoder>
MetalViduS3TextEncoder::load(std::shared_ptr<WeightSet> ws,
                             const std::string& dir, MetalCompute* mc,
                             std::string* err, int i8_tier, bool autotune)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr && err->empty()) { *err = m; }
    return std::unique_ptr<MetalViduS3TextEncoder>{};
  };
  if (!ws || mc == nullptr) { return fail("t5gemma: no weights"); }
  std::unique_ptr<MetalViduS3TextEncoder> m(new MetalViduS3TextEncoder());
  if (!config_from_dir(dir, &m->_cfg, err)) { return fail(""); }
  const Config& c = m->_cfg;
  m->_ws = ws;
  m->_p = std::make_unique<Impl>();
  Impl& P = *m->_p;
  P.mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  {
    std::string oe;
    if (!m->_ops->load(mc, true, &oe)) { return fail(oe); }
    m->_ops->set_flops(&m->_flops);
  }
  // The int8 tier, settled before the first projection loads (a holding
  // tier converts each as it loads).
  if (i8_tier >= 0) { (void)m->_ops->set_i8(i8_tier, autotune); }
  P.lib_s = mc->load_library("vidu_s3_bf16");
  P.lib_rope = mc->load_library("rope_bf16");
  P.lib_sdpa = mc->load_library("sdpa_bf16");
  P.lib_elt = mc->load_library("llm_elementwise_bf16");
  struct Need {
    ComputeFunction* fn;
    const ComputeLibrary* lib;
    const char* name;
  };
  const Need need[] = {
      {&P.rms_scale, &P.lib_s, "vidu_rms_scale"},
      {&P.gate_res, &P.lib_s, "vidu_gate_res"},
      {&P.rope, &P.lib_rope, "transpose_rope_half_part_ftab_f16"},
      {&P.attn, &P.lib_sdpa, "sdpa_full_mma_f16"},
      {&P.transpose, &P.lib_elt, "transpose_abd_f16"},
      {&P.geglu, &P.lib_elt, "geglu_f16"},
  };
  for (const Need& n : need) {
    *n.fn = n.lib->function(n.name);
    if (!n.fn->valid()) {
      return fail(fmt("t5gemma: kernel '{}' did not load", n.name)());
    }
  }
  P.stream = mc->make_command_stream();
  WeightSet& W = *ws;
  for (const char* pre : {"model.encoder.", "encoder."}) {
    if (W.has(std::string(pre) + "layers.0.self_attn.q_proj.weight")) {
      P.pre = pre;
      break;
    }
  }
  if (P.pre.empty()) {
    return fail("t5gemma: no encoder layers in the checkpoint");
  }
  P.embed = P.pre + "embed_tokens.weight";
  {
    const auto* ei = W.src().info(P.embed);
    if (ei == nullptr || ei->shape.size() != 2 ||
        ei->shape[1] != c.hidden || ei->shape[0] < c.vocab) {
      return fail(fmt("t5gemma: '{}' is missing or not [vocab, {}]",
                      P.embed, c.hidden)());
    }
    P.embed_dtype = ei->dtype;
    if (P.embed_dtype == "F32") {
      P.embed_esz = 4;
    } else if (P.embed_dtype == "BF16" || P.embed_dtype == "F16") {
      P.embed_esz = 2;
    } else {
      return fail("t5gemma: the token table is neither F32, BF16 nor F16");
    }
    std::string rerr;
    const std::string en = P.embed;
    // The set may be opened on its one file: the reader takes the dir.
    fs::path wd = W.dir();
    if (fs::is_regular_file(wd)) { wd = wd.parent_path(); }
    P.rows = SafetensorsRanges::open(
        wd.string(), W.src(), &rerr, /*cached=*/true,
        [en](std::string_view n) { return n == en; });
    if (!P.rows) { return fail("t5gemma: the token table: " + rerr); }
  }
  // Norms as f32 (1 + w), the reference's (x * rsqrt) * (1 + w).
  auto norm = [&](const std::string& nm, SharedBuffer* out) {
    std::vector<float> w;
    if (!relayvsr::read_f32(W, mc, nm, &w) || (int)w.size() != c.hidden) {
      return false;
    }
    for (float& v : w) { v = 1.0f + v; }
    *out = relayvsr::upload_f32(mc, w);
    m->_held += out->byte_size();
    return !out->empty();
  };
  if (!norm(P.pre + "norm.weight", &P.n_final)) {
    return fail("t5gemma: the final norm did not read");
  }
  const int H = c.hidden, D = c.head_dim, F = c.ffn;
  const int NQ = c.heads * D, NKV = c.kv_heads * D;
  relayvsr::Ops& ops = *m->_ops;
  P.layers.resize(c.layers);
  for (int L = 0; L < c.layers; ++L) {
    Impl::Layer& ly = P.layers[L];
    const std::string lp = P.pre + fmt("layers.{}.", L)();
    const std::string key = "vidu-s3-t5gemma/";
    auto proj = [&](const char* nm, int N, int K, relayvsr::Proj* out) {
      *out = ops.load_proj(W, lp + nm + ".weight", "", N, K, key);
      if (!out->valid()) { return false; }
      m->_held += out->bytes();
      return true;
    };
    if (!proj("self_attn.q_proj", NQ, H, &ly.q) ||
        !proj("self_attn.k_proj", NKV, H, &ly.k) ||
        !proj("self_attn.v_proj", NKV, H, &ly.v) ||
        !proj("self_attn.o_proj", H, NQ, &ly.o) ||
        !proj("mlp.gate_proj", F, H, &ly.gate) ||
        !proj("mlp.up_proj", F, H, &ly.up) ||
        !proj("mlp.down_proj", H, F, &ly.down)) {
      return fail(fmt("t5gemma: layer {}'s projections did not read", L)());
    }
    if (!norm(lp + "pre_self_attn_layernorm.weight", &ly.n_attn) ||
        !norm(lp + "post_self_attn_layernorm.weight", &ly.n_attn_post) ||
        !norm(lp + "pre_feedforward_layernorm.weight", &ly.n_ffn) ||
        !norm(lp + "post_feedforward_layernorm.weight", &ly.n_ffn_post)) {
      return fail(fmt("t5gemma: layer {}'s norms did not read", L)());
    }
  }
  // ---- the tokenizer, where the dir carries one --------------------------
  const fs::path tj = fs::path(dir) / "tokenizer.json";
  if (fs::exists(tj)) {
    m->_tok = Tokenizer::from_huggingface_json(tj.string(), nullptr);
    if (!m->_tok) { return fail("t5gemma: tokenizer.json did not parse"); }
    bool add_bos = true, add_eos = false;
    std::string bos = "<bos>", eos = "<eos>";
    std::ifstream tc(fs::path(dir) / "tokenizer_config.json");
    if (tc) {
      const FlexData t = FlexData::from_json(tc);
      if (t.is_object()) {
        const auto o = t.as_object();
        auto flag = [&](const char* k, bool* v) {
          if (o.contains(k) && o.at(k).is_bool()) { *v = o.at(k).as_bool(); }
        };
        auto token = [&](const char* k, std::string* v) {
          if (!o.contains(k)) { return; }
          const FlexData x = o.at(k);
          if (x.is_string()) {
            *v = x.as_string();
          } else if (x.is_object() && x.as_object().contains("content")) {
            const FlexData ct = x.as_object().at("content");
            if (ct.is_string()) { *v = ct.as_string(); }
          }
        };
        flag("add_bos_token", &add_bos);
        flag("add_eos_token", &add_eos);
        token("bos_token", &bos);
        token("eos_token", &eos);
      }
    }
    if (add_bos) {
      m->_bos = m->_tok->special_token_id(bos);
      if (m->_bos < 0) { return fail("t5gemma: no '" + bos + "' token"); }
    }
    if (add_eos) {
      m->_eos = m->_tok->special_token_id(eos);
      if (m->_eos < 0) { return fail("t5gemma: no '" + eos + "' token"); }
    }
  }
  return m;
}

// ---- tokenize ----------------------------------------------------------

bool
MetalViduS3TextEncoder::tokenize(const std::string& text,
                                 std::vector<std::int32_t>* ids,
                                 std::string* err) const
{
  if (!_tok) {
    if (err != nullptr) { *err = "t5gemma: no tokenizer.json"; }
    return false;
  }
  std::vector<std::int32_t> body = _tok->encode(text);
  const int specials = (_bos >= 0 ? 1 : 0) + (_eos >= 0 ? 1 : 0);
  const int room = std::max(0, _cfg.max_tokens - specials);
  if ((int)body.size() > room) { body.resize(room); }
  ids->clear();
  if (_bos >= 0) { ids->push_back(_bos); }
  ids->insert(ids->end(), body.begin(), body.end());
  if (_eos >= 0) { ids->push_back(_eos); }
  return true;
}

bool
MetalViduS3TextEncoder::encode(const std::string& text,
                               std::vector<float>* out, int* tokens,
                               std::string* err)
{
  std::vector<std::int32_t> ids;
  if (!tokenize(text, &ids, err)) { return false; }
  if (tokens != nullptr) { *tokens = (int)ids.size(); }
  return encode_ids(ids, out, err);
}

// ---- memory ------------------------------------------------------------

std::uint64_t
MetalViduS3TextEncoder::weight_bytes(const Config& c, int t)
{
  const int H = c.hidden, F = c.ffn;
  const int NQ = c.heads * c.head_dim, NKV = c.kv_heads * c.head_dim;
  using relayvsr::proj_bytes;
  const std::uint64_t layer =
      proj_bytes(NQ, H, t) + 2 * proj_bytes(NKV, H, t) +
      proj_bytes(H, NQ, t) + 2 * proj_bytes(F, H, t) + proj_bytes(H, F, t) +
      4 * 4 * (std::uint64_t)H;
  return layer * (std::uint64_t)c.layers + 4 * (std::uint64_t)H;
}

long
MetalViduS3TextEncoder::int8_gemms() const noexcept
{
  return _ops->i8_gemms();
}

int
MetalViduS3TextEncoder::i8_tier() const noexcept
{
  return _ops->i8_tier();
}

namespace {

// The work buffers of a text of `n` tokens (element counts).
struct Sizes {
  std::size_t x, q, kv, qh, att, g, rope;
};

Sizes
sizes_(const MetalViduS3TextEncoder::Config& c, int n)
{
  const std::size_t N = (std::size_t)n, D = c.head_dim;
  Sizes s;
  s.x = N * c.hidden;
  s.q = N * c.heads * D;
  s.kv = N * c.kv_heads * D;
  s.qh = (N + kQueryPad) * c.heads * D;
  s.att = N * c.heads * D;
  s.g = N * c.ffn;
  s.rope = N * D / 2;
  return s;
}

std::uint64_t
work_bytes_(const Sizes& s)
{
  // x, xn, o, d; q, ao; k, v, kh, vh; qh; att; g, u (bf16); cos, sin (f32).
  return 2 * (4 * s.x + 2 * s.q + 4 * s.kv + s.qh + s.att + 2 * s.g) +
         4 * 2 * s.rope;
}

}  // namespace

std::uint64_t
MetalViduS3TextEncoder::scratch_bytes(const Config& c, int tokens,
                                      int i8_tier, bool autotune)
{
  const int n = std::max(1, std::min(tokens, c.max_tokens));
  const Sizes s = sizes_(c, n);
  // The work buffers, the host's f32 output and the rows read, and the
  // int8 context's at the text's rows.
  const int H = c.hidden, F = c.ffn;
  const int NQ = c.heads * c.head_dim, NKV = c.kv_heads * c.head_dim;
  const std::uint64_t i8 = relayvsr::Ops::i8_scratch_bytes(
      i8_tier, autotune, n,
      {{NQ, H}, {NKV, H}, {H, NQ}, {F, H}, {H, F}});
  return work_bytes_(s) + 4 * s.x + 4 * s.x + i8;
}

std::uint64_t
MetalViduS3TextEncoder::scratch_held() const noexcept
{
  const Impl& P = *_p;
  std::uint64_t t = 0;
  for (const SharedBuffer* b : {&P.x, &P.xn, &P.q, &P.k, &P.v, &P.qh,
                                &P.kh, &P.vh, &P.att, &P.ao, &P.o, &P.g,
                                &P.u, &P.d, &P.cos, &P.sin}) {
    t += b->byte_size();
  }
  return t;
}

void
MetalViduS3TextEncoder::release_scratch()
{
  Impl& P = *_p;
  for (SharedBuffer* b : {&P.x, &P.xn, &P.q, &P.k, &P.v, &P.qh, &P.kh,
                          &P.vh, &P.att, &P.ao, &P.o, &P.g, &P.u, &P.d,
                          &P.cos, &P.sin}) {
    *b = SharedBuffer{};
  }
  P.cap = 0;
}

// ---- encode ------------------------------------------------------------

bool
MetalViduS3TextEncoder::encode_ids(const std::vector<std::int32_t>& ids,
                                   std::vector<float>* out, std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  Impl& P = *_p;
  const Config& c = _cfg;
  const int n = (int)ids.size();
  if (n <= 0) { return fail("t5gemma: no tokens"); }
  if (n > c.max_tokens) {
    return fail(fmt("t5gemma: {} tokens, past the {} the release takes", n,
                    c.max_tokens)());
  }
  // Every pair within the sliding layers' window: |i - j| <= window.
  if (c.any_sliding && n - 1 > c.sliding) {
    return fail(fmt("t5gemma: {} tokens pass the sliding window ({})", n,
                    c.sliding)());
  }
  for (const std::int32_t id : ids) {
    if (id < 0 || id >= c.vocab) {
      return fail(fmt("t5gemma: token {} is not in the vocabulary", id)());
    }
  }
  MetalCompute* mc = P.mc;
  const int H = c.hidden, D = c.head_dim, F = c.ffn;
  const int HQ = c.heads, HKV = c.kv_heads;
  const int NQ = HQ * D, NKV = HKV * D;
  // ---- work buffers, grown to the longest text ---------------------------
  if (n > P.cap) {
    release_scratch();
    const Sizes s = sizes_(c, n);
    auto mk = [&](std::size_t elems, std::size_t esz) {
      return mc->make_shared_buffer(std::max<std::size_t>(elems * esz, 16));
    };
    P.x = mk(s.x, 2); P.xn = mk(s.x, 2); P.o = mk(s.x, 2); P.d = mk(s.x, 2);
    P.q = mk(s.q, 2); P.ao = mk(s.q, 2);
    P.k = mk(s.kv, 2); P.v = mk(s.kv, 2);
    P.kh = mk(s.kv, 2); P.vh = mk(s.kv, 2);
    P.qh = mk(s.qh, 2); P.att = mk(s.att, 2);
    P.g = mk(s.g, 2); P.u = mk(s.g, 2);
    P.cos = mk(s.rope, 4); P.sin = mk(s.rope, 4);
    for (const SharedBuffer* b : {&P.x, &P.xn, &P.o, &P.d, &P.q, &P.ao,
                                  &P.k, &P.v, &P.kh, &P.vh, &P.qh, &P.att,
                                  &P.g, &P.u, &P.cos, &P.sin}) {
      if (b->empty()) {
        release_scratch();
        return fail("t5gemma: out of memory for the work buffers");
      }
    }
    // The queries' pad rows are read, never written: zero them once.
    std::memset(P.qh.contents(), 0, P.qh.byte_size());
    P.cap = n;
  }
  // ---- the token rows, times sqrt(hidden), rounded once ------------------
  {
    const float scale = std::sqrt((float)H);
    std::unordered_map<std::int32_t, std::vector<float>> row;
    std::vector<std::uint8_t> raw((std::size_t)H * P.embed_esz);
    auto* xo = (std::uint16_t*)P.x.contents();
    for (int t = 0; t < n; ++t) {
      auto it = row.find(ids[t]);
      if (it == row.end()) {
        if (!P.rows->read(P.embed,
                          (std::size_t)ids[t] * H * P.embed_esz,
                          raw.size(), raw.data())) {
          return fail("t5gemma: a token row did not read");
        }
        std::vector<float> r(H);
        for (int i = 0; i < H; ++i) {
          if (P.embed_esz == 4) {
            std::memcpy(&r[i], raw.data() + 4 * i, 4);
          } else {
            std::uint16_t h;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            r[i] = P.embed_dtype == "BF16" ? relayvsr::from_bf16(h)
                                           : relayvsr::from_f16(h);
          }
        }
        it = row.emplace(ids[t], std::move(r)).first;
      }
      for (int i = 0; i < H; ++i) {
        xo[(std::size_t)t * H + i] = relayvsr::to_bf16(it->second[i] * scale);
      }
    }
  }
  // ---- the rotary table: transformers' default, in f32 -------------------
  {
    auto* cs = (float*)P.cos.contents();
    auto* sn = (float*)P.sin.contents();
    const int half = D / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) {
      const float e = (float)(2 * i) / (float)D;
      inv[i] = 1.0f / std::pow((float)c.rope_theta, e);
    }
    for (int t = 0; t < n; ++t) {
      for (int i = 0; i < half; ++i) {
        const float a = (float)t * inv[i];
        cs[(std::size_t)t * half + i] = std::cos(a);
        sn[(std::size_t)t * half + i] = std::sin(a);
      }
    }
  }
  relayvsr::Ops& ops = *_ops;
  ops.tune_pending();
  _flops.begin();
  ComputeEncoder enc = P.stream.begin_compute();
  auto rms_scale = [&](const SharedBuffer& x, const SharedBuffer& s,
                       const SharedBuffer& y) {
    const RowP rp{n, H, H, H, n, 0};
    enc.set_function(P.rms_scale);
    enc.set_buffer(0, x);
    enc.set_buffer(1, s);
    enc.set_buffer(2, y);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)n * 256u, 1, 1}, {256, 1, 1});
  };
  auto gate_res = [&](const SharedBuffer& v, const SharedBuffer& g) {
    const RowP rp{n, H, H, H, n, 0};
    enc.set_function(P.gate_res);
    enc.set_buffer(0, P.x);
    enc.set_buffer(1, v);
    enc.set_buffer(2, g);
    enc.set_constant(3, rp);
    enc.dispatch({(unsigned)n * 256u, 1, 1}, {256, 1, 1});
  };
  // [n, heads * D] -> [heads, n, D], rotated over the whole head (rot D)
  // or copied (rot 0).
  auto to_heads = [&](const SharedBuffer& in, const SharedBuffer& o,
                      int heads, int rot) {
    enc.set_function(P.rope);
    enc.set_buffer(0, in);
    enc.set_buffer(1, o);
    enc.set_buffer(2, P.cos);
    enc.set_buffer(3, P.sin);
    enc.set_constant(4, heads);
    enc.set_constant(5, n);
    enc.set_constant(6, D);
    enc.set_constant(7, rot);
    enc.set_constant(8, heads * D);
    enc.set_constant(9, 0);
    enc.set_constant(10, D);
    enc.dispatch({(unsigned)D, (unsigned)n, (unsigned)heads},
                 {(unsigned)D, 1, 1});
  };
  for (int L = 0; L < c.layers; ++L) {
    _flops.flush(P.stream);   // the layer before
    const Impl::Layer& ly = P.layers[L];
    // ---- attention ------------------------------------------------------
    rms_scale(P.x, ly.n_attn, P.xn);
    ops.proj_shared(enc, P.xn, 0, n,
                    {{&ly.q, &P.q, 0}, {&ly.k, &P.k, 0}, {&ly.v, &P.v, 0}});
    to_heads(P.q, P.qh, HQ, D);
    to_heads(P.k, P.kh, HKV, D);
    to_heads(P.v, P.vh, HKV, 0);
    _flops.attention(HQ, (long long)n * n, D);
    enc.set_function(P.attn);
    enc.set_buffer(0, P.qh);
    enc.set_buffer(1, P.kh);
    enc.set_buffer(2, P.vh);
    enc.set_buffer(3, P.att);
    enc.set_constant(4, c.qscale);
    enc.set_constant(5, n);
    enc.set_constant(6, D);
    enc.set_constant(7, HQ);
    enc.set_constant(8, HKV);
    enc.set_constant(9, n);
    enc.set_constant(10, n);
    {
      const unsigned nth = 4u * (unsigned)(D / 64) * 32u;
      const unsigned tiles = (unsigned)((n + kQueryPad - 1) / kQueryPad);
      enc.dispatch({nth, (unsigned)HQ, tiles}, {nth, 1, 1});
    }
    enc.set_function(P.transpose);
    enc.set_buffer(0, P.att);
    enc.set_buffer(1, P.ao);
    enc.set_constant(2, HQ);
    enc.set_constant(3, n);
    enc.set_constant(4, D);
    enc.dispatch({(unsigned)D, (unsigned)n, (unsigned)HQ},
                 {(unsigned)std::min(D, 256), 1, 1});
    ops.proj(enc, P.ao, 0, ly.o, P.o, 0, n);
    gate_res(P.o, ly.n_attn_post);
    // ---- feed-forward ---------------------------------------------------
    rms_scale(P.x, ly.n_ffn, P.xn);
    ops.proj_shared(enc, P.xn, 0, n,
                    {{&ly.gate, &P.g, 0}, {&ly.up, &P.u, 0}});
    enc.set_function(P.geglu);
    enc.set_buffer(0, P.g);
    enc.set_buffer(1, P.u);
    enc.set_buffer(2, P.g);
    enc.set_constant(3, n * F);
    enc.dispatch({(unsigned)(n * F), 1, 1}, {256, 1, 1});
    ops.proj(enc, P.g, 0, ly.down, P.d, 0, n);
    gate_res(P.d, ly.n_ffn_post);
  }
  rms_scale(P.x, P.n_final, P.xn);
  enc.end();
  _flops.flush(P.stream);
  std::string ge;
  if (!P.stream.commit().wait_ok(&ge)) {
    return fail("t5gemma: the encode failed on the GPU: " + ge);
  }
  out->resize((std::size_t)n * H);
  const auto* y = (const std::uint16_t*)P.xn.contents();
  for (std::size_t i = 0; i < out->size(); ++i) {
    (*out)[i] = relayvsr::from_bf16(y[i]);
  }
  (void)NQ;
  (void)NKV;
  return true;
}

}  // namespace genai
}  // namespace vpipe
