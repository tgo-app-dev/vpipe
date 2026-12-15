#include "generative-models/moss-sfx/metal-moss-sfx-dit.h"

#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/moss-sfx/moss-sfx-protocol.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/weight-set.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>

#pragma clang fp contract(off)

namespace vpipe::genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace {

constexpr const char* kKey = "moss-sfx-dit/f16|";
constexpr int kMmaMinRows = 64;

// attn_steel's parameter block. One per attention, because a command
// buffer reads the buffer when it runs, not when it was encoded.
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

bool
read_json_(const std::filesystem::path& p, FlexData* out)
{
  std::ifstream in(p);
  if (!in) { return false; }
  try {
    *out = FlexData::from_json(in);
  } catch (const std::exception&) {
    return false;
  }
  return out->is_object();
}

int
gi_(const FlexData& o, const char* k, int d)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return d; }
  const FlexData& v = o.as_object().at(k);
  if (v.is_int() || v.is_uint() || v.is_real()) { return (int)v.as_int(d); }
  return d;
}

double
gr_(const FlexData& o, const char* k, double d)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return d; }
  const FlexData& v = o.as_object().at(k);
  if (v.is_int() || v.is_uint() || v.is_real()) { return v.as_real(d); }
  return d;
}

struct Raw {
  SharedBuffer buf;
  int es = 0;
  std::size_t n = 0;
};

bool
read_raw_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
          std::size_t want, Raw* out)
{
  const auto* info = ws.src().info(nm);
  if (info == nullptr) { return false; }
  const std::string& dt = info->dtype;
  const int es = dt == "F32" ? 4 : dt == "F16" ? 2 : dt == "BF16" ? 1 : 0;
  if (es == 0) { return false; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  if (want != 0 && n != want) { return false; }
  out->buf = ws.read(nm, mc, WeightSet::Residency::Copied);
  out->es = es;
  out->n = n;
  return !out->buf.empty() &&
         out->buf.byte_size() >= n * (std::size_t)(es == 4 ? 4 : 2);
}

void
narrow_run_(const Raw& r, std::size_t from, _Float16* dst, std::size_t n)
{
  const void* p = r.buf.contents();
  if (r.es == 4) {
    const float* s = static_cast<const float*>(p) + from;
    for (std::size_t i = 0; i < n; ++i) { dst[i] = (_Float16)s[i]; }
  } else if (r.es == 2) {
    std::memcpy(dst, static_cast<const _Float16*>(p) + from, n * 2);
  } else {
    const auto* s = static_cast<const std::uint16_t*>(p) + from;
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint32_t u = (std::uint32_t)s[i] << 16;
      float f;
      std::memcpy(&f, &u, 4);
      dst[i] = (_Float16)f;
    }
  }
}

void
narrow_(const Raw& r, _Float16* dst)
{
  constexpr std::size_t kChunk = (std::size_t)1 << 20;
  const std::size_t n = r.n;
  const std::size_t chunks = (n + kChunk - 1) / kChunk;
  const Raw* rp = &r;
  dispatch_apply(
      chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
      ^(std::size_t c) {
        const std::size_t a = c * kChunk;
        narrow_run_(*rp, a, dst + a, std::min(n, a + kChunk) - a);
      });
}

SharedBuffer
read_f16_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
          std::size_t want)
{
  Raw r;
  if (!read_raw_(ws, mc, nm, want, &r)) { return {}; }
  SharedBuffer o = mc->make_shared_buffer(r.n * 2);
  if (o.empty()) { return {}; }
  narrow_(r, static_cast<_Float16*>(o.contents()));
  return o;
}

bool
read_f32_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
          std::vector<float>* out, std::size_t want)
{
  Raw r;
  if (!read_raw_(ws, mc, nm, want, &r)) { return false; }
  out->resize(r.n);
  if (r.es == 4) {
    std::memcpy(out->data(), r.buf.contents(), r.n * 4);
  } else {
    std::vector<_Float16> tmp(r.n);
    narrow_(r, tmp.data());
    for (std::size_t i = 0; i < r.n; ++i) { (*out)[i] = (float)tmp[i]; }
  }
  return true;
}

int
fast_group_for_(int K)
{
  int target = 512;
  if (const char* e = std::getenv("VPIPE_I8_FAST_GROUP")) {
    const int v = std::atoi(e);
    if (v == 256 || v == 512 || v == 1024) { target = v; }
  }
  for (int gc : {1024, 512, 256}) {
    if (gc <= target && K % gc == 0) { return gc; }
  }
  return 0;
}

bool
has_(const WeightSet& ws, const std::string& n)
{
  return ws.src().info(n) != nullptr;
}

// Diffusers names first, then the native Wan names the reference
// renames them to. `i` < 0 is a global tensor.
std::string
pick_(const WeightSet& ws, int i, const char* diff, const char* native)
{
  std::string a = diff;
  std::string b = native;
  if (i >= 0) {
    const std::string p = "blocks." + std::to_string(i) + ".";
    a = p + diff;
    b = p + native;
  }
  if (has_(ws, a)) { return a; }
  if (has_(ws, b)) { return b; }
  return {};
}

bool
block_proj_name_(const std::string& n)
{
  auto ends = [&](const char* t) {
    const std::size_t l = std::strlen(t);
    return n.size() >= l && n.compare(n.size() - l, l, t) == 0;
  };
  if (n.rfind("blocks.", 0) != 0) { return false; }
  return ends(".to_q.weight") || ends(".to_k.weight") ||
         ends(".to_v.weight") || ends(".to_out.0.weight") ||
         ends(".q.weight") || ends(".k.weight") || ends(".v.weight") ||
         ends(".o.weight") || ends(".ffn.net.0.proj.weight") ||
         ends(".ffn.net.2.weight") || ends(".ffn.0.weight") ||
         ends(".ffn.2.weight");
}

void
fill_params_(SteelAttnParams* p, int heads, int dh, int qL, int kL,
             bool nax, bool q_head_major, bool kv_head_major)
{
  std::memset(p, 0, sizeof(*p));
  const int bq = nax ? 64 : 32;
  const int bk = nax ? 32 : 16;
  const int dim = heads * dh;
  p->B = 1;
  p->H = heads;
  p->D = dh;
  p->qL = qL;
  p->kL = kL;
  p->gqa_factor = 1;
  p->scale = 1.0f / std::sqrt((float)dh);
  p->NQ = (qL + bq - 1) / bq;
  p->NK = (kL + bk - 1) / bk;
  p->NQ_aligned = qL / bq;
  p->NK_aligned = kL / bk;
  p->qL_rem = qL - p->NQ_aligned * bq;
  p->kL_rem = kL - p->NK_aligned * bk;
  p->qL_off = 0;
  auto lay = [&](std::int64_t* st, int len, bool head_major) {
    if (head_major) {
      st[0] = (std::int64_t)heads * len * dh;
      st[1] = (std::int64_t)len * dh;
      st[2] = dh;
    } else {
      st[0] = (std::int64_t)len * dim;
      st[1] = dh;
      st[2] = dim;
    }
  };
  lay(p->Q_strides, qL, q_head_major);
  lay(p->K_strides, kL, kv_head_major);
  lay(p->V_strides, kL, kv_head_major);
  lay(p->O_strides, qL, /*head_major=*/false);
}

}  // namespace

int
MetalMossSfxDit::effective_i8_tier(int i8_tier, bool matrix_cores)
{
  bool on = i8_tier >= 0;
  if (const char* e = std::getenv("VPIPE_I8_GEMM")) {
    on = std::atoi(e) != 0;
  }
  if (!on || !matrix_cores) { return -1; }
  int t = std::clamp(i8_tier, 0, 3);
  bool rot = t == 2;
  if (const char* e = std::getenv("VPIPE_I8_TIER")) {
    if (std::strcmp(e, "token") == 0 || std::strcmp(e, "2") == 0) {
      t = 2;
    } else if (std::strcmp(e, "fast") == 0 || std::strcmp(e, "1") == 0) {
      t = 1;
    } else if (std::strcmp(e, "accurate") == 0 ||
               std::strcmp(e, "0") == 0) {
      t = 0;
    } else if (std::strcmp(e, "token_plain") == 0 ||
               std::strcmp(e, "plain") == 0 || std::strcmp(e, "3") == 0) {
      t = 3;
    }
  }
  if (const char* e = std::getenv("VPIPE_I8_TOKEN_ROT")) {
    rot = std::atoi(e) != 0;
  }
  if (t >= 2) { return rot ? 2 : 3; }
  return t;
}

const char*
MetalMossSfxDit::i8_tier_name(int tier)
{
  switch (tier) {
    case 0: return "accurate";
    case 1: return "fast";
    case 2: return "token";
    case 3: return "token_plain";
    default: return "off";
  }
}

bool
MetalMossSfxDit::config_from_dir(const std::string& dir, Config* out,
                                 std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  namespace fs = std::filesystem;
  fs::path p = fs::path(dir) / "config.json";
  if (!fs::exists(p)) { p = fs::path(dir) / "transformer" / "config.json"; }
  FlexData fd;
  if (!read_json_(p, &fd)) {
    return fail("no transformer config.json under " + dir);
  }
  Config c = out != nullptr ? *out : Config{};
  c.dim = gi_(fd, "dim", c.dim);
  c.ffn_dim = gi_(fd, "ffn_dim", c.ffn_dim);
  c.heads = gi_(fd, "num_heads", c.heads);
  c.layers = gi_(fd, "num_layers", c.layers);
  c.in_dim = gi_(fd, "in_dim", c.in_dim);
  c.out_dim = gi_(fd, "out_dim", c.out_dim);
  c.text_dim = gi_(fd, "text_dim", c.text_dim);
  c.freq_dim = gi_(fd, "freq_dim", c.freq_dim);
  c.eps = (float)gr_(fd, "eps", c.eps);
  if (c.heads <= 0 || c.dim % c.heads != 0 || c.head_dim() != 128) {
    return fail("the audio DiT's head dim is not 128");
  }
  if (c.layers <= 0 || c.ffn_dim <= 0 || c.in_dim <= 0 || c.out_dim <= 0 ||
      c.text_dim <= 0 || c.freq_dim <= 0 || (c.freq_dim % 2) != 0) {
    return fail("the audio DiT config is incomplete");
  }
  if (out != nullptr) { *out = c; }
  return true;
}

std::size_t
MetalMossSfxDit::transformer_weight_bytes(const std::string& root,
                                          int effective_tier)
{
  namespace fs = std::filesystem;
  fs::path dir = root;
  if (fs::exists(fs::path(root) / "transformer")) {
    dir = fs::path(root) / "transformer";
  }
  auto wts = MetalLlamaWeights::open_model(dir.string());
  if (!wts.has_value()) { return 0; }
  std::size_t b = 0;
  for (const std::string& nm : wts->tensor_names()) {
    const auto* ti = wts->info(nm);
    if (ti == nullptr) { continue; }
    std::size_t n = 1;
    for (auto d : ti->shape) { n *= (std::size_t)d; }
    if (effective_tier >= 1 && ti->shape.size() == 2 &&
        block_proj_name_(nm)) {
      const int N = (int)ti->shape[0];
      const int K = (int)ti->shape[1];
      const int gc = effective_tier >= 2 ? I8GemmContext::kTokenGroup
                                         : fast_group_for_(K);
      if (gc > 0) {
        b += n + I8GemmContext::fast_scale_bytes(N, K, gc);
        continue;
      }
    }
    b += n * 2;
  }
  return b;
}

MetalMossSfxDit::~MetalMossSfxDit() = default;

std::unique_ptr<MetalMossSfxDit>
MetalMossSfxDit::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                      const Config& cfg, std::string* err)
{
  auto m = std::unique_ptr<MetalMossSfxDit>(new MetalMossSfxDit());
  if (!m->init_(ws, mc, cfg, err)) { return nullptr; }
  return m;
}

bool
MetalMossSfxDit::init_(const std::shared_ptr<WeightSet>& ws,
                       MetalCompute* mc, const Config& cfg, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (!ws || mc == nullptr) { return fail("no weights or metal device"); }
  _ws = ws;
  _mc = mc;
  _cfg = cfg;
  WeightSet& w = *ws;
  const int D = cfg.dim;
  const int F = cfg.ffn_dim;
  const int TD = cfg.text_dim;
  const int FD = cfg.freq_dim;

  {
    auto i8 = std::make_unique<I8GemmContext>(mc, cfg.i8_tier >= 0,
                                              /*bf16=*/false);
    i8->set_tier(cfg.i8_tier >= 2   ? I8GemmContext::Tier::kToken
                 : cfg.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                    : I8GemmContext::Tier::kAccurate);
    i8->set_token_rotation(cfg.i8_tier == 2);
    i8->set_autotune(cfg.autotune);
    if (i8->enabled()) {
      _i8 = std::move(i8);
      _i8_tier = _i8->tier() == I8GemmContext::Tier::kAccurate ? 0
                 : _i8->tier() == I8GemmContext::Tier::kFast   ? 1
                 : _i8->token_rotated()                        ? 2
                                                               : 3;
      // Held layouts win at any row count. Accurate keeps the floor:
      // it re-quantizes the weight per call, and under 1024 rows that
      // lost to f16 on the shapes this DiT runs.
      if (_i8_tier >= 1) { _i8->set_min_rows(1); }
    }
  }

  auto f16 = [&](const std::string& nm, std::size_t want) -> SharedBuffer {
    return w.derived(std::string(kKey) + nm, [&]() -> SharedBuffer {
      return read_f16_(w, mc, nm, want);
    });
  };
  auto proj = [&](const std::string& nm, int N, int K) -> Proj {
    Proj p;
    p.n = N;
    p.k = K;
    const int gc = _i8_tier >= 1 && _i8 ? _i8->fast_group(K) : 0;
    if (gc == 0) {
      p.w = f16(nm, (std::size_t)N * K);
      return p;
    }
    const std::size_t cb = (std::size_t)N * K;
    const std::size_t sb = I8GemmContext::fast_scale_bytes(N, K, gc);
    SharedBuffer both = w.derived(
        std::string(kKey) + _i8->layout_tag(gc) + "|" + nm,
        [&]() -> SharedBuffer {
          SharedBuffer f = read_f16_(w, mc, nm, cb);
          SharedBuffer out = mc->make_shared_buffer(cb + sb);
          if (f.empty() || out.empty()) { return {}; }
          CommandStream& st = stream_();
          bool ok = false;
          {
            ComputeEncoder e = st.begin_compute();
            ok = _i8->encode_quant_fast(e, f, out.subview(0, cb),
                                        out.subview(cb, sb), gc, N, K);
          }
          return ok && st.commit().wait_ok(nullptr) ? std::move(out)
                                                    : SharedBuffer{};
        });
    if (!both.empty()) {
      p.gc = gc;
      p.codes = both.subview(0, cb);
      p.scales = both.subview(cb, sb);
    }
    return p;
  };
  auto need = [&](const SharedBuffer& b, const std::string& nm) -> bool {
    if (!b.empty()) { return true; }
    fail("missing or wrong-shaped tensor " + nm);
    return false;
  };

  _blocks.resize((std::size_t)cfg.layers);
  _mod_h.resize((std::size_t)cfg.layers);
  for (int i = 0; i < cfg.layers; ++i) {
    Block& b = _blocks[(std::size_t)i];
    const std::string iq = pick_(w, i, "attn1.to_q.weight",
                                 "self_attn.q.weight");
    const std::string ik = pick_(w, i, "attn1.to_k.weight",
                                 "self_attn.k.weight");
    const std::string iv = pick_(w, i, "attn1.to_v.weight",
                                 "self_attn.v.weight");
    const std::string io = pick_(w, i, "attn1.to_out.0.weight",
                                 "self_attn.o.weight");
    const std::string cq = pick_(w, i, "attn2.to_q.weight",
                                 "cross_attn.q.weight");
    const std::string ck = pick_(w, i, "attn2.to_k.weight",
                                 "cross_attn.k.weight");
    const std::string cv = pick_(w, i, "attn2.to_v.weight",
                                 "cross_attn.v.weight");
    const std::string co = pick_(w, i, "attn2.to_out.0.weight",
                                 "cross_attn.o.weight");
    const std::string f0 = pick_(w, i, "ffn.net.0.proj.weight",
                                 "ffn.0.weight");
    const std::string f2 = pick_(w, i, "ffn.net.2.weight", "ffn.2.weight");
    if (iq.empty() || ik.empty() || iv.empty() || io.empty() ||
        cq.empty() || ck.empty() || cv.empty() || co.empty() ||
        f0.empty() || f2.empty()) {
      return fail("block " + std::to_string(i) +
                  " is missing a projection");
    }
    auto bias_of = [](std::string n) {
      const std::string suf = ".weight";
      if (n.size() >= suf.size() &&
          n.compare(n.size() - suf.size(), suf.size(), suf) == 0) {
        n.resize(n.size() - suf.size());
        n += ".bias";
      }
      return n;
    };
    b.q = proj(iq, D, D);
    b.k = proj(ik, D, D);
    b.v = proj(iv, D, D);
    b.o = proj(io, D, D);
    b.cq = proj(cq, D, D);
    b.ck = proj(ck, D, D);
    b.cv = proj(cv, D, D);
    b.co = proj(co, D, D);
    b.ff0 = proj(f0, F, D);
    b.ff2 = proj(f2, D, F);
    b.q_b = f16(bias_of(iq), (std::size_t)D);
    b.k_b = f16(bias_of(ik), (std::size_t)D);
    b.v_b = f16(bias_of(iv), (std::size_t)D);
    b.o_b = f16(bias_of(io), (std::size_t)D);
    b.cq_b = f16(bias_of(cq), (std::size_t)D);
    b.ck_b = f16(bias_of(ck), (std::size_t)D);
    b.cv_b = f16(bias_of(cv), (std::size_t)D);
    b.co_b = f16(bias_of(co), (std::size_t)D);
    b.ff0_b = f16(bias_of(f0), (std::size_t)F);
    b.ff2_b = f16(bias_of(f2), (std::size_t)D);
    const std::string nq = pick_(w, i, "attn1.norm_q.weight",
                                 "self_attn.norm_q.weight");
    const std::string nk = pick_(w, i, "attn1.norm_k.weight",
                                 "self_attn.norm_k.weight");
    const std::string cnq = pick_(w, i, "attn2.norm_q.weight",
                                  "cross_attn.norm_q.weight");
    const std::string cnk = pick_(w, i, "attn2.norm_k.weight",
                                  "cross_attn.norm_k.weight");
    const std::string n3 = pick_(w, i, "norm2.weight", "norm3.weight");
    const std::string n3b = pick_(w, i, "norm2.bias", "norm3.bias");
    const std::string mod = pick_(w, i, "scale_shift_table", "modulation");
    if (nq.empty() || nk.empty() || cnq.empty() || cnk.empty() ||
        n3.empty() || n3b.empty() || mod.empty()) {
      return fail("block " + std::to_string(i) + " is missing a norm");
    }
    b.nq = f16(nq, (std::size_t)D);
    b.nk = f16(nk, (std::size_t)D);
    b.cnq = f16(cnq, (std::size_t)D);
    b.cnk = f16(cnk, (std::size_t)D);
    b.n3w = f16(n3, (std::size_t)D);
    b.n3b = f16(n3b, (std::size_t)D);
    if (!read_f32_(w, mc, mod, &_mod_h[(std::size_t)i],
                   (std::size_t)6 * D)) {
      return fail("block " + std::to_string(i) +
                  " modulation has the wrong shape");
    }
    if (b.q.empty() || b.k.empty() || b.v.empty() || b.o.empty() ||
        b.cq.empty() || b.ck.empty() || b.cv.empty() || b.co.empty() ||
        b.ff0.empty() || b.ff2.empty()) {
      return fail("block " + std::to_string(i) +
                  " projection has the wrong shape");
    }
    if (!need(b.q_b, bias_of(iq)) || !need(b.nq, nq) || !need(b.n3w, n3) ||
        !need(b.n3b, n3b) || !need(b.ff0_b, bias_of(f0)) ||
        !need(b.ff2_b, bias_of(f2))) {
      return false;
    }
  }

  const std::string pw = pick_(w, -1, "patch_embedding.weight",
                               "patch_embedding.weight");
  const std::string pb = pick_(w, -1, "patch_embedding.bias",
                               "patch_embedding.bias");
  const std::string t1 = pick_(
      w, -1, "condition_embedder.text_embedder.linear_1.weight",
      "text_embedding.0.weight");
  const std::string t1b = pick_(
      w, -1, "condition_embedder.text_embedder.linear_1.bias",
      "text_embedding.0.bias");
  const std::string t2 = pick_(
      w, -1, "condition_embedder.text_embedder.linear_2.weight",
      "text_embedding.2.weight");
  const std::string t2b = pick_(
      w, -1, "condition_embedder.text_embedder.linear_2.bias",
      "text_embedding.2.bias");
  const std::string e1 = pick_(
      w, -1, "condition_embedder.time_embedder.linear_1.weight",
      "time_embedding.0.weight");
  const std::string e1b = pick_(
      w, -1, "condition_embedder.time_embedder.linear_1.bias",
      "time_embedding.0.bias");
  const std::string e2 = pick_(
      w, -1, "condition_embedder.time_embedder.linear_2.weight",
      "time_embedding.2.weight");
  const std::string e2b = pick_(
      w, -1, "condition_embedder.time_embedder.linear_2.bias",
      "time_embedding.2.bias");
  const std::string tp = pick_(w, -1, "condition_embedder.time_proj.weight",
                               "time_projection.1.weight");
  const std::string tpb = pick_(w, -1, "condition_embedder.time_proj.bias",
                                "time_projection.1.bias");
  const std::string hw = pick_(w, -1, "proj_out.weight", "head.head.weight");
  const std::string hb = pick_(w, -1, "proj_out.bias", "head.head.bias");
  const std::string hm = pick_(w, -1, "scale_shift_table",
                               "head.modulation");
  if (pw.empty() || t1.empty() || t2.empty() || e1.empty() || e2.empty() ||
      tp.empty() || hw.empty() || hm.empty()) {
    return fail("the audio DiT is missing a global projection");
  }
  // The block tables are also named scale_shift_table. The global one
  // is the head's, and pick_ for i < 0 does not prefix "blocks.".
  // These GEMMs are small (the text context is 512 rows, the patch K
  // is 128). They stay f16 at every int8 tier.
  auto as_f16 = [&](const std::string& nm, int N, int K) -> Proj {
    Proj p;
    p.n = N;
    p.k = K;
    p.w = f16(nm, (std::size_t)N * K);
    return p;
  };
  _patch = as_f16(pw, D, cfg.in_dim);
  _patch_b = f16(pb, (std::size_t)D);
  _text1 = as_f16(t1, D, TD);
  _text1_b = f16(t1b, (std::size_t)D);
  _text2 = as_f16(t2, D, D);
  _text2_b = f16(t2b, (std::size_t)D);
  _head = as_f16(hw, cfg.out_dim, D);
  _head_b = f16(hb, (std::size_t)cfg.out_dim);
  if (_patch.empty() || _text1.empty() || _text2.empty() || _head.empty() ||
      !need(_patch_b, pb) || !need(_text1_b, t1b) ||
      !need(_text2_b, t2b) || !need(_head_b, hb)) {
    return false;
  }
  if (!read_f32_(w, mc, e1, &_tw1, (std::size_t)D * FD) ||
      !read_f32_(w, mc, e1b, &_tb1, (std::size_t)D) ||
      !read_f32_(w, mc, e2, &_tw2, (std::size_t)D * D) ||
      !read_f32_(w, mc, e2b, &_tb2, (std::size_t)D) ||
      !read_f32_(w, mc, tp, &_tpw, (std::size_t)6 * D * D) ||
      !read_f32_(w, mc, tpb, &_tpb, (std::size_t)6 * D) ||
      !read_f32_(w, mc, hm, &_head_mod_h, (std::size_t)2 * D)) {
    return fail("the time embedding or the head modulation is missing");
  }

  _lib_gemm = mc->load_library("dense_gemm");
  _lib_elt = mc->load_library("llm_elementwise");
  _lib_rope = mc->load_library("rope");
  _fn_gemm = _lib_gemm.function("dense_gemm_t_f16");
  _fn_gemm_bm64 = _lib_gemm.function("dense_gemm_t_bm64_f16");
  _fn_gemm_bm64bn64 = _lib_gemm.function("dense_gemm_t_bm64bn64_f16");
  _fn_bias = _lib_elt.function("bias_add_rows_f16");
  _fn_add = _lib_elt.function("residual_add_f16");
  _fn_gelu = _lib_elt.function("gelu_tanh_ff_f16");
  _fn_gate = _lib_elt.function("gated_residual_f16");
  _fn_ln_mod = _lib_elt.function("layernorm_modulate_f16");
  _fn_ln_aff = _lib_elt.function("layer_norm_affine_f16");
  _lib_rms = mc->load_library("rms_norm");
  _fn_rms = _lib_rms.function("rms_norm_f16");
  _fn_rope = _lib_rope.function("transpose_rope_pair_ftab_f16");
  if (!_fn_gemm.valid() || !_fn_bias.valid() || !_fn_add.valid() ||
      !_fn_gelu.valid() || !_fn_gate.valid() || !_fn_ln_mod.valid() ||
      !_fn_ln_aff.valid() || !_fn_rms.valid() || !_fn_rope.valid()) {
    return fail("an audio DiT kernel did not resolve");
  }
  if (mc->supports_matrix_cores()) {
    if (std::getenv("VPIPE_MOSS_SFX_NO_MMA2") == nullptr) {
      _lib_mma = mc->load_library("dense_gemm_mma");
      _fn_mma = _lib_mma.function("dense_gemm_mma_t_n128_f16");
      _fn_mma_deep = _lib_mma.function("dense_gemm_mma_t_n128x256_f16");
      _use_mma = _fn_mma.valid() && _fn_mma_deep.valid();
    }
    if (std::getenv("VPIPE_MOSS_SFX_NO_NAX_ATTN") == nullptr) {
      _lib_attn = mc->load_library("attn_steel_nax");
      _use_nax = _lib_attn.valid();
    }
  }
  if (!_use_nax) { _lib_attn = mc->load_library("attn_steel"); }
  if (!_lib_attn.valid() || !_fn_rope.valid() || !_fn_rms.valid()) {
    return fail("attention or RoPE did not load");
  }
  _mod_gpu.resize((std::size_t)cfg.layers);
  for (int i = 0; i < cfg.layers; ++i) {
    _mod_gpu[(std::size_t)i] =
        mc->make_shared_buffer((std::size_t)6 * D * 2);
    if (_mod_gpu[(std::size_t)i].empty()) {
      return fail("the modulation table did not allocate");
    }
  }
  return true;
}

std::size_t
MetalMossSfxDit::resident_bytes() const
{
  std::size_t b = 0;
  auto addp = [&](const Proj& p) { b += p.bytes(); };
  auto addb = [&](const SharedBuffer& s) { b += s.byte_size(); };
  for (const Block& k : _blocks) {
    addp(k.q); addp(k.k); addp(k.v); addp(k.o);
    addp(k.cq); addp(k.ck); addp(k.cv); addp(k.co);
    addp(k.ff0); addp(k.ff2);
    addb(k.q_b); addb(k.k_b); addb(k.v_b); addb(k.o_b);
    addb(k.cq_b); addb(k.ck_b); addb(k.cv_b); addb(k.co_b);
    addb(k.nq); addb(k.nk); addb(k.cnq); addb(k.cnk);
    addb(k.ff0_b); addb(k.ff2_b); addb(k.n3w); addb(k.n3b);
  }
  addp(_patch); addp(_text1); addp(_text2); addp(_head);
  addb(_patch_b); addb(_text1_b); addb(_text2_b); addb(_head_b);
  for (const SharedBuffer& m : _mod_gpu) { addb(m); }
  b += (_tw1.size() + _tb1.size() + _tw2.size() + _tb2.size() +
        _tpw.size() + _tpb.size() + _head_mod_h.size()) * 4;
  for (const auto& m : _mod_h) { b += m.size() * 4; }
  return b;
}

std::size_t
MetalMossSfxDit::plan_scratch_bytes(const Config& c, int i8_tier)
{
  const int T = moss_sfx::latent_frames(moss_sfx::kDefaultHop);
  const int D = c.dim;
  const int S = c.text_len;
  const int F = c.ffn_dim;
  std::size_t e = 0;
  auto add = [&](std::size_t n) { e += n * 2; };
  add((std::size_t)T * c.in_dim);
  add((std::size_t)T * D * 9);
  add((std::size_t)T * F);
  add((std::size_t)S * c.text_dim);
  add((std::size_t)S * D);
  add((std::size_t)S * D);
  add((std::size_t)T * c.out_dim);
  add((std::size_t)(6 + 2) * D);
  e += (std::size_t)T * D * 4 * 2;
  e += sizeof(SteelAttnParams) * 2;
  if (i8_tier >= 0) {
    e += I8GemmContext::forward_bytes_bound(T, std::max(D, F), F, F,
                                            i8_tier == 0);
  }
  if (i8_tier >= 1) { e += (std::size_t)F * D * 2; }
  return e;
}

std::size_t
MetalMossSfxDit::scratch_bytes() const
{
  return plan_scratch_bytes(_cfg, _i8_tier);
}

CommandStream&
MetalMossSfxDit::stream_()
{
  static const bool fresh =
      std::getenv("VPIPE_MOSS_SFX_FRESH_STREAMS") != nullptr;
  if (fresh || !_stream.valid()) { _stream = _mc->make_command_stream(); }
  return _stream;
}

bool
MetalMossSfxDit::ensure_(int frames)
{
  if (frames <= _scratch_T) { return true; }
  const int D = _cfg.dim;
  const int F = _cfg.ffn_dim;
  const int S = _cfg.text_len;
  const int Ci = _cfg.in_dim;
  const int Co = _cfg.out_dim;
  auto mk = [&](std::size_t n) { return _mc->make_shared_buffer(n * 2); };
  _xin = mk((std::size_t)frames * Ci);
  _x = mk((std::size_t)frames * D);
  _n = mk((std::size_t)frames * D);
  _q = mk((std::size_t)frames * D);
  // Cross-attention keys are the text context, which can be longer
  // than a short latent a test asks for.
  const int kv_rows = std::max(frames, S);
  _k = mk((std::size_t)kv_rows * D);
  _v = mk((std::size_t)kv_rows * D);
  _qh = mk((std::size_t)frames * D);
  _kh = mk((std::size_t)frames * D);
  _att = mk((std::size_t)frames * D);
  _tmp = mk((std::size_t)frames * D);
  _ff = mk((std::size_t)frames * F);
  _raw = mk((std::size_t)S * _cfg.text_dim);
  _ctx = mk((std::size_t)S * D);
  _th = mk((std::size_t)S * D);
  _yout = mk((std::size_t)frames * Co);
  _mod = mk((std::size_t)6 * D);
  _hmod = mk((std::size_t)2 * D);
  _rcos = _mc->make_shared_buffer((std::size_t)frames * D * 4);
  _rsin = _mc->make_shared_buffer((std::size_t)frames * D * 4);
  _ap_self = _mc->make_shared_buffer(sizeof(SteelAttnParams));
  _ap_cross = _mc->make_shared_buffer(sizeof(SteelAttnParams));
  for (const SharedBuffer* s : {&_xin, &_x, &_n, &_q, &_k, &_v, &_qh, &_kh,
                                &_att, &_tmp, &_ff, &_raw, &_ctx, &_th,
                                &_yout, &_mod, &_hmod, &_rcos, &_rsin,
                                &_ap_self, &_ap_cross}) {
    if (s->empty()) {
      _scratch_T = 0;
      return false;
    }
  }
  _scratch_T = frames;
  _spec_T = 0;
  return true;
}

bool
MetalMossSfxDit::specialize_(int T)
{
  if (_spec_T == T) { return true; }
  const int H = _cfg.heads;
  const int Dh = _cfg.head_dim();
  const int S = _cfg.text_len;
  const int bq = _use_nax ? 64 : 32;
  const int bk = _use_nax ? 32 : 16;
  auto* c = static_cast<float*>(_rcos.contents());
  auto* s = static_cast<float*>(_rsin.contents());
  std::vector<double> inv((std::size_t)Dh / 2);
  for (int i = 0; i < Dh / 2; ++i) {
    inv[(std::size_t)i] = std::pow(10000.0, -(double)(2 * i) / (double)Dh);
  }
  for (int t = 0; t < T; ++t) {
    for (int i = 0; i < Dh / 2; ++i) {
      const double a = (double)t * inv[(std::size_t)i];
      const std::size_t o = (std::size_t)t * Dh + (std::size_t)(2 * i);
      c[o] = (float)std::cos(a);
      s[o] = (float)std::sin(a);
    }
  }
  auto* ps = static_cast<SteelAttnParams*>(_ap_self.contents());
  auto* pc = static_cast<SteelAttnParams*>(_ap_cross.contents());
  // Self-attention: Q and K are head-major after RoPE, V stays
  // token-major. Cross-attention is token-major on every operand.
  fill_params_(ps, H, Dh, T, T, _use_nax, true, true);
  // V of self-attention is token-major. fill_params_ set K and V alike,
  // so correct V (and only V).
  {
    const int dim = H * Dh;
    ps->V_strides[0] = (std::int64_t)T * dim;
    ps->V_strides[1] = Dh;
    ps->V_strides[2] = dim;
  }
  fill_params_(pc, H, Dh, T, S, _use_nax, false, false);
  const char* fname = _use_nax ? "attn_steel_nax_h_bd128"
                               : "attn_steel_h_bd128";
  auto spec = [&](int qL, int kL) {
    metal_compute::FunctionConstants fc;
    fc.set_bool(200, (qL % bq) == 0).set_bool(201, (kL % bk) == 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false);
    return _lib_attn.function(fname, fc);
  };
  _fn_attn_self = spec(T, T);
  _fn_attn_cross = spec(T, S);
  if (!_fn_attn_self.valid() || !_fn_attn_cross.valid()) { return false; }
  _spec_T = T;
  return true;
}

void
MetalMossSfxDit::time_mod_(float timestep, std::vector<float>* t_emb,
                           std::vector<float>* t_mod) const
{
  const int D = _cfg.dim;
  const int H = _cfg.freq_dim / 2;
  std::vector<float> f((std::size_t)_cfg.freq_dim);
  for (int i = 0; i < H; ++i) {
    const double inv = std::pow(10000.0, -(double)i / (double)H);
    const double ang = (double)timestep * inv;
    f[(std::size_t)i] = (float)std::cos(ang);
    f[(std::size_t)(H + i)] = (float)std::sin(ang);
  }
  auto linear = [](const float* w, const float* b, const float* x, int N,
                   int K, float* y, bool silu) {
    for (int o = 0; o < N; ++o) {
      double acc = (double)b[o];
      const float* wr = w + (std::size_t)o * K;
      for (int i = 0; i < K; ++i) { acc += (double)wr[i] * (double)x[i]; }
      float v = (float)acc;
      if (silu) { v = v / (1.0f + std::exp(-v)); }
      y[o] = v;
    }
  };
  std::vector<float> h((std::size_t)D), h2((std::size_t)D);
  linear(_tw1.data(), _tb1.data(), f.data(), D, _cfg.freq_dim, h.data(),
         true);
  t_emb->resize((std::size_t)D);
  linear(_tw2.data(), _tb2.data(), h.data(), D, D, t_emb->data(), false);
  for (int i = 0; i < D; ++i) {
    const float v = (*t_emb)[(std::size_t)i];
    h2[(std::size_t)i] = v / (1.0f + std::exp(-v));
  }
  t_mod->resize((std::size_t)6 * D);
  linear(_tpw.data(), _tpb.data(), h2.data(), 6 * D, D, t_mod->data(),
         false);
}

void
MetalMossSfxDit::dense_gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                             std::size_t xe, const SharedBuffer& w,
                             const SharedBuffer* bias, const SharedBuffer& y,
                             std::size_t ye, int M, int N, int K)
{
  if (_use_mma && M >= kMmaMinRows && N >= 16 && M <= mma_row_band(N, K)) {
    const bool wide = mma_use_wide_tile(N, K);
    const int RN = wide ? 256 : 128;
    ++_mma_gemms;
    enc.set_function(wide ? _fn_mma_deep : _fn_mma);
    enc.set_buffer(0, x, xe * 2);
    enc.set_buffer(1, w);
    enc.set_buffer(2, w);
    enc.set_buffer(3, y, ye * 2);
    enc.set_constant(4, K);
    enc.set_constant(5, N);
    enc.set_constant(6, M);
    enc.set_constant(7, 0);
    enc.dispatch({(unsigned)(((N + RN - 1) / RN) * 256),
                  (unsigned)((M + 127) / 128), 1}, {256, 1, 1});
    if (bias != nullptr) {
      const std::uint32_t total = (std::uint32_t)((std::size_t)M * N);
      enc.set_function(_fn_bias);
      enc.set_buffer(0, y, ye * 2);
      enc.set_buffer(1, *bias);
      enc.set_constant(2, N);
      enc.set_constant(3, total);
      enc.dispatch({total, 1, 1}, {256, 1, 1});
    }
    return;
  }
  int bm = 32, bn = 32;
  const metal_compute::ComputeFunction* fn = &_fn_gemm;
  if (M >= 128) {
    bm = 64;
    if (N >= 64) {
      fn = &_fn_gemm_bm64bn64;
      bn = 64;
    } else {
      fn = &_fn_gemm_bm64;
    }
  }
  enc.set_function(*fn);
  enc.set_buffer(0, x, xe * 2);
  enc.set_buffer(1, w);
  enc.set_buffer(2, bias != nullptr ? *bias : w);
  enc.set_buffer(3, y, ye * 2);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, bias != nullptr ? 1 : 0);
  enc.dispatch({(unsigned)(((N + bn - 1) / bn) * 32),
                (unsigned)(((M + bm - 1) / bm) * 2), 2}, {32, 2, 2});
}

bool
MetalMossSfxDit::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                       std::size_t xe, const Proj& w,
                       const SharedBuffer* bias, const SharedBuffer& y,
                       std::size_t ye, int M)
{
  const int N = w.n, K = w.k;
  _flops.gemm(M, N, K);
  const SharedBuffer nob;
  if (w.gc != 0) {
    if (_i8->gemm_fast(enc, x, xe, w.codes, w.scales, w.gc,
                       bias != nullptr ? *bias : nob, y, ye, M, N, K)) {
      ++_i8_gemms;
      return true;
    }
    if (_wdeq.empty()) {
      std::size_t widest = (std::size_t)_cfg.ffn_dim * _cfg.dim;
      _wdeq = _mc->make_shared_buffer(widest * 2);
      if (_wdeq.empty()) { return false; }
    }
    if (!_i8->encode_dequant_fast(enc, w.codes, w.scales, w.gc, _wdeq, N,
                                  K)) {
      return false;
    }
    ++_i8_deq_gemms;
    dense_gemm_(enc, x, xe, _wdeq, bias, y, ye, M, N, K);
    return true;
  }
  if (_i8 && _i8->gemm(enc, x, xe, w.w, bias != nullptr ? *bias : nob, y,
                       ye, M, N, K)) {
    ++_i8_gemms;
    return true;
  }
  dense_gemm_(enc, x, xe, w.w, bias, y, ye, M, N, K);
  return true;
}

bool
MetalMossSfxDit::forward(const std::vector<float>& x, float timestep,
                         const std::vector<float>& context,
                         std::vector<float>* y, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  const int C = _cfg.in_dim;
  const int D = _cfg.dim;
  const int H = _cfg.heads;
  const int Dh = _cfg.head_dim();
  const int S = _cfg.text_len;
  const int TD = _cfg.text_dim;
  const int Co = _cfg.out_dim;
  if (y == nullptr || C <= 0 || x.size() % (std::size_t)C != 0) {
    return fail("a state of the wrong size");
  }
  const int T = (int)(x.size() / (std::size_t)C);
  if (T <= 0 || context.size() != (std::size_t)S * (std::size_t)TD) {
    return fail("the text context has the wrong size");
  }
  if ((int)_mod_gpu.size() != _cfg.layers) {
    return fail("the audio DiT is not loaded");
  }
  if (!ensure_(T)) { return fail("DiT scratch allocation failed"); }
  if (!specialize_(T)) { return fail("attention did not specialise"); }

  std::vector<float> t_emb, t_mod;
  time_mod_(timestep, &t_emb, &t_mod);
  auto put = [](SharedBuffer& b, const float* s, std::size_t n) {
    auto* d = static_cast<_Float16*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = (_Float16)s[i]; }
  };
  std::vector<float> mix((std::size_t)6 * D);
  for (int i = 0; i < _cfg.layers; ++i) {
    const float* table = _mod_h[(std::size_t)i].data();
    for (int j = 0; j < 6 * D; ++j) {
      mix[(std::size_t)j] = table[j] + t_mod[(std::size_t)j];
    }
    put(_mod_gpu[(std::size_t)i], mix.data(), mix.size());
  }
  std::vector<float> hm((std::size_t)2 * D);
  for (int c = 0; c < D; ++c) {
    const float te = t_emb[(std::size_t)c];
    hm[(std::size_t)c] = _head_mod_h[(std::size_t)c] + te;
    hm[(std::size_t)(D + c)] = _head_mod_h[(std::size_t)(D + c)] + te;
  }
  put(_hmod, hm.data(), hm.size());

  auto* xin = static_cast<_Float16*>(_xin.contents());
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < C; ++c) {
      xin[(std::size_t)t * C + c] = (_Float16)x[(std::size_t)c * T + t];
    }
  }
  auto* raw = static_cast<_Float16*>(_raw.contents());
  for (std::size_t i = 0; i < context.size(); ++i) {
    raw[i] = (_Float16)context[i];
  }

  const int bq = _use_nax ? 64 : 32;
  const float eps = _cfg.eps;
  const unsigned nqb = (unsigned)((T + bq - 1) / bq);
  if (_i8) { _i8->tune_pending(_mc); }
  _flops.begin();
  _i8_gemms = 0;
  _i8_deq_gemms = 0;
  bool routed = true;
  CommandStream& st = stream_();
  {
    ComputeEncoder enc = st.begin_compute();
    auto rms = [&](const SharedBuffer& src, const SharedBuffer& w,
                   const SharedBuffer& dst, int rows) {
      enc.set_function(_fn_rms);
      enc.set_buffer(0, src);
      enc.set_buffer(1, w);
      enc.set_buffer(2, dst);
      enc.set_constant(3, D);
      enc.set_constant(4, eps);
      enc.dispatch({512, (unsigned)rows, 1}, {512, 1, 1});
    };
    auto ln_mod = [&](const SharedBuffer& src, const SharedBuffer& m,
                      std::size_t scale_off, std::size_t shift_off,
                      int rows) {
      enc.set_function(_fn_ln_mod);
      enc.set_buffer(0, src);
      enc.set_buffer(1, m, scale_off * 2);
      enc.set_buffer(2, m, shift_off * 2);
      enc.set_buffer(3, _n);
      enc.set_constant(4, D);
      enc.set_constant(5, eps);
      enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
    };
    auto gate = [&](const SharedBuffer& g, std::size_t goff,
                    const SharedBuffer& sub) {
      const int n = T * D;
      enc.set_function(_fn_gate);
      enc.set_buffer(0, _x);
      enc.set_buffer(1, g, goff * 2);
      enc.set_buffer(2, sub);
      enc.set_constant(3, D);
      enc.set_constant(4, n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    };
    auto add = [&](int n) {
      enc.set_function(_fn_add);
      enc.set_buffer(0, _x);
      enc.set_buffer(1, _tmp);
      enc.set_buffer(2, _x);
      enc.set_constant(3, n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    };
    auto gelu = [&](const SharedBuffer& buf, int n) {
      enc.set_function(_fn_gelu);
      enc.set_buffer(0, buf);
      enc.set_buffer(1, buf);
      enc.set_constant(2, n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    };
    auto rope = [&](const SharedBuffer& in, const SharedBuffer& out) {
      enc.set_function(_fn_rope);
      enc.set_buffer(0, in);
      enc.set_buffer(1, out);
      enc.set_buffer(2, _rcos);
      enc.set_buffer(3, _rsin);
      enc.set_constant(4, H);
      enc.set_constant(5, T);
      enc.set_constant(6, Dh);
      enc.dispatch({(unsigned)(Dh / 2), (unsigned)T, (unsigned)H},
                   {32, 1, 1});
    };
    auto attend = [&](bool self_attn) {
      enc.set_function(self_attn ? _fn_attn_self : _fn_attn_cross);
      enc.set_buffer(0, self_attn ? _qh : _q);
      enc.set_buffer(1, self_attn ? _kh : _k);
      enc.set_buffer(2, _v);
      enc.set_buffer(3, _att);
      enc.set_buffer(4, self_attn ? _ap_self : _ap_cross);
      enc.dispatch({32u * nqb, 4u * (unsigned)H, 1}, {32, 4, 1});
      const long long kL = self_attn ? T : S;
      _flops.attention(H, (long long)T * kL, Dh);
    };
    // Several linears over one activation share its int8 quant.
    auto fans = [&](const SharedBuffer& src, int rows,
                    const std::vector<const Proj*>& ws,
                    const std::vector<const SharedBuffer*>& bs,
                    const std::vector<const SharedBuffer*>& ys) {
      const Proj& a = *ws[0];
      bool share = _i8 && a.gc != 0 && _i8->fast_accepts(rows, a.n, a.k);
      for (const Proj* w : ws) {
        share = share && w->gc == a.gc && w->k == a.k;
      }
      if (share && _i8->quantize_fast(enc, src, 0, rows, a.k, a.gc)) {
        for (std::size_t i = 0; i < ws.size(); ++i) {
          const Proj& w = *ws[i];
          _flops.gemm(rows, w.n, w.k);
          if (!_i8->gemm_fast_quantized(enc, w.codes, w.scales, w.gc,
                                        *bs[i], *ys[i], 0, rows, w.n,
                                        w.k)) {
            return false;
          }
          ++_i8_gemms;
        }
        return true;
      }
      bool ok = true;
      for (std::size_t i = 0; i < ws.size(); ++i) {
        ok = gemm_(enc, src, 0, *ws[i], bs[i], *ys[i], 0, rows) && ok;
      }
      return ok;
    };

    routed &= gemm_(enc, _raw, 0, _text1, &_text1_b, _th, 0, S);
    gelu(_th, S * D);
    routed &= gemm_(enc, _th, 0, _text2, &_text2_b, _ctx, 0, S);
    routed &= gemm_(enc, _xin, 0, _patch, &_patch_b, _x, 0, T);

    for (int i = 0; i < _cfg.layers; ++i) {
      const Block& b = _blocks[(std::size_t)i];
      const SharedBuffer& mod = _mod_gpu[(std::size_t)i];
      // shift, scale, gate, then the same three for the MLP.
      ln_mod(_x, mod, (std::size_t)D, 0, T);
      routed &= fans(_n, T, {&b.q, &b.k, &b.v},
                     {&b.q_b, &b.k_b, &b.v_b}, {&_q, &_k, &_v});
      rms(_q, b.nq, _q, T);
      rms(_k, b.nk, _k, T);
      rope(_q, _qh);
      rope(_k, _kh);
      attend(true);
      routed &= gemm_(enc, _att, 0, b.o, &b.o_b, _tmp, 0, T);
      gate(mod, (std::size_t)2 * D, _tmp);

      enc.set_function(_fn_ln_aff);
      enc.set_buffer(0, _x);
      enc.set_buffer(1, b.n3w);
      enc.set_buffer(2, b.n3b);
      enc.set_buffer(3, _n);
      enc.set_constant(4, D);
      enc.set_constant(5, eps);
      enc.dispatch({256, (unsigned)T, 1}, {256, 1, 1});
      routed &= gemm_(enc, _n, 0, b.cq, &b.cq_b, _q, 0, T);
      routed &= fans(_ctx, S, {&b.ck, &b.cv}, {&b.ck_b, &b.cv_b},
                     {&_k, &_v});
      rms(_q, b.cnq, _q, T);
      rms(_k, b.cnk, _k, S);
      attend(false);
      routed &= gemm_(enc, _att, 0, b.co, &b.co_b, _tmp, 0, T);
      add(T * D);

      ln_mod(_x, mod, (std::size_t)4 * D, (std::size_t)3 * D, T);
      routed &= gemm_(enc, _n, 0, b.ff0, &b.ff0_b, _ff, 0, T);
      gelu(_ff, T * _cfg.ffn_dim);
      routed &= gemm_(enc, _ff, 0, b.ff2, &b.ff2_b, _tmp, 0, T);
      gate(mod, (std::size_t)5 * D, _tmp);
    }
    // Head modulation is [shift | scale], both plus the time embedding.
    ln_mod(_x, _hmod, (std::size_t)D, 0, T);
    routed &= gemm_(enc, _n, 0, _head, &_head_b, _yout, 0, T);
  }
  _flops.flush(st);
  std::string gerr;
  if (!st.commit().wait_ok(&gerr) || !routed) {
    return fail(!gerr.empty() ? gerr
                : routed      ? "DiT forward failed"
                              : "the int8 stand-in could not be had");
  }
  const auto* o = static_cast<const _Float16*>(_yout.contents());
  y->resize((std::size_t)Co * T);
  for (int t = 0; t < T; ++t) {
    for (int c = 0; c < Co; ++c) {
      (*y)[(std::size_t)c * T + t] = (float)o[(std::size_t)t * Co + c];
    }
  }
  return true;
}

bool
MetalMossSfxDit::sample(const std::vector<float>& pos,
                        const std::vector<float>& neg, int frames,
                        std::uint64_t seed, int steps, float cfg,
                        float shift, std::vector<float>* latent,
                        const ProgressFn& progress, std::string* err)
{
  using clk = std::chrono::steady_clock;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  const std::size_t ctx =
      (std::size_t)_cfg.text_len * (std::size_t)_cfg.text_dim;
  if (latent == nullptr || frames <= 0 || steps < 1) {
    return fail("the sample request is incomplete");
  }
  if (pos.size() != ctx || neg.size() != ctx) {
    return fail("the text context has the wrong size");
  }
  const std::size_t n = (std::size_t)_cfg.in_dim * (std::size_t)frames;
  TorchCpuRandn gen(seed);
  std::vector<float> x = gen.randn(n);
  if (x.size() != n) { return fail("the noise draw was refused"); }
  const moss_sfx::Schedule sch = moss_sfx::make_schedule(steps, shift);
  if ((int)sch.sigmas.size() != steps) {
    return fail("the schedule is empty");
  }
  std::vector<float> vp, vn, pred;
  _stats = Stats{};
  const auto t0 = clk::now();
  const bool guided = cfg != 1.0f;
  for (int i = 0; i < steps; ++i) {
    const float sigma = sch.sigmas[(std::size_t)i];
    const float ts = sch.timesteps[(std::size_t)i];
    const float next =
        (i + 1 < steps) ? sch.sigmas[(std::size_t)(i + 1)] : 0.0f;
    const auto a = clk::now();
    if (!forward(x, ts, pos, &vp, err)) { return false; }
    _stats.fwd_ms += std::chrono::duration<double, std::milli>(
                         clk::now() - a).count();
    ++_stats.evals;
    if (vp.size() != x.size()) {
      return fail("the velocity has the wrong size");
    }
    if (guided) {
      const auto b = clk::now();
      if (!forward(x, ts, neg, &vn, err)) { return false; }
      _stats.fwd_ms += std::chrono::duration<double, std::milli>(
                           clk::now() - b).count();
      ++_stats.evals;
      moss_sfx::apply_cfg(vp, vn, cfg, &pred);
    } else {
      pred.swap(vp);
    }
    moss_sfx::euler_step(&x, pred, sigma, next);
    if (progress && !progress(i + 1, steps)) {
      if (err != nullptr) { err->clear(); }
      return false;
    }
  }
  _stats.ms = std::chrono::duration<double, std::milli>(
                  clk::now() - t0).count();
  *latent = std::move(x);
  return true;
}

}  // namespace vpipe::genai
