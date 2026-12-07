#include "generative-models/kandinsky-sr/metal-kandinsky-sr-dit.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/ane-ffn.h"
#include "generative-models/shared/fp8-layout.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::from_bf16;
using relayvsr::to_bf16;

namespace {

constexpr const char* kKey = "kandinsky-sr/";

float
bf(float v)
{
  return from_bf16(to_bf16(v));
}

}  // namespace

struct MetalKandinskySrDit::Block {
  relayvsr::Proj q, k, v, o, f1, f2;
  SharedBuffer nq, nk;
  // The baked tables: the modulation, bf16 [timesteps, 6 dim] (the
  // attention's shift, scale, gate, then the feed-forward's), and the
  // cross-attention's output, f32 [timesteps, dim].
  SharedBuffer mod, xb;
};

struct MetalKandinskySrDit::Scratch {
  SharedBuffer x, y, q, k, v, a, o, ff, prow, head;
  // The modulation at the forward's timestep, f32: [blocks, 6, dim] and the
  // head's [2, dim].
  SharedBuffer mod, hmod;
};

MetalKandinskySrDit::~MetalKandinskySrDit()
{
  ane_join_();
}

bool
MetalKandinskySrDit::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

bool
MetalKandinskySrDit::attention_on_matrix_cores() const noexcept
{
  return _ops && _ops->cross_on_matrix_cores();
}

bool
MetalKandinskySrDit::config_from_dir(const std::string& dir, Config* out,
                                     std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) {
    return fail(fmt("kandinsky-image-sr: no config.json under '{}'", dir)());
  }
  const FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) {
    return fail("kandinsky-image-sr: the transformer's config.json is not "
                "an object");
  }
  const auto o = fd.as_object();
  auto str = [&](const char* k) {
    return o.contains(k) ? std::string(o.at(k).as_string("")) : "";
  };
  auto num = [&](const char* k, double d) {
    return o.contains(k) ? o.at(k).as_real(d) : d;
  };
  auto flag = [&](const char* k, bool d) {
    return o.contains(k) ? o.at(k).as_bool(d) : d;
  };
  const std::string cls = str("_class_name");
  if (cls != "KandinskyImageSRBakedTransformer3DModel") {
    return fail(fmt("kandinsky-image-sr: the transformer is '{}', not the "
                    "baked ImageSR transformer this port runs",
                    cls.empty() ? "unnamed" : cls)());
  }
  if (!flag("baked_visual_modulation", false)) {
    return fail("kandinsky-image-sr: a transformer without its modulation "
                "baked (baked_visual_modulation false) is not one this port "
                "runs: the released bundle bakes it");
  }
  if (flag("visual_cond", false)) {
    return fail("kandinsky-image-sr: visual_cond (the latent and a mask "
                "beside it) is not the released model's, and not run here");
  }
  if (str("attention_type") != "regular" && !str("attention_type").empty()) {
    return fail(fmt("kandinsky-image-sr: attention_type '{}' -- only "
                    "'regular' (dense) attention is run",
                    str("attention_type"))());
  }
  Config c;
  c.dim = (int)num("model_dim", c.dim);
  c.ffn = (int)num("ff_dim", c.ffn);
  c.blocks = (int)num("num_visual_blocks", c.blocks);
  c.in_ch = (int)num("in_visual_dim", c.in_ch);
  c.out_ch = (int)num("out_visual_dim", c.out_ch);
  c.time_dim = (int)num("time_dim", c.time_dim);
  c.tile = (int)num("baked_latent_size", c.tile);
  if (o.contains("axes_dims") && o.at("axes_dims").is_array()) {
    const FlexData ad = o.at("axes_dims");
    const auto a = ad.as_array();
    if (a.size() != 3) {
      return fail("kandinsky-image-sr: axes_dims is not three axes");
    }
    for (int i = 0; i < 3; ++i) {
      c.axes[i] = (int)a[(std::size_t)i].as_real(0.0);
    }
  }
  c.head_dim = c.axes[0] + c.axes[1] + c.axes[2];
  if (o.contains("patch_size") && o.at("patch_size").is_array()) {
    const FlexData ps = o.at("patch_size");
    const auto a = ps.as_array();
    if (a.size() != 3 || a[0].as_real(0) != 1 || a[1].as_real(0) != 2 ||
        a[2].as_real(0) != 2) {
      return fail("kandinsky-image-sr: patch_size is not (1, 2, 2)");
    }
  }
  if (o.contains("baked_timesteps") && o.at("baked_timesteps").is_array()) {
    const FlexData bt = o.at("baked_timesteps");
    for (const auto& v : bt.as_array()) {
      c.timesteps.push_back((float)v.as_real(0.0));
    }
  }
  if (c.timesteps.empty()) {
    return fail("kandinsky-image-sr: the config bakes no timesteps");
  }
  if (c.head_dim != 128 || c.dim % c.head_dim != 0 ||
      c.axes[0] % 2 != 0 || c.axes[1] % 2 != 0 || c.axes[2] % 2 != 0) {
    return fail(fmt("kandinsky-image-sr: head dim {} (axes {} {} {}) -- the "
                    "attention runs at 128", c.head_dim, c.axes[0],
                    c.axes[1], c.axes[2])());
  }
  if (c.in_ch != c.out_ch || c.tile <= 0 || c.tile % 2 != 0) {
    return fail("kandinsky-image-sr: an unexpected latent shape");
  }
  c.heads = c.dim / c.head_dim;
  *out = c;
  return true;
}

std::uint64_t
MetalKandinskySrDit::scratch_bytes(const Config& cfg)
{
  const std::uint64_t N = (std::uint64_t)cfg.tokens();
  const std::uint64_t D = (std::uint64_t)cfg.dim;
  const std::uint64_t F = (std::uint64_t)cfg.ffn;
  const std::uint64_t C4 = 4u * (std::uint64_t)cfg.in_ch;
  std::uint64_t b = 0;
  b += 7u * N * D * 2u;                       // x y q k v a o
  b += N * F * 2u;                            // ff
  b += 2u * N * C4 * 2u;                      // prow head
  b += (std::uint64_t)cfg.blocks * 6u * D * 4u + 2u * D * 4u;   // mod hmod
  const int Di = cfg.dim, Fi = cfg.ffn;
  b += relayvsr::Ops::i8_scratch_bytes(cfg.i8_tier, cfg.autotune,
                                       cfg.tokens(),
                                       {{Di, Di}, {Fi, Di}, {Di, Fi}});
  b += relayvsr::Ops::cross_int8_bytes(cfg.heads, cfg.tokens(),
                                       cfg.tokens(), cfg.sage_mode());
  b += relayvsr::Ops::widen_bytes(cfg.i8_tier, cfg.int8, {Di, Fi, Di},
                                  {Di, Di, Fi});
  return b;
}

std::uint64_t
MetalKandinskySrDit::weight_bytes(const Config& cfg)
{
  const std::uint64_t D = (std::uint64_t)cfg.dim;
  const std::uint64_t F = (std::uint64_t)cfg.ffn;
  const std::uint64_t T = (std::uint64_t)cfg.timesteps.size();
  const std::uint64_t C4 = 4u * (std::uint64_t)cfg.in_ch;
  const int t = cfg.i8_tier;
  const bool q = cfg.int8;
  // A block: q k v out and the feed-forward at the tier's layout, the four
  // biases and the two norms (bf16), the modulation table (bf16) and the
  // cross bias table (f32).
  const std::uint64_t blk =
      4u * relayvsr::proj_bytes((int)D, (int)D, t, q) +
      relayvsr::proj_bytes((int)F, (int)D, t, q) +
      relayvsr::proj_bytes((int)D, (int)F, t, q) +
      4u * D * 2u + 2u * (std::uint64_t)cfg.head_dim * 2u +
      T * 6u * D * 2u + T * D * 4u;
  // The embedding and the head (bf16), the head's modulation (f32, on
  // the host), and the rotary tables load() builds (f32 cos and sin, a
  // tile's tokens x half a head).
  const std::uint64_t top =
      (C4 * D + D + D * C4 + C4) * 2u + T * 2u * D * 4u +
      2u * (std::uint64_t)cfg.tokens() * (std::uint64_t)(cfg.head_dim / 2) *
          4u;
  return (std::uint64_t)cfg.blocks * blk + top;
}

std::uint64_t
MetalKandinskySrDit::held_bytes() const
{
  std::uint64_t b = weight_bytes(_cfg);
  for (const Block& k : _blocks) {
    for (const relayvsr::Proj* p : {&k.q, &k.k, &k.v, &k.o, &k.f1, &k.f2}) {
      b += p->weight_bytes();
      b -= relayvsr::proj_bytes(p->n, p->k, _cfg.i8_tier, _cfg.int8);
    }
  }
  return b;
}

bool
MetalKandinskySrDit::ane_stages(const Config& cfg)
{
  // The up projection is dim deep, the down ffn deep: neither held.
  return relayvsr::held_group(cfg.dim, cfg.i8_tier) == 0 &&
         relayvsr::held_group(cfg.ffn, cfg.i8_tier) == 0;
}

bool
MetalKandinskySrDit::ane_qkv_stages(const Config& cfg)
{
  return relayvsr::held_group(cfg.dim, cfg.i8_tier) == 0;
}

int
MetalKandinskySrDit::ane_chunk_() const
{
  // 2048 (where the ANE's rate saturates) unless pinned: a tile is 4096
  // rows, so the ANE takes one chunk of it and the balancer has two
  // choices; VPIPE_KANDINSKY_SR_ANE_CHUNK=1024 gives it three.
  return AneFeedForward::chunk_rows(
      "VPIPE_KANDINSKY_SR_ANE_CHUNK");
}

std::uint64_t
MetalKandinskySrDit::ane_runtime_bytes(const Config& cfg)
{
  if (!cfg.ane_ffn) { return 0; }
  const int chunk = AneFeedForward::chunk_rows(
      "VPIPE_KANDINSKY_SR_ANE_CHUNK");
  std::uint64_t b = 0;
  if (ane_stages(cfg)) {
    b += AneFeedForward::gelu_runtime_bytes(cfg.dim, cfg.ffn, chunk);
  }
  if (cfg.ane_qkv && ane_qkv_stages(cfg)) {
    b += AneFeedForward::matmul_runtime_bytes(cfg.dim, 3 * cfg.dim,
                                              cfg.tokens(), chunk);
  }
  return b;
}

std::uint64_t
MetalKandinskySrDit::ane_held_bytes() const
{
  std::uint64_t b = 0;
  if (_ane) {
    b += AneFeedForward::gelu_runtime_bytes(_cfg.dim, _cfg.ffn,
                                            _ane->chunk());
  }
  if (_ane_qkv) {
    b += AneFeedForward::matmul_runtime_bytes(_cfg.dim, 3 * _cfg.dim,
                                              _cfg.tokens(),
                                              _ane_qkv->chunk());
  }
  return b;
}

// THE TIER, built at the first forward: a GELU module (the exact GELU, no
// biases) for the feed-forward, and with ane_qkv a matmul module dim ->
// 3 dim for q, k and v. Either may decline (CoreML, a share under one
// chunk), and the block then keeps the GPU for that sublayer.
bool
MetalKandinskySrDit::ane_setup_()
{
  if (_ane_tried) { return _ane != nullptr || _ane_qkv != nullptr; }
  _ane_tried = true;
  if (_mc->session() == nullptr) { return false; }
  const int rows = _cfg.tokens();
  const bool prof = std::getenv("VPIPE_KANDINSKY_SR_ANE_PROFILE") != nullptr;
  if (ane_stages(_cfg)) {
    AneFeedForward::Options o;
    o.session    = _mc->session();
    o.mc         = _mc;
    o.tag        = "kandinsky-sr";
    o.hidden     = _cfg.dim;
    o.ffn        = _cfg.ffn;
    o.seq        = rows;
    o.rows       = _cfg.ane_rows;
    o.chunk      = ane_chunk_();
    o.gelu       = true;
    o.gelu_exact = true;
    o.profile    = prof;
    _ane = AneFeedForward::create(o);
  } else {
    _mc->session()->info(
        fmt("kandinsky-sr: the int8 tier holds the feed-forward, which the "
            "ANE cannot stage; it stays on the GPU"));
  }
  if (_cfg.ane_qkv && ane_qkv_stages(_cfg)) {
    AneFeedForward::Options o;
    o.session    = _mc->session();
    o.mc         = _mc;
    o.tag        = "kandinsky-sr-qkv";
    o.hidden     = _cfg.dim;
    o.ffn        = 3 * _cfg.dim;      // the matmul's output width
    o.seq        = rows;
    o.rows       = _cfg.ane_rows;
    o.chunk      = ane_chunk_();
    o.matmul     = true;
    o.int8       = _cfg.ane_int8;
    o.int8_plain = _cfg.ane_int8_plain;
    o.profile    = prof;
    _ane_qkv = AneFeedForward::create(o);
  }
  return _ane != nullptr || _ane_qkv != nullptr;
}

bool
MetalKandinskySrDit::ane_ffn_eligible_(int bi) const
{
  if (_ane == nullptr) { return false; }
  const Block& b = _blocks[(std::size_t)bi];
  return !b.f1.held() && !b.f2.held();
}

bool
MetalKandinskySrDit::ane_qkv_eligible_(int bi) const
{
  if (_ane_qkv == nullptr) { return false; }
  const Block& b = _blocks[(std::size_t)bi];
  return !b.q.held() && !b.k.held() && !b.v.held();
}

namespace {

// A projection as the ANE stages it: the bf16 weight, or ComfyUI's int8 as
// stored (staged as the GPU's widening holds it). No bias: the GELU module
// takes none (the model's feed-forward has none), and the q / k / v
// biases are added on the GPU.
AneFfnSource
ane_src_(const relayvsr::Proj& p)
{
  AneFfnSource s;
  if (p.stored()) {
    s.w      = &p.i8;
    s.scales = &p.i8s;
    s.bits   = AneFfnSource::kInt8;
    s.rot    = p.rot;
  } else {
    s.w = &p.w;
  }
  return s;
}

}  // namespace

void
MetalKandinskySrDit::ane_ffn_stage_(int bi)
{
  const Block& b = _blocks[(std::size_t)bi];
  // A GELU module: {up, down}.
  _ane->stage(bi, std::vector<AneFfnSource>{ane_src_(b.f1), ane_src_(b.f2)},
              0);
}

void
MetalKandinskySrDit::ane_qkv_stage_(int bi)
{
  const Block& b = _blocks[(std::size_t)bi];
  const std::size_t D = (std::size_t)_cfg.dim;
  // Stacked along the slot's rows in the order the split scatters the
  // output columns: q, then k, then v.
  auto part = [&](const relayvsr::Proj& p, std::size_t row0) {
    AneFfnSource s = ane_src_(p);
    s.slot     = 0;
    s.slot_row = row0;
    s.rows     = D;
    return s;
  };
  _ane_qkv->stage(bi,
                  std::vector<AneFfnSource>{part(b.q, 0), part(b.k, D),
                                            part(b.v, 2 * D)},
                  0);
}

void
MetalKandinskySrDit::ane_join_()
{
  if (_ane) { _ane->join(); }
  if (_ane_qkv) { _ane_qkv->join(); }
}

int
MetalKandinskySrDit::timestep_index(float t) const
{
  int best = -1;
  float bd = 0.0f;
  for (std::size_t i = 0; i < _cfg.timesteps.size(); ++i) {
    const float d = std::fabs(t - _cfg.timesteps[i]);
    if (best < 0 || d < bd) {
      best = (int)i;
      bd = d;
    }
  }
  return best >= 0 && bd <= 1e-6f ? best : -1;
}

std::unique_ptr<MetalKandinskySrDit>
MetalKandinskySrDit::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                          const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m)
      -> std::unique_ptr<MetalKandinskySrDit> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("no weights or backend"); }
  auto m = std::unique_ptr<MetalKandinskySrDit>(new MetalKandinskySrDit());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/true, err)) { return nullptr; }
  m->_lib_ksr = mc->load_library("kandinsky_sr_bf16");
  m->_lib_elt = mc->load_library("llm_elementwise_bf16");
  m->_fn_patch = m->_lib_ksr.function("ksr_patch_rows");
  m->_fn_qk = m->_lib_ksr.function("ksr_qk_norm_rope");
  m->_fn_bias = m->_lib_ksr.function("ksr_res_bias");
  m->_fn_x0 = m->_lib_ksr.function("ksr_x0");
  m->_fn_gelu = m->_lib_elt.function("gelu_erf_f16");
  m->_fn_bias_rows = m->_lib_elt.function("bias_add_rows_f16");
  for (const auto& [fn, name] :
       {std::pair{&m->_fn_patch, "ksr_patch_rows"},
        std::pair{&m->_fn_qk, "ksr_qk_norm_rope"},
        std::pair{&m->_fn_bias, "ksr_res_bias"},
        std::pair{&m->_fn_x0, "ksr_x0"},
        std::pair{&m->_fn_gelu, "gelu_erf_f16"},
        std::pair{&m->_fn_bias_rows, "bias_add_rows_f16"}}) {
    if (!fn->valid()) {
      return fail(fmt("kandinsky-image-sr: kernel '{}' did not load",
                      name)());
    }
  }
  // The int8 tier first: a tier that holds the layout converts each block
  // projection as it loads. What it settles on (the context declines
  // without matrix cores) is the tier recorded.
  (void)m->_ops->set_i8(cfg.i8_tier, cfg.autotune);
  m->_cfg.i8_tier = m->_ops->i8_tier();
  WeightSet& w = *m->_ws;
  {
    std::string le;
    if (!fp8::scan(w.src(), &m->_f8, &le, /*int8=*/true)) {
      return fail("kandinsky-image-sr: " + le);
    }
    m->_cfg.int8 = m->_f8.any();
  }
  auto t = [&](const std::string& nm) {
    return relayvsr::tensor_elt(w, mc, nm, true, kKey);
  };
  const int D = cfg.dim, F = cfg.ffn, C4 = 4 * cfg.in_ch;
  const std::size_t T = cfg.timesteps.size();
  m->_embed_w = t("visual_embeddings.in_layer.weight");
  m->_embed_b = t("visual_embeddings.in_layer.bias");
  m->_head_w = t("out_layer.out_layer.weight");
  m->_head_b = t("out_layer.out_layer.bias");
  for (const SharedBuffer* b :
       {&m->_embed_w, &m->_embed_b, &m->_head_w, &m->_head_b}) {
    if (b->empty()) {
      return fail("kandinsky-image-sr: a top-level tensor is missing");
    }
  }
  auto shape_is = [&](const std::string& nm,
                      std::vector<std::int64_t> want) {
    const auto* info = w.src().info(nm);
    return info != nullptr && info->shape == want;
  };
  if (!shape_is("visual_embeddings.in_layer.weight", {D, C4}) ||
      !shape_is("out_layer.out_layer.weight", {C4, D})) {
    return fail("kandinsky-image-sr: the embedding or the head is not the "
                "config's shape");
  }

  // THE HEAD'S MODULATION, every timestep: Kandinsky5Modulation(silu(
  // time_embed)) -- an f32 Linear the reference's bf16 autocast runs in
  // bf16 (its input, weight and bias rounded to bf16, the sum in f32, the
  // output bf16).
  {
    std::vector<float> te, mb;
    std::vector<std::int64_t> tes;
    relayvsr::RawTensor mw;
    if (!relayvsr::read_f32(w, mc, "time_embed_table", &te, &tes) ||
        !relayvsr::read_raw(w, mc, "out_layer.modulation.out_layer.weight",
                            &mw) ||
        !relayvsr::read_f32(w, mc, "out_layer.modulation.out_layer.bias",
                            &mb)) {
      return fail("kandinsky-image-sr: the out layer's time embedding or "
                  "modulation is missing");
    }
    const int TD = cfg.time_dim;
    if (tes.size() != 2 || tes[0] != (std::int64_t)T || tes[1] != TD ||
        mw.shape.size() != 2 || mw.shape[0] != 2 * D || mw.shape[1] != TD ||
        (int)mb.size() != 2 * D) {
      return fail("kandinsky-image-sr: the out layer's tables are not the "
                  "config's shape");
    }
    m->_head_mod.assign(T * 2u * (std::size_t)D, 0.0f);
    std::vector<float> xs((std::size_t)TD);
    for (std::size_t ti = 0; ti < T; ++ti) {
      for (int i = 0; i < TD; ++i) {
        const float v = te[ti * (std::size_t)TD + (std::size_t)i];
        xs[(std::size_t)i] = bf(v / (1.0f + std::exp(-v)));
      }
      for (int n = 0; n < 2 * D; ++n) {
        const std::size_t row = (std::size_t)n * (std::size_t)TD;
        double acc = 0.0;
        for (int i = 0; i < TD; ++i) {
          acc += (double)bf(mw.at(row + (std::size_t)i)) *
                 (double)xs[(std::size_t)i];
        }
        m->_head_mod[ti * 2u * (std::size_t)D + (std::size_t)n] =
            bf((float)acc + bf(mb[(std::size_t)n]));
      }
    }
  }

  m->_blocks.resize((std::size_t)cfg.blocks);
  relayvsr::Ops& op = *m->_ops;
  for (int i = 0; i < cfg.blocks; ++i) {
    Block& b = m->_blocks[(std::size_t)i];
    const std::string p = fmt("visual_transformer_blocks.{}.", i)();
    std::string pe;
    auto proj = [&](const std::string& nm, bool bias, int N, int K) {
      const std::string wn = p + nm + ".weight";
      return op.load_proj(w, wn, bias ? p + nm + ".bias" : std::string(), N,
                          K, kKey, true, m->_f8.find(wn), true, &pe);
    };
    b.q = proj("self_attention.to_query", true, D, D);
    b.k = proj("self_attention.to_key", true, D, D);
    b.v = proj("self_attention.to_value", true, D, D);
    b.o = proj("self_attention.out_layer", true, D, D);
    b.f1 = proj("feed_forward.in_layer", false, F, D);
    b.f2 = proj("feed_forward.out_layer", false, D, F);
    b.nq = t(p + "self_attention.query_norm.weight");
    b.nk = t(p + "self_attention.key_norm.weight");
    // The tables as stored: the modulation bf16, the cross bias f32.
    b.mod = t(p + "visual_modulation_table");
    b.xb = w.tensor(p + "xattn_bias_table", mc,
                    WeightSet::Residency::Copied);
    bool ok = true;
    for (const relayvsr::Proj* pr : {&b.q, &b.k, &b.v, &b.o, &b.f1, &b.f2}) {
      ok = ok && pr->valid();
    }
    for (const SharedBuffer* s : {&b.nq, &b.nk, &b.mod, &b.xb}) {
      ok = ok && !s->empty();
    }
    if (!ok) {
      return fail(pe.empty()
                      ? fmt("kandinsky-image-sr: block {} is incomplete",
                            i)()
                      : pe);
    }
    const auto* xi = w.src().info(p + "xattn_bias_table");
    if (!shape_is(p + "visual_modulation_table",
                  {(std::int64_t)T, 6 * D}) ||
        xi == nullptr || xi->dtype != "F32" ||
        xi->shape != std::vector<std::int64_t>{(std::int64_t)T, D}) {
      return fail(fmt("kandinsky-image-sr: block {}'s baked tables are not "
                      "[{}, {}] bf16 and [{}, {}] f32", i, T, 6 * D, T,
                      D)());
    }
  }

  // THE ROTARY TABLES, the tile's token grid at T = 1: Kandinsky5RoPE3D's
  // angles pos * 10000^(-k / (d / 2)) per axis -- in f32, as torch builds
  // them -- the time axis at 0, then the row's, then the column's.
  {
    const int g = cfg.tile / 2;
    const int pairs = cfg.head_dim / 2;
    std::vector<float> cs((std::size_t)g * g * pairs);
    std::vector<float> sn(cs.size());
    auto freqs = [](int d) {
      std::vector<float> f((std::size_t)(d / 2));
      const float a = (float)(-std::log(10000.0));
      for (int k = 0; k < d / 2; ++k) {
        f[(std::size_t)k] = std::exp(a * (float)k / (float)(d / 2));
      }
      return f;
    };
    const std::vector<float> fh = freqs(cfg.axes[1]);
    const std::vector<float> fw = freqs(cfg.axes[2]);
    const int pt = cfg.axes[0] / 2, ph = cfg.axes[1] / 2;
    for (int r = 0; r < g; ++r) {
      for (int c = 0; c < g; ++c) {
        const std::size_t base = ((std::size_t)r * g + c) * pairs;
        for (int i = 0; i < pairs; ++i) {
          float arg = 0.0f;
          if (i >= pt && i < pt + ph) {
            arg = (float)r * fh[(std::size_t)(i - pt)];
          } else if (i >= pt + ph) {
            arg = (float)c * fw[(std::size_t)(i - pt - ph)];
          }
          cs[base + (std::size_t)i] = (float)std::cos((double)arg);
          sn[base + (std::size_t)i] = (float)std::sin((double)arg);
        }
      }
    }
    m->_rope_cos = relayvsr::upload_f32(mc, cs);
    m->_rope_sin = relayvsr::upload_f32(mc, sn);
    if (m->_rope_cos.empty() || m->_rope_sin.empty()) {
      return fail("kandinsky-image-sr: the rotary tables did not allocate");
    }
  }
  return m;
}

std::uint64_t
MetalKandinskySrDit::forward_flops(const Config& cfg)
{
  const long long n = cfg.tokens(), D = cfg.dim, F = cfg.ffn;
  const long long C4 = 4LL * cfg.in_ch;
  const std::uint64_t block =
      4u * gemm_flops(n, D, D) + gemm_flops(n, F, D) + gemm_flops(n, D, F) +
      attention_flops(cfg.heads, n * n, cfg.head_dim);
  return (std::uint64_t)cfg.blocks * block + gemm_flops(n, D, C4) +
         gemm_flops(n, C4, D);
}

bool
MetalKandinskySrDit::ensure_scratch_(std::string* err)
{
  if (_sc) { return true; }
  auto sc = std::make_unique<Scratch>();
  const std::size_t N = (std::size_t)_cfg.tokens();
  const std::size_t D = (std::size_t)_cfg.dim;
  const std::size_t F = (std::size_t)_cfg.ffn;
  const std::size_t C4 = 4u * (std::size_t)_cfg.in_ch;
  bool ok = true;
  auto mk = [&](SharedBuffer* b, std::size_t bytes) {
    *b = _mc->make_shared_buffer(bytes);
    ok = ok && !b->empty();
  };
  for (SharedBuffer* b :
       {&sc->x, &sc->y, &sc->q, &sc->k, &sc->v, &sc->a, &sc->o}) {
    mk(b, N * D * 2);
  }
  mk(&sc->ff, N * F * 2);
  mk(&sc->prow, N * C4 * 2);
  mk(&sc->head, N * C4 * 2);
  mk(&sc->mod, (std::size_t)_cfg.blocks * 6 * D * 4);
  mk(&sc->hmod, 2 * D * 4);
  if (!ok) {
    if (err != nullptr) {
      *err = "kandinsky-image-sr: the forward's scratch did not allocate";
    }
    return false;
  }
  _sc = std::move(sc);
  _mod_t = -1;
  return true;
}

void
MetalKandinskySrDit::set_timestep_(int ti)
{
  if (_mod_t == ti) { return; }
  const std::size_t D = (std::size_t)_cfg.dim;
  auto* dst = (float*)_sc->mod.contents();
  for (std::size_t b = 0; b < _blocks.size(); ++b) {
    const auto* row = (const std::uint16_t*)_blocks[b].mod.contents() +
                      (std::size_t)ti * 6 * D;
    for (std::size_t i = 0; i < 6 * D; ++i) {
      dst[b * 6 * D + i] = from_bf16(row[i]);
    }
  }
  std::memcpy(_sc->hmod.contents(),
              _head_mod.data() + (std::size_t)ti * 2 * D, 2 * D * 4);
  _mod_t = ti;
}

bool
MetalKandinskySrDit::forward(const SharedBuffer& lq, int ti, SharedBuffer* x0,
                             SharedBuffer* x0h, std::string* err,
                             const std::function<bool(int, int)>& after)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  const int C = _cfg.in_ch, T = _cfg.tile;
  const std::size_t lat = (std::size_t)C * T * T;
  if (ti < 0 || ti >= (int)_cfg.timesteps.size()) {
    return fail("kandinsky-image-sr: not a baked timestep");
  }
  if (lq.byte_size() < lat * 4) {
    return fail(fmt("kandinsky-image-sr: the latent is not f32 [{}, {}, {}]",
                    C, T, T)());
  }
  if (!ensure_scratch_(err)) { return false; }
  if (x0->empty() || x0->byte_size() < lat * 4) {
    *x0 = _mc->make_shared_buffer(lat * 4);
  }
  if (x0h->empty() || x0h->byte_size() < lat * 2) {
    *x0h = _mc->make_shared_buffer(lat * 2);
  }
  if (x0->empty() || x0h->empty()) {
    return fail("kandinsky-image-sr: the output latent did not allocate");
  }
  Scratch& s = *_sc;
  set_timestep_(ti);
  // The accurate tier's split-K tuning of the shapes the last forward met,
  // with no encoder open.
  _ops->tune_pending();
  const relayvsr::Ops& op = *_ops;
  const long i8_0 = op.i8_gemms(), dense_0 = op.dense_gemms();
  const int n = _cfg.tokens(), D = _cfg.dim, F = _cfg.ffn, NH = _cfg.heads;
  const int C4 = 4 * C;
  const float t = _cfg.timesteps[(std::size_t)ti];
  if (!_have_stream) {
    _stream = _mc->make_command_stream();
    _have_stream = true;
  }
  _flops.begin();
  // Every commit below flushes first: what was counted is credited when
  // the buffer it was encoded into retires.
  auto commit = [&](const char* what) {
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail(fmt("kandinsky-image-sr: {} failed: {}", what, ge)());
    }
    return true;
  };
  relayvsr::Profile prof("kandinsky-sr tile");
  // A BLOCK IS NOT WAITED FOR: its buffer is committed and the wait is for
  // the one BEFORE it, so the GPU always has the next block queued -- a
  // wait per block left it idle between blocks (~0.2 ms of every ~8 ms
  // block, plus the host's encode of the next). Progress and a stop are
  // seen a block later. A wait per block where the profiler marks (its
  // marks wait anyway), where block 0's output is kept for a test, or
  // with VPIPE_KANDINSKY_SR_BLOCK_WAIT=1 (the A/B).
  const bool pipelined =
      !prof.on() && !_keep_debug &&
      std::getenv("VPIPE_KANDINSKY_SR_BLOCK_WAIT") == nullptr;
  metal_compute::CommandStream::Fence pending;
  // EVERY WAY OUT waits for the buffer still in flight: a failed or
  // stopped forward must not hand back a model whose scratch the GPU is
  // still writing (the next forward's host writes -- the timestep's
  // modulation -- would race it, and a caller that frees the model frees
  // it under the GPU).
  struct Drain {
    metal_compute::CommandStream::Fence& f;
    ~Drain() {
      if (f.valid()) {
        std::string ge;
        (void)f.wait_ok(&ge);
      }
    }
  } drain{pending};
  auto settle = [&](const char* what) {
    if (!pending.valid()) { return true; }
    std::string ge;
    const bool ok = pending.wait_ok(&ge);
    pending = {};
    if (!ok) {
      return fail(fmt("kandinsky-image-sr: {} failed: {}", what, ge)());
    }
    return true;
  };
  // Commit what is encoded; pipelined, wait for the buffer before it.
  auto submit = [&](const char* what) {
    if (!pipelined) { return commit(what); }
    _flops.flush(_stream);
    metal_compute::CommandStream::Fence f = _stream.commit();
    const bool ok = settle(what);
    pending = std::move(f);         // waited by `drain` if this failed
    return ok;
  };
  auto ln_mod = [&](ComputeEncoder& enc, const SharedBuffer& mod,
                    std::size_t base, int shift, int scale) {
    enc.set_function(op.ln_mod);
    enc.set_buffer(0, s.x);
    enc.set_buffer(1, mod, base + (std::size_t)scale * D * 4);
    enc.set_buffer(2, mod, base + (std::size_t)shift * D * 4);
    enc.set_buffer(3, s.y);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.ln_eps);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
  };
  auto gated = [&](ComputeEncoder& enc, std::size_t base, int gate,
                   const SharedBuffer& sub) {
    enc.set_function(op.gated_res);
    enc.set_buffer(0, s.x);
    enc.set_buffer(1, s.mod, base + (std::size_t)gate * D * 4);
    enc.set_buffer(2, sub);
    enc.set_constant(3, D);
    enc.set_constant(4, (unsigned)((std::size_t)n * D));
    enc.dispatch({(unsigned)((std::size_t)n * D), 1, 1}, {256, 1, 1});
  };
  auto qk = [&](ComputeEncoder& enc, const SharedBuffer& x,
                const SharedBuffer& g) {
    enc.set_function(_fn_qk);
    enc.set_buffer(0, x); enc.set_buffer(1, g);
    enc.set_buffer(2, _rope_cos); enc.set_buffer(3, _rope_sin);
    enc.set_constant(4, D); enc.set_constant(5, FLT_EPSILON);
    enc.dispatch({32, (unsigned)n, (unsigned)NH}, {32, 1, 1});
  };

  // ---- the patch rows and their embedding.
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_patch);
    enc.set_buffer(0, lq); enc.set_buffer(1, s.prow);
    enc.set_constant(2, C); enc.set_constant(3, T); enc.set_constant(4, T);
    enc.dispatch({(unsigned)C4, (unsigned)n, 1}, {64, 1, 1});
    op.gemm(enc, s.prow, 0, _embed_w, &_embed_b, s.x, 0, n, D, C4);
    _flops.gemm(n, D, C4);
    prof.mark(enc, "embed");
    enc.end();
    if (!submit("the embedding")) { return false; }
  }

  const std::size_t mod_blk = (std::size_t)6 * D * 4;
  using Clk = std::chrono::steady_clock;
  auto ms_since = [](Clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clk::now() - t0)
        .count();
  };
  // THE NEURAL ENGINE, where asked: built at the first forward; what is
  // staged ahead is forgotten at every forward's start, and block 0's
  // q / k / v staged now, under the embedding's commit just made.
  const bool ane_on = (_cfg.ane_ffn || _cfg.ane_qkv) && ane_setup_();
  _ane_rows = _ane_qkv_rows = 0;
  if (ane_on) {
    if (_ane) { _ane->forget_staged(); }
    if (_ane_qkv) {
      _ane_qkv->forget_staged();
      if (_ane_qkv->may_split_next() && ane_qkv_eligible_(0)) {
        ane_qkv_stage_(0);
      }
    }
  }
  // The GPU's q / k / v of rows [r0, r0 + m), biases in.
  auto gpu_qkv = [&](ComputeEncoder& enc, const Block& b, int r0, int m) {
    if (m <= 0) { return; }
    const std::size_t o = (std::size_t)r0 * D * 2;
    op.proj_shared(enc, s.y, o, m,
                   {{&b.q, &s.q, o}, {&b.k, &s.k, o}, {&b.v, &s.v, o}});
    _flops.add(3u * gemm_flops(m, D, D));
  };
  // The q / k / v biases over rows [r0, r1): the ANE's matmul takes none.
  auto bias_rows = [&](ComputeEncoder& enc, const Block& b, int r0, int r1) {
    if (r1 <= r0) { return; }
    const std::size_t o = (std::size_t)r0 * D * 2;
    const unsigned total = (unsigned)((std::size_t)(r1 - r0) * D);
    for (const auto& [buf, p] : {std::pair{&s.q, &b.q},
                                 std::pair{&s.k, &b.k},
                                 std::pair{&s.v, &b.v}}) {
      enc.set_function(_fn_bias_rows);
      enc.set_buffer(0, *buf, o); enc.set_buffer(1, p->b);
      enc.set_constant(2, D); enc.set_constant(3, total);
      enc.dispatch({(unsigned)D, (unsigned)(r1 - r0), 1}, {256, 1, 1});
    }
  };
  // The GPU's feed-forward of rows [r0, r0 + m) into s.o.
  auto gpu_ff = [&](ComputeEncoder& enc, const Block& b, int r0, int m) {
    if (m <= 0) { return; }
    op.proj(enc, s.y, (std::size_t)r0 * D * 2, b.f1, s.ff,
            (std::size_t)r0 * F * 2, m);
    enc.set_function(_fn_gelu);
    enc.set_buffer(0, s.ff, (std::size_t)r0 * F * 2);
    enc.set_buffer(1, s.ff, (std::size_t)r0 * F * 2);
    enc.set_constant(2, m * F);
    enc.dispatch({(unsigned)(m * F), 1, 1}, {256, 1, 1});
    op.proj(enc, s.ff, (std::size_t)r0 * F * 2, b.f2, s.o,
            (std::size_t)r0 * D * 2, m);
    _flops.add(gemm_flops(m, F, D) + gemm_flops(m, D, F));
  };
  auto bail = [&](const std::string& m) {
    ane_join_();
    return fail(m);
  };
  for (int bi = 0; bi < _cfg.blocks; ++bi) {
    const Block& b = _blocks[(std::size_t)bi];
    const std::size_t mb = (std::size_t)bi * mod_blk;
    // Each sublayer's split, asked at the block's start, before staging.
    // Every block commits at its end, so no barrier is owed here.
    const AneFeedForward::Plan qp =
        ane_on && ane_qkv_eligible_(bi) ? _ane_qkv->plan_block()
                                        : AneFeedForward::Plan::kGpu;
    const AneFeedForward::Plan fp =
        ane_on && ane_ffn_eligible_(bi) ? _ane->plan_block()
                                        : AneFeedForward::Plan::kGpu;
    if (qp == AneFeedForward::Plan::kSplit && !_ane_qkv->queued(bi)) {
      ane_qkv_stage_(bi);
    }
    // The feed-forward's weights on their own queue, under the attention.
    if (fp == AneFeedForward::Plan::kSplit) { ane_ffn_stage_(bi); }
    ComputeEncoder enc = _stream.begin_compute();
    // Self-attention. With q / k / v split, the norm is drained, the ANE
    // started on the tail rows -- its output columns scattered into q, k
    // and v -- and only then the GPU's head rows encoded.
    ln_mod(enc, s.mod, mb, 0, 1);
    int q_rows = 0;
    double q_drain = 0.0;
    if (qp != AneFeedForward::Plan::kGpu) {
      const auto t0 = Clk::now();
      enc.end();
      _flops.flush(_stream);
      std::string ge;
      if (!_stream.commit().wait_ok(&ge)) {
        return bail("kandinsky-image-sr: a block failed: " + ge);
      }
      q_drain = ms_since(t0);
      if (qp == AneFeedForward::Plan::kSplit && _ane_qkv->join_stage(bi)) {
        q_rows = _ane_qkv->begin(
            s.y,
            std::vector<AneFeedForward::OutSeg>{
                {&s.q, D, 0}, {&s.k, D, 0}, {&s.v, D, 0}},
            n);
      } else if (qp == AneFeedForward::Plan::kSplit) {
        _mc->session()->warn(fmt("kandinsky-sr: staging block {}'s q/k/v "
                                 "for the ANE failed; it keeps the GPU",
                                 bi));
      }
      enc = _stream.begin_compute();
    }
    const auto tq0 = Clk::now();
    gpu_qkv(enc, b, 0, n - q_rows);
    if (qp != AneFeedForward::Plan::kGpu) {
      _flops.flush(_stream);
      std::string ge;
      if (!metal_compute::CommandStream::sync_and_reopen(enc, &ge)) {
        return bail("kandinsky-image-sr: a block failed: " + ge);
      }
      const double gpu_ms = ms_since(tq0);
      if (q_rows > 0) {
        const bool ok = _ane_qkv->finish(bi, n, gpu_ms, q_drain);
        _ane_qkv_rows += q_rows;
        // Rows the ANE did not write (an fp16 overflow it could not
        // rescale) are the GPU's again, biases and all.
        const int lost = ok ? -1 : _ane_qkv->lost_row0();
        const int r1 = lost >= 0 && lost < n ? lost : n;
        bias_rows(enc, b, n - q_rows, r1);
        gpu_qkv(enc, b, r1, n - r1);
      } else {
        _ane_qkv->note_probe(q_drain, gpu_ms);
      }
    }
    // The NEXT block's q / k / v staged ahead, under this block's attention
    // and feed-forward. Only once this block's predict is finished: stage()
    // waits for a predict of its module in flight, and asked right after
    // begin() it held the host -- and the GPU's rows -- until the ANE's
    // were done (MEASURED, M4 Pro: ~13 ms a block, the split slower than
    // the feed-forward's alone).
    if (ane_on && _ane_qkv && bi + 1 < _cfg.blocks &&
        _ane_qkv->may_split_next() && ane_qkv_eligible_(bi + 1)) {
      ane_qkv_stage_(bi + 1);
    }
    qk(enc, s.q, b.nq);
    qk(enc, s.k, b.nk);
    prof.mark(enc, "qkv");
    op.cross_attention(enc, s.q, n, s.k, s.v, n, s.a, NH, _cfg.sage_mode());
    _flops.attention(NH, (long long)n * n, _cfg.head_dim);
    prof.mark(enc, "attention");
    op.proj(enc, s.a, 0, b.o, s.o, 0, n);
    _flops.gemm(n, D, D);
    gated(enc, mb, 2, s.o);
    // The baked cross-attention.
    enc.set_function(_fn_bias);
    enc.set_buffer(0, s.x);
    enc.set_buffer(1, b.xb, (std::size_t)ti * D * 4);
    enc.set_constant(2, D);
    enc.set_constant(3, (unsigned)((std::size_t)n * D));
    enc.dispatch({(unsigned)((std::size_t)n * D), 1, 1}, {256, 1, 1});
    prof.mark(enc, "out");
    // The feed-forward, the same way: split, the ANE takes the tail rows
    // of y into the same rows of o.
    ln_mod(enc, s.mod, mb, 3, 4);
    int f_rows = 0;
    double f_drain = 0.0;
    if (fp != AneFeedForward::Plan::kGpu) {
      const auto t0 = Clk::now();
      enc.end();
      _flops.flush(_stream);
      std::string ge;
      if (!_stream.commit().wait_ok(&ge)) {
        return bail("kandinsky-image-sr: a block failed: " + ge);
      }
      f_drain = ms_since(t0);
      if (fp == AneFeedForward::Plan::kSplit && _ane->join_stage(bi)) {
        f_rows = _ane->begin(s.y, s.o, n);
      } else if (fp == AneFeedForward::Plan::kSplit) {
        _mc->session()->warn(fmt("kandinsky-sr: staging block {}'s "
                                 "feed-forward for the ANE failed; it "
                                 "keeps the GPU", bi));
      }
      enc = _stream.begin_compute();
      prof.host("ff-drain");
    }
    const auto tf0 = Clk::now();
    gpu_ff(enc, b, 0, n - f_rows);
    if (f_rows == 0 && fp == AneFeedForward::Plan::kGpu) {
      prof.mark(enc, "ff");
    }
    if (fp != AneFeedForward::Plan::kGpu) {
      _flops.flush(_stream);
      std::string ge;
      if (!metal_compute::CommandStream::sync_and_reopen(enc, &ge)) {
        return bail("kandinsky-image-sr: a block failed: " + ge);
      }
      const double gpu_ms = ms_since(tf0);
      if (f_rows > 0) {
        const bool ok = _ane->finish(bi, n, gpu_ms, f_drain);
        _ane_rows += f_rows;
        const int lost = ok ? -1 : _ane->lost_row0();
        if (lost >= 0 && lost < n) { gpu_ff(enc, b, lost, n - lost); }
      } else {
        _ane->note_probe(f_drain, gpu_ms);
      }
      prof.host(f_rows > 0 ? "ff-split" : "ff-probe");
    }
    gated(enc, mb, 5, s.o);
    prof.mark(enc, "ff-tail");
    enc.end();
    if (!submit("a block")) {
      ane_join_();
      return false;
    }
    if (_keep_debug && bi == 0) {
      _dbg_blk0.resize((std::size_t)n * D);
      const auto* p = (const std::uint16_t*)s.x.contents();
      for (std::size_t i = 0; i < _dbg_blk0.size(); ++i) {
        _dbg_blk0[i] = from_bf16(p[i]);
      }
    }
    // Pipelined, what has finished is the block before this one.
    const int done = pipelined ? bi : bi + 1;
    if (after && done > 0 && !after(done, _cfg.blocks)) {
      ane_join_();
      (void)settle("a block");
      return false;
    }
  }

  // ---- the head and the one step.
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(op.ln_mod);
    enc.set_buffer(0, s.x);
    enc.set_buffer(1, s.hmod, (std::size_t)D * 4);
    enc.set_buffer(2, s.hmod, 0);
    enc.set_buffer(3, s.y);
    enc.set_constant(4, D); enc.set_constant(5, _cfg.ln_eps);
    enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
    op.gemm(enc, s.y, 0, _head_w, &_head_b, s.head, 0, n, C4, D);
    _flops.gemm(n, C4, D);
    enc.set_function(_fn_x0);
    enc.set_buffer(0, s.head); enc.set_buffer(1, lq);
    enc.set_buffer(2, *x0); enc.set_buffer(3, *x0h);
    enc.set_constant(4, C); enc.set_constant(5, T); enc.set_constant(6, T);
    enc.set_constant(7, t);
    enc.dispatch({(unsigned)T, (unsigned)T, (unsigned)C}, {32, 8, 1});
    prof.mark(enc, "head");
    enc.end();
    // The last wait: the head's buffer, and every block before it (one
    // queue runs its buffers in order).
    if (!commit("the head")) {
      pending = {};
      return false;
    }
    pending = {};
    if (pipelined && after && !after(_cfg.blocks, _cfg.blocks)) {
      return false;
    }
  }
  _i8_gemms = op.i8_gemms() - i8_0;
  _dense_gemms = op.dense_gemms() - dense_0;
  prof.report(_mc, fmt("{} tokens, {} int8 / {} dense GEMMs, {} / {} "
                       "ANE rows (q/k/v, feed-forward)", n, _i8_gemms,
                       _dense_gemms, _ane_qkv_rows, _ane_rows)());
  return true;
}

}  // namespace genai
}  // namespace vpipe
