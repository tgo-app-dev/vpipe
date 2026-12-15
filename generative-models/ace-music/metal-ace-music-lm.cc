#include "generative-models/ace-music/metal-ace-music-lm.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace vpipe::genai::ace_music {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = "[ace-music lm] " + std::move(m); }
  return false;
}

std::uint16_t
bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) { return (std::uint16_t)0x7fc0; }
  u += 0x7fffu + ((u >> 16) & 1u);
  return (std::uint16_t)(u >> 16);
}

float
bf16_f_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// The rows a window computes: whole tiles of 8 (the GEMVs' tile).
int
tile_rows_(int n)
{
  return (n + 7) / 8 * 8;
}

std::string
read_text_(const std::string& path)
{
  std::ifstream f(path);
  if (!f) { return {}; }
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

struct LoopSpec {
  int depth = 2;
  double eps = 1e-6;
  bool ok = false;
};

LoopSpec
read_loop_(const std::string& dir, std::string* err)
{
  LoopSpec l;
  const std::string t = read_text_(dir + "/loop/config.json");
  if (t.empty()) {
    fail_(err, "no loop/config.json in " + dir);
    return l;
  }
  const FlexData j = FlexData::from_json(t);
  if (!j.is_object()) {
    fail_(err, "loop/config.json is not an object");
    return l;
  }
  const auto o = j.as_object();
  if (o.contains("injection") &&
      o.at("injection").as_string() != "orthoinj") {
    fail_(err, "loop injection '" +
                   std::string(o.at("injection").as_string()) +
                   "' is not orthoinj");
    return l;
  }
  if (o.contains("layout")) {
    const FlexData lay = o.at("layout");
    const auto a = lay.as_array();
    if (a.size() != 3 || a[0].as_int() != 8 || a[1].as_int() != 8 ||
        a[2].as_int() != 8) {
      fail_(err, "loop layout is not [8, 8, 8]");
      return l;
    }
  }
  if (o.contains("depth")) { l.depth = (int)o.at("depth").as_int(2); }
  if (o.contains("ortho_eps")) { l.eps = o.at("ortho_eps").as_real(1e-6); }
  l.ok = true;
  return l;
}

// The stack's prefix: the MLX packs keep `language_model.model.`, the
// release `model.language_model.`.
struct Layout {
  std::string prefix, seg;
  int bits = 0;
};

Layout
layout_of_(const MetalLlamaWeights& w)
{
  Layout l;
  if (w.has("language_model.model.embed_tokens.weight")) {
    l.prefix = "language_model.";
    l.seg = "model.";
  } else {
    l.prefix = "model.language_model.";
    l.seg = "";
  }
  const auto* e = w.info(l.prefix + l.seg + "embed_tokens.weight");
  if (e != nullptr && e->dtype == "U32" && e->shape.size() == 2) {
    l.bits = (int)(e->shape[1] * 32 / kLmHidden);
  }
  return l;
}

MetalQwenModel::Config
qwen_config_(const SessionContextIntf* s, const std::string& dir,
             const Layout& lay, int depth, int max_seq)
{
  MetalQwenModel::Config c;
  ModelLoader loader(s);
  const auto mcfg = loader.load_config(dir);
  if (mcfg.has_value()) { c = MetalQwenModel::config_from(*mcfg); }
  c.use_bf16 = true;
  c.backbone_only = true;
  c.weight_prefix = lay.prefix;
  c.model_seg = lay.seg;
  c.zero_centered_norm = true;
  c.max_seq = max_seq;
  c.page_tokens = 256;
  c.gdn_l2_sum_eps = true;
  c.visits.clear();
  for (int i = 0; i < 8; ++i) { c.visits.push_back(i); }
  for (int d = 0; d < depth; ++d) {
    for (int i = 8; i < 16; ++i) { c.visits.push_back(i); }
  }
  for (int i = 16; i < 24; ++i) { c.visits.push_back(i); }
  return c;
}

}  // namespace

// ---------------------------------------------------------------- heads

int
HeadRows::count() const
{
  int n = 0;
  for (const auto& w : windows) { n += w.second - w.first; }
  return n;
}

HeadRows
HeadRows::plan()
{
  return HeadRows{{{0, kMusicFirst}}};
}

HeadRows
HeadRows::score()
{
  return HeadRows{{{0, kEosId}}};
}

HeadRows
HeadRows::music()
{
  return HeadRows{{{kMusicFirst, kMusicFirst + kMusicCodes},
                   {kEosId, kEosId + 1},
                   {kImEndId, kImEndId + 1}}};
}

// ---------------------------------------------------------------- load

MetalAceMusicLm::MetalAceMusicLm() = default;

MetalAceMusicLm::~MetalAceMusicLm()
{
  end_sequence();
}

std::unique_ptr<MetalAceMusicLm>
MetalAceMusicLm::load(std::shared_ptr<WeightSet> ws,
                      metal_compute::MetalCompute* mc,
                      const SessionContextIntf* s, const Config& cfg,
                      std::string* err)
{
  if (!ws || mc == nullptr || !mc->valid()) {
    fail_(err, "no weights or no GPU");
    return nullptr;
  }
  std::unique_ptr<MetalAceMusicLm> m(new MetalAceMusicLm());
  m->_cfg = cfg;
  m->_ws = std::move(ws);
  m->_mc = mc;
  if (!m->init_(s, err)) { return nullptr; }
  return m;
}

bool
MetalAceMusicLm::init_(const SessionContextIntf* s, std::string* err)
{
  const std::string dir = _ws->dir();
  const LoopSpec loop = read_loop_(dir, err);
  if (!loop.ok) { return false; }
  _depth = _cfg.depth > 0 ? _cfg.depth : loop.depth;
  if (_depth < 1 || _depth > 3) {
    return fail_(err, "depth " + std::to_string(_depth) + " is not 1-3");
  }
  _eps = (float)loop.eps;
  if (_cfg.max_seq < 1 || _cfg.max_seq > kLmContext) {
    return fail_(err, "max_seq past the table's " +
                          std::to_string(kLmContext) + " rows");
  }
  const Layout lay = layout_of_(_ws->src());
  _bits = lay.bits;
  if (_bits != 0 && _bits != 4 && _bits != 8) {
    return fail_(err, "a " + std::to_string(_bits) +
                          "-bit embedding is not read");
  }
  MetalQwenModel::Config qc =
      qwen_config_(s, dir, lay, _depth, _cfg.max_seq);
  if (qc.hidden != kLmHidden || qc.vocab != kLmVocab ||
      qc.n_layers != 24) {
    return fail_(err, "config is not ACE-Music's Qwen3.5-2B text stack");
  }
  _lm = MetalQwenModel::load(_ws, _mc, qc);
  if (!_lm) { return fail_(err, "the stack did not load from " + dir); }
  {
    const char* e = std::getenv("VPIPE_ACE_MUSIC_NAX_HEAD");
    _nax_head = _lm->loop_nax_on() && (e == nullptr || std::atoi(e) != 0);
  }

  // The tied embedding, as stored.
  const std::string en = lay.prefix + lay.seg + "embed_tokens.";
  _embed = _ws->tensor(en + "weight", _mc, WeightSet::Residency::Copied);
  if (_bits != 0) {
    _embed_s = _ws->tensor(en + "scales", _mc,
                           WeightSet::Residency::Copied);
    _embed_b = _ws->tensor(en + "biases", _mc,
                           WeightSet::Residency::Copied);
    const auto* si = _ws->src().info(en + "scales");
    if (si == nullptr || si->dtype != "BF16" || _embed_s.empty() ||
        _embed_b.empty() || si->shape.size() != 2 ||
        si->shape[1] != kLmHidden / 64) {
      return fail_(err, "the embedding's scales are not bf16 group 64");
    }
  } else {
    const auto* ei = _ws->src().info(en + "weight");
    if (ei == nullptr || ei->dtype != "BF16") {
      return fail_(err, "the embedding is not bf16");
    }
  }
  if (_embed.empty()) { return fail_(err, "no embedding table"); }

  // The boundary's weights (loop/weights.safetensors: 8 MiB, beside the
  // checkpoint, read here once) and its derived constants.
  const auto lw =
      MetalLlamaWeights::open(dir + "/loop/weights.safetensors");
  if (!lw.has_value()) { return fail_(err, "no loop/weights.safetensors"); }
  for (const char* n : {"projection.weight", "log_a", "dt_bias"}) {
    const auto* i = lw->info(n);
    if (i == nullptr || i->dtype != "BF16") {
      return fail_(err, std::string("loop tensor ") + n + " is not bf16");
    }
  }
  _proj = lw->load("projection.weight", _mc);
  const SharedBuffer la = lw->load("log_a", _mc);
  const SharedBuffer db = lw->load("dt_bias", _mc);
  if (_proj.empty() || la.empty() || db.empty() ||
      _proj.byte_size() != (std::size_t)kLmHidden * kLmHidden * 2) {
    return fail_(err, "the loop's weights are not [2048, 2048] / [2048]");
  }
  _scale = _mc->make_shared_buffer((std::size_t)kLmHidden * 2);
  _decay = _mc->make_shared_buffer((std::size_t)kLmHidden * 2);
  {
    const auto* a = static_cast<const std::uint16_t*>(la.contents());
    const auto* d = static_cast<const std::uint16_t*>(db.contents());
    auto* sc = static_cast<std::uint16_t*>(_scale.contents());
    auto* dc = static_cast<std::uint16_t*>(_decay.contents());
    for (int i = 0; i < kLmHidden; ++i) {
      // torch.nn.functional.softplus (beta 1, threshold 20), in f32.
      const float x = bf16_f_(d[i]);
      const float step = x > 20.0f ? x : std::log1p(std::exp(x));
      sc[i] = bf16_(step);
      dc[i] = bf16_(std::exp(-step * std::exp(bf16_f_(a[i]))));
    }
  }
  if (_cfg.test_no_projection) {
    std::memset(_proj.contents(), 0, _proj.byte_size());
  }

  // The table: torch.randn(context, width) off a CPU generator seeded 42,
  // / sqrt(width), rounded to bf16.
  {
    const std::size_t n = (std::size_t)kLmContext * kLmHidden;
    _table = _mc->make_shared_buffer(n * 2);
    if (_table.empty()) { return fail_(err, "no room for the table"); }
    TorchCpuRandn g(42);
    const std::vector<float> r = g.randn(n);
    const float sq = (float)std::sqrt((double)kLmHidden);
    auto* t = static_cast<std::uint16_t*>(_table.contents());
    const float gain = _cfg.test_table_gain;
    for (std::size_t i = 0; i < n; ++i) {
      t[i] = bf16_(r[i] / sq * gain);
    }
  }

  _ops = std::make_unique<relayvsr::Ops>();
  if (!_ops->load(_mc, true, err)) { return false; }
  _lib = _mc->load_library("ace_music_lm_bf16");
  _lib_elt = _mc->load_library("llm_elementwise_bf16");
  _fn_boundary = _lib.function("ace_lm_boundary");
  _fn_copy = _lib.function("ace_lm_copy");
  _fn_rows_copy = _lib.function("ace_lm_rows_copy");
  if (_bits == 0) {
    _fn_gather = _lib_elt.function("embed_gather_f16");
    _lib_dense = _mc->load_library("dense_decode_bf16");
    _fn_gemv = _lib_dense.function("dense_gemv_t_v32_f16");
    if (!_fn_gemv.valid()) {
      _lib_dense = _mc->load_library("dense_gemm_bf16");
      _fn_gemv = _lib_dense.function("dense_gemv_t_f16");
    }
  } else {
    _fn_gather = _lib_elt.function(_bits == 4
                                       ? "dequant_embed_gather_f16"
                                       : "dequant_embed_gather_w8_f16");
    _lib_qmv = _mc->load_library("affine_qmv_bf16");
    _fn_gemv = _lib_qmv.function(_bits == 4 ? "affine_qmv_w4g64"
                                            : "affine_qmv_w8g64");
  }
  for (const auto* f : {&_fn_boundary, &_fn_copy, &_fn_gather, &_fn_gemv,
                        &_fn_rows_copy}) {
    if (!f->valid()) { return fail_(err, "a kernel is missing"); }
  }
  _stream = _mc->make_command_stream();
  _lm->set_visit_hook(
      [this](ComputeEncoder& enc, int v, const SharedBuffer& x,
             std::size_t xoff, int n, int pos0) {
        boundary_(enc, v, x, xoff, n, pos0);
      });
  return true;
}

// ---------------------------------------------------------------- forward

void
MetalAceMusicLm::ensure_rows_(int n)
{
  if (n <= _rows && !_ids.empty()) { return; }
  const int r = std::max(n, 1);
  const std::size_t row = (std::size_t)kLmHidden * 2;
  _ids = _mc->make_shared_buffer((std::size_t)r * 4);
  _x = _mc->make_shared_buffer((std::size_t)r * row);
  _prod = _mc->make_shared_buffer((std::size_t)r * row);
  _write = _mc->make_shared_buffer((std::size_t)r * row);
  _rows = r;
}

bool
MetalAceMusicLm::embed_(ComputeEncoder& enc, const SharedBuffer& ids,
                        int n, const SharedBuffer& out, std::size_t out_off)
{
  enc.set_function(_fn_gather);
  enc.set_buffer(0, ids);
  if (_bits == 0) {
    enc.set_buffer(1, _embed);
    enc.set_buffer(2, out, out_off);
    enc.set_constant(3, kLmHidden);
  } else {
    enc.set_buffer(1, _embed);
    enc.set_buffer(2, _embed_s);
    enc.set_buffer(3, _embed_b);
    enc.set_buffer(4, out, out_off);
    enc.set_constant(5, kLmHidden);
  }
  enc.dispatch({(unsigned)kLmHidden, (unsigned)n, 1}, {256, 1, 1});
  return true;
}

void
MetalAceMusicLm::boundary_(ComputeEncoder& enc, int v,
                           const SharedBuffer& x, std::size_t xoff, int n,
                           int pos0)
{
  const int H = kLmHidden;
  // The output of visit v - 1, before this visit's boundary.
  for (std::size_t i = 0; i < _cap_visits.size(); ++i) {
    if (_cap_visits[i] != v - 1) { continue; }
    const int at = pos0 - _cap_rows[i];
    enc.set_function(_fn_copy);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, _cap_buf[i], (std::size_t)at * H * 2);
    const std::uint32_t cnt = (std::uint32_t)n * H;
    enc.set_constant(2, cnt);
    enc.dispatch({cnt, 1, 1}, {256, 1, 1});
  }
  const bool core_entry =
      v >= 8 && v < 8 + 8 * _depth && (v - 8) % 8 == 0;
  if (!core_entry) { return; }
  const bool first = v == 8;
  if (first) {
    if (n > _rows) { ensure_rows_(n); }
    if (_per_row) {
      // A verify's rows are decode rows: the one-row product a row.
      for (int r = 0; r < n; ++r) {
        const std::size_t o = (std::size_t)r * H * 2;
        _ops->gemm(enc, x, xoff + o, _proj, nullptr, _prod, o, 1, H, H);
      }
    } else {
      _ops->gemm(enc, x, xoff, _proj, nullptr, _prod, 0, n, H, H);
    }
  }
  const int tpos = pos0 + (_cfg.test_table_shift ? 1 : 0);
  enc.set_function(_fn_boundary);
  enc.set_buffer(0, x, xoff);
  enc.set_buffer(1, _write);
  enc.set_buffer(2, _prod);
  enc.set_buffer(3, _table);
  enc.set_buffer(4, _decay);
  enc.set_buffer(5, _scale);
  enc.set_constant(6, H);
  enc.set_constant(7, first ? 1 : 0);
  enc.set_constant(8, tpos);
  enc.set_constant(9, _eps);
  enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
}

namespace {

std::size_t
head_span_(const HeadRows& head)
{
  std::size_t need = 0;
  for (const auto& w : head.windows) {
    need += (std::size_t)tile_rows_(w.second - w.first);
  }
  return need;
}

}  // namespace

void
MetalAceMusicLm::head_(ComputeEncoder& enc, const SharedBuffer& h,
                       const HeadRows& head, int row, int slot)
{
  const int H = kLmHidden;
  const std::size_t span = head_span_(head);
  const std::size_t need = span * (std::size_t)(slot + 1);
  if (_logits.byte_size() < need * 2) {
    _logits = _mc->make_shared_buffer(need * 2);
  }
  const std::size_t hoff = (std::size_t)row * H * 2;
  std::size_t at = span * (std::size_t)slot;
  for (const auto& w : head.windows) {
    const int N = tile_rows_(w.second - w.first);
    const std::size_t r0 = (std::size_t)w.first;
    enc.set_function(_fn_gemv);
    if (_bits == 0) {
      enc.set_buffer(0, h, hoff);
      enc.set_buffer(1, _embed, r0 * H * 2);
      enc.set_buffer(2, _logits, at * 2);
      enc.set_constant(3, H);
      enc.set_constant(4, N);
    } else {
      enc.set_buffer(0, _embed, r0 * (std::size_t)(H * _bits / 8));
      enc.set_buffer(1, _embed_s, r0 * (H / 64) * 2);
      enc.set_buffer(2, _embed_b, r0 * (H / 64) * 2);
      enc.set_buffer(3, h, hoff);
      enc.set_buffer(4, _logits, at * 2);
      enc.set_constant(5, H);
      enc.set_constant(6, N);
    }
    enc.dispatch({32, (unsigned)(N / 4), 1}, {32, 2, 1});
    at += (std::size_t)N;
  }
}

void
MetalAceMusicLm::head_rows_(ComputeEncoder& enc, const SharedBuffer& h,
                            const HeadRows& head, int row0, int rows)
{
  const int H = kLmHidden;
  const std::size_t span = head_span_(head);
  const std::size_t need = span * (std::size_t)rows;
  if (_logits.byte_size() < need * 2) {
    _logits = _mc->make_shared_buffer(need * 2);
  }
  for (int r = 0; r < rows;) {
    const int k = std::min(rows - r, 16);
    bool nax = _nax_head;
    std::size_t at = 0;
    for (const auto& w : head.windows) {
      if (!nax) { break; }
      const int n = w.second - w.first;
      const int N = (n + 15) / 16 * 16;
      const std::size_t r0 = (std::size_t)w.first;
      const std::size_t hneed = (std::size_t)k * N * 2;
      if (_hrows.byte_size() < hneed) {
        _hrows = _mc->make_shared_buffer(hneed);
      }
      const std::size_t xoff = (std::size_t)(row0 + r) * H * 2;
      nax = _bits == 0
          ? _lm->encode_nax_rows(enc, 0, 0, _embed, r0 * H * 2, _embed,
                                 _embed, 0, h, xoff, _hrows, 0, H, N, k)
          : _lm->encode_nax_rows(enc, _bits, 64, _embed,
                                 r0 * (std::size_t)(H * _bits / 8),
                                 _embed_s, _embed_b, r0 * (H / 64) * 2, h,
                                 xoff, _hrows, 0, H, N, k);
      if (!nax) { break; }
      const std::uint32_t cn = (std::uint32_t)tile_rows_(n);
      const std::uint32_t nin = (std::uint32_t)N;
      const std::uint32_t sp = (std::uint32_t)span;
      enc.set_function(_fn_rows_copy);
      enc.set_buffer(0, _hrows);
      enc.set_buffer(1, _logits, ((std::size_t)r * span + at) * 2);
      enc.set_constant(2, cn); enc.set_constant(3, nin);
      enc.set_constant(4, sp);
      enc.dispatch({cn, (unsigned)k, 1}, {256, 1, 1});
      at += cn;
    }
    if (!nax) {
      // (a window it did not take: every row a GEMV, all windows)
      for (int j = 0; j < k; ++j) { head_(enc, h, head, row0 + r + j, r + j); }
    }
    r += k;
  }
}

bool
MetalAceMusicLm::read_head_(const HeadRows& head, std::vector<float>* out,
                            int slots)
{
  if (out == nullptr) { return true; }
  const std::size_t cnt = (std::size_t)head.count();
  out->resize(cnt * (std::size_t)slots);
  const auto* l = static_cast<const std::uint16_t*>(_logits.contents());
  const std::size_t span = head_span_(head);
  std::size_t k = 0;
  for (int s = 0; s < slots; ++s) {
    std::size_t at = span * (std::size_t)s;
    for (const auto& w : head.windows) {
      const int n = w.second - w.first;
      for (int i = 0; i < n; ++i) { (*out)[k++] = bf16_f_(l[at + i]); }
      at += (std::size_t)tile_rows_(n);
    }
  }
  return true;
}

std::uint64_t
MetalAceMusicLm::matrix_rows() const
{
  return _lm ? _lm->loop_nax_count() : 0;
}

void
MetalAceMusicLm::take_verify_profile(double ms[3], long* n)
{
  _lm->take_verify_profile(ms, n);
}

bool
MetalAceMusicLm::ring_on_(std::string* err)
{
  if (!_lm->context_manager()->gdn_ring_begin(_cid, kVerifyMax)) {
    return fail_(err, "the DeltaNet ring");
  }
  _ring = true;
  return true;
}

void
MetalAceMusicLm::end_sequence()
{
  if (_live && _lm && _ring) {
    _lm->context_manager()->gdn_ring_end(_cid);
  }
  _ring = false;
  _bare_steps = 0;
  _pending = 0;
  if (_live && _lm) {
    _lm->context_manager()->release(_cid);
    _live = false;
  }
  _pos = 0;
}

void
MetalAceMusicLm::set_captures(std::vector<int> visits)
{
  _cap_visits = std::move(visits);
  _cap_buf.clear();
  _cap_buf.resize(_cap_visits.size());
  _cap.assign(_cap_visits.size(), {});
  _cap_rows.assign(_cap_visits.size(), 0);
}

const std::vector<float>&
MetalAceMusicLm::captured(std::size_t i) const
{
  return _cap.at(i);
}

namespace {

void
read_caps_(const std::vector<SharedBuffer>& b, int n,
           std::vector<std::vector<float>>* out)
{
  for (std::size_t i = 0; i < b.size(); ++i) {
    const std::size_t m = (std::size_t)n * kLmHidden;
    (*out)[i].resize(m);
    const auto* p = static_cast<const std::uint16_t*>(b[i].contents());
    for (std::size_t k = 0; k < m; ++k) { (*out)[i][k] = bf16_f_(p[k]); }
  }
}

}  // namespace


bool
MetalAceMusicLm::begin_(const std::vector<std::int32_t>& ids,
                        std::string* err)
{
  const int n = (int)ids.size();
  if (n < 1) { return fail_(err, "an empty prefix"); }
  if (n > _cfg.max_seq) {
    return fail_(err, "a " + std::to_string(n) + "-token prefix past " +
                          std::to_string(_cfg.max_seq));
  }
  for (const std::int32_t id : ids) {
    if (id < 0 || id >= kLmVocab) { return fail_(err, "an id past vocab"); }
  }
  end_sequence();
  _cid = _lm->context_manager()->acquire_root();
  _live = true;
  ensure_rows_(n);
  for (std::size_t i = 0; i < _cap_buf.size(); ++i) {
    _cap_buf[i] = _mc->make_shared_buffer((std::size_t)n * kLmHidden * 2);
    _cap_rows[i] = 0;
  }
  std::memcpy(_ids.contents(), ids.data(), (std::size_t)n * 4);
  ComputeEncoder enc = _stream.begin_compute();
  embed_(enc, _ids, n, _x, 0);
  enc.end();
  std::string werr;
  if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  return true;
}

bool
MetalAceMusicLm::prefill(const std::vector<std::int32_t>& ids,
                         const HeadRows& head, std::vector<float>* logits,
                         std::string* err)
{
  if (!begin_(ids, err)) { return false; }
  const int n = (int)ids.size();
  const SharedBuffer h = _lm->forward_embeddings_hidden(_cid, _x, n);
  if (h.empty()) { return fail_(err, "the prefill failed"); }
  {
    ComputeEncoder enc = _stream.begin_compute();
    head_rows_(enc, h, head, 0, 1);
    enc.end();
    std::string werr;
    if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  }
  _pos = n;
  if (_cap_host) { read_caps_(_cap_buf, n, &_cap); }
  return read_head_(head, logits);
}

bool
MetalAceMusicLm::prefill_rows(const std::vector<std::int32_t>& ids,
                              int row0, const HeadRows& head,
                              std::vector<float>* logits, std::string* err)
{
  const int n = (int)ids.size();
  if (row0 < 0 || row0 >= n) { return fail_(err, "row0 past the ids"); }
  if (!begin_(ids, err)) { return false; }
  const SharedBuffer h = _lm->forward_embeddings_hidden_all(_cid, _x, n);
  if (h.empty()) { return fail_(err, "the prefill failed"); }
  const int rows = n - row0;
  const std::size_t need = head_span_(head) * (std::size_t)rows * 2;
  if (_logits.byte_size() < need) {
    _logits = _mc->make_shared_buffer(need);
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    head_rows_(enc, h, head, row0, rows);
    enc.end();
    std::string werr;
    if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  }
  _pos = n;
  if (_cap_host) { read_caps_(_cap_buf, n, &_cap); }
  return read_head_(head, logits, rows);
}

bool
MetalAceMusicLm::step(std::int32_t id, const HeadRows& head,
                      std::vector<float>* logits, std::string* err)
{
  if (!_live) { return fail_(err, "a step with no sequence"); }
  if (id < 0 || id >= kLmVocab) { return fail_(err, "an id past vocab"); }
  if (_pos >= _cfg.max_seq) { return fail_(err, "the sequence is full"); }
  // A sequence a drafter follows steps with the ring on from the first
  // step: a verify after steps taken without it reads a wrong state (seen
  // as a different draw at its second row; the cause is open).
  if (!_ring && !_cap_visits.empty() && !ring_on_(err)) { return false; }
  if (!_ring) { ++_bare_steps; }
  ensure_rows_(1);
  for (std::size_t i = 0; i < _cap_buf.size(); ++i) {
    if (_cap_buf[i].byte_size() < (std::size_t)kLmHidden * 2) {
      _cap_buf[i] = _mc->make_shared_buffer((std::size_t)kLmHidden * 2);
    }
    _cap_rows[i] = _pos;
  }
  static_cast<std::int32_t*>(_ids.contents())[0] = id;
  ComputeEncoder enc = _stream.begin_compute();
  embed_(enc, _ids, 1, _lm->decode_input_buffer(), 0);
  const SharedBuffer* h = _lm->encode_decode_prewritten(enc, _cid, _pos);
  if (h == nullptr) { return fail_(err, "the decode step failed"); }
  head_rows_(enc, *h, head, 0, 1);
  enc.end();
  std::string werr;
  if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  // With the ring on, the step read the cursor's slot and wrote the next.
  if (_ring) { _lm->context_manager()->gdn_ring_advance(_cid); }
  ++_pos;
  if (_cap_host) { read_caps_(_cap_buf, 1, &_cap); }
  return read_head_(head, logits);
}

bool
MetalAceMusicLm::verify(const std::vector<std::int32_t>& rows,
                        const HeadRows& head, std::vector<float>* logits,
                        std::string* err)
{
  if (!_live) { return fail_(err, "a verify with no sequence"); }
  if (_pending != 0) { return fail_(err, "a verify not committed"); }
  const int n = (int)rows.size();
  if (n < 1 || n > kVerifyMax) { return fail_(err, "1-8 verify rows"); }
  if (_pos + n > _cfg.max_seq) { return fail_(err, "the sequence is full"); }
  for (const std::int32_t id : rows) {
    if (id < 0 || id >= kLmVocab) { return fail_(err, "an id past vocab"); }
  }
  if (!_ring) {
    if (_bare_steps > 0) {
      return fail_(err, "a verify after steps taken without the DeltaNet "
                        "ring (set the captures before the prefill)");
    }
    if (!ring_on_(err)) { return false; }
  }
  ensure_rows_(n);
  for (std::size_t i = 0; i < _cap_buf.size(); ++i) {
    const std::size_t need = (std::size_t)n * kLmHidden * 2;
    if (_cap_buf[i].byte_size() < need) {
      _cap_buf[i] = _mc->make_shared_buffer(need);
    }
    _cap_rows[i] = _pos;
  }
  const std::size_t need = head_span_(head) * (std::size_t)n * 2;
  if (_logits.byte_size() < need) { _logits = _mc->make_shared_buffer(need); }
  std::memcpy(_ids.contents(), rows.data(), (std::size_t)n * 4);
  _per_row = true;
  const bool ok = _lm->verify_rows_hidden(
      _cid, _x, n,
      [&](ComputeEncoder& enc) { embed_(enc, _ids, n, _x, 0); },
      [&](ComputeEncoder& enc, const SharedBuffer& hn) {
        head_rows_(enc, hn, head, 0, n);
      });
  _per_row = false;
  if (!ok) { return fail_(err, "the verify forward failed"); }
  _pending = n;
  if (_cap_host) { read_caps_(_cap_buf, n, &_cap); }
  return read_head_(head, logits, n);
}

bool
MetalAceMusicLm::commit_verify(int keep, std::string* err)
{
  const int n = _pending;
  if (n == 0) { return fail_(err, "no verify to commit"); }
  if (keep < 1 || keep > n) { return fail_(err, "keep 1..rows"); }
  ContextManager* cm = _lm->context_manager();
  if (keep < n && cm->kv_rollback(_cid, n - keep) < 0) {
    return fail_(err, "the K/V rollback");
  }
  // Row p's state is in the ring's slot p + 1: the cursor moves to the
  // last row kept (the test seam: to the last row run).
  const int adv = _test_skip_rb ? n : keep;
  for (int a = 0; a < adv; ++a) { cm->gdn_ring_advance(_cid); }
  _pos += keep;
  _pending = 0;
  return true;
}

// ---------------------------------------------------------------- memory

std::size_t
MetalAceMusicLm::resident_bytes() const
{
  std::size_t b = _lm ? _lm->resident_bytes() : 0;
  for (const SharedBuffer* p : {&_embed, &_embed_s, &_embed_b, &_proj,
                                &_scale, &_decay, &_table}) {
    b += p->byte_size();
  }
  return b;
}

std::size_t
MetalAceMusicLm::held_bytes(const std::string& dir,
                            const SessionContextIntf* s, std::string* err)
{
  (void)s;
  const auto w = MetalLlamaWeights::open_model(dir);
  if (!w.has_value()) {
    fail_(err, "no checkpoint at " + dir);
    return 0;
  }
  const Layout lay = layout_of_(*w);
  const std::string stack = lay.prefix + lay.seg;
  std::size_t b = 0;
  for (const std::string& n : w->tensor_names()) {
    if (n.rfind(stack, 0) != 0) { continue; }
    const auto* i = w->info(n);
    if (i == nullptr) { continue; }
    // The DeltaNet's A_log / dt_bias are held in f32.
    const bool f32 = n.find("linear_attn.A_log") != std::string::npos ||
                     n.find("linear_attn.dt_bias") != std::string::npos;
    b += f32 && i->dtype == "BF16" ? (std::size_t)i->nbytes * 2
                                   : (std::size_t)i->nbytes;
  }
  // The boundary: P, scale and decay, the table.
  b += (std::size_t)kLmHidden * kLmHidden * 2 + 2 * (std::size_t)kLmHidden * 2;
  b += (std::size_t)kLmContext * kLmHidden * 2;
  return b;
}

std::size_t
MetalAceMusicLm::run_bytes(const std::string& dir,
                           const SessionContextIntf* s, int max_tokens,
                           int depth, bool draft)
{
  const auto w = MetalLlamaWeights::open_model(dir);
  if (!w.has_value()) { return 0; }
  const Layout lay = layout_of_(*w);
  if (depth <= 0) {
    std::string e;
    depth = read_loop_(dir, &e).depth;
  }
  const int n = std::clamp(max_tokens, 1, kLmContext);
  const MetalQwenModel::Config qc =
      qwen_config_(s, dir, lay, depth, kLmContext);
  std::size_t b = MetalQwenModel::run_bytes(
      qc, n, 1, false, lay.bits != 0, false, 0, lay.bits == 0, false,
      0);
  // This class's own: ids and embeddings, P h and the write (the longest
  // prefix), the head's logits (the plan's window), the captures none.
  const std::size_t row = (std::size_t)kLmHidden * 2;
  b += (std::size_t)n * (4 + 3 * row);
  b += (std::size_t)tile_rows_(kMusicFirst) * 2;
  // The few rows on the matrix units (where they run): gate|up's
  // interleaved rows [8, 2 ffn], a residual's row and an up row, and a
  // head window's rows [rows, N16] (the plan's [0, kMusicFirst) the
  // widest; 16 rows at a time).
  b += ((std::size_t)8 * 2 * qc.ffn_inner + qc.hidden + qc.ffn_inner) * 2;
  b += (std::size_t)16 * ((kMusicFirst + 15) / 16 * 16) * 2;
  if (draft) {
    // Every linear visit's conv tail (f16) and DeltaNet state (f32), once
    // a shadow slot of the ring.
    std::size_t linear = 0;
    for (int V = 0; V < qc.n_visits(); ++V) {
      linear += qc.layer_is_full(qc.visit_layer(V)) ? 0 : 1;
    }
    const std::size_t state =
        linear *
        ((std::size_t)std::max(qc.gdn_conv_kernel - 1, 0) *
             qc.gdn_conv_dim * 2 +
         (std::size_t)qc.gdn_v_heads * qc.gdn_v_dim * qc.gdn_k_dim * 4);
    b += (std::size_t)kVerifyMax * state;
    b += (std::size_t)kDraftTaps * n * row;                 // captures
    b += (std::size_t)tile_rows_(kMusicFirst) * 2 * (kVerifyMax - 1);
    // The verify's few-row GEMV pipelines, built at its first round: on
    // an M5 the 4-bit pack's split-K tiles grew the device 5.5-7.3 MB
    // past everything else booked (the same run with them off did not).
    b += (std::size_t)16 << 20;
  }
  return b;
}

}  // namespace vpipe::genai::ace_music
