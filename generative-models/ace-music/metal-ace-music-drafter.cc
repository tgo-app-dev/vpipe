#include "generative-models/ace-music/metal-ace-music-drafter.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <chrono>
#include <map>
#include <sstream>

namespace vpipe::genai::ace_music {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

constexpr int kH = kLmHidden;       // 2048
constexpr int kTaps = 5;
constexpr int kFeat = kTaps * kH;   // 10240
constexpr int kHeads = 8, kKv = 2, kD = 256;
constexpr int kKvW = kKv * kD;      // 512
constexpr int kFfn = 6144;
constexpr int kRank = 256;
constexpr int kLayers = 5;
constexpr int kMaskId = 248077;
constexpr float kTheta = 1e7f;
constexpr int kPiece = 256;         // an ingest's rows at a time
constexpr int kGemvRows = 8;        // mm_'s GEMV rows at most
constexpr int kAttnChunk = 128;     // the split attention's keys a chunk

// The split attention's partials at a capacity: a block's rows x heads x
// chunks x (max, sum, 256 outputs) floats.
std::size_t
attn_part_bytes_(int capacity)
{
  const std::size_t P = (std::size_t)(capacity + kAttnChunk - 1) /
                        kAttnChunk;
  return (std::size_t)kDraftMax * kHeads * P * 258 * 4;
}
// The largest penalty window the stages use (the score's 100), as the
// sampled block's history buffer is booked.
constexpr int kDraftWindowMax = 128;

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = "[ace-music drafter] " + std::move(m); }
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

int
tile_rows_(int n)
{
  return (n + 7) / 8 * 8;
}

std::size_t
span_of_(const HeadRows& head)
{
  std::size_t s = 0;
  for (const auto& w : head.windows) {
    s += (std::size_t)tile_rows_(w.second - w.first);
  }
  return s;
}

FlexData
config_(const std::string& dir)
{
  std::ifstream f(dir + "/config.json");
  if (!f) { return FlexData(); }
  std::stringstream ss;
  ss << f.rdbuf();
  return FlexData::from_json(ss.str());
}

// What the layers hold: every tensor read.
std::vector<std::string>
held_names_()
{
  std::vector<std::string> n = {"fc.weight", "hidden_norm.weight",
                                "norm.weight",
                                "markov_head.markov_w1.weight",
                                "markov_head.markov_w2.weight"};
  for (int L = 0; L < kLayers; ++L) {
    const std::string p = "layers." + std::to_string(L) + ".";
    for (const char* t :
         {"input_layernorm.weight", "post_attention_layernorm.weight",
          "self_attn.q_proj.weight", "self_attn.k_proj.weight",
          "self_attn.v_proj.weight", "self_attn.o_proj.weight",
          "self_attn.q_norm.weight", "self_attn.k_norm.weight",
          "mlp.gate_proj.weight", "mlp.up_proj.weight",
          "mlp.down_proj.weight"}) {
      n.push_back(p + t);
    }
  }
  return n;
}

struct Windows {
  int count;
  int first[3];
  int n[3];
  int at[3];
};

}  // namespace

std::vector<int>
MetalAceMusicDrafter::taps_of(const std::string& dir, int depth)
{
  const FlexData j = config_(dir);
  if (!j.is_object()) { return {}; }
  const auto o = j.as_object();
  if (!o.contains("target_layer_ids_by_depth")) { return {}; }
  const FlexData by = o.at("target_layer_ids_by_depth");
  if (!by.is_object()) { return {}; }
  const auto bo = by.as_object();
  const std::string k = std::to_string(depth);
  if (!bo.contains(k)) { return {}; }
  const FlexData l = bo.at(k);
  std::vector<int> t;
  for (const auto& v : l.as_array()) { t.push_back((int)v.as_int()); }
  return t;
}

std::unique_ptr<MetalAceMusicDrafter>
MetalAceMusicDrafter::load(std::shared_ptr<WeightSet> ws, MetalAceMusicLm* lm,
                           std::string* err)
{
  if (!ws || lm == nullptr) {
    fail_(err, "no weights or no target");
    return nullptr;
  }
  std::unique_ptr<MetalAceMusicDrafter> d(new MetalAceMusicDrafter());
  d->_ws = std::move(ws);
  d->_lm = lm;
  d->_mc = lm->_mc;
  if (!d->init_(err)) { return nullptr; }
  return d;
}

MetalAceMusicDrafter::~MetalAceMusicDrafter() = default;

bool
MetalAceMusicDrafter::init_(std::string* err)
{
  const std::string dir = _ws->dir();
  const FlexData j = config_(dir);
  if (!j.is_object()) { return fail_(err, "no config.json in " + dir); }
  const auto o = j.as_object();
  auto num = [&](const char* k) {
    return o.contains(k) ? (long)o.at(k).as_int(-1) : -1L;
  };
  if (num("hidden_size") != kH || num("num_hidden_layers") != kLayers ||
      num("num_attention_heads") != kHeads ||
      num("num_key_value_heads") != kKv || num("head_dim") != kD ||
      num("intermediate_size") != kFfn || num("markov_rank") != kRank ||
      num("mask_token_id") != kMaskId) {
    return fail_(err, "config is not ACE-Music's DSpark drafter");
  }
  if (o.contains("rms_norm_eps")) {
    _eps = (float)o.at("rms_norm_eps").as_real(1e-6);
  }
  _taps = taps_of(dir, _lm->depth());
  if ((int)_taps.size() != kTaps) {
    return fail_(err, "no tap list for depth " +
                          std::to_string(_lm->depth()));
  }
  for (const int v : _taps) {
    if (v < 0 || v >= _lm->n_visits()) {
      return fail_(err, "a tap past the target's visits");
    }
  }
  auto T = [&](const std::string& n) {
    const auto* i = _ws->src().info(n);
    if (i == nullptr || i->dtype != "BF16") { return SharedBuffer(); }
    return _ws->tensor(n, _mc, WeightSet::Residency::Copied);
  };
  _fc = T("fc.weight");
  _hnorm = T("hidden_norm.weight");
  _norm = T("norm.weight");
  _w1 = T("markov_head.markov_w1.weight");
  _w2 = T("markov_head.markov_w2.weight");
  bool ok = !_fc.empty() && !_hnorm.empty() && !_norm.empty() &&
            !_w1.empty() && !_w2.empty() &&
            _fc.byte_size() == (std::size_t)kH * kFeat * 2 &&
            _w1.byte_size() == (std::size_t)kLmVocab * kRank * 2;
  _layers.resize(kLayers);
  for (int L = 0; L < kLayers && ok; ++L) {
    const std::string p = "layers." + std::to_string(L) + ".";
    Layer& l = _layers[(std::size_t)L];
    l.in_ln = T(p + "input_layernorm.weight");
    l.post_ln = T(p + "post_attention_layernorm.weight");
    l.q = T(p + "self_attn.q_proj.weight");
    l.k = T(p + "self_attn.k_proj.weight");
    l.v = T(p + "self_attn.v_proj.weight");
    l.o = T(p + "self_attn.o_proj.weight");
    l.qn = T(p + "self_attn.q_norm.weight");
    l.kn = T(p + "self_attn.k_norm.weight");
    l.gate = T(p + "mlp.gate_proj.weight");
    l.up = T(p + "mlp.up_proj.weight");
    l.down = T(p + "mlp.down_proj.weight");
    for (const SharedBuffer* b :
         {&l.in_ln, &l.post_ln, &l.q, &l.k, &l.v, &l.o, &l.qn, &l.kn,
          &l.gate, &l.up, &l.down}) {
      ok = ok && !b->empty();
    }
    ok = ok && l.k.byte_size() == (std::size_t)kKvW * kH * 2 &&
         l.down.byte_size() == (std::size_t)kH * kFfn * 2;
  }
  if (!ok) { return fail_(err, "a tensor is missing or not bf16"); }

  _lib = _mc->load_library("ace_music_lm_bf16");
  _fn_rms = _lib.function("ace_ds_rms");
  _fn_rope = _lib.function("ace_ds_head_norm_rope");
  _fn_attn = _lib.function("ace_ds_attn");
  _fn_swiglu = _lib.function("ace_ds_swiglu");
  _fn_add = _lib.function("ace_ds_add");
  _fn_pack = _lib.function("ace_ds_pack");
  _fn_markov = _lib.function("ace_ds_markov");
  _fn_pick = _lib.function("ace_ds_pick");
  _fn_sample = _lib.function("ace_ds_sample");
  {
    const char* e = std::getenv("VPIPE_ACE_MUSIC_DS_ATTN_SPLIT");
    if (e == nullptr || std::atoi(e) != 0) {
      _fn_attn_part = _lib.function("ace_ds_attn_part");
      _fn_attn_merge = _lib.function("ace_ds_attn_merge");
      _attn_split = _fn_attn_part.valid() && _fn_attn_merge.valid();
    }
  }
  {
    const char* e = std::getenv("VPIPE_ACE_MUSIC_DS_GEMV");
    if (e == nullptr || std::atoi(e) != 0) {
      _lib_gemv = _mc->load_library("dense_decode_bf16");
      _fn_gemv = _lib_gemv.function("dense_gemv_t_v32_f16");
    }
    const char* x = std::getenv("VPIPE_ACE_MUSIC_DS_NAX");
    if (_mc->supports_matrix_cores() &&
        (x == nullptr || std::atoi(x) != 0)) {
      _lib_nax = _mc->load_library("qmv_nax_rows_bf16");
      for (int k = 0; k < 4; ++k) {
        _fn_nax[k] = _lib_nax.function("qmv_nax_dense128_s" +
                                       std::to_string(1 << k));
        if (!_fn_nax[k].valid()) { _fn_nax[0] = {}; break; }
      }
    }
  }
  for (const auto* f : {&_fn_rms, &_fn_rope, &_fn_attn, &_fn_swiglu,
                        &_fn_add, &_fn_pack, &_fn_markov, &_fn_pick,
                        &_fn_sample}) {
    if (!f->valid()) { return fail_(err, "a kernel is missing"); }
  }
  _stream = _mc->make_command_stream();
  // The block's scratch (kDraftMax rows), the ingest piece's.
  auto mk = [&](std::size_t bytes) { return _mc->make_shared_buffer(bytes); };
  const std::size_t R = kDraftMax;
  _bids = mk(R * 4);
  _bh = mk(R * kH * 2);
  _ba = mk(R * kH * 2);
  _bq = mk(R * kH * 2);
  _bk = mk((std::size_t)kKvW * 2);
  _bo = mk(R * kH * 2);
  _bp = mk(R * kH * 2);
  _bg = mk(R * kFfn * 2);
  _bu = mk(R * kFfn * 2);
  _bn = mk(R * kH * 2);
  _picks = mk((R + 1) * 4);
  _suni = mk(R * 4);
  _sq = mk(R * (1 + 2 * (std::size_t)kDraftTopKMax) * 4);
  _packed = mk((std::size_t)kPiece * kFeat * 2);
  _fo = mk((std::size_t)kPiece * kH * 2);
  _hc = mk((std::size_t)kPiece * kH * 2);
  _ha = mk((std::size_t)kPiece * kH * 2);
  _hk = mk((std::size_t)kPiece * kKvW * 2);
  return true;
}

void
MetalAceMusicDrafter::ensure_cap_(int capacity)
{
  if (capacity <= _cap) { return; }
  // Grown in place: the rows written so far are copied over. An empty
  // cache is let go first (the old and the new are never held at once).
  if (_ctx == 0) {
    _K.clear();
    _V.clear();
  }
  std::vector<SharedBuffer> K, V;
  const std::size_t row = (std::size_t)kKvW * 2;
  for (int L = 0; L < kLayers; ++L) {
    K.push_back(_mc->make_shared_buffer((std::size_t)capacity * row));
    V.push_back(_mc->make_shared_buffer((std::size_t)capacity * row));
    if (_ctx > 0) {
      std::memcpy(K.back().contents(), _K[(std::size_t)L].contents(),
                  (std::size_t)_ctx * row);
      std::memcpy(V.back().contents(), _V[(std::size_t)L].contents(),
                  (std::size_t)_ctx * row);
    }
  }
  _K = std::move(K);
  _V = std::move(V);
  _cap = capacity;
  if (_attn_split) {
    _apart = SharedBuffer{};
    _apart = _mc->make_shared_buffer(attn_part_bytes_(capacity));
  }
}

bool
MetalAceMusicDrafter::reset(int capacity, std::string* err)
{
  if (capacity < 1 || capacity > kLmContext + kDraftMax + 1) {
    return fail_(err, "a capacity past the table");
  }
  if (!settle(err)) { return false; }
  _ctx = 0;
  ensure_cap_(capacity);
  return true;
}

void
MetalAceMusicDrafter::mm_(ComputeEncoder& enc, const SharedBuffer& x,
                          std::size_t xoff, const SharedBuffer& w,
                          const SharedBuffer& y, std::size_t yoff, int rows,
                          int n, int k) const
{
  if (rows <= 8 && _fn_nax[0].valid() && n % 16 == 0 && k % 128 == 0 &&
      (std::size_t)n * (std::size_t)k < (std::size_t{1} << 31)) {
    // (qmv_nax_rows' rule: K split by shape, a dense one stopping where
    // the tiles alone fill the GPU)
    int sk = std::clamp(k / 512, 1, 8);
    sk = std::clamp(std::min(sk, 4096 / ((n + 31) / 32)), 1, 8);
    const int ki = sk >= 8 ? 3 : sk >= 4 ? 2 : sk >= 2 ? 1 : 0;
    const unsigned tg = 32u << ki;
    enc.set_function(_fn_nax[ki]);
    enc.set_buffer(0, w); enc.set_buffer(1, w); enc.set_buffer(2, w);
    enc.set_buffer(3, x, xoff); enc.set_buffer(4, y, yoff);
    enc.set_constant(5, k); enc.set_constant(6, n);
    enc.set_constant(7, rows);
    enc.dispatch({tg, (unsigned)((n + 31) / 32), 1}, {tg, 1, 1});
    return;
  }
  if (rows <= kGemvRows && _fn_gemv.valid() && n % 8 == 0) {
    enc.set_function(_fn_gemv);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, w);
    enc.set_buffer(2, y, yoff);
    enc.set_constant(3, k);
    enc.set_constant(4, n);
    enc.dispatch({32u * (unsigned)rows, (unsigned)((n / 8) * 2), 1},
                 {32, 2, 1});
    return;
  }
  _lm->_ops->gemm(enc, x, xoff, w, nullptr, y, yoff, rows, n, k);
}

bool
MetalAceMusicDrafter::ingest_packed_(int n, std::string* err, bool hold)
{
  // _packed holds n rows of taps; append them at _ctx.
  ComputeEncoder enc = _stream.begin_compute();
  mm_(enc, _packed, 0, _fc, _fo, 0, n, kH, kFeat);
  auto rms = [&](const SharedBuffer& x, const SharedBuffer& w,
                 const SharedBuffer& y, int rows) {
    enc.set_function(_fn_rms);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w);
    enc.set_buffer(2, y);
    enc.set_constant(3, kH);
    enc.set_constant(4, _eps);
    enc.set_constant(5, kH);
    enc.set_constant(6, kH);
    enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
  };
  rms(_fo, _hnorm, _hc, n);
  const std::size_t at = (std::size_t)_ctx * kKvW * 2;
  for (int L = 0; L < kLayers; ++L) {
    const Layer& l = _layers[(std::size_t)L];
    rms(_hc, l.in_ln, _ha, n);
    mm_(enc, _ha, 0, l.k, _hk, 0, n, kKvW, kH);
    enc.set_function(_fn_rope);
    enc.set_buffer(0, _hk);
    enc.set_buffer(1, l.kn);
    enc.set_buffer(2, _K[(std::size_t)L], at);
    enc.set_constant(3, kKvW);
    enc.set_constant(4, kKvW);
    enc.set_constant(5, _ctx);
    enc.set_constant(6, _eps);
    enc.set_constant(7, kTheta);
    enc.dispatch({256, (unsigned)n, (unsigned)kKv}, {256, 1, 1});
    mm_(enc, _ha, 0, l.v, _V[(std::size_t)L], at, n, kKvW, kH);
  }
  enc.end();
  _ctx += n;
  if (hold) {
    _held = true;
    return true;
  }
  _held = false;
  std::string werr;
  if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  return true;
}

bool
MetalAceMusicDrafter::settle(std::string* err)
{
  if (!_held) { return true; }
  _held = false;
  std::string werr;
  if (!_stream.commit().wait_ok(&werr)) { return fail_(err, werr); }
  return true;
}

bool
MetalAceMusicDrafter::ingest(int n, std::string* err, bool hold)
{
  static const bool may_hold = [] {
    const char* v = std::getenv("VPIPE_ACE_MUSIC_DS_HOLD");
    return v == nullptr || std::atoi(v) != 0;
  }();
  hold = hold && may_hold && n <= kPiece;
  if (n < 0) { return fail_(err, "a negative ingest"); }
  if (_lm->_cap_visits != _taps || _lm->_cap_buf.size() != _taps.size()) {
    return fail_(err, "the target does not capture the drafter's taps");
  }
  if (_ctx + n > _cap) { return fail_(err, "an ingest past the capacity"); }
  for (int r0 = 0; r0 < n; r0 += kPiece) {
    const int m = std::min(kPiece, n - r0);
    {
      ComputeEncoder enc = _stream.begin_compute();
      for (int t = 0; t < kTaps; ++t) {
        enc.set_function(_fn_pack);
        enc.set_buffer(0, _lm->_cap_buf[(std::size_t)t],
                       (std::size_t)r0 * kH * 2);
        enc.set_buffer(1, _packed);
        enc.set_constant(2, kH);
        enc.set_constant(3, kFeat);
        enc.set_constant(4, t * kH);
        enc.dispatch({(unsigned)kH, (unsigned)m, 1}, {256, 1, 1});
      }
      enc.end();
    }
    if (!ingest_packed_(m, err, hold)) { return false; }
  }
  return true;
}

bool
MetalAceMusicDrafter::ingest_host(const float* taps, int n, std::string* err)
{
  if (_ctx + n > _cap) { return fail_(err, "an ingest past the capacity"); }
  if (!settle(err)) { return false; }
  for (int r0 = 0; r0 < n; r0 += kPiece) {
    const int m = std::min(kPiece, n - r0);
    auto* p = static_cast<std::uint16_t*>(_packed.contents());
    const float* s = taps + (std::size_t)r0 * kFeat;
    for (std::size_t i = 0; i < (std::size_t)m * kFeat; ++i) {
      p[i] = bf16_(s[i]);
    }
    if (!ingest_packed_(m, err)) { return false; }
  }
  return true;
}

bool
MetalAceMusicDrafter::draft(std::int32_t anchor, int count,
                            const HeadRows& head, double penalty, int window,
                            const std::vector<std::int32_t>& history,
                            std::vector<std::int32_t>* drafts,
                            std::string* err, std::vector<float>* logits)
{
  return draft_(anchor, count, head, penalty, window, history, nullptr,
                nullptr, drafts, nullptr, err, logits);
}

bool
MetalAceMusicDrafter::draft_sampled(std::int32_t anchor, int count,
                                    const HeadRows& head,
                                    const LmSampling& s,
                                    const std::vector<std::int32_t>& history,
                                    const std::vector<float>& uniforms,
                                    std::vector<std::int32_t>* drafts,
                                    std::vector<DraftQ>* q, std::string* err,
                                    std::vector<float>* logits)
{
  if ((int)uniforms.size() < count) { return fail_(err, "few uniforms"); }
  return draft_(anchor, count, head, s.penalty, s.window, history, &s,
                &uniforms, drafts, q, err, logits);
}

void
MetalAceMusicDrafter::profile(double out[8], int* drafts)
{
  for (int i = 0; i < 8; ++i) {
    out[i] = _prof[i];
    _prof[i] = 0;
  }
  *drafts = _prof_n;
  _prof_n = 0;
}

std::vector<float>
MetalAceMusicDrafter::test_bias(const HeadRows& head) const
{
  std::vector<float> out;
  const auto* b = static_cast<const float*>(_bias.contents());
  int at = 0;
  for (const auto& w : head.windows) {
    const int n = w.second - w.first;
    out.insert(out.end(), b + at, b + at + n);
    at += tile_rows_(n);
  }
  return out;
}

bool
MetalAceMusicDrafter::draft_(std::int32_t anchor, int count,
                             const HeadRows& head, double penalty,
                             int window,
                             const std::vector<std::int32_t>& history,
                             const LmSampling* sp,
                             const std::vector<float>* uniforms,
                             std::vector<std::int32_t>* drafts,
                             std::vector<DraftQ>* q, std::string* err,
                             std::vector<float>* logits)
{
  if (count < 1 || count > kDraftMax) { return fail_(err, "a bad count"); }
  if (_ctx + 1 > _cap) { return fail_(err, "a draft past the capacity"); }
  if (anchor < 0 || anchor >= kLmVocab) { return fail_(err, "a bad anchor"); }
  if (head.windows.empty() || head.windows.size() > 3) {
    return fail_(err, "a head of 1-3 windows");
  }
  const std::size_t span = span_of_(head);
  if (span > _span_cap) {
    _bias = _mc->make_shared_buffer(span * 4);
    _factor = _mc->make_shared_buffer(span * 4);
    auto* f = static_cast<float*>(_factor.contents());
    std::fill(f, f + span, 1.0f);
    _span_cap = span;
  }
  Windows win{};
  win.count = (int)head.windows.size();
  {
    int at = 0;
    for (int w = 0; w < win.count; ++w) {
      const auto& hw = head.windows[(std::size_t)w];
      win.first[w] = hw.first;
      win.n[w] = hw.second - hw.first;
      win.at[w] = at;
      at += tile_rows_(win.n[w]);
    }
  }
  auto index_of = [&](std::int32_t id) {
    for (int w = 0; w < win.count; ++w) {
      if (id >= win.first[w] && id < win.first[w] + win.n[w]) {
        return win.at[w] + id - win.first[w];
      }
    }
    return -1;
  };
  // The window penalty's factors (restored after the draft).
  std::vector<int> touched;
  const bool pen = window > 0 && penalty != 1.0;
  if (sp == nullptr && pen && !history.empty()) {
    std::map<std::int32_t, int> counts;
    const std::size_t from = history.size() > (std::size_t)window
                                 ? history.size() - (std::size_t)window
                                 : 0;
    for (std::size_t i = from; i < history.size(); ++i) {
      ++counts[history[i]];
    }
    auto* f = static_cast<float*>(_factor.contents());
    for (const auto& [id, c] : counts) {
      const int i = index_of(id);
      if (i < 0) { continue; }
      f[i] = (float)std::pow(penalty, (double)c);
      touched.push_back(i);
    }
  }
  // A sampled block: the history's tail and the penalty's powers.
  struct {
    int hist, window, top_k;
    float top_p, inv_t;
    int stride;
  } sa{};
  if (sp != nullptr) {
    const int h = pen ? std::min(window, (int)history.size()) : 0;
    if (h + 1 > _shist_cap || _shist.empty()) {
      const int cap = std::max(h + 1, 64);
      _shist = _mc->make_shared_buffer((std::size_t)cap * 4);
      _spow = _mc->make_shared_buffer((std::size_t)(cap + kDraftMax) * 4);
      _shist_cap = cap;
    }
    auto* hp = static_cast<std::int32_t*>(_shist.contents());
    std::copy(history.end() - h, history.end(), hp);
    auto* pw = static_cast<float*>(_spow.contents());
    for (int c = 0; c <= h + kDraftMax - 1 && c < _shist_cap + kDraftMax;
         ++c) {
      pw[c] = pen ? (float)std::pow(penalty, (double)c) : 1.0f;
    }
    auto* u = static_cast<float*>(_suni.contents());
    for (int i = 0; i < count; ++i) { u[i] = (*uniforms)[(std::size_t)i]; }
    sa.hist = h;
    sa.window = pen ? window : 0;
    sa.top_k = std::min(sp->top_k > 0 ? sp->top_k : kDraftTopKMax,
                        kDraftTopKMax);
    sa.top_p = (float)sp->top_p;
    sa.inv_t = 1.0f / (float)std::max(sp->temperature, 1e-5);
    sa.stride = 1 + 2 * kDraftTopKMax;
  }
  {
    auto* b = static_cast<std::int32_t*>(_bids.contents());
    b[0] = anchor;
    for (int i = 1; i < count; ++i) { b[i] = kMaskId; }
    static_cast<std::int32_t*>(_picks.contents())[0] = anchor;
  }
  // The head writes the target's logits buffer, a slot a row: grown
  // here, before anything is encoded over it.
  if (_lm->_logits.byte_size() < span * (std::size_t)count * 2) {
    _lm->_logits = _mc->make_shared_buffer(span * (std::size_t)count * 2);
  }
  ComputeEncoder enc = _stream.begin_compute();
  auto rms = [&](const SharedBuffer& x, const SharedBuffer& w,
                 const SharedBuffer& y, int rows) {
    enc.set_function(_fn_rms);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w);
    enc.set_buffer(2, y);
    enc.set_constant(3, kH);
    enc.set_constant(4, _eps);
    enc.set_constant(5, kH);
    enc.set_constant(6, kH);
    enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
  };
  auto rope = [&](const SharedBuffer& src, const SharedBuffer& w,
                  const SharedBuffer& dst, std::size_t dst_off, int stride,
                  int rows, int heads) {
    enc.set_function(_fn_rope);
    enc.set_buffer(0, src);
    enc.set_buffer(1, w);
    enc.set_buffer(2, dst, dst_off);
    enc.set_constant(3, stride);
    enc.set_constant(4, stride);
    enc.set_constant(5, _ctx);
    enc.set_constant(6, _eps);
    enc.set_constant(7, kTheta);
    enc.dispatch({256, (unsigned)rows, (unsigned)heads}, {256, 1, 1});
  };
  auto add = [&](const SharedBuffer& x, const SharedBuffer& y, int rows) {
    enc.set_function(_fn_add);
    enc.set_buffer(0, x);
    enc.set_buffer(1, y);
    const std::uint32_t cnt = (std::uint32_t)rows * kH;
    enc.set_constant(2, cnt);
    enc.dispatch({cnt, 1, 1}, {256, 1, 1});
  };
  // VPIPE_ACE_MUSIC_DS_PROFILE=1: a commit and wait between the
  // sections (the stack, the head, the Markov bias, the pick / sample),
  // each one's ms accumulated (profile()).
  static const bool prof = [] {
    const char* v = std::getenv("VPIPE_ACE_MUSIC_DS_PROFILE");
    return v != nullptr && (v[0] == '1' || v[0] == '2');
  }();
  // =2: the stack's sections too (projections, attention, output, MLP:
  // _prof[4..7]), a commit a section a layer.
  static const bool fine = [] {
    const char* v = std::getenv("VPIPE_ACE_MUSIC_DS_PROFILE");
    return v != nullptr && v[0] == '2';
  }();
  auto pt = std::chrono::steady_clock::now();
  auto mark = [&](int sec) {
    if (!prof) { return; }
    enc.end();
    std::string e2;
    _held = false;
    (void)_stream.commit().wait_ok(&e2);
    const auto t = std::chrono::steady_clock::now();
    _prof[sec] += std::chrono::duration<double>(t - pt).count() * 1e3;
    pt = t;
    enc = _stream.begin_compute();
  };
  if (prof) { ++_prof_n; }
  auto fmark = [&](int sec) {
    if (fine) { mark(sec); }
  };
  const int c = count;
  _lm->embed_(enc, _bids, c, _bh, 0);
  rms(_bh, _hnorm, _bh, c);
  const std::size_t at = (std::size_t)_ctx * kKvW * 2;
  for (int L = 0; L < kLayers; ++L) {
    const Layer& l = _layers[(std::size_t)L];
    rms(_bh, l.in_ln, _ba, c);
    mm_(enc, _ba, 0, l.q, _bq, 0, c, kH, kH);
    rope(_bq, l.qn, _bq, 0, kH, c, kHeads);
    // The anchor's key and value: the cache's next slot (an ingest of the
    // anchor's own row overwrites it later).
    mm_(enc, _ba, 0, l.k, _bk, 0, 1, kKvW, kH);
    rope(_bk, l.kn, _K[(std::size_t)L], at, kKvW, 1, kKv);
    mm_(enc, _ba, 0, l.v, _V[(std::size_t)L], at, 1, kKvW, kH);
    fmark(4);
    enc.set_function(_attn_split ? _fn_attn_part : _fn_attn);
    enc.set_buffer(0, _bq);
    enc.set_buffer(1, _K[(std::size_t)L]);
    enc.set_buffer(2, _V[(std::size_t)L]);
    enc.set_buffer(3, _bo);
    enc.set_constant(4, _ctx + 1);
    enc.set_constant(5, kHeads);
    enc.set_constant(6, kKv);
    enc.set_constant(7, 1.0f / std::sqrt((float)kD));
    if (_attn_split) {
      const int nch = (_ctx + 1 + kAttnChunk - 1) / kAttnChunk;
      const int P = (_cap + kAttnChunk - 1) / kAttnChunk;
      enc.set_buffer(8, _apart);
      enc.set_constant(9, kAttnChunk);
      enc.set_constant(10, P);
      enc.dispatch({256u * (unsigned)nch, (unsigned)c, (unsigned)kHeads},
                   {256, 1, 1});
      enc.set_function(_fn_attn_merge);
      enc.set_buffer(3, _bo);
      enc.set_constant(5, kHeads);
      enc.set_buffer(8, _apart);
      enc.set_constant(10, P);
      enc.set_constant(11, nch);
      enc.dispatch({32, (unsigned)c, (unsigned)kHeads}, {32, 1, 1});
    } else {
      enc.dispatch({256, (unsigned)c, (unsigned)kHeads}, {256, 1, 1});
    }
    fmark(5);
    mm_(enc, _bo, 0, l.o, _bp, 0, c, kH, kH);
    add(_bh, _bp, c);
    fmark(6);
    rms(_bh, l.post_ln, _ba, c);
    mm_(enc, _ba, 0, l.gate, _bg, 0, c, kFfn, kH);
    mm_(enc, _ba, 0, l.up, _bu, 0, c, kFfn, kH);
    {
      enc.set_function(_fn_swiglu);
      enc.set_buffer(0, _bg);
      enc.set_buffer(1, _bu);
      enc.set_buffer(2, _bg);
      const std::uint32_t cnt = (std::uint32_t)c * kFfn;
      enc.set_constant(3, cnt);
      enc.dispatch({cnt, 1, 1}, {256, 1, 1});
    }
    mm_(enc, _bg, 0, l.down, _bp, 0, c, kH, kFfn);
    add(_bh, _bp, c);
    fmark(7);
  }
  rms(_bh, _norm, _bn, c);
  mark(0);
  for (int r = 0; r < c; ++r) { _lm->head_(enc, _bn, head, r, r); }
  mark(1);
  for (int i = 0; i < c; ++i) {
    for (int w = 0; w < win.count; ++w) {
      enc.set_function(_fn_markov);
      enc.set_buffer(0, _w1);
      enc.set_buffer(1, _w2, (std::size_t)win.first[w] * kRank * 2);
      enc.set_buffer(2, _bias, (std::size_t)win.at[w] * 4);
      enc.set_buffer(3, _picks);
      enc.set_constant(4, i);
      enc.set_constant(5, win.n[w]);
      const unsigned tg = (unsigned)((win.n[w] + 7) / 8);
      enc.dispatch({tg * 256u, 1, 1}, {256, 1, 1});
    }
    mark(2);
    enc.set_function(sp != nullptr ? _fn_sample : _fn_pick);
    enc.set_buffer(0, _lm->_logits, span * (std::size_t)i * 2);
    enc.set_buffer(1, _bias);
    enc.set_buffer(2, _factor);
    enc.set_buffer(3, _picks);
    enc.set_constant(4, i);
    enc.set_constant(5, win);
    if (sp != nullptr) {
      enc.set_buffer(6, _shist);
      enc.set_constant(7, sa);
      enc.set_buffer(8, _spow);
      enc.set_buffer(9, _suni);
      enc.set_buffer(10, _sq);
    }
    enc.dispatch({1024, 1, 1}, {1024, 1, 1});
    mark(3);
  }
  enc.end();
  std::string werr;
  _held = false;
  const bool ok = _stream.commit().wait_ok(&werr);
  if (prof) {
    _prof[3] += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - pt).count() * 1e3;
  }
  {
    auto* f = static_cast<float*>(_factor.contents());
    for (const int i : touched) { f[i] = 1.0f; }
  }
  if (!ok) { return fail_(err, werr); }
  const auto* p = static_cast<const std::int32_t*>(_picks.contents());
  drafts->assign(p + 1, p + 1 + c);
  if (q != nullptr) {
    q->resize((std::size_t)c);
    const auto* o = static_cast<const std::int32_t*>(_sq.contents());
    for (int i = 0; i < c; ++i) {
      const std::int32_t* r = o + (std::size_t)i * (1 + 2 * kDraftTopKMax);
      const int n = r[0];
      const auto* qv = reinterpret_cast<const float*>(r + 1 + kDraftTopKMax);
      DraftQ& d = (*q)[(std::size_t)i];
      d.ids.assign(r + 1, r + 1 + n);
      d.q.assign(qv, qv + n);
    }
  }
  if (logits != nullptr) { _lm->read_head_(head, logits, c); }
  return true;
}

std::size_t
MetalAceMusicDrafter::held_bytes(const std::string& dir)
{
  const auto w = MetalLlamaWeights::open_model(dir);
  if (!w.has_value()) { return 0; }
  std::size_t b = 0;
  for (const std::string& n : held_names_()) {
    const auto* i = w->info(n);
    if (i != nullptr) { b += (std::size_t)i->nbytes; }
  }
  return b;
}

std::size_t
MetalAceMusicDrafter::resident_bytes() const
{
  std::size_t b = _fc.byte_size() + _hnorm.byte_size() + _norm.byte_size() +
                  _w1.byte_size() + _w2.byte_size();
  for (const Layer& l : _layers) {
    for (const SharedBuffer* x :
         {&l.in_ln, &l.post_ln, &l.q, &l.k, &l.v, &l.o, &l.qn, &l.kn,
          &l.gate, &l.up, &l.down}) {
      b += x->byte_size();
    }
  }
  return b;
}

std::size_t
MetalAceMusicDrafter::run_bytes(int capacity)
{
  const std::size_t cap = (std::size_t)std::max(capacity, 1);
  const std::size_t R = kDraftMax;
  std::size_t b = 2 * kLayers * cap * kKvW * 2;              // K / V
  b += (std::size_t)kPiece * (kFeat + 3 * kH + kKvW) * 2;     // a piece
  b += R * 4 + R * kH * 2 * 6 + (std::size_t)kKvW * 2 +       // a block
       R * kFfn * 2 * 2 + (R + 1) * 4;
  b += R * 4 + R * (1 + 2 * (std::size_t)kDraftTopKMax) * 4;  // sampled
  b += (std::size_t)(kDraftWindowMax + 1) * 4 +               // history
       (std::size_t)(kDraftWindowMax + 1 + R) * 4;            // powers
  b += (std::size_t)tile_rows_(kMusicFirst) * 4 * 2;          // bias, f
  b += attn_part_bytes_((int)cap);                             // partials
  return b;
}

}  // namespace vpipe::genai::ace_music
