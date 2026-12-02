// MetalInkling2Model's DSpark drafter: Inkling 2 Mini's own 3-layer block
// drafter as Unsloth's dspark-*.gguf carries it (llama.cpp's `dflash`
// arch; src/models/dflash.cpp + dspark.cpp and common/speculative.cpp's
// DSpark driver, read as data -- transformers carries no drafter).
//
//   context   every token the target processes gives four features --
//             the inputs of three visits (`dflash.target_layers`) and the
//             final norm's output -- which each drafter layer mixes
//             (ctx_mix), norms (ctx_norm) and projects to a K (q / k norm,
//             NeoX RoPE at the token's position) and a V of its own
//             context; f_rnn, the same mix by markov_ctx_mix, of the last
//             one.
//   draft     the block [the last token -- its embedding normed by the
//             drafter's token_embd_norm --, mask rows] at the next
//             positions through the layers: pre-norm attention (q / k
//             norms, NeoX RoPE theta 1e6) over the context -- the sliding
//             layers its last window - 1 positions -- and the whole block,
//             unmasked; a SwiGLU MLP; the output norm; the target's head
//             (no softcap). Then for each draft row in turn the Markov
//             RNN: joint = [state, markov_w1[previous token], the row's
//             hidden, f_rnn] -> joint_proj -> gate / candidate / output;
//             the row's logits + markov_w2 (output) + bias, softcapped;
//             its argmax the draft and the next row's previous token.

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
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>

namespace vpipe::genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

namespace fs = std::filesystem;

// A sliding layer's ring: the window's positions and a verify's rows
// past them, so the rows a verify rejects never overwrite a kept one.
constexpr int kRingSlack = 8;

std::string
lower_(std::string s)
{
  for (char& c : s) { c = (char)std::tolower((unsigned char)c); }
  return s;
}

}  // namespace

bool
MetalInkling2Model::is_dspark_gguf(const std::string& path)
{
  auto g = GgufFile::open(path);
  if (!g) { return false; }
  const auto a = g->get_string("general.architecture");
  return a && *a == "dflash" && g->tensor("markov_w1.weight") != nullptr &&
         g->tensor("blk.0.ctx_mix.weight") != nullptr;
}

std::string
MetalInkling2Model::find_dspark(const std::string& model)
{
  std::error_code ec;
  const fs::path dir = fs::is_directory(model, ec)
      ? fs::path(model) : fs::path(model).parent_path();
  std::vector<std::string> found;
  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const fs::path p = e.path();
    if (p.extension() != ".gguf") { continue; }
    const std::string n = lower_(p.filename().string());
    if (n.find("dspark") == std::string::npos &&
        n.find("dflash") == std::string::npos) {
      continue;
    }
    if (is_dspark_gguf(p.string())) { found.push_back(p.string()); }
  }
  // the Q8_0 first (the repo's default), else the first by name
  std::sort(found.begin(), found.end());
  for (const auto& f : found) {
    if (lower_(fs::path(f).filename().string()).find("q8_0") !=
        std::string::npos) {
      return f;
    }
  }
  return found.empty() ? std::string() : found.front();
}

int
MetalInkling2Model::dspark_block() const noexcept
{
  return _dsp != nullptr ? _dsp->block : 0;
}

std::size_t
MetalInkling2Model::dspark_weight_bytes() const noexcept
{
  return _dsp != nullptr ? _dsp->bytes : 0;
}

void
MetalInkling2Model::detach_dspark()
{
  _dsp.reset();
  _dctx.clear();
  _cring = {};
  for (SharedBuffer* b : {&_taps, &_dmix, &_dy, &_dk, &_dv}) { *b = {}; }
  _taps_rows = 0;
}

bool
MetalInkling2Model::attach_dspark(std::shared_ptr<WeightSet> ws,
                                  const std::string& gguf, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = "DSpark: " + std::move(m); }
    return false;
  };
  if (ws == nullptr) { return fail("no weights"); }
  auto g = GgufFile::open(gguf);
  if (!g) { return fail("cannot open " + gguf); }
  const auto arch = g->get_string("general.architecture");
  if (!arch || *arch != "dflash" || g->tensor("markov_w1.weight") == nullptr) {
    return fail(gguf + " is not a DSpark drafter");
  }
  const Config& c = _cfg;
  auto gi = [&](const char* k, std::int64_t d) {
    const auto v = g->get_int(std::string("dflash.") + k);
    return v ? *v : d;
  };
  auto gf = [&](const char* k, double d) {
    const auto v = g->get_float(std::string("dflash.") + k);
    return v ? *v : d;
  };
  auto gb = [&](const char* k) {
    const auto v = g->get_int(std::string("dflash.") + k);
    return v && *v != 0;
  };
  auto d = std::make_unique<Dspark>();
  d->layers = (int)gi("block_count", 0);
  d->H = (int)gi("embedding_length", 0);
  d->ffn = (int)gi("feed_forward_length", 0);
  d->nh = (int)gi("attention.head_count", 0);
  d->nkv = (int)gi("attention.head_count_kv", 0);
  d->D = (int)gi("attention.key_length", 0);
  d->window = (int)gi("attention.sliding_window", 0);
  d->block = (int)gi("block_size", 0);
  d->theta = (float)gf("rope.freq_base", 1e6);
  d->eps = (float)gf("attention.layer_norm_rms_epsilon", 1e-6);
  d->cap = (float)gf("final_logit_softcapping", 0.0);
  d->vocab = c.vocab;
  for (std::int64_t t : g->get_int_array("dflash.target_layers")) {
    d->taps.push_back((int)t);
  }
  const auto swa = g->get_int_array("dflash.attention.sliding_window_pattern");
  const int V = c.visits();
  // what this port runs: the Inkling 2 base backbone, the Markov context
  // head, no confidence head, the anchor a bonus slot
  if (d->H != c.hidden || d->D != 128 || d->nh <= 0 || d->nkv <= 0 ||
      d->nh % d->nkv != 0 || d->nh / d->nkv > 4 || d->layers <= 0 ||
      d->block < 2 || d->block > 8 || d->cap <= 0.0f ||
      (int)swa.size() != d->layers) {
    return fail(fmt("unexpected sizes (hidden {}, heads {} / {}, head "
                    "dim {}, block {})", d->H, d->nh, d->nkv, d->D,
                    d->block)());
  }
  if (!gb("has_markov_context") || gb("sample_from_anchor") ||
      gb("has_confidence_head")) {
    return fail("not the Markov-context drafter of Inkling 2 (the anchor "
                "a bonus slot, no confidence head)");
  }
  if (d->taps.size() != 4 || d->taps.back() != V) {
    return fail(fmt("target layers {} of {} visits: expected three "
                    "visits and the stack's end", d->taps.size(), V)());
  }
  for (std::size_t k = 0; k + 1 < d->taps.size(); ++k) {
    if (d->taps[k] < 0 || d->taps[k] >= V) {
      return fail(fmt("target layer {} outside the {} visits", d->taps[k],
                      V)());
    }
  }

  std::string why;
  auto info = [&](const std::string& n) { return g->tensor(n); };
  auto raw = [&](const std::string& n) -> SharedBuffer {
    if (info(n) == nullptr) { return {}; }
    SharedBuffer b = ws->tensor(n, _mc, WeightSet::Residency::Copied);
    d->bytes += b.byte_size();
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
  auto lin = [&](const std::string& n, int N, int K) -> Lin {
    const GgufFile::Tensor* t = info(n);
    if (t == nullptr || t->dims.size() < 2 || t->dims[0] != K ||
        t->dims[1] != N || !inkling2::readable(t->type) ||
        inkling2::row_bytes(t->type, K) < 0) {
      if (why.empty()) {
        why = n + ": missing, or an unexpected shape or type";
      }
      return {};
    }
    Lin l = specialize_(t->type, N, K, raw(n));
    if (!l.gemv[0].valid() && why.empty()) {
      why = n + ": its kernels did not build";
    }
    return l;
  };
  const int H = d->H, qd = d->nh * d->D, kvd = d->nkv * d->D;
  d->L.resize((std::size_t)d->layers);
  for (int L = 0; L < d->layers; ++L) {
    const std::string p = "blk." + std::to_string(L) + ".";
    DsLayer& ly = d->L[(std::size_t)L];
    ly.sliding = swa[(std::size_t)L] != 0;
    ly.attn_norm = f32(p + "attn_norm.weight", H);
    ly.q_norm = f32(p + "attn_q_norm.weight", d->D);
    ly.k_norm = f32(p + "attn_k_norm.weight", d->D);
    ly.ffn_norm = f32(p + "ffn_norm.weight", H);
    ly.ctx_mix = f32(p + "ctx_mix.weight", 4);
    ly.ctx_norm = f32(p + "ctx_norm.weight", H);
    ly.k_ctx_norm = f32(p + "attn_k_ctx_norm.weight", d->D);
    ly.q = lin(p + "attn_q.weight", qd, H);
    ly.k = lin(p + "attn_k.weight", kvd, H);
    ly.v = lin(p + "attn_v.weight", kvd, H);
    ly.o = lin(p + "attn_output.weight", H, qd);
    ly.gate = lin(p + "ffn_gate.weight", d->ffn, H);
    ly.up = lin(p + "ffn_up.weight", d->ffn, H);
    ly.down = lin(p + "ffn_down.weight", H, d->ffn);
    ly.k_ctx = lin(p + "attn_k_ctx.weight", kvd, H);
    ly.v_ctx = lin(p + "attn_v_ctx.weight", kvd, H);
  }
  d->tok_norm = f32("token_embd_norm.weight", H);
  d->out_norm = f32("output_norm.weight", H);
  d->mask = f32("mask_embd.weight", (std::int64_t)(d->block - 1) * H);
  d->mctx_mix = f32("markov_ctx_mix.weight", 4);
  d->mctx_norm = f32("markov_ctx_norm.weight", H);
  {
    const GgufFile::Tensor* t = info("markov_w1.weight");
    if (t == nullptr || t->type != ggml::kBF16 || t->dims.size() != 2 ||
        t->dims[1] != c.vocab) {
      if (why.empty()) { why = "markov_w1: not BF16 [rank, vocab]"; }
    } else {
      d->R = (int)t->dims[0];
      d->w1 = raw("markov_w1.weight");
    }
  }
  const int R = d->R;
  if (R > 0) {
    d->w2 = lin("markov_w2.weight", c.vocab, R);
    d->w2bias = f32("markov_w2.bias", c.vocab);
    d->joint = lin("joint_proj.weight", 3 * R, 2 * R + 2 * H);
    d->jbias = f32("joint_proj.bias", 3 * R);
  }
  if (!why.empty()) { return fail(why); }

  // kernels
  _fn_dsp_mix = _lib.function("ink_dsp_mix");
  _fn_dsp_heads = _lib.function("ink_dsp_heads");
  _fn_dsp_attn = _lib.function("ink_dsp_attn");
  _fn_dsp_merge = _lib.function("ink_dsp_merge");
  _fn_dsp_add = _lib.function("ink_dsp_add");
  _fn_dsp_swiglu = _lib.function("ink_dsp_swiglu");
  _fn_dsp_joint = _lib.function("ink_dsp_joint");
  _fn_dsp_gru = _lib.function("ink_dsp_gru");
  _fn_dsp_pick = _lib.function("ink_dsp_pick");
  _fn_conv_ring = _lib.function("ink_conv_state_ring");
  _fn_copy_words = _lib.function("ink_copy_words");
  for (const auto* f :
       {&_fn_dsp_mix, &_fn_dsp_heads, &_fn_dsp_attn, &_fn_dsp_merge,
        &_fn_dsp_add, &_fn_dsp_swiglu, &_fn_dsp_joint, &_fn_dsp_gru,
        &_fn_dsp_pick, &_fn_conv_ring, &_fn_copy_words}) {
    if (!f->valid()) { return fail("a kernel did not load"); }
  }

  // the draft's buffers, block rows
  auto buf = [&](std::size_t bytes) {
    return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
  };
  const std::size_t B = 8;
  d->x = buf(B * H * 4);
  d->y = buf(B * H * 2);
  d->q = buf(B * qd * 2);
  d->k = buf(B * kvd * 2);
  d->v = buf(B * kvd * 2);
  d->qn = buf(B * qd * 2);
  d->kn = buf(B * kvd * 2);
  d->ao = buf(B * qd * 2);
  d->o = buf(B * H * 2);
  d->g = buf(B * (std::size_t)d->ffn * 2);
  d->u = buf(B * (std::size_t)d->ffn * 2);
  d->a = buf(B * (std::size_t)d->ffn * 2);
  d->hid = buf(B * H * 2);
  d->base = buf(B * (std::size_t)c.vocab * 4);
  d->bias = buf((std::size_t)c.vocab * 4);
  d->cols = buf(B * (std::size_t)c.vocab * 4);
  d->joint_in = buf((std::size_t)(2 * R + 2 * H) * 2);
  d->jo = buf((std::size_t)3 * R * 4);
  d->state = buf((std::size_t)R * 4);
  d->markov = buf((std::size_t)R * 2);
  d->prev = buf(16);
  d->drafts = buf(B * 4);
  d->ids = buf(16);
  for (const SharedBuffer* b :
       {&d->x, &d->y, &d->q, &d->k, &d->v, &d->qn, &d->kn, &d->ao, &d->o,
        &d->g, &d->u, &d->a, &d->hid, &d->base, &d->bias, &d->cols,
        &d->joint_in, &d->jo, &d->state, &d->markov, &d->prev, &d->drafts,
        &d->ids}) {
    if (b->empty()) { return fail("no memory for the draft's buffers"); }
  }
  // the verify's conv-state ring: a state a row, every visit
  const std::size_t ring =
      B * (std::size_t)V * 3 * (std::size_t)c.conv_dim() * 2;
  _cring = buf(ring);
  if (_cring.empty()) { return fail("no memory for the verify's ring"); }
  d->ws = std::move(ws);
  _dsp = std::move(d);
  _dctx.clear();
  return true;
}

void
MetalInkling2Model::drop_dspark_context(ContextId cid)
{
  _dctx.erase(cid.v);
}

std::size_t
MetalInkling2Model::dspark_context_bytes(std::int64_t tokens)
{
  // Inkling 2 Mini's drafter: 3 layers (two sliding) of 8 x 128 K and V,
  // f16; the full layer at the capacity its doubling reaches, the rings
  // the window and the slack; f_rnn's rows
  const std::size_t row = (std::size_t)8 * 128 * 2 * 2;
  std::size_t cap = 1024;
  while ((std::int64_t)cap < tokens) { cap *= 2; }
  return cap * row + 2 * (std::size_t)(1025 + kRingSlack) * row +
         (std::size_t)8 * 2304 * 4;
}

std::size_t
MetalInkling2Model::dspark_run_bytes(const Config& c, std::int64_t kv_tokens,
                                     int contexts)
{
  // attach_dspark's and dsp_prepare_'s buffers, term for term (Inkling 2
  // Mini's drafter: hidden 2304, 24 / 8 heads of 128, MLP 9216, rank 256)
  const std::size_t H = (std::size_t)c.hidden, V = (std::size_t)c.vocab;
  const std::size_t B = 8, qd = 24 * 128, kvd = 8 * 128, F = 9216, R = 256;
  std::size_t b = B * (H * 4 + H * 2 * 3 + qd * 2 * 3 + kvd * 2 * 4 +
                       F * 2 * 3);
  b += 2 * B * V * 4 + V * 4;                      // base, cols, bias
  b += (2 * R + 2 * H) * 2 + 3 * R * 4 + R * 6 + 64;
  b += B * 24 * (std::size_t)((kv_tokens + 8 + 255) / 256) * 130 * 4;
  // the verify's conv-state ring and the forward's features (a piece)
  b += B * (std::size_t)c.visits() * 3 * (std::size_t)c.conv_dim() * 2;
  const std::size_t Rr = (std::size_t)kPieceRows;
  b += Rr * (4 * H * 4 + H * 4 + H * 2 + 2 * kvd * 2);
  b += (std::size_t)std::max(contexts, 1) * dspark_context_bytes(kv_tokens);
  return b;
}

std::size_t
MetalInkling2Model::dspark_kv_bytes() const
{
  std::size_t b = 0;
  for (const auto& [id, d] : _dctx) {
    for (const SharedBuffer& x : d.k) { b += x.byte_size(); }
    for (const SharedBuffer& x : d.v) { b += x.byte_size(); }
    b += d.frnn.byte_size();
  }
  return b;
}

bool
MetalInkling2Model::dspark_ready(ContextId cid) const
{
  if (_dsp == nullptr) { return false; }
  auto it = _dctx.find(cid.v);
  if (it == _dctx.end()) { return false; }
  const DsCtx& d = it->second;
  const int n = _ctx->seq_len_of(cid);
  return n > 0 && d.P == n && d.frnn_n > 0 &&
         n - 1 >= d.frnn_pos0 && n - 1 < d.frnn_pos0 + d.frnn_n;
}

bool
MetalInkling2Model::dsp_prepare_(std::span<const Segment> segs,
                                 std::span<const int> p0,
                                 std::vector<SharedBuffer>* keep)
{
  const Dspark& ds = *_dsp;
  const std::size_t row = (std::size_t)ds.nkv * ds.D * 2;   // T
  const int ring = ds.window - 1 + kRingSlack;
  bool any = false;
  int total = 0;
  for (const Segment& s : segs) { total = std::max(total, s.row0 + s.n); }
  for (std::size_t i = 0; i < segs.size(); ++i) {
    const Segment& s = segs[i];
    auto it = _dctx.find(s.cid.v);
    if (p0[i] == 0) {
      // a context from its start: a drafter context of its own
      if (it == _dctx.end()) {
        it = _dctx.emplace(s.cid.v, DsCtx{}).first;
      }
      it->second.P = 0;
    } else if (it == _dctx.end()) {
      continue;   // a context the drafter never saw (a branch)
    }
    DsCtx& d = it->second;
    if (d.k.empty()) {
      d.k.resize((std::size_t)ds.layers);
      d.v.resize((std::size_t)ds.layers);
      for (int L = 0; L < ds.layers; ++L) {
        if (!ds.L[(std::size_t)L].sliding) { continue; }
        d.k[(std::size_t)L] = _mc->make_shared_buffer((std::size_t)ring * row);
        d.v[(std::size_t)L] = _mc->make_shared_buffer((std::size_t)ring * row);
      }
      d.frnn = _mc->make_shared_buffer((std::size_t)8 * ds.H * 4);
    }
    const int need = p0[i] + s.n;
    if (need > d.cap) {
      // the full layers grow by doubling; the GPU is idle between
      // forwards, so the old rows move on the host
      int cap = std::max(1024, d.cap);
      while (cap < need) { cap *= 2; }
      for (int L = 0; L < ds.layers; ++L) {
        if (ds.L[(std::size_t)L].sliding) { continue; }
        for (auto* v : {&d.k[(std::size_t)L], &d.v[(std::size_t)L]}) {
          SharedBuffer nb = _mc->make_shared_buffer((std::size_t)cap * row);
          if (nb.empty()) { return false; }
          if (!v->empty()) {
            std::memcpy(nb.contents(), v->contents(),
                        std::min(v->byte_size(), nb.byte_size()));
            keep->push_back(std::move(*v));
          }
          *v = std::move(nb);
        }
      }
      d.cap = cap;
    }
    for (const SharedBuffer& b : d.k) {
      if (b.empty()) { return false; }
    }
    any = true;
  }
  if (!any) { return false; }
  // the features of the forward's rows: four planes [rows, H] f32
  if (total > _taps_rows) {
    const std::size_t Rr = (std::size_t)std::max(total, 8);
    _taps = _mc->make_shared_buffer(4 * Rr * ds.H * 4);
    _dmix = _mc->make_shared_buffer(Rr * ds.H * 4);
    _dy = _mc->make_shared_buffer(Rr * ds.H * 2);
    _dk = _mc->make_shared_buffer(Rr * ds.nkv * ds.D * 2);
    _dv = _mc->make_shared_buffer(Rr * ds.nkv * ds.D * 2);
    if (_taps.empty() || _dmix.empty() || _dy.empty() || _dk.empty() ||
        _dv.empty()) {
      _taps_rows = 0;
      return false;
    }
    _taps_rows = (int)Rr;
  }
  return true;
}

void
MetalInkling2Model::dsp_tap_(ComputeEncoder& enc, int k, int total)
{
  const unsigned n = (unsigned)total * (unsigned)_dsp->H;
  enc.set_function(_fn_copy_words);
  enc.set_buffer(0, _s.h);
  enc.set_buffer(1, _taps,
                 (std::size_t)k * _taps_rows * _dsp->H * 4);
  enc.set_constant(2, n);
  enc.dispatch({n, 1, 1}, {256, 1, 1});
}

void
MetalInkling2Model::lin32_(ComputeEncoder& enc, const Lin& w,
                           const SharedBuffer& x, std::size_t xoff,
                           const SharedBuffer& y, std::size_t yoff, int M)
{
  const float one = 1.0f, nocap = 0.0f;
  const int which = M <= 1 ? 0 : M <= 2 ? 1 : M <= 4 ? 2 : 3;
  enc.set_function(w.gemv32[which]);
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
}

void
MetalInkling2Model::dsp_inject_(ComputeEncoder& enc,
                                std::span<const Segment> segs,
                                std::span<const int> p0, int total)
{
  const Dspark& ds = *_dsp;
  const int H = ds.H, kvd = ds.nkv * ds.D;
  const std::int64_t plane = (std::int64_t)_taps_rows * H;
  const int ring = ds.window - 1 + kRingSlack;
  // the stack's end: the final norm's output (f32)
  auto mixk = [&](const SharedBuffer& x, std::size_t xoff, int K,
                  const SharedBuffer* mix, const SharedBuffer& norm,
                  const SharedBuffer* outh, const SharedBuffer* outf,
                  std::size_t ooff, int rows, std::int64_t pl) {
    const int to_f32 = outf != nullptr ? 1 : 0;
    const int has_mix = mix != nullptr ? 1 : 0;
    enc.set_function(_fn_dsp_mix);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, mix != nullptr ? *mix : norm);
    enc.set_buffer(2, norm);
    enc.set_buffer(3, outh != nullptr ? *outh : *outf, ooff);
    enc.set_buffer(4, outf != nullptr ? *outf : *outh, ooff);
    enc.set_constant(5, K);
    enc.set_constant(6, H);
    enc.set_constant(7, pl);
    enc.set_constant(8, _cfg.eps);
    enc.set_constant(9, to_f32);
    enc.set_constant(10, has_mix);
    enc.dispatch({256u * (unsigned)rows, 1, 1}, {256, 1, 1});
  };
  mixk(_dmix, 0, 1, nullptr, _output_norm, nullptr, &_taps,
       (std::size_t)3 * plane * 4, total, 0);
  auto heads = [&](const SharedBuffer& x, std::size_t xoff, int ld,
                   const SharedBuffer* norm, const SharedBuffer& out,
                   int pos0, int obase, int rg, int rows, bool rope) {
    const int col0 = 0, hn = norm != nullptr ? 1 : 0, hr = rope ? 1 : 0;
    enc.set_function(_fn_dsp_heads);
    enc.set_buffer(0, x, xoff);
    enc.set_buffer(1, norm != nullptr ? *norm : ds.tok_norm);
    enc.set_buffer(2, out);
    enc.set_constant(3, ld);
    enc.set_constant(4, col0);
    enc.set_constant(5, ds.nkv);
    enc.set_constant(6, pos0);
    enc.set_constant(7, obase);
    enc.set_constant(8, rg);
    enc.set_constant(9, ds.theta);
    enc.set_constant(10, ds.eps);
    enc.set_constant(11, hn);
    enc.set_constant(12, hr);
    enc.dispatch({32, (unsigned)ds.nkv, (unsigned)rows}, {32, 1, 1});
  };
  for (int L = 0; L < ds.layers; ++L) {
    const DsLayer& ly = ds.L[(std::size_t)L];
    // the drafter eps for its own norms
    enc.set_function(_fn_dsp_mix);
    {
      const int K = 4, to_f32 = 0, has_mix = 1;
      enc.set_buffer(0, _taps);
      enc.set_buffer(1, ly.ctx_mix);
      enc.set_buffer(2, ly.ctx_norm);
      enc.set_buffer(3, _dy);
      enc.set_buffer(4, _dmix);
      enc.set_constant(5, K);
      enc.set_constant(6, H);
      enc.set_constant(7, plane);
      enc.set_constant(8, ds.eps);
      enc.set_constant(9, to_f32);
      enc.set_constant(10, has_mix);
      enc.dispatch({256u * (unsigned)total, 1, 1}, {256, 1, 1});
    }
    lin_(enc, ly.k_ctx, _dy, 0, _dk, 0, total);
    lin_(enc, ly.v_ctx, _dy, 0, _dv, 0, total);
    for (std::size_t i = 0; i < segs.size(); ++i) {
      auto it = _dctx.find(segs[i].cid.v);
      if (it == _dctx.end()) { continue; }
      DsCtx& d = it->second;
      const std::size_t xo = (std::size_t)segs[i].row0 * kvd * 2;
      const int rg = ly.sliding ? ring : 0;
      heads(_dk, xo, kvd, &ly.k_ctx_norm, d.k[(std::size_t)L], p0[i],
            p0[i], rg, segs[i].n, true);
      heads(_dv, xo, kvd, nullptr, d.v[(std::size_t)L], p0[i], p0[i], rg,
            segs[i].n, false);
    }
  }
  // f_rnn of each context's last rows (a draft reads its last kept one)
  for (std::size_t i = 0; i < segs.size(); ++i) {
    auto it = _dctx.find(segs[i].cid.v);
    if (it == _dctx.end()) { continue; }
    DsCtx& d = it->second;
    const int m = std::min(segs[i].n, 8);
    const int r0 = segs[i].row0 + segs[i].n - m;
    enc.set_function(_fn_dsp_mix);
    const int K = 4, to_f32 = 1, has_mix = 1;
    enc.set_buffer(0, _taps, (std::size_t)r0 * H * 4);
    enc.set_buffer(1, ds.mctx_mix);
    enc.set_buffer(2, ds.mctx_norm);
    enc.set_buffer(3, _dy);
    enc.set_buffer(4, d.frnn);
    enc.set_constant(5, K);
    enc.set_constant(6, H);
    enc.set_constant(7, plane);
    enc.set_constant(8, ds.eps);
    enc.set_constant(9, to_f32);
    enc.set_constant(10, has_mix);
    enc.dispatch({256u * (unsigned)m, 1, 1}, {256, 1, 1});
    d.frnn_pos0 = p0[i] + segs[i].n - m;
    d.frnn_n = m;
    d.P = p0[i] + segs[i].n;
  }
}

bool
MetalInkling2Model::dspark_draft(ContextId cid, std::int32_t anchor, int n,
                                 std::vector<std::int32_t>* drafts,
                                 std::vector<float>* cols)
{
  if (drafts != nullptr) { drafts->clear(); }
  if (_dsp == nullptr || n <= 0 || anchor < 0 || anchor >= _cfg.vocab) {
    return false;
  }
  Dspark& ds = *_dsp;
  n = std::min(n, ds.block - 1);
  auto it = _dctx.find(cid.v);
  if (it == _dctx.end()) { return false; }
  DsCtx& d = it->second;
  const int P = d.P;
  const int fr = P - 1 - d.frnn_pos0;
  if (P <= 0 || fr < 0 || fr >= d.frnn_n) { return false; }
  const Config& c = _cfg;
  const int H = ds.H, qd = ds.nh * ds.D, kvd = ds.nkv * ds.D;
  const int B = n + 1;
  const int ring = ds.window - 1 + kRingSlack;
  // the block's inputs: the anchor's row on the GPU, the mask rows here
  *static_cast<std::int32_t*>(ds.ids.contents()) = anchor;
  std::memcpy(static_cast<float*>(ds.x.contents()) + H,
              ds.mask.contents(), (std::size_t)n * H * 4);
  std::memset(ds.state.contents(), 0, (std::size_t)ds.R * 4);
  *static_cast<std::int32_t*>(ds.prev.contents()) = anchor;
  // the attention's splits over the longest key list
  const int split = 256;
  const int keys = P + B;
  const int nsplit = (keys + split - 1) / split;
  const std::size_t part =
      (std::size_t)B * ds.nh * nsplit * (ds.D + 2) * 4;
  if (ds.part.byte_size() < part) {
    ds.part = _mc->make_shared_buffer(part);
    if (ds.part.empty()) { return false; }
  }

  metal_compute::CommandStream& stream = stream_();
  ComputeEncoder enc = stream.begin_compute();
  auto norm = [&](const SharedBuffer& x, const SharedBuffer& w,
                  const SharedBuffer& out, int rows) {
    const int K = 1, to_f32 = 0, has_mix = 0;
    const std::int64_t pl = 0;
    enc.set_function(_fn_dsp_mix);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w);
    enc.set_buffer(2, w);
    enc.set_buffer(3, out);
    enc.set_buffer(4, x);
    enc.set_constant(5, K);
    enc.set_constant(6, H);
    enc.set_constant(7, pl);
    enc.set_constant(8, ds.eps);
    enc.set_constant(9, to_f32);
    enc.set_constant(10, has_mix);
    enc.dispatch({256u * (unsigned)rows, 1, 1}, {256, 1, 1});
  };
  auto heads = [&](const SharedBuffer& x, int ld, int nheads,
                   const SharedBuffer& w, const SharedBuffer& out) {
    const int col0 = 0, obase = 0, rg = 0, hn = 1, hr = 1;
    enc.set_function(_fn_dsp_heads);
    enc.set_buffer(0, x);
    enc.set_buffer(1, w);
    enc.set_buffer(2, out);
    enc.set_constant(3, ld);
    enc.set_constant(4, col0);
    enc.set_constant(5, nheads);
    enc.set_constant(6, P);
    enc.set_constant(7, obase);
    enc.set_constant(8, rg);
    enc.set_constant(9, ds.theta);
    enc.set_constant(10, ds.eps);
    enc.set_constant(11, hn);
    enc.set_constant(12, hr);
    enc.dispatch({32, (unsigned)nheads, (unsigned)B}, {32, 1, 1});
  };
  auto add = [&](const SharedBuffer& y) {
    const int cnt = B * H;
    enc.set_function(_fn_dsp_add);
    enc.set_buffer(0, ds.x);
    enc.set_buffer(1, y);
    enc.set_constant(2, cnt);
    enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
  };
  // the anchor: the target's table row, normed by the drafter's weight
  enc.set_function(_fn_embed);
  enc.set_buffer(0, _embed.w);
  enc.set_buffer(1, _tab);
  enc.set_buffer(2, ds.ids);
  enc.set_buffer(3, ds.tok_norm);
  enc.set_buffer(4, ds.x);
  enc.set_constant(5, _embed.type);
  enc.set_constant(6, H);
  enc.set_constant(7, ds.eps);
  enc.dispatch({256, 1, 1}, {256, 1, 1});
  for (int L = 0; L < ds.layers; ++L) {
    const DsLayer& ly = ds.L[(std::size_t)L];
    norm(ds.x, ly.attn_norm, ds.y, B);
    lin_(enc, ly.q, ds.y, 0, ds.q, 0, B);
    lin_(enc, ly.k, ds.y, 0, ds.k, 0, B);
    lin_(enc, ly.v, ds.y, 0, ds.v, 0, B);
    heads(ds.q, qd, ds.nh, ly.q_norm, ds.qn);
    heads(ds.k, kvd, ds.nkv, ly.k_norm, ds.kn);
    {
      const int lo = ly.sliding ? std::max(0, P - (ds.window - 1)) : 0;
      const int rg = ly.sliding ? ring : 0;
      const int ns = (P - lo + B + split - 1) / split;
      enc.set_function(_fn_dsp_attn);
      enc.set_buffer(0, ds.qn);
      enc.set_buffer(1, d.k[(std::size_t)L]);
      enc.set_buffer(2, d.v[(std::size_t)L]);
      enc.set_buffer(3, ds.kn);
      enc.set_buffer(4, ds.v);
      enc.set_buffer(5, ds.part);
      enc.set_constant(6, ds.nh);
      enc.set_constant(7, ds.nkv);
      enc.set_constant(8, lo);
      enc.set_constant(9, P);
      enc.set_constant(10, rg);
      enc.set_constant(11, B);
      enc.set_constant(12, split);
      enc.set_constant(13, ns);
      enc.dispatch({(unsigned)ds.nkv * 128, (unsigned)B, (unsigned)ns},
                   {128, 1, 1});
      enc.set_function(_fn_dsp_merge);
      enc.set_buffer(0, ds.part);
      enc.set_buffer(1, ds.ao);
      enc.set_constant(2, ds.nh);
      enc.set_constant(3, ns);
      enc.dispatch({(unsigned)ds.nh * 32, (unsigned)B, 1}, {32, 1, 1});
    }
    lin_(enc, ly.o, ds.ao, 0, ds.o, 0, B);
    add(ds.o);
    norm(ds.x, ly.ffn_norm, ds.y, B);
    lin_(enc, ly.gate, ds.y, 0, ds.g, 0, B);
    lin_(enc, ly.up, ds.y, 0, ds.u, 0, B);
    {
      const int cnt = B * ds.ffn;
      enc.set_function(_fn_dsp_swiglu);
      enc.set_buffer(0, ds.g);
      enc.set_buffer(1, ds.u);
      enc.set_buffer(2, ds.a);
      enc.set_constant(3, cnt);
      enc.dispatch({(unsigned)cnt, 1, 1}, {256, 1, 1});
    }
    lin_(enc, ly.down, ds.a, 0, ds.o, 0, B);
    add(ds.o);
  }
  norm(ds.x, ds.out_norm, ds.hid, B);
  // the target's head over the draft rows, uncapped
  {
    const float one = 1.0f, nocap = 0.0f;
    const int which = n <= 1 ? 0 : n <= 2 ? 1 : n <= 4 ? 2 : 3;
    enc.set_function(_output.gemv32[which]);
    enc.set_buffer(0, _output.w);
    enc.set_buffer(1, _tab);
    enc.set_buffer(2, ds.hid, (std::size_t)H * 2);
    enc.set_buffer(3, ds.base);
    enc.set_constant(4, _output.type);
    enc.set_constant(5, H);
    enc.set_constant(6, c.vocab);
    enc.set_constant(7, n);
    enc.set_constant(8, H);
    enc.set_constant(9, c.vocab);
    enc.set_constant(10, one);
    enc.set_constant(11, nocap);
    enc.dispatch({32, (unsigned)(((c.vocab + 7) / 8) * 4), 1}, {32, 4, 1});
  }
  // the Markov chain, a draft row at a time, its argmax on the GPU
  const int R = ds.R;
  for (int i = 1; i < B; ++i) {
    enc.set_function(_fn_dsp_joint);
    enc.set_buffer(0, ds.state);
    enc.set_buffer(1, ds.w1);
    enc.set_buffer(2, ds.prev);
    enc.set_buffer(3, ds.hid, (std::size_t)i * H * 2);
    enc.set_buffer(4, d.frnn, (std::size_t)fr * H * 4);
    enc.set_buffer(5, ds.joint_in);
    enc.set_constant(6, R);
    enc.set_constant(7, H);
    enc.dispatch({(unsigned)(2 * R + 2 * H), 1, 1}, {256, 1, 1});
    lin32_(enc, ds.joint, ds.joint_in, 0, ds.jo, 0, 1);
    enc.set_function(_fn_dsp_gru);
    enc.set_buffer(0, ds.jo);
    enc.set_buffer(1, ds.jbias);
    enc.set_buffer(2, ds.state);
    enc.set_buffer(3, ds.markov);
    enc.set_constant(4, R);
    enc.dispatch({(unsigned)R, 1, 1}, {256, 1, 1});
    lin32_(enc, ds.w2, ds.markov, 0, ds.bias, 0, 1);
    const int slot = i - 1;
    enc.set_function(_fn_dsp_pick);
    enc.set_buffer(0, ds.base, (std::size_t)slot * c.vocab * 4);
    enc.set_buffer(1, ds.bias);
    enc.set_buffer(2, ds.w2bias);
    enc.set_buffer(3, ds.cols, (std::size_t)slot * c.vocab * 4);
    enc.set_buffer(4, ds.prev);
    enc.set_buffer(5, ds.drafts);
    enc.set_constant(6, c.vocab);
    enc.set_constant(7, ds.cap);
    enc.set_constant(8, slot);
    enc.dispatch({1024, 1, 1}, {1024, 1, 1});
  }
  enc.end();
  std::string why;
  if (!stream.commit().wait_ok(&why)) {
    if (const SessionContextIntf* sess = _mc->session()) {
      sess->warn(fmt("MetalInkling2Model: the DSpark draft failed on the "
                     "GPU ({})", why));
    }
    return false;
  }
  const auto* dr = static_cast<const std::int32_t*>(ds.drafts.contents());
  if (drafts != nullptr) { drafts->assign(dr, dr + n); }
  if (cols != nullptr) {
    const auto* cp = static_cast<const float*>(ds.cols.contents());
    cols->assign(cp, cp + (std::size_t)n * c.vocab);
  }
  return true;
}

bool
MetalInkling2Model::verify(ContextId cid, std::span<const std::int32_t> ids,
                           std::vector<float>* logits)
{
  const int n = (int)ids.size();
  if (n <= 0 || n > 8 || _cring.empty()) { return false; }
  _ring_rows = n;
  const Segment s{cid, 0, n};
  const bool ok = forward(std::span<const Segment>(&s, 1), ids, nullptr, 0,
                          logits);
  _ring_rows = 0;
  return ok;
}

bool
MetalInkling2Model::commit_verify(ContextId cid, int rows, int keep)
{
  if (rows <= 0 || keep <= 0 || keep > rows || _cring.empty()) {
    return false;
  }
  if (keep < rows && _ctx->kv_rollback(cid, rows - keep) < 0) {
    return false;
  }
  // each visit's conv state as after row keep - 1
  const int V = _cfg.visits();
  const std::size_t one = (std::size_t)3 * _cfg.conv_dim();   // halves
  metal_compute::CommandStream& stream = stream_();
  ComputeEncoder enc = stream.begin_compute();
  const unsigned words = (unsigned)(one / 2);
  for (int vi = 0; vi < V; ++vi) {
    const SharedBuffer* st = _ctx->conv_state(cid, V + vi);
    if (st == nullptr) { return false; }
    enc.set_function(_fn_copy_words);
    enc.set_buffer(0, _cring,
                   (((std::size_t)(keep - 1) * V + vi) * one) * 2);
    enc.set_buffer(1, *st);
    enc.set_constant(2, words);
    enc.dispatch({words, 1, 1}, {256, 1, 1});
  }
  enc.end();
  if (!stream.commit().wait_ok(nullptr)) { return false; }
  auto it = _dctx.find(cid.v);
  if (it != _dctx.end()) {
    it->second.P = std::min(it->second.P, _ctx->seq_len_of(cid));
  }
  return true;
}

}  // namespace vpipe::genai
