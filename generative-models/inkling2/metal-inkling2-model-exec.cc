#include "generative-models/inkling2/metal-inkling2-model-exec.h"

#include "generative-models/sampler.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

namespace vpipe::genai {

MetalInkling2ModelExec::MetalInkling2ModelExec(
    const std::string& gguf, metal_compute::MetalCompute* mc,
    int page_tokens, std::uint32_t max_pages,
    const SessionContextIntf* session, const std::string& dspark)
  : _session(session)
{
  std::string err;
  auto g = GgufFile::open(gguf);
  MetalInkling2Model::Config cfg;
  if (!g) {
    err = "cannot open " + gguf;
  } else if (MetalInkling2Model::Config::from_gguf(*g, &cfg, &err)) {
    cfg.page_tokens = page_tokens > 0 ? (page_tokens + 15) / 16 * 16 : 256;
    cfg.max_pages = (int)max_pages;
    g.reset();
    _model = MetalInkling2Model::load(open_weight_set(gguf, session), gguf,
                                      mc, cfg, &err);
  }
  if (_model == nullptr && session != nullptr) {
    session->warn(fmt("MetalInkling2ModelExec('{}'): {}", gguf, err));
  }
  if (_model != nullptr && !dspark.empty()) {
    std::string derr;
    if (!attach_drafter(dspark, 0, &derr) && session != nullptr) {
      session->warn(fmt("MetalInkling2ModelExec('{}'): the DSpark drafter "
                        "did not attach ({}); decoding without it", gguf,
                        derr));
    }
  }
}

void*
MetalInkling2ModelExec::query_extension(std::string_view id) noexcept
{
  if (id == spec_decode::kExtensionId) {
    return static_cast<SpecDecodeExt*>(this);
  }
  return ModelExec::query_extension(id);
}

std::string_view
MetalInkling2ModelExec::drafter() const noexcept
{
  // a DFlash-family block drafter (llama.cpp's dflash arch)
  return _model != nullptr && _model->has_dspark()
      ? spec_decode::kDrafterDFlash : std::string_view();
}

bool
MetalInkling2ModelExec::attach_drafter(const std::string& dir, int bits,
                                       std::string* err)
{
  (void)bits;   // held as the file stores it (Q8_0 / BF16)
  if (_model == nullptr) {
    if (err != nullptr) { *err = "no model"; }
    return false;
  }
  if (dir.empty()) {
    _model->detach_dspark();
    return true;
  }
  std::string path = dir;
  if (!MetalInkling2Model::is_dspark_gguf(path)) {
    path = MetalInkling2Model::find_dspark(dir);
  }
  if (path.empty()) {
    if (err != nullptr) { *err = "no DSpark drafter at " + dir; }
    return false;
  }
  return _model->attach_dspark(open_weight_set(path, _session), path, err);
}

std::int32_t
MetalInkling2ModelExec::pick_row_(std::vector<float>& v, int row) const
{
  const int V = _model->config().vocab;
  float* p = v.data() + (std::size_t)row * V;
  for (std::int32_t id : _suppress) {
    if (id >= 0 && id < V) {
      p[id] = -std::numeric_limits<float>::infinity();
    }
  }
  std::int32_t best = 0;
  for (int i = 1; i < V; ++i) {
    if (p[i] > p[best]) { best = i; }
  }
  return best;
}

double
MetalInkling2ModelExec::DraftChoice::expect(int k) const
{
  double e = 1.0, run = 1.0;
  for (int i = 1; i <= k && i < kArms; ++i) {
    run *= (kept[i] + 1.0) / (tried[i] + 2.0);   // a prior of 1/2
    e += run;
  }
  return e;
}

int
MetalInkling2ModelExec::DraftChoice::pick(int most)
{
  const int top = std::clamp(most, 0, kArms - 1);
  ++rounds;
  for (int a = 0; a <= top; ++a) {
    if (n[a] < kTries) { return a; }
  }
  int best = 0;
  double br = -1.0;
  for (int a = 0; a <= top; ++a) {
    const double r = ms[a] > 0.0 ? expect(a) / ms[a] : 0.0;
    if (r > br) {
      br = r;
      best = a;
    }
  }
  if (rounds % 8 == 0) {
    // a neighbour, alternately below and above
    const int nb = (rounds / 8) % 2 == 0 ? best - 1 : best + 1;
    if (nb >= 0 && nb <= top) { return nb; }
  }
  return best;
}

void
MetalInkling2ModelExec::DraftChoice::note(int nd, double m, int kept_n)
{
  if (nd < 0 || nd >= kArms) { return; }
  ms[nd] = n[nd] == 0 ? m : ms[nd] * kCostKeep + m * (1.0 - kCostKeep);
  ++n[nd];
  for (int i = 1; i < kArms; ++i) {
    tried[i] *= kDecay;
    kept[i] *= kDecay;
  }
  // positions 1 .. kept kept, the one after it (if drafted) rejected
  const int a = std::clamp(kept_n, 0, nd);
  for (int i = 1; i <= std::min(nd, a + 1); ++i) {
    tried[i] += 1.0;
    if (i <= a) { kept[i] += 1.0; }
  }
}

bool
MetalInkling2ModelExec::generate(const SpecDecodeRequest& rq,
                                 SpecDecodeResult* out)
{
  SpecDecodeResult r;
  if (_model == nullptr || !_model->has_dspark() || rq.first_token < 0 ||
      rq.max_tokens <= 0) {
    return false;
  }
  // Each verify row is drawn as the plain decode draws its token (greedy,
  // or the host sampler in the same order, a draw a kept token), and a
  // draft is kept while the draw equals it: the tokens are the model's
  // own samples whatever the drafter proposed.
  SamplerParams sp;
  sp.temperature = rq.sampler.greedy ? 0.0f : rq.sampler.temperature;
  sp.top_k = rq.sampler.top_k;
  sp.top_p = rq.sampler.top_p;
  sp.min_p = rq.sampler.min_p;
  sp.repetition_penalty = rq.sampler.repetition_penalty;
  sp.presence_penalty = rq.sampler.presence_penalty;
  sp.seed = rq.sampler.seed;
  Sampler sampler(sp);
  const bool greedy = rq.sampler.greedy || sampler.is_argmax();
  if (!greedy) {
    sampler.prime(rq.prime);
    sampler.prime(std::span<const std::int32_t>(&rq.first_token, 1));
  }
  auto draw = [&](std::vector<float>& v, int row) -> std::int32_t {
    if (greedy) { return pick_row_(v, row); }
    const int V = _model->config().vocab;
    float* p = v.data() + (std::size_t)row * V;
    for (std::int32_t id : _suppress) {
      if (id >= 0 && id < V) {
        p[id] = -std::numeric_limits<float>::infinity();
      }
    }
    return sampler.sample(std::span<const float>(p, (std::size_t)V));
  };
  const ContextId cid = model_context(rq.ctx);
  if (!cid.valid() || !_model->dspark_ready(cid)) { return false; }
  auto stop = [&](std::int32_t t) {
    return rq.is_stop != nullptr && (*rq.is_stop)(t);
  };
  // a pinned block, else the measured count (DraftChoice), at most the
  // trained block's
  const int bmax = _model->dspark_block() - 1;
  const bool pinned = rq.block > 0;
  const int nd_pin = std::clamp(rq.block - 1, 0, bmax);
  std::int32_t anchor = rq.first_token;
  std::vector<std::int32_t> drafts, rows, emitted;
  std::vector<float> lg;
  bool done = stop(anchor);
  r.hit_stop = done;
  // VPIPE_INKLING2_SPEC_PROFILE=1: a round's draft / verify / commit ms
  static const bool kProf =
      std::getenv("VPIPE_INKLING2_SPEC_PROFILE") != nullptr;
  // VPIPE_INKLING2_SPEC_TRACE=1: each round's drafts and how many were
  // kept (stderr)
  static const bool kTrace =
      std::getenv("VPIPE_INKLING2_SPEC_TRACE") != nullptr;
  using clk = std::chrono::steady_clock;
  double t_draft = 0.0, t_verify = 0.0, t_commit = 0.0;
  auto ms = [](clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  while (!done && r.produced < rq.max_tokens) {
    const int want = pinned ? nd_pin : _choice.pick(bmax);
    int nd = std::min(want, rq.max_tokens - r.produced - 1);
    const auto t0 = clk::now();
    if (nd > 0 && !_model->dspark_draft(cid, anchor, nd, &drafts)) {
      nd = 0;
    }
    const auto t1 = clk::now();
    t_draft += ms(t0, t1);
    drafts.resize((std::size_t)nd);
    rows.assign(1, anchor);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    // no drafts: a plain decode step (nothing to keep apart)
    const bool ok = nd > 0
        ? _model->verify(cid, rows, &lg)
        : _model->forward(std::span<const MetalInkling2Model::Segment>(
                              std::array<MetalInkling2Model::Segment, 1>{
                                  MetalInkling2Model::Segment{cid, 0, 1}}),
                          rows, nullptr, 0, &lg);
    if (!ok) {
      if (r.rounds == 0) { return false; }
      break;
    }
    const auto t2 = clk::now();
    t_verify += ms(t1, t2);
    // the rows drawn in turn while each draw is the draft after it: the
    // longest prefix the model agrees with; a stop among it ends the
    // decode there (the stop not kept)
    std::vector<std::int32_t> preds;
    int j = 0;
    for (;;) {
      preds.push_back(draw(lg, j));
      if (j < nd && preds.back() == drafts[(std::size_t)j]) {
        ++j;
        continue;
      }
      break;
    }
    int kept = j;
    for (int t = 0; t < j; ++t) {
      if (stop(drafts[(std::size_t)t])) {
        kept = t;
        r.hit_stop = done = true;
        break;
      }
    }
    if (nd > 0 && !_model->commit_verify(cid, nd + 1, kept + 1)) {
      return false;
    }
    const auto t3 = clk::now();
    t_commit += ms(t2, t3);
    if (!pinned && want == nd) { _choice.note(nd, ms(t0, t3), kept); }
    if (kTrace) {
      std::fprintf(stderr, "[inkling2.spec] round %ld at %ld: drafts",
                   (long)r.rounds, (long)r.produced);
      for (int t = 0; t < nd; ++t) {
        std::fprintf(stderr, " %d", drafts[(std::size_t)t]);
      }
      std::fprintf(stderr, ", kept %d\n", kept);
    }
    ++r.rounds;
    r.drafted += nd;
    r.accepted += kept;
    emitted.assign(1, anchor);
    emitted.insert(emitted.end(), drafts.begin(), drafts.begin() + kept);
    r.produced += (int)emitted.size();
    if (rq.on_tokens != nullptr && !(*rq.on_tokens)(emitted)) { break; }
    if (done) { break; }
    anchor = preds[(std::size_t)kept];
    if (stop(anchor)) {
      r.hit_stop = true;
      break;
    }
  }
  if (kProf && r.rounds > 0 && _session != nullptr) {
    _session->info(fmt("MetalInkling2ModelExec: {} rounds, ms a round: "
                       "draft {:.2f}, verify {:.2f}, commit {:.2f}",
                       r.rounds, t_draft / r.rounds, t_verify / r.rounds,
                       t_commit / r.rounds));
  } else if (kProf && r.rounds > 0) {
    std::fprintf(stderr, "MetalInkling2ModelExec: %ld rounds, ms a round: "
                 "draft %.2f, verify %.2f, commit %.2f\n", r.rounds,
                 t_draft / r.rounds, t_verify / r.rounds,
                 t_commit / r.rounds);
  }
  if (out != nullptr) { *out = std::move(r); }
  return true;
}

ContextId
MetalInkling2ModelExec::state_for_(ContextId ctx)
{
  if (_model == nullptr) { return {}; }
  auto it = _map.find(ctx.v);
  if (it != _map.end()) { return it->second; }
  const ContextId cid = _model->context_manager()->acquire_root();
  if (!cid.valid()) { return {}; }
  _map.emplace(ctx.v, cid);
  return cid;
}

ContextId
MetalInkling2ModelExec::model_context(ContextId ctx) const
{
  auto it = _map.find(ctx.v);
  return it != _map.end() ? it->second : ContextId{};
}

int
MetalInkling2ModelExec::context_seq_len(ContextId ctx) const
{
  if (_model == nullptr) { return 0; }
  auto it = _map.find(ctx.v);
  if (it == _map.end()) { return 0; }
  return _model->context_manager()->seq_len_of(it->second);
}

bool
MetalInkling2ModelExec::branch_context(ContextId parent, ContextId child)
{
  if (_model == nullptr) { return false; }
  auto it = _map.find(parent.v);
  if (it == _map.end()) { return false; }
  const ContextId c = _model->context_manager()->branch(it->second);
  if (!c.valid()) { return false; }
  _map[child.v] = c;
  return true;
}

void
MetalInkling2ModelExec::release_context(ContextId ctx)
{
  if (_model == nullptr) { return; }
  auto it = _map.find(ctx.v);
  if (it == _map.end()) { return; }
  _model->drop_dspark_context(it->second);
  _model->context_manager()->release(it->second);
  _map.erase(it);
}

bool
MetalInkling2ModelExec::reserve_branch_context(ContextId child, int)
{
  if (_model == nullptr) { return false; }
  // buffers only, no pages held: a branch's pages come from the pool as
  // it appends and go back at the detach
  auto ids = _model->context_manager()->reserve_branches(1, 0);
  if (ids.empty() || !ids[0].valid()) { return false; }
  _map[child.v] = ids[0];
  return true;
}

bool
MetalInkling2ModelExec::rebranch_context(ContextId parent, ContextId child)
{
  if (_model == nullptr) { return false; }
  const ContextId p = model_context(parent), c = model_context(child);
  if (!p.valid() || !c.valid()) { return false; }
  return _model->context_manager()->rebranch(c, p);
}

bool
MetalInkling2ModelExec::detach_branch_context(ContextId child)
{
  if (_model == nullptr) { return false; }
  const ContextId c = model_context(child);
  if (!c.valid()) { return false; }
  _model->context_manager()->detach_branch(c);
  return true;
}

std::int32_t
MetalInkling2ModelExec::pick_()
{
  const int V = _model->config().vocab;
  if ((int)_logits.size() < V) { return -1; }
  for (std::int32_t id : _suppress) {
    if (id >= 0 && id < V) {
      _logits[(std::size_t)id] = -std::numeric_limits<float>::infinity();
    }
  }
  std::int32_t best = 0;
  float bv = _logits[0];
  for (int i = 1; i < V; ++i) {
    if (_logits[(std::size_t)i] > bv) {
      bv = _logits[(std::size_t)i];
      best = i;
    }
  }
  return best;
}

std::int32_t
MetalInkling2ModelExec::prefill(ContextId ctx,
                                std::span<const std::int32_t> tokens)
{
  if (tokens.empty()) { return -1; }
  const ContextId cid = state_for_(ctx);
  if (!cid.valid() || !_model->prefill(cid, tokens, nullptr, &_logits)) {
    return -1;
  }
  return pick_();
}

std::int32_t
MetalInkling2ModelExec::decode_one(ContextId ctx, std::int32_t id)
{
  const ContextId cid = state_for_(ctx);
  if (!cid.valid()) { return -1; }
  const MetalInkling2Model::Segment s{cid, 0, 1};
  if (!_model->forward(std::span<const MetalInkling2Model::Segment>(&s, 1),
                       std::span<const std::int32_t>(&id, 1), nullptr, 0,
                       &_logits)) {
    return -1;
  }
  return pick_();
}

std::vector<float>
MetalInkling2ModelExec::embed_text_rows(std::span<const std::int32_t> ids)
{
  return _model != nullptr ? _model->embed_rows(ids) : std::vector<float>{};
}

std::int32_t
MetalInkling2ModelExec::prefill_embeddings(ContextId ctx,
                                           const std::vector<float>& rows,
                                           int n)
{
  const int H = _model != nullptr ? _model->config().hidden : 0;
  if (_model == nullptr || n <= 0 || rows.size() < (std::size_t)n * H) {
    return -1;
  }
  const ContextId cid = state_for_(ctx);
  if (!cid.valid()) { return -1; }
  bool ok;
  if (rows.size() == (std::size_t)n * H) {
    ok = _model->prefill(cid, {}, &rows, &_logits);
  } else {
    const std::vector<float> r(rows.begin(), rows.begin() + (long)n * H);
    ok = _model->prefill(cid, {}, &r, &_logits);
  }
  return ok ? pick_() : -1;
}

bool
MetalInkling2ModelExec::batched_decode_logits(
    std::span<const ContextId>    cids,
    std::span<const std::int32_t> in_tokens,
    std::span<const std::int32_t> rope_pos,
    std::vector<float>&           out_logits)
{
  (void)rope_pos;   // no rotary positions: a context's next slot
  if (_model == nullptr || cids.empty() ||
      cids.size() != in_tokens.size()) {
    return false;
  }
  // eight branches a forward (the few-row GEMV's rows); more in turns
  const int V = _model->config().vocab;
  out_logits.resize(cids.size() * (std::size_t)V);
  std::vector<float> part;
  for (std::size_t at = 0; at < cids.size(); at += 8) {
    const std::size_t k = std::min<std::size_t>(8, cids.size() - at);
    std::vector<MetalInkling2Model::Segment> segs;
    for (std::size_t i = 0; i < k; ++i) {
      const ContextId c = state_for_(cids[at + i]);
      if (!c.valid()) { return false; }
      segs.push_back({c, (int)i, 1});
    }
    if (!_model->forward(segs, in_tokens.subspan(at, k), nullptr, 0,
                         &part)) {
      return false;
    }
    std::copy(part.begin(), part.end(),
              out_logits.begin() + (long)(at * (std::size_t)V));
  }
  for (std::size_t i = 0; i < cids.size(); ++i) {
    for (std::int32_t id : _suppress) {
      if (id >= 0 && id < V) {
        out_logits[i * (std::size_t)V + (std::size_t)id] =
            -std::numeric_limits<float>::infinity();
      }
    }
  }
  return true;
}

}  // namespace vpipe::genai
