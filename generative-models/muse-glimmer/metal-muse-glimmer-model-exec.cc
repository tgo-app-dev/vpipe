#include "generative-models/muse-glimmer/metal-muse-glimmer-model-exec.h"

#include <Accelerate/Accelerate.h>

#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/gguf-dflash.h"

#include "generative-models/sampler.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/weight-set.h"
#include "common/flex-bag.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>

namespace vpipe::genai {

MetalMuseGlimmerModelExec::MetalMuseGlimmerModelExec(
    const std::string& gguf, metal_compute::MetalCompute* mc,
    int page_tokens, std::uint32_t max_pages,
    const SessionContextIntf* session, const std::string& drafter)
  : _session(session), _mc(mc)
{
  std::string err;
  auto g = GgufFile::open(gguf);
  MetalMuseGlimmerModel::Config cfg;
  if (!g) {
    err = "cannot open " + gguf;
  } else if (MetalMuseGlimmerModel::Config::from_gguf(*g, &cfg, &err)) {
    cfg.page_tokens = page_tokens > 0 ? (page_tokens + 15) / 16 * 16 : 256;
    cfg.max_pages = (int)max_pages;
    g.reset();
    _model = MetalMuseGlimmerModel::load(open_weight_set(gguf, session), gguf,
                                      mc, cfg, &err);
  }
  if (_model == nullptr && session != nullptr) {
    session->warn(fmt("MetalMuseGlimmerModelExec('{}'): {}", gguf, err));
  }
  if (_model != nullptr && !drafter.empty()) {
    std::string derr;
    // held as affine w8 (the file's Q8_0 requantized at load: 8.5 bits a
    // weight either way, where bf16 would hold 16): on an M5 Ultra a
    // block-8 draft 5.4 ms against 8.0 dense, the same drafts kept
    if (!attach_drafter(drafter, 8, &derr) && session != nullptr) {
      session->warn(fmt("MetalMuseGlimmerModelExec('{}'): the DFlash 2 "
                        "drafter did not attach ({}); decoding without it",
                        gguf, derr));
    }
  }
}

void*
MetalMuseGlimmerModelExec::query_extension(std::string_view id) noexcept
{
  if (id == spec_decode::kExtensionId) {
    return static_cast<SpecDecodeExt*>(this);
  }
  if (id == i8_prefill_tier::kExtensionId) {
    return static_cast<I8PrefillTierExt*>(this);
  }
  if (id == spec_batch::kExtensionId) {
    return static_cast<SpecBatchExt*>(this);
  }
  if (id == spec_batch::kContextsExtensionId) {
    return static_cast<DrafterContextsExt*>(this);
  }
  if (id == context_io::kExtensionId) {
    return static_cast<ContextIoExt*>(this);
  }
  return ModelExec::query_extension(id);
}

bool
MetalMuseGlimmerModelExec::export_context(
    ContextId ctx, const ContextManager::ByteSink& out)
{
  if (_model == nullptr) { return false; }
  auto it = _map.find(ctx.v);
  if (it == _map.end()) { return false; }
  return _model->context_manager()->export_context(it->second, out);
}

bool
MetalMuseGlimmerModelExec::import_context(
    ContextId ctx, const ContextManager::ByteSource& in)
{
  if (_model == nullptr || _map.count(ctx.v) != 0) { return false; }
  const ContextId cid = _model->context_manager()->import_context(in);
  if (!cid.valid()) { return false; }
  _map.emplace(ctx.v, cid);
  return true;
}

std::string_view
MetalMuseGlimmerModelExec::drafter() const noexcept
{
  return _model != nullptr && _model->has_drafter()
      ? spec_decode::kDrafterDFlash2 : std::string_view();
}

bool
MetalMuseGlimmerModelExec::attach_drafter(const std::string& dir, int bits,
                                          std::string* err)
{
  if (_model == nullptr) {
    if (err != nullptr) { *err = "no model"; }
    return false;
  }
  if (dir.empty()) {
    _model->detach_drafter();
    return true;
  }
  MetalDFlashDrafter::Options opt;
  opt.quant_bits = bits;        // 0: as read (the GGUF decoded to bf16)
  if (const char* e = std::getenv("VPIPE_MUSE_DRAFT_BITS")) {
    opt.quant_bits = std::atoi(e);   // (an A/B: 8 / 4 affine at load)
  }
  opt.target_bf16 = false;      // this model's activations are f16
  const auto& mc = _model->config();
  const int kv_cap = mc.page_tokens * mc.max_pages;
  opt.max_context = kv_cap > 0 ? std::max(1024, kv_cap) : 32768;
  std::string from = dir;
  {
    std::error_code ec;
    if (std::filesystem::is_directory(dir, ec) &&
        !std::filesystem::exists(dir + "/config.json", ec)) {
      if (const std::string g = dflash_gguf_file(dir); !g.empty()) {
        from = g;
      }
    }
  }
  auto d = MetalDFlashDrafter::load(open_weight_set(from, _session), _mc,
                                    opt, err);
  if (!d) { return false; }
  return _model->attach_drafter(std::move(d), err);
}

std::int32_t
MetalMuseGlimmerModelExec::pick_row_(std::vector<float>& v, int row) const
{
  const int V = _model->config().vocab;
  float* p = v.data() + (std::size_t)row * V;
  for (std::int32_t id : _suppress) {
    if (id >= 0 && id < V) {
      p[id] = -std::numeric_limits<float>::infinity();
    }
  }
  // the largest value (vectorised), then the first index holding it:
  // the scalar loop's pick, ties to the lowest index, at a fraction of
  // its time (it was ~0.2 ms a row over a 202K vocabulary)
  float mx = 0.0f;
  vDSP_maxv(p, 1, &mx, (vDSP_Length)V);
  std::int32_t best = 0;
  while (best < V - 1 && !(p[best] == mx)) { ++best; }
  return best;
}

double
MetalMuseGlimmerModelExec::DraftChoice::expect(int k) const
{
  double e = 1.0, run = 1.0;
  for (int i = 1; i <= k && i < kArms; ++i) {
    run *= (kept[i] + 1.0) / (tried[i] + 2.0);   // a prior of 1/2
    e += run;
  }
  return e;
}

int
MetalMuseGlimmerModelExec::DraftChoice::pick(int most)
{
  const int top = std::clamp(most, 0, kArms - 1);
  ++rounds;
  // the small counts first (a block of 16 is rarely kept whole)
  for (int a = 0; a <= std::min(top, kTriesAbove); ++a) {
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
MetalMuseGlimmerModelExec::DraftChoice::note(int nd, double m, int kept_n)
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

void
MetalMuseGlimmerModelExec::DraftChoice::note_shares(int nd, int kept_n)
{
  if (nd < 0 || nd >= kArms) { return; }
  for (int i = 1; i < kArms; ++i) {
    tried[i] *= kDecay;
    kept[i] *= kDecay;
  }
  const int a = std::clamp(kept_n, 0, nd);
  for (int i = 1; i <= std::min(nd, a + 1); ++i) {
    tried[i] += 1.0;
    if (i <= a) { kept[i] += 1.0; }
  }
}

double
MetalMuseGlimmerModelExec::BatchCost::est(int k) const
{
  // least squares a + b k over the counts measured
  double sw = 0, sk = 0, sm = 0, skk = 0, skm = 0;
  for (int a = 0; a < DraftChoice::kArms; ++a) {
    if (n[a] == 0) { continue; }
    sw += 1;
    sk += a;
    sm += ms[a];
    skk += (double)a * a;
    skm += a * ms[a];
  }
  if (sw == 0) { return 0.0; }
  if (n[k] > 0) { return ms[k]; }
  const double det = sw * skk - sk * sk;
  if (sw < 2 || det <= 0) { return sm / sw; }
  const double b = (sw * skm - sk * sm) / det;
  const double a0 = (sm - b * sk) / sw;
  return std::max(a0 + b * k, 1e-3);
}

int
MetalMuseGlimmerModelExec::BatchCost::pick(const DraftChoice& shares,
                                          int most)
{
  const int top = std::clamp(most, 0, DraftChoice::kArms - 1);
  ++rounds;
  // the cost measured at both ends first, then fitted between
  if (top >= 1 && n[1] < 2) { return 1; }
  if (n[top] < 2) { return top; }
  int best = 0;
  double br = -1.0;
  for (int a = 0; a <= top; ++a) {
    const double m = est(a);
    const double r = m > 0.0 ? shares.expect(a) / m : 0.0;
    if (r > br) {
      br = r;
      best = a;
    }
  }
  if (rounds % 8 == 0) {
    const int nb = (rounds / 8) % 2 == 0 ? best - 1 : best + 1;
    if (nb >= 0 && nb <= top) { return nb; }
  }
  return best;
}

void
MetalMuseGlimmerModelExec::BatchCost::note(int nd, double m)
{
  if (nd < 0 || nd >= DraftChoice::kArms) { return; }
  ms[nd] = n[nd] == 0 ? m : ms[nd] * DraftChoice::kCostKeep +
                                m * (1.0 - DraftChoice::kCostKeep);
  ++n[nd];
}

bool
MetalMuseGlimmerModelExec::build_tree_(std::int32_t anchor, int rows,
                                       int cand_row, int R,
                                       std::vector<std::int32_t>* toks,
                                       std::vector<int>* parent) const
{
  const MetalDFlashDrafter* dfl = _model->drafter();
  return dfl != nullptr &&
         dfl->build_tree(anchor, rows, cand_row, R, toks, parent);
}

bool
MetalMuseGlimmerModelExec::generate(const SpecDecodeRequest& rq,
                                 SpecDecodeResult* out)
{
  SpecDecodeResult r;
  if (_model == nullptr || !_model->has_drafter() || rq.first_token < 0 ||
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
  if (!cid.valid() || !_model->drafter_ready(cid)) { return false; }
  auto stop = [&](std::int32_t t) {
    return rq.is_stop != nullptr && (*rq.is_stop)(t);
  };
  // a pinned block, else the measured count (DraftChoice), at most the
  // trained block's
  const int bmax = std::min(_model->drafter()->config().block_size - 1,
                            DraftChoice::kArms - 1);
  const bool pinned = rq.block > 0;
  const int nd_pin = std::clamp(rq.block - 1, 0, bmax);
  std::int32_t anchor = rq.first_token;
  std::vector<std::int32_t> drafts, rows, emitted;
  std::vector<float> lg;
  bool done = stop(anchor);
  r.hit_stop = done;
  // VPIPE_MUSE_SPEC_PROFILE=1: a round's draft / verify / commit ms
  static const bool kProf =
      std::getenv("VPIPE_MUSE_SPEC_PROFILE") != nullptr;
  // VPIPE_MUSE_SPEC_TRACE=1: each round's drafts and how many were
  // kept (stderr)
  static const bool kTrace =
      std::getenv("VPIPE_MUSE_SPEC_TRACE") != nullptr;
  using clk = std::chrono::steady_clock;
  double t_draft = 0.0, t_verify = 0.0, t_commit = 0.0;
  auto ms = [](clk::time_point a, clk::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  };
  // A DRAFT TREE a round (set_tree_rows; an unpinned request on a DFlash
  // 2 drafter): the drafter drafts its whole block, a tree of that many
  // rows is grown off its candidates, and the verify walks it with the
  // plain decode's draws -- the kept path is the model's own tokens.
  const int tree_rows = !pinned && _model->drafter()->config().v2()
      ? std::min(_tree_rows, rq.max_tokens - r.produced) : 0;
  std::vector<int> par, path;
  while (!done && tree_rows >= 2 && r.produced < rq.max_tokens) {
    const int Ld = std::min(16, _model->drafter()->config().block_size);
    const auto t0 = clk::now();
    int n = std::min(tree_rows, rq.max_tokens - r.produced);
    bool treed = n >= 2 && _model->draft(cid, anchor, Ld, &drafts) &&
                 build_tree_(anchor, n, 0, Ld - 1, &drafts, &par);
    const auto t1 = clk::now();
    t_draft += ms(t0, t1);
    if (!treed) { drafts.clear(); par.assign(1, -1); }
    n = 1 + (int)drafts.size();
    rows.assign(1, anchor);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    const MetalMuseGlimmerModel::Segment seg{cid, 0, n};
    const bool ok = n > 1
        ? _model->verify_tree(
              std::span<const MetalMuseGlimmerModel::Segment>(&seg, 1), rows,
              par, &lg)
        : _model->forward(
              std::span<const MetalMuseGlimmerModel::Segment>(&seg, 1), rows,
              nullptr, 0, &lg);
    if (!ok) {
      if (r.rounds == 0) { return false; }
      break;
    }
    const auto t2 = clk::now();
    t_verify += ms(t1, t2);
    // the draws in turn along the tree: each goes to the child holding it
    path.assign(1, 0);
    std::int32_t next = -1;
    for (int cur = 0;;) {
      next = draw(lg, cur);
      int child = -1;
      for (int i = cur + 1; i < n; ++i) {
        if (par[(std::size_t)i] == cur && rows[(std::size_t)i] == next) {
          child = i;
          break;
        }
      }
      if (child < 0) { break; }
      path.push_back(child);
      cur = child;
    }
    int kept = (int)path.size() - 1;
    for (int t = 1; t <= kept; ++t) {
      if (stop(rows[(std::size_t)path[(std::size_t)t]])) {
        kept = t - 1;
        r.hit_stop = done = true;
        break;
      }
    }
    path.resize((std::size_t)kept + 1);
    if (n > 1 && !_model->commit_path(cid, n, 0, n, path)) { return false; }
    const auto t3 = clk::now();
    t_commit += ms(t2, t3);
    if (kTrace) {
      std::fprintf(stderr, "[muse.tree] round %ld at %ld: %d rows, kept %d"
                   " (path", (long)r.rounds, (long)r.produced, n, kept);
      for (int p : path) { std::fprintf(stderr, " %d", p); }
      std::fprintf(stderr, ")\n");
    }
    ++r.rounds;
    r.drafted += n - 1;
    r.accepted += kept;
    emitted.assign(1, anchor);
    for (int t = 1; t <= kept; ++t) {
      emitted.push_back(rows[(std::size_t)path[(std::size_t)t]]);
    }
    r.produced += (int)emitted.size();
    bag::set_integer(r.extra, spec_decode::kNextToken, next);
    if (rq.on_tokens != nullptr && !(*rq.on_tokens)(emitted)) { done = true; }
    if (done) { break; }
    anchor = next;
    if (stop(anchor)) {
      r.hit_stop = done = true;
      break;
    }
  }
  if (tree_rows >= 2) { done = true; }
  while (!done && r.produced < rq.max_tokens) {
    const int want = pinned ? nd_pin : _choice.pick(bmax);
    int nd = std::min(want, rq.max_tokens - r.produced - 1);
    const auto t0 = clk::now();
    if (nd > 0 && !_model->draft(cid, anchor, nd + 1, &drafts)) {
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
        : _model->forward(std::span<const MetalMuseGlimmerModel::Segment>(
                              std::array<MetalMuseGlimmerModel::Segment, 1>{
                                  MetalMuseGlimmerModel::Segment{cid, 0, 1}}),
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
      std::fprintf(stderr, "[muse.spec] round %ld at %ld: drafts",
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
    // the verifier's pick after the kept prefix: the next round's anchor
    // (or the stop it ended on), for a caller resuming round by round
    bag::set_integer(r.extra, spec_decode::kNextToken,
                     preds[(std::size_t)kept]);
    if (rq.on_tokens != nullptr && !(*rq.on_tokens)(emitted)) { break; }
    if (done) { break; }
    anchor = preds[(std::size_t)kept];
    if (stop(anchor)) {
      r.hit_stop = true;
      break;
    }
  }
  if (kProf && r.rounds > 0 && _session != nullptr) {
    _session->info(fmt("MetalMuseGlimmerModelExec: {} rounds, ms a round: "
                       "draft {:.2f}, verify {:.2f}, commit {:.2f}",
                       r.rounds, t_draft / r.rounds, t_verify / r.rounds,
                       t_commit / r.rounds));
  } else if (kProf && r.rounds > 0) {
    std::fprintf(stderr, "MetalMuseGlimmerModelExec: %ld rounds, ms a round: "
                 "draft %.2f, verify %.2f, commit %.2f\n", r.rounds,
                 t_draft / r.rounds, t_verify / r.rounds,
                 t_commit / r.rounds);
  }
  if (out != nullptr) { *out = std::move(r); }
  return true;
}

void
MetalMuseGlimmerModelExec::set_drafter_contexts(int n)
{
  if (_model != nullptr && _model->drafter() != nullptr) {
    _model->drafter()->set_max_contexts(n);
  }
}

std::size_t
MetalMuseGlimmerModelExec::drafter_context_bytes() const
{
  return _model != nullptr && _model->has_drafter()
             ? const_cast<MetalMuseGlimmerModel&>(*_model).drafter()
                   ->cache_bytes()
             : 0;
}

int
MetalMuseGlimmerModelExec::max_rows() const
{
  return MetalMuseGlimmerModel::kFewRows;
}

bool
MetalMuseGlimmerModelExec::spec_round_batch(
    LmSpecTurn* t, int n, const std::function<bool(std::int32_t)>& is_stop,
    int block)
{
  using Model = MetalMuseGlimmerModel;
  // the rows a round verifies: up to kVerifyRows across its turns, a
  // turn's at most kFewRows (VPIPE_MUSE_SPEC_ROWS caps them: an A/B)
  static const int B = [] {
    const char* e = std::getenv("VPIPE_MUSE_SPEC_ROWS");
    return e == nullptr ? Model::kVerifyRows
                        : std::clamp(std::atoi(e), 2, Model::kVerifyRows);
  }();
  if (_model == nullptr || !_model->has_drafter() || t == nullptr ||
      n <= 0 || 2 * n > B) {
    return false;
  }
  std::vector<ContextId> cids((std::size_t)n);
  for (int i = 0; i < n; ++i) {
    cids[(std::size_t)i] = model_context(t[i].ctx);
    if (!cids[(std::size_t)i].valid() ||
        !_model->drafter_ready(cids[(std::size_t)i]) ||
        t[i].anchor < 0 || t[i].max_tokens <= 0) {
      return false;
    }
  }
  // drafts a turn: the measured count (or a pinned block), within the
  // verify's rows shared out
  const int bmax = std::min(_model->drafter()->config().block_size - 1,
                            DraftChoice::kArms - 1);
  const int per = std::min(B / n, Model::kFewRows) - 1;
  const bool pinned = block > 0;
  BatchCost& bc = _bcost[n];
  const int want = pinned ? std::clamp(block - 1, 0, bmax)
                  : n == 1 ? _choice.pick(std::min(bmax, per))
                           : bc.pick(_choice, std::min(bmax, per));
  // CONTEXT COPY: a turn whose tail occurred earlier in its context (the
  // history the caller hands over, then the anchor) verifies the tokens
  // that followed it there in place of a draft -- up to 3 rows until a
  // copy has paid, then VPIPE_MUSE_COPY_MAX (15) -- and is not drafted
  // this round; a copy that keeps nothing sits out 16 rounds.
  // VPIPE_MUSE_COPY=0 turns it off.
  static const bool kCopy = [] {
    const char* e = std::getenv("VPIPE_MUSE_COPY");
    return e == nullptr || std::atoi(e) != 0;
  }();
  static const int kCopyMax = [] {
    const char* e = std::getenv("VPIPE_MUSE_COPY_MAX");
    return std::clamp(e != nullptr ? std::atoi(e) : 15, 1,
                      Model::kFewRows - 1);
  }();
  std::vector<std::vector<std::int32_t>> copies((std::size_t)n);
  int copy_rows = 0;   // the copies' rows beyond their anchors
  if (kCopy) {
    for (int i = 0; i < n; ++i) {
      if (t[i].history.empty() || t[i].max_tokens < 2) { continue; }
      CopyLane& cl = _copy[cids[(std::size_t)i].v];
      auto& h = cl.ci.h;
      const auto& hist = t[i].history;
      // h was the last round's history + anchor: a prefix of this
      // round's history (else rebuilt)
      if (h.size() > hist.size() ||
          (!h.empty() && (h.back() != hist[h.size() - 1] ||
                          h.front() != hist[0]))) {
        cl.ci.clear();
      }
      h.insert(h.end(), hist.begin() + (std::ptrdiff_t)h.size(),
               hist.end());
      h.push_back(t[i].anchor);
      if (cl.off > 0) {
        --cl.off;
        continue;
      }
      cl.ci.sync();
      int ext = 0;
      const int at = cl.ci.find(&ext);
      if (at < 0) { continue; }
      const int len = std::min({!cl.paid ? 3 : kCopyMax,
                                B - n - copy_rows, t[i].max_tokens - 1,
                                (int)h.size() - at});
      int ok = 0;   // (a media row's negative id is no token)
      while (ok < len && h[(std::size_t)(at + ok)] >= 0) { ++ok; }
      if (ok <= 0) { continue; }
      copies[(std::size_t)i].assign(h.begin() + at, h.begin() + at + ok);
      copy_rows += ok;
    }
  }
  // the drafted turns share what the copies leave
  int rest = 0;
  for (int i = 0; i < n; ++i) { rest += copies[(std::size_t)i].empty(); }
  const int dper = rest > 0 ? std::min((B - n - copy_rows) / rest,
                                       Model::kFewRows - 1)
                            : 0;
  // DRAFT TREES (DFlash 2, unpinned, set_tree_rows not 0): a drafted
  // turn's rows grown as a tree off its candidates (build_tree_) -- a
  // lone turn's to set_tree_rows, several turns' to the rows the measured
  // chain would take (a wide round's rows cost more), within the rows
  // shared out. VPIPE_MUSE_BATCH_TREE=<rows> pins several turns' (0:
  // chains; the A/B).
  static const int kBatchTree = [] {
    const char* e = std::getenv("VPIPE_MUSE_BATCH_TREE");
    return e != nullptr ? std::clamp(std::atoi(e), 0, Model::kFewRows) : -1;
  }();
  const int tree_rows =
      pinned || !_model->drafter()->config().v2() || _tree_rows < 2 ? 0
      : n == 1 ? _tree_rows
      : kBatchTree >= 0 ? kBatchTree : want + 1;
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  std::vector<int> nd((std::size_t)n);
  std::vector<std::vector<std::int32_t>> drafts((std::size_t)n);
  std::vector<Model::DraftReq> reqs;
  std::vector<int> req_of((std::size_t)n, -1);
  std::vector<std::vector<int>> par((std::size_t)n);
  std::vector<char> treed((std::size_t)n, 0);
  for (int i = 0; i < n; ++i) {
    if (!copies[(std::size_t)i].empty()) {
      drafts[(std::size_t)i] = copies[(std::size_t)i];
      nd[(std::size_t)i] = (int)copies[(std::size_t)i].size();
      continue;
    }
    treed[(std::size_t)i] = tree_rows >= 2 && dper >= 1;
    nd[(std::size_t)i] = treed[(std::size_t)i]
        ? std::max(0, std::min({tree_rows - 1, dper, t[i].max_tokens - 1}))
        : std::max(0, std::min({want, dper, t[i].max_tokens - 1}));
    if (nd[(std::size_t)i] > 0) {
      req_of[(std::size_t)i] = (int)reqs.size();
      reqs.push_back(Model::DraftReq{cids[(std::size_t)i], t[i].anchor,
                                     nd[(std::size_t)i] + 1,
                                     &drafts[(std::size_t)i]});
    }
  }
  const auto t_d0 = clk::now();
  if (!reqs.empty() && !_model->draft_many(reqs)) {
    for (int i = 0; i < n; ++i) {       // verify the anchors alone
      if (copies[(std::size_t)i].empty()) { nd[(std::size_t)i] = 0; }
    }
  }
  bool any_tree = false;
  for (int i = 0; i < n; ++i) {
    auto& pr = par[(std::size_t)i];
    if (treed[(std::size_t)i] && nd[(std::size_t)i] > 0 &&
        req_of[(std::size_t)i] >= 0) {
      std::vector<std::int32_t> tk;
      const int cr =
          _model->draft_cand_row((std::size_t)req_of[(std::size_t)i]);
      if (build_tree_(t[i].anchor, nd[(std::size_t)i] + 1, cr,
                      nd[(std::size_t)i], &tk, &pr)) {
        drafts[(std::size_t)i] = std::move(tk);
        nd[(std::size_t)i] = (int)drafts[(std::size_t)i].size();
        any_tree = true;
        continue;
      }
    }
    treed[(std::size_t)i] = 0;
    drafts[(std::size_t)i].resize((std::size_t)nd[(std::size_t)i]);
    pr.assign(1, -1);       // a chain
    for (int r = 1; r <= nd[(std::size_t)i]; ++r) { pr.push_back(r - 1); }
  }
  // one forward: every turn's anchor and drafts, a segment each
  std::vector<Model::Segment> segs;
  std::vector<std::int32_t> rows;
  std::vector<int> parents;
  for (int i = 0; i < n; ++i) {
    segs.push_back(Model::Segment{cids[(std::size_t)i], (int)rows.size(),
                                  1 + nd[(std::size_t)i]});
    rows.push_back(t[i].anchor);
    rows.insert(rows.end(), drafts[(std::size_t)i].begin(),
                drafts[(std::size_t)i].end());
    parents.insert(parents.end(), par[(std::size_t)i].begin(),
                   par[(std::size_t)i].end());
  }
  const int total = (int)rows.size();
  const auto t_v0 = clk::now();
  if (any_tree
          ? !_model->verify_tree(std::span<const Model::Segment>(segs), rows,
                                 parents, &_logits)
          : !_model->verify_many(std::span<const Model::Segment>(segs),
                                 rows, &_logits)) {
    return false;
  }
  const auto t_v1 = clk::now();
  const int V = _model->config().vocab;
  auto stop = [&](std::int32_t x) { return is_stop && is_stop(x); };
  for (int i = 0; i < n; ++i) {
    LmSpecTurn& u = t[i];
    Sampler* sm = u.sampler;
    const bool greedy = sm == nullptr || sm->is_argmax();
    const int r0 = segs[(std::size_t)i].row0;
    const int k = nd[(std::size_t)i];
    const auto& d = drafts[(std::size_t)i];
    // rows drawn in turn while each draw is the draft after it; each
    // token kept primed before the row after it is drawn
    if (sm != nullptr) {
      sm->prime(std::span<const std::int32_t>(&u.anchor, 1));
    }
    auto draw_row = [&](int row_in_seg) -> std::int32_t {
      if (greedy) { return pick_row_(_logits, r0 + row_in_seg); }
      float* row = _logits.data() + (std::size_t)(r0 + row_in_seg) * V;
      for (std::int32_t id : _suppress) {
        if (id >= 0 && id < V) {
          row[id] = -std::numeric_limits<float>::infinity();
        }
      }
      return sm->sample(std::span<const float>(row, (std::size_t)V));
    };
    if (treed[(std::size_t)i]) {
      // along the tree: each draw goes to the child holding it
      const auto& pr = par[(std::size_t)i];
      std::vector<int> path{0};
      std::int32_t next = -1;
      for (int cur = 0;;) {
        next = draw_row(cur);
        int child = -1;
        for (int c = cur + 1; c <= k; ++c) {
          if (pr[(std::size_t)c] == cur && d[(std::size_t)(c - 1)] == next) {
            child = c;
            break;
          }
        }
        if (child < 0) { break; }
        if (sm != nullptr) {
          sm->prime(std::span<const std::int32_t>(&next, 1));
        }
        path.push_back(child);
        cur = child;
      }
      // a stop among the path ends it there (the stop not kept, and the
      // turn's next token, as a chain's)
      int kept = (int)path.size() - 1;
      for (int q = 1; q <= kept; ++q) {
        const std::int32_t x = d[(std::size_t)(path[(std::size_t)q] - 1)];
        if (stop(x)) {
          kept = q - 1;
          next = x;
          break;
        }
      }
      path.resize((std::size_t)kept + 1);
      if (!_model->commit_path(cids[(std::size_t)i], total, r0, 1 + k,
                               path)) {
        return i > 0;
      }
      u.kept.assign(1, u.anchor);
      for (int q = 1; q <= kept; ++q) {
        u.kept.push_back(d[(std::size_t)(path[(std::size_t)q] - 1)]);
      }
      u.next = next;
      u.hit_stop = stop(u.next);
      u.drafted = k;
      u.ran = true;
      // several turns' trees take the chain's measured count: what they
      // keep is what it learns from (a lone turn's tree is fixed)
      if (n > 1 && kBatchTree < 0 && want == k) {
        _choice.note_shares(k, kept);
        if (i == n - 1 && copy_rows == 0) {
          bc.note(k, std::chrono::duration<double, std::milli>(
                         clk::now() - t0).count());
        }
      }
      continue;
    }
    std::vector<std::int32_t> preds;
    int j = 0;
    for (;;) {
      const std::int32_t p = draw_row(j);
      preds.push_back(p);
      if (j < k && p == d[(std::size_t)j]) {
        if (sm != nullptr) {
          sm->prime(std::span<const std::int32_t>(&p, 1));
        }
        ++j;
        continue;
      }
      break;
    }
    int kept = j;
    for (int q = 0; q < j; ++q) {
      if (stop(d[(std::size_t)q])) {
        kept = q;
        break;
      }
    }
    if (!_model->commit_at(cids[(std::size_t)i], total, r0, 1 + k,
                           kept + 1)) {
      return i > 0;
    }
    u.kept.assign(1, u.anchor);
    u.kept.insert(u.kept.end(), d.begin(), d.begin() + kept);
    u.next = preds[(std::size_t)kept];
    u.hit_stop = stop(u.next);
    u.drafted = k;
    u.ran = true;
    if (!copies[(std::size_t)i].empty()) {
      // a copy: not the drafter's, so nothing learned of draft counts
      CopyLane& cl = _copy[cids[(std::size_t)i].v];
      cl.paid = cl.paid || kept > 0;
      if (kept == 0) { cl.off = 16; }
      continue;
    }
    if (!pinned && want == k) {
      const double ms = std::chrono::duration<double, std::milli>(
                            clk::now() - t0).count();
      if (n == 1) {
        _choice.note(k, ms, kept);
      } else {
        _choice.note_shares(k, kept);   // the round's cost noted below
      }
    }
    if (n > 1 && i == n - 1 && !pinned && want == k && copy_rows == 0) {
      bc.note(k, std::chrono::duration<double, std::milli>(
                     clk::now() - t0).count());
    }
  }
  // VPIPE_MUSE_SPEC_PROFILE=1: a batched round's parts (stderr)
  static const bool kProf =
      std::getenv("VPIPE_MUSE_SPEC_PROFILE") != nullptr;
  if (kProf) {
    auto ms = [](clk::time_point a, clk::time_point b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    int kept_all = 0;
    for (int i = 0; i < n; ++i) { kept_all += (int)t[i].kept.size(); }
    std::fprintf(stderr, "[muse round] %d turns, %d rows (%d copied), "
                 "%d kept | plan %.2f ms, draft %.2f, verify %.2f, "
                 "commit %.2f\n", n, total, copy_rows, kept_all,
                 ms(t0, t_d0), ms(t_d0, t_v0), ms(t_v0, t_v1),
                 ms(t_v1, clk::now()));
  }
  return true;
}

ContextId
MetalMuseGlimmerModelExec::state_for_(ContextId ctx)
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
MetalMuseGlimmerModelExec::model_context(ContextId ctx) const
{
  auto it = _map.find(ctx.v);
  return it != _map.end() ? it->second : ContextId{};
}

int
MetalMuseGlimmerModelExec::context_seq_len(ContextId ctx) const
{
  if (_model == nullptr) { return 0; }
  auto it = _map.find(ctx.v);
  if (it == _map.end()) { return 0; }
  return _model->context_manager()->seq_len_of(it->second);
}

bool
MetalMuseGlimmerModelExec::branch_context(ContextId parent, ContextId child)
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
MetalMuseGlimmerModelExec::release_context(ContextId ctx)
{
  if (_model == nullptr) { return; }
  auto it = _map.find(ctx.v);
  if (it == _map.end()) { return; }
  _model->drop_context(it->second);
  _model->context_manager()->release(it->second);
  _copy.erase(it->second.v);
  _map.erase(it);
}

bool
MetalMuseGlimmerModelExec::reserve_branch_context(ContextId child, int)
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
MetalMuseGlimmerModelExec::rebranch_context(ContextId parent, ContextId child)
{
  if (_model == nullptr) { return false; }
  const ContextId p = model_context(parent), c = model_context(child);
  if (!p.valid() || !c.valid()) { return false; }
  return _model->context_manager()->rebranch(c, p);
}

bool
MetalMuseGlimmerModelExec::detach_branch_context(ContextId child)
{
  if (_model == nullptr) { return false; }
  const ContextId c = model_context(child);
  if (!c.valid()) { return false; }
  _model->context_manager()->detach_branch(c);
  return true;
}

std::int32_t
MetalMuseGlimmerModelExec::pick_()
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
MetalMuseGlimmerModelExec::prefill(ContextId ctx,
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
MetalMuseGlimmerModelExec::decode_one(ContextId ctx, std::int32_t id)
{
  const ContextId cid = state_for_(ctx);
  if (!cid.valid()) { return -1; }
  const MetalMuseGlimmerModel::Segment s{cid, 0, 1};
  if (!_model->forward(std::span<const MetalMuseGlimmerModel::Segment>(&s, 1),
                       std::span<const std::int32_t>(&id, 1), nullptr, 0,
                       &_logits)) {
    return -1;
  }
  return pick_();
}

std::vector<float>
MetalMuseGlimmerModelExec::embed_text_rows(std::span<const std::int32_t> ids)
{
  return _model != nullptr ? _model->embed_rows(ids) : std::vector<float>{};
}

std::int32_t
MetalMuseGlimmerModelExec::prefill_embeddings(ContextId ctx,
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
MetalMuseGlimmerModelExec::batched_decode_logits(
    std::span<const ContextId>    cids,
    std::span<const std::int32_t> in_tokens,
    std::span<const std::int32_t> rope_pos,
    std::vector<float>&           out_logits)
{
  (void)rope_pos;   // 1-D positions: a context's next slot
  if (_model == nullptr || cids.empty() ||
      cids.size() != in_tokens.size()) {
    return false;
  }
  // up to kFewRows branches a forward, each a decode row; more in turns
  const int V = _model->config().vocab;
  out_logits.resize(cids.size() * (std::size_t)V);
  std::vector<float> part;
  for (std::size_t at = 0; at < cids.size();
       at += MetalMuseGlimmerModel::kFewRows) {
    const std::size_t k = std::min<std::size_t>(
        MetalMuseGlimmerModel::kFewRows, cids.size() - at);
    std::vector<MetalMuseGlimmerModel::Segment> segs;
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
