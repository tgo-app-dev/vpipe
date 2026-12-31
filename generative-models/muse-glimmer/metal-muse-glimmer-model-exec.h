#ifndef VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_MODEL_EXEC_H
#define VPIPE_GENERATIVE_MODELS_MUSE_GLIMMER_METAL_MUSE_GLIMMER_MODEL_EXEC_H

// The ModelExec for Muse Glimmer 1.5 (MetalMuseGlimmerModel):
// LoadedLanguageModel's contexts mapped onto the model's own
// ContextManager -- prefill, decode, the embedding splice a vision tower's
// rows ride in on (1-D positions), the batched step a stage decodes its
// branches with, and the speculative decode with its DFlash 2 drafter
// (SpecDecodeExt: every verify row a decode row, drawn as the plain decode
// draws -- greedy, or the host sampler a draw a kept token -- so the
// output is the plain decode's).

#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/qwen3/copy-index.h"
#include "generative-models/context-io.h"
#include "generative-models/model-exec.h"
#include "generative-models/speculative-decode.h"
#include "generative-models/spec-batch-ext.h"
#include "generative-models/i8-prefill-tier.h"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vpipe { class SessionContextIntf; }
namespace vpipe::metal_compute { class MetalCompute; }

namespace vpipe::genai {

class MetalMuseGlimmerModelExec : public ModelExec, public SpecDecodeExt,
                                  public SpecBatchExt,
                                  public DrafterContextsExt,
                                  private I8PrefillTierExt,
                                  private ContextIoExt {
public:
  // `gguf` the model's file; `page_tokens` / `max_pages` size the paged
  // K/V (LoadSpec). `drafter` a DFlash 2 drafter to attach (its file or a
  // directory holding one), or empty.
  MetalMuseGlimmerModelExec(const std::string&           gguf,
                         metal_compute::MetalCompute* mc,
                         int page_tokens, std::uint32_t max_pages,
                         const SessionContextIntf*    session,
                         const std::string&           drafter = {});

  void* query_extension(std::string_view id) noexcept override;
  // ContextIoExt: a context written out and read back (its K/V pages and
  // length through the ContextManager; the drafter's cache for it is
  // not kept -- a read-back context drafts from its next tokens on).
  bool export_context(ContextId ctx,
                      const ContextManager::ByteSink& out) override;
  bool import_context(ContextId ctx,
                      const ContextManager::ByteSource& in) override;
  void set_i8_gemm(bool on) override
  {
    if (_model != nullptr) { _model->set_i8_gemm(on); }
  }
  void set_i8_prefill_tier(int tier) override
  {
    if (_model != nullptr) { _model->set_i8_tier(tier); }
  }

  // SpecDecodeExt
  std::string_view drafter() const noexcept override;
  bool attach_drafter(const std::string& dir, int bits,
                      std::string* err) override;
  bool generate(const SpecDecodeRequest& rq,
                SpecDecodeResult* out) override;
  // SpecBatchExt: every turn's drafts in one command buffer, one forward
  // verifying them all (each row a decode row).
  int max_rows() const override;
  void set_drafter_contexts(int n) override;
  // A draft TREE of `rows` rows (2..16) a round for a request whose
  // block is not pinned (0: a chain; VPIPE_MUSE_TREE sets the default,
  // 16 unset): DFlash 2's candidates grown best first, verified as decode
  // rows at their depths. A pinned block drafts a chain of it.
  void set_tree_rows(int rows) { _tree_rows = std::clamp(rows, 0, 16); }
  int  tree_rows() const noexcept { return _tree_rows; }
  std::size_t drafter_context_bytes() const override;
  bool spec_round_batch(LmSpecTurn* turns, int n,
                        const std::function<bool(std::int32_t)>& is_stop,
                        int block) override;

  bool valid() const noexcept override { return _model != nullptr; }
  bool owns_kv() const noexcept override { return true; }
  std::size_t kv_bytes() const override
  {
    return _model != nullptr ? _model->kv_bytes() : 0;
  }

  int context_seq_len(ContextId ctx) const override;
  bool branch_context(ContextId parent, ContextId child) override;
  void release_context(ContextId ctx) override;

  std::int32_t
  prefill(ContextId ctx, std::span<const std::int32_t> tokens) override;
  std::int32_t decode_one(ContextId ctx, std::int32_t id) override;
  const std::vector<float>& last_logits_host() const override
  {
    return _logits;
  }
  void set_eval_per_layer(bool) noexcept override {}
  void set_suppressed_tokens(std::span<const std::int32_t> ids) override
  {
    _suppress.assign(ids.begin(), ids.end());
  }

  // The multimodal splice: text rows from the table (normed, as the model
  // embeds them), an image's rows from its tower.
  std::vector<float>
  embed_text_rows(std::span<const std::int32_t> ids) override;
  std::int32_t prefill_embeddings(ContextId ctx,
                                  const std::vector<float>& rows,
                                  int n) override;

  bool supports_branch_pool() const noexcept override { return true; }
  bool reserve_branch_context(ContextId child, int max_tokens) override;
  bool rebranch_context(ContextId parent, ContextId child) override;
  bool detach_branch_context(ContextId child) override;

  bool supports_batched_decode() const override { return true; }
  bool batched_decode_logits(std::span<const ContextId>    cids,
                             std::span<const std::int32_t> in_tokens,
                             std::span<const std::int32_t> rope_pos,
                             std::vector<float>& out_logits) override;

  MetalMuseGlimmerModel* model() { return _model.get(); }
  // The model's context for an exec context (tests), invalid if unknown.
  ContextId model_context(ContextId ctx) const;

private:
  ContextId state_for_(ContextId ctx);
  std::int32_t pick_();            // suppress, then argmax _logits
  // suppress, then argmax a row of `v` (vocab wide)
  std::int32_t pick_row_(std::vector<float>& v, int row) const;
  // A draft tree off the last draft's candidates (DFlash 2's selector
  // scores under each parent, grown best first by path probability) to
  // `rows` rows, the anchor first: toks[i] / parent[i] for rows 1.. (a
  // depth-first order, each node's likeliest child first, so the chain
  // the selector would walk is the first rows). False: no tree.
  bool build_tree_(std::int32_t anchor, int rows, int cand_row, int R,
                   std::vector<std::int32_t>* toks,
                   std::vector<int>* parent) const;

  // How many drafts a round asks for when the request leaves it open: the
  // count k of the most expected tokens a millisecond, E(k) / cost(k),
  // measured on this machine and checkpoint (0 is a plain decode step),
  // kept across decodes. E(k) = 1 + sum_i prod_{m <= i} p_m from each
  // draft position's kept share p_m, pooled over every round that reached
  // it (decayed: about the last 50 rounds) -- one count's own tokens a
  // round swing too much to rank by; cost(k) a round's ms at k (a moving
  // average). Each count is tried a few rounds first, then the best kept
  // and a neighbour retried 1 round in 8 (the count above it is how the
  // next position's share stays measured).
  struct DraftChoice {
    // 0 .. 15 drafts: the drafter's block is 16
    static constexpr int kArms = 16;
    static constexpr int kTriesAbove = 8;   // counts tried at first
    static constexpr int kTries = 3;
    static constexpr double kDecay = 0.98;      // the shares' memory
    static constexpr double kCostKeep = 0.9;    // a count's cost average
    double ms[kArms] = {};                 // a round's ms at each count
    int n[kArms] = {};
    double tried[kArms] = {}, kept[kArms] = {};   // position i (from 1)
    long rounds = 0;
    int pick(int most);
    // a round of `nd` drafts took `ms` and kept `kept` of them
    void note(int nd, double ms, int kept);
    double expect(int k) const;
    // the drafts' fate alone (a batched round's turn: its cost is the
    // batch's)
    void note_shares(int nd, int kept);
  };
  DraftChoice _choice;
  int _tree_rows = [] {
    const char* e = std::getenv("VPIPE_MUSE_TREE");
    return e != nullptr ? std::clamp(std::atoi(e), 0, 16) : 16;
  }();
  // Rounds of n turns verified together: the drafts' fate is the text's
  // (pooled in _choice), the cost the width's -- a round's ms at each
  // count measured, fitted a + b k between them; index n.
  struct BatchCost {
    double ms[DraftChoice::kArms] = {};
    int n[DraftChoice::kArms] = {};
    long rounds = 0;
    int pick(const DraftChoice& shares, int most);
    void note(int nd, double ms);
    double est(int k) const;
  };
  BatchCost _bcost[MetalMuseGlimmerModel::kVerifyRows / 2 + 1];
  // Context copy in batched rounds (spec_round_batch): a lane a context
  // (keyed by the model's context id), its history + anchor indexed.
  struct CopyLane {
    CopyIndex ci;
    int off = 0;         // rounds left sitting out after a copy kept none
    bool paid = false;   // a copy has kept a token
  };
  std::unordered_map<std::uint32_t, CopyLane> _copy;

  const SessionContextIntf* _session = nullptr;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<MetalMuseGlimmerModel> _model;
  std::unordered_map<std::uint32_t, ContextId> _map;
  std::vector<float> _logits;
  std::vector<std::int32_t> _suppress;
};

}  // namespace vpipe::genai

#endif
