#ifndef VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_MODEL_EXEC_H
#define VPIPE_GENERATIVE_MODELS_INKLING2_METAL_INKLING2_MODEL_EXEC_H

// The ModelExec for Inkling 2 (MetalInkling2Model): LoadedLanguageModel's
// contexts mapped onto the model's own ContextManager -- prefill, decode,
// the embedding splice a vision tower's rows ride in on (1-D positions:
// the model has no RoPE), the batched step a stage decodes its branches
// with (one forward, the weights read once for every branch), and the
// speculative decode with its DSpark drafter (SpecDecodeExt: every verify
// row a decode row, drawn as the plain decode draws -- greedy, or the host
// sampler a draw a kept token -- so the output is the plain decode's).

#include "generative-models/inkling2/metal-inkling2-model.h"
#include "generative-models/model-exec.h"
#include "generative-models/speculative-decode.h"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace vpipe { class SessionContextIntf; }
namespace vpipe::metal_compute { class MetalCompute; }

namespace vpipe::genai {

class MetalInkling2ModelExec : public ModelExec, public SpecDecodeExt {
public:
  // `gguf` the model's file; `page_tokens` / `max_pages` size the paged
  // K/V (LoadSpec). `dspark` a drafter to attach (its file or a
  // directory holding one), or empty.
  MetalInkling2ModelExec(const std::string&           gguf,
                         metal_compute::MetalCompute* mc,
                         int page_tokens, std::uint32_t max_pages,
                         const SessionContextIntf*    session,
                         const std::string&           dspark = {});

  void* query_extension(std::string_view id) noexcept override;

  // SpecDecodeExt
  std::string_view drafter() const noexcept override;
  bool attach_drafter(const std::string& dir, int bits,
                      std::string* err) override;
  bool generate(const SpecDecodeRequest& rq,
                SpecDecodeResult* out) override;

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

  MetalInkling2Model* model() { return _model.get(); }
  // The model's context for an exec context (tests), invalid if unknown.
  ContextId model_context(ContextId ctx) const;

private:
  ContextId state_for_(ContextId ctx);
  std::int32_t pick_();            // suppress, then argmax _logits
  // suppress, then argmax a row of `v` (vocab wide)
  std::int32_t pick_row_(std::vector<float>& v, int row) const;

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
    // 0 .. 7 drafts: the drafter's block is 8
    static constexpr int kArms = 8;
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
  };
  DraftChoice _choice;

  const SessionContextIntf* _session = nullptr;
  std::unique_ptr<MetalInkling2Model> _model;
  std::unordered_map<std::uint32_t, ContextId> _map;
  std::vector<float> _logits;
  std::vector<std::int32_t> _suppress;
};

}  // namespace vpipe::genai

#endif
