#ifndef VPIPE_STAGES_MULTI_CHAT_STAGE_H
#define VPIPE_STAGES_MULTI_CHAT_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vpipe::genai { struct LmRunShape; }

namespace vpipe {

// Stage: ONE language model serving MANY clients at once. Every request
// is a conversation turn of some client; the turns in flight decode
// together, one batched forward a step (LoadedLanguageModel::
// m_batched_decode_step), clients joining and leaving between steps.
//
// A request comes as a FlexData beat on in-port 0 (an object, or a plain
// string: one user turn of no conversation) or as a `chat` command -- the
// command stays open and is answered with the request's record when it
// ends, so each caller gets its own reply. Its keys:
//   client         (string) -- who asks; echoed.
//   request        (string) -- an id of the caller's; echoed (the stage
//                              numbers requests that bring none).
//   context        (string) -- the conversation's KEY: the turn continues
//                              the context of that name and leaves its
//                              end there. Without one the turn's context
//                              is anonymous: kept only as a prefix other
//                              requests may share.
//   fork           (string) -- start from the context of THAT name
//                              instead, leaving it as it was: a branch.
//   messages       (array)  -- the whole conversation, {role: system |
//                              user | assistant | tool, content}, as
//                              text-chat's conversation beat. A user's
//                              content may be an array of parts: text,
//                              and {type: image | audio | video, path |
//                              url | data} through the model's own
//                              towers (docs/MULTI-CHAT.md). OR
//   text           (string) -- one user turn, after the context's end.
//   system         (string) -- the system turn of a conversation the
//                              stage starts from `text` (else the stage's
//                              `system`).
//   tools          (array)  -- the host's tools ({name, description,
//                              parameters}): advertised in the system
//                              turn; a reply calling them ends the turn
//                              with `tool_calls`, never run here.
//   agents         (array)  -- tasks (strings) for SUB-AGENTS: the
//                              prompt is read as context (no reply of its
//                              own) and each task decodes in a branch of
//                              it, all at once; `agents` in the record.
//   max_new_tokens (int)    -- this turn's budget.
//   sampler        (object) -- sampler-select's spec, for this turn.
//
// THE CONTEXT TREE. Every context the stage keeps is a node of a tree:
// its tokens, its key, what it branched from. A request starts from the
// node holding most of its prompt -- on a model whose every layer's
// state is its K/V pages (Llama, Ministral, dense Qwen) any node's
// common prefix, cut there by LoadedLanguageModel::branch_at; on a
// recurrent one (Qwen3.5's Gated DeltaNet) a node whose whole token list
// begins the prompt, with the system turn kept as an ANCHOR every
// conversation under it branches from (`share_system`). Branches share
// their parent's pages by refcount: nothing is copied or read again.
// What is kept, admitted and let go follows the model's page pool
// (LoadedLanguageModel::kv_pool / exclusive_pages): a request is
// admitted when the pages its prompt and reply can take are free beside
// what the turns in flight still need, waits while others run, and nodes
// nothing needs are released oldest first -- anonymous ones, then
// anchors, then named conversations -- when room is wanted or more than
// `max_contexts` are held.
//
// SUB-AGENTS. With `sub_agents` the model is offered a tool,
// `run_agents(tasks)`. A reply calling it fans out: each task decodes in
// a branch of the caller's context -- the whole conversation, read once
// -- batched with every other turn in flight; when all have answered,
// their answers are the call's result and the caller decodes on. Agents
// may delegate again up to `max_agent_depth`.
//
// Out-port 0, one FlexData record a request: client, request, context,
// text, content (less tool-call blocks), tool_calls, finish (stop |
// length | tool_calls | cancelled | stopped | error), error, prompt_tokens
// (prefilled), reused (tokens shared from the tree), decoded, prefill_ms,
// decode_ms, ctx_pos, agents ([{task, text, answer, decoded, finish}]),
// rounds (sub-agent rounds), spec_rounds / drafted / accepted (its
// speculative rounds). Out-port 1 streams the replies as they decode:
// {client, request, context, agent (-1 the request's own), text,
// end_of_response},
// + `speed` with stream_speed; stream_answer_only folds reasoning and
// tool calls out of it. Both, and disable_thinking / reasoning_effort,
// may be set per request (a context keeps the thinking mode its turns
// were rendered under).
//
// Commands: `chat` (the request; answered with its record), `cancel`
// ({request} or {client}), `contexts` (the tree, the pool, what the stage
// books), `release` ({context}), `save` / `restore` ({context, path}: a
// context's K/V and state written out and read back).
//
// A HOST's keys, text-chat's meaning (feature multi-chat-host/1):
// memory_limit_mb (everything the stage books sits inside it -- a MoE's
// expert cache is sized after the rest), expert_cache_mb, far_memory,
// wire_weights, mtp_model, vision_model. While its graph runs, the
// stage's holdings stay on the manager's books past other launches'
// plans (GenerativeModelManager::hold_standing).
class MultiChatStage final : public TypedStage<MultiChatStage> {
public:
  static constexpr const char* kTypeName = "multi-chat";

  MultiChatStage(const SessionContextIntf* session,
                 std::string               id,
                 std::vector<InEdge>       iports,
                 FlexData                  config);
  ~MultiChatStage() override;

  Job initialize(RuntimeContext& ctx) override;
  Job process(RuntimeContext& ctx) override;
  std::vector<ResourceClaim> declare_resources() const override;
  StageMemory declare_memory() const override;
  void reset_run_state() override;
  const StageSpec& spec() const noexcept override;

  // Test-only accessors.
  int max_batch() const noexcept { return _max_batch; }
  int max_contexts() const noexcept { return _max_contexts; }
  int max_new_tokens() const noexcept { return _max_new_tokens; }
  bool sub_agents() const noexcept { return _sub_agents; }
  // (test) the share of a MoE's experts its cache holds, as `auto`
  // decided it before the load (1: every one, or dense), and the answer
  bool spec_allowed() const { return spec_allowed_(); }
  double expert_share() const noexcept { return _expert_share; }
  int max_agents() const noexcept { return _max_agents; }
  int max_agent_depth() const noexcept { return _max_agent_depth; }
  // The largest batch a decode step ran this run, and the steps run.
  int widest_step() const noexcept;
  long decode_steps() const noexcept;
  // The most contexts held at once this run, the most the plan books, and
  // what the run arena is booked at for `contexts` of them.
  int most_contexts() const noexcept;
  // Speculative rounds run, drafts offered / kept, and turns that fell
  // back to the plain decode (a test's evidence).
  struct SpecCounts {
    long rounds = 0, drafted = 0, accepted = 0, tokens = 0, fallbacks = 0;
  };
  SpecCounts spec_counts() const noexcept;
  std::string spec_drafter() const;
  // The forwards' time and tokens, each forward counted once (a batched
  // step's rows together): prompts read, tokens decoded.
  struct Throughput {
    double prefill_s = 0, decode_s = 0;
    long   prefill_tokens = 0, decode_tokens = 0;
  };
  Throughput throughput() const noexcept;
  // A DFlash drafter's caches of the conversations it keeps aside (at
  // most kDrafterKeptContexts), booked as `spec:<id>`.
  static constexpr int kDrafterKeptContexts = 8;
  static std::string spec_label(const std::string& id) { return "spec:" + id; }
  std::size_t spec_launch_bytes() const;
  std::size_t copy_lane_bytes_() const;
#ifdef VPIPE_BUILD_APPLE_SILICON
  genai::LmRunShape run_shape_(int contexts) const;
#endif
  int booked_contexts() const noexcept;
  std::size_t run_bytes(int contexts) const;
  // The attachments' arena: its plan label, and what a launch books --
  // the larger of a picture at the tower's bound and a video at the
  // stage's caps (1080p frames), decoded and as rows; revised up to the
  // most held at once.
  static std::string media_label(std::string_view id)
  {
    return "media:" + std::string(id);
  }
  std::size_t media_launch_bytes() const;
  // The attachments' bytes held now, the most held at once this run, and
  // what the arena is booked at.
  std::size_t media_held() const noexcept;
  std::size_t media_most() const noexcept;
  std::size_t media_booked() const noexcept;

  struct Engine;

private:
  // A drafter the model carries but loads only when asked (Muse
  // Glimmer's DFlash 2 beside its GGUF): its dir, else "".
  std::string own_draft_dir_(const std::string& dir) const;
  // vision_model's dir, else a tower beside the checkpoint (DeepSeek's)
  std::string vision_dir_(const std::string& dir) const;
  // a drafter loaded and speculation on at all (`auto`: not where a MoE's
  // experts are cached short of every one)
  bool spec_allowed_() const;
  double expert_cache_share_() const;
  static constexpr double kSpecExpertShare = 0.5;
  mutable std::optional<bool> _auto_spec;
  mutable double _expert_share = 1.0;
public:
  // memory_limit_mb less the stage's bookings beside the model (0: none)
  std::size_t model_limit_bytes_() const;
  // what it holds and books, by use (the `contexts` command's `memory`)
  FlexData memory_figures_() const;
  // its holdings on the manager's books past other launches' plans
  void refresh_standing_() const;
  void drop_standing_() const;
  // the checkpoints it claims, at what the plan counts for each
  std::vector<std::pair<std::string, std::size_t>>
  standing_weights_() const;
private:
  std::string             _hf_dir;
  std::string             _compute_dtype;
  int                     _page_tokens = 64;
  std::uint32_t           _max_pages = 1024;
  int                     _max_new_tokens = 1024;
  int                     _max_batch = 16;
  bool                    _ngram_resident = false;
  int                     _max_contexts = 64;
  int                     _prefill_chunk = 4096;
  std::string             _system;
  std::optional<bool>     _disable_thinking;
  std::string             _reasoning_effort;
  bool                    _share_system = true;
  bool                    _sub_agents = false;
  bool                    _batch_invariant = false;
  // speculative decoding: the model's own drafter (an MTP head, a DFlash
  // drafter it carries) or a named one; off / on / auto
  bool                    _mtp = true;
  std::string             _draft_model;
  int                     _draft_bits = 8;
  int                     _draft_block = 0;
  std::string             _speculative = "auto";
  int                     _speculative_max_turns = 0;
  int                     _max_agents = 8;
  int                     _max_agent_depth = 1;
  int                     _max_agent_rounds = 4;
  std::string             _agent_prompt;
  int                     _stream_words = 0;
  int                     _max_picture_tokens = 0;
  double                  _video_fps = 2.0;
  int                     _video_max_frames = 32;
  double                  _video_max_seconds = 120.0;
  bool                    _i8_prefill = false;
  int                     _i8_prefill_tier = 2;
  bool                    _sampler_latched = false;
  // the host's keys (text-chat's meaning)
  bool                    _stream_answer_only = false;
  bool                    _stream_speed = false;
  std::int64_t            _memory_limit_mb = 0;
  std::int64_t            _expert_cache_mb = 0;
  bool                    _wire_weights = true;
  std::string             _mtp_model;
  std::string             _vision_model;
  FlexData                _far_memory;

  std::unique_ptr<Engine> _eng;
};

}  // namespace vpipe

#endif
