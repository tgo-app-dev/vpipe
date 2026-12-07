#ifndef VPIPE_STAGES_TEXT_CHAT_STAGE_H
#define VPIPE_STAGES_TEXT_CHAT_STAGE_H

#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "generative-models/shared/mcp/file-sandbox.h"
#include "generative-models/shared/mcp/mcp-tools.h"
#include "generative-models/shared/mcp/url-fetch.h"

// The language-model subsystem (chat template, LoadedLanguageModel,
// sampler) is MLX-free and builds on the VPIPE_BUILD_APPLE_SILICON axis;
// generation runs on the metal-compute backend when MLX is off.
#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/chat-template.h"
#include "generative-models/lm-run-memory.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/sampler.h"
#endif

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace vpipe::genai {
class LoadedLanguageModel;
}

namespace vpipe {

// Stage: 2 inputs (the 2nd optional), 2 outputs. The model is loaded once in
// initialize() and a single K/V chat context is acquired there too;
// every subsequent beat on in-port 0 appends a user turn to that
// context, runs chat-templated inference using the per-model
// ChatTemplate the LM provides (Llama-3 headers, ChatML, etc.),
// and streams the assistant's tokens to the user as they are produced
// via the session UI delegate's live text stream
// (session()->open_text_stream()). The
// context carries the conversation history across beats, so the
// model "remembers" prior turns until the user types `/clear`,
// which resets the K/V cache and re-seeds the next turn's session-
// start tokens. EOS on in-port 0 ends the stage.
//
// In-port 1 is an OPTIONAL token-sampler spec from a `sampler-select` stage,
// latched on the first turn and reused thereafter. Unwired => greedy (argmax)
// decoding, which is what this stage has always done by default.
//
// A user turn may embed image/audio attachments as media-line markers
// (common/media-line.h; produced by text-input's `media` mode or typed
// by hand). Markers are processed BEFORE the tokenizer: each item is
// decoded with FFmpeg to the encoder's native input, encoded through
// the model's own vision/audio tower, and its embeddings are spliced
// at the marker position via prefill_multimodal_metal. A modality the
// loaded model does not provide (no tower / no pad token) warns and
// drops that attachment, keeping the surrounding text.
//
// A CONVERSATION beat. A host that runs a graph per turn -- an agent
// that asks the model, acts on its answer, then asks again -- sends the
// whole conversation as a FlexData OBJECT instead of a line:
//   messages   (array, required) -- {role: system | user | assistant |
//                                  tool, content, name?}, oldest first;
//                                  the last is the user's or a tool's
//                                  (the reply comes after it). A
//                                  `system` message first is the system
//                                  turn; tool messages in a row are one
//                                  tool-results turn. Media markers are
//                                  read in the LAST user message only.
//   tools      (array)           -- the HOST's tools, {name, description,
//                                  parameters (JSON Schema)}, advertised
//                                  in the system turn in the family's
//                                  own form (Qwen3.5 / 3.6 / 3.8: the
//                                  XML `<function=NAME>` calls their
//                                  template teaches, each value read
//                                  back by its parameter's type here).
//                                  A call is read from the reply's
//                                  answer, never its reasoning (a call
//                                  only drafted there is not one made).
//                                  Never run here: a
//                                  reply calling them ENDS the turn, the
//                                  calls going out on out-port 0, and the
//                                  host sends their results as the next
//                                  beat's tool messages.
//   context    (string)          -- a KEY: the context the turn ends on
//                                  is parked under it with the model
//                                  (GenerativeModelManager::park_context)
//                                  for the next graph naming it, which
//                                  then prefills only the messages after
//                                  what it holds. Without one the stage
//                                  keeps it for its own next beat.
//   context_dir (string)         -- where the keyed context is SAVED when
//                                  the model goes (its warm hold ends, or
//                                  a launch needs the room) and read back
//                                  from by the next turn: the host's
//                                  folder, the host's to remove.
//   max_new_tokens (int)         -- this turn's budget, in place of the
//                                  stage's.
// What a kept context holds is matched message by message: an assistant
// message matches the reply decoded here only when the host sends it
// back exactly as out-port 0's `text` was. Messages that do not begin
// with what it holds start a new context, and so does a beat whose
// `tools` -- or the stage's own rendering of the system and generation
// turns (its thinking mode, the reasoning instruction) -- differ from
// the ones the context was made under. ChatML / Qwen families only;
// another's chat template refuses the beat by name.
//
// Per assistant turn the stage emits a FlexData object on out-port 0
// with keys:
//   text        (string) -- the full assistant response text
//   prefill_ms  (int)    -- prefill wall time in milliseconds
//   decode_ms   (int)    -- decode wall time in milliseconds
//   decoded     (int)    -- tokens decoded in it (a drafter's accepted
//                           ones included): decode_ms's tokens a second
//   prefilled   (int)    -- tokens prefilled this turn: prefill_ms's
//   ctx_pos     (int)    -- K/V context length after this turn
// where a drafter decoded (MTP, DFlash):
//   drafter     (string) -- which
//   rounds      (int)    -- its verify forwards: decoded / rounds the
//                           tokens a forward bought
//   drafted     (int)    -- draft tokens offered to the verifier
//   accepted    (int)    -- of those, kept
// and, for a conversation beat:
//   content     (string) -- the reply less its tool-call blocks
//   tool_calls  (array)  -- {name, arguments (JSON text)}, in order
//   finish      (string) -- tool_calls | stop | length | interrupted |
//                           stopped | error
//   reused      (int)    -- tokens of the kept context reused
//   restored    (string) -- where the context came from: memory (kept
//                           with the model), disk (read back), stage (the
//                           stage's own), new
//   ctx_bytes   (int)    -- the model's K/V held now, every context's
// The oport is unconditional; downstream consumers are optional --
// the runtime drops writes when no cursor is attached. The intended
// consumer is a feedback-rx + feedback-tx pair driving the input
// stage in an interactive chat loop.
//
// Out-port 1 ("stream") emits the SAME reply progressively, as a series
// of FlexData objects with keys:
//   text            (string) -- one chunk of the reply
//   end_of_response (bool)   -- true only on the final chunk of the turn
// A chunk is flushed roughly every ~20 words at a sentence/clause
// punctuation boundary (English + Chinese; see common/text-stream-chunk.h),
// so a streaming consumer -- notably text-to-speech, whose barge-in
// respects end_of_response -- can start before the turn finishes.
// `stream_words` sets that target; 0 flushes each decoded piece as it
// comes, for a reader watching the reply being written. Like
// out-port 0 it is unconditional and downstream-optional. When
// `stream_answer_only` is set the reasoning (<think>) and tool-call blocks
// are folded OUT of this port so a speaking consumer voices only the
// answer; out-port 0 still carries the full text.
//
// Configuration (FlexData object on the 4th constructor parameter):
//   hf_dir         (string, required)         -- path to a Hugging-
//                                                Face style Llama
//                                                3.x directory.
//   compute_dtype  (string, default "bf16")   -- "bf16" | "f16" | "f32"
//   page_tokens    (int,    default 16)       -- ContextManager page
//                                                size.
//   max_pages      (int,    default 256)      -- per-LM page pool
//                                                capacity (caps the
//                                                K/V cache size).
//   max_new_tokens (int,    default 128)      -- per-turn generation
//                                                budget.
//   enable_tools   (bool,   default false)    -- MCP tool calling. When
//                                                set and the chat
//                                                template supports tools
//                                                (ChatML / Qwen), the
//                                                first prompt advertises
//                                                the built-in tools
//                                                (get_current_time) and
//                                                the stage runs any
//                                                <tool_call> the model
//                                                emits, feeding the
//                                                results back for another
//                                                decode round.
//   disable_thinking (bool, optional)         -- override the chat
//                                                template's family-
//                                                default thinking
//                                                mode. true forces the
//                                                thinking-OFF preamble
//                                                ("<think>\n\n</think>
//                                                \n\n"); false forces
//                                                thinking-ON
//                                                ("<think>\n"). Absent
//                                                = use family default
//                                                (Qwen3 text-only:
//                                                OFF; Qwen3-VL: ON;
//                                                Llama-3 / ChatML
//                                                ignore this flag).
//   stream_words     (int,    default 20)      -- out-port 1's chunk:
//                                                flushed at punctuation
//                                                past this many words
//                                                (hard cap 3x, at least
//                                                60); 0 = every decoded
//                                                piece as it comes.
//   mtp              (bool,   default true)    -- use the MTP speculative-
//                                                decode head when the
//                                                loaded model carries one
//                                                (Qwen3.5-OptiQ / GGUF
//                                                NextN; metal path only).
//                                                Token-exact, so perf-only;
//                                                false forces the standard
//                                                pdecode loop.
//   mtp_model        (string, default "")      -- a SEPARATE MTP drafter
//                                                (models-DB key or dir:
//                                                mlx-community's *-MTP-4bit,
//                                                whose model ships without
//                                                its head) to decode with.
//   draft_model      (string, default "")      -- a DFlash / DFlash 2 block
//                                                drafter (models-DB key or
//                                                dir: incoai's Qwen3.8-27B-
//                                                DFlash2 for mlx-community's
//                                                Qwen3.8-27B-4bit). Takes
//                                                over from MTP when set.
//   draft_block_size (int,    default 0)       -- tokens a DFlash round
//                                                verifies; 0 adapts it to
//                                                the measured cost of a
//                                                round on this machine.
//   draft_bits       (int,    default 8)       -- the drafter's in-memory
//                                                precision: 8 / 4 affine,
//                                                0 as stored (bf16).
//
// Available on VPIPE_BUILD_APPLE_SILICON builds (both the MLX and the
// no-MLX metal path, which is the default). On other builds the
// constructor logs an error through session() and the stage does
// nothing on each beat.
class TextChatStage final : public TypedStage<TextChatStage> {
public:
  static constexpr const char* kTypeName = "text-chat";

  TextChatStage(const SessionContextIntf* session,
                std::string               id,
                std::vector<InEdge>       iports,
                FlexData                  config);

  ~TextChatStage() override;

  Job initialize(RuntimeContext& ctx) override;

  // The LM this stage holds. Declared before any stage initializes so
  // the diffusion stages -- which cannot see it from their own config --
  // size the box against it. See Stage::declare_resources.
  std::vector<ResourceClaim> declare_resources() const override;
  // See Stage::declare_memory.
  StageMemory declare_memory() const override;
  void reset_run_state() override;
  Job process   (RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

  // Test-only accessors.
  const std::string& hf_dir() const noexcept { return _hf_dir; }
  int max_new_tokens() const noexcept { return _max_new_tokens; }
  bool tools_enabled() const noexcept { return _enable_tools; }
  bool python_tool_enabled() const noexcept { return _enable_python_tool; }
  bool file_tools_enabled() const noexcept { return _enable_file_tools; }
  bool shell_tool_enabled() const noexcept { return _enable_shell_tool; }
  bool web_tools_enabled() const noexcept { return _enable_web_tools; }
  bool allow_system_temp() const noexcept { return _allow_system_temp; }
  bool stream_answer_only() const noexcept { return _stream_answer_only; }
  int stream_words() const noexcept { return _stream_words; }
  const std::string& file_sandbox_mode() const noexcept
  { return _file_sandbox_mode; }
  const std::string& file_sandbox_root() const noexcept
  { return _file_sandbox_root; }
  // Test-only: run the file-sandbox root resolution (normally done inside
  // initialize(), after the model load, which the test skips) and return
  // the resolved root.
  const std::string& resolve_file_sandbox_for_test()
  { setup_file_sandbox_(); return _file_sandbox_root; }
#if defined(VPIPE_BUILD_APPLE_SILICON)
  // The flattened `mtp` opt-out (metal path only). Test-visible.
  bool mtp_enabled() const noexcept { return _mtp_enabled; }
#endif

private:
  // keep_loaded: the model kept warm from now (end of a reply).
  void renew_warm_();
  // The speculative verify's pooled scratch (declare_resources): its
  // arena's name for the model in `dir`, and what it grows to when a
  // drafter will run (0 when none will).
  static std::string spec_scratch_label_(const std::string& dir);
  std::size_t spec_scratch_bytes_(const std::string& dir) const;
  // Whether `mtp` asks for a draft head the model carries but loads only
  // when asked (DeepSeek-V4.1's DSpark).
  // How this stage runs its LM, for the plan's figure of what it runs in
  // (genai::lm_run_bytes).
  genai::LmRunShape run_shape_(const std::string& dir) const;
  bool own_draft_head_(const std::string& dir) const;
  // Config attributes; defaults live in kSpec.attrs and are read in the
  // constructor via attr_*. Declarations carry no non-zero default.
  std::string _hf_dir;
  // A separate MTP drafter (config "mtp_model"); "" none.
  std::string _mtp_model;
  // A vision tower the checkpoint does not carry (config "vision_model",
  // load_spec::kVisionDir); "" none named.
  std::string _vision_model;
  // Each picture's tokens at most (config "max_picture_tokens"), a
  // larger picture resized under it -- the tower's encode and the plan's
  // booking of it one figure; 0 the checkpoint's own bound.
  int         _max_picture_tokens{};
  // That tower's folder for the checkpoint `dir` (its resolved path):
  // the one named, else the one beside it (DeepseekV41Config::
  // vision_dir), else "" -- ONE answer for the plan (declare_resources)
  // and the load.
  std::string vision_dir_(const std::string& dir) const;
  // A DFlash block drafter (config "draft_model"); "" none. Its round
  // length (0 = adaptive) and in-memory precision.
  std::string _draft_model;
  int         _draft_block{};
  int         _draft_bits{};
  // Seconds the model stays loaded after the graph (config
  // "keep_loaded"); 0 none.
  double      _keep_loaded{};
  // Its buffers wired as they are allocated (config "wire_weights").
  bool        _wire_weights{};
  // The most the model may hold, MB (load_spec::kMemoryLimitMb); 0 none.
  std::int64_t _memory_limit_mb{};
  // Its routed experts' cache, MB (load_spec::kExpertCacheMb); 0 the
  // model's own sizing.
  std::int64_t _expert_cache_mb{};
  // Its n-gram table held in memory where it fits (load_spec::
  // kNgramResident; config "ngram_resident").
  bool        _ngram_resident{};
  FlexData _far_memory;   // far_memory: the expert cache's far tier
  std::string _compute_dtype;
  int         _page_tokens{};
  std::uint32_t _max_pages{};
  int         _max_new_tokens{};
  // Enable MCP tool calling (config "enable_tools", default false). When
  // set and the model's chat template renders the tool scaffold, the
  // first prompt advertises the built-in tools (get_current_time) and
  // the stage runs any <tool_call> the model emits, feeding results back.
  bool        _enable_tools{};
  // Enable the sandboxed Python tool (config "enable_python_tool",
  // default false). Independent opt-in from _enable_tools (executing
  // model-written code is a bigger risk); either flag activates the tool
  // loop. Adds a `run_python` tool backed by a seatbelt sandbox.
  bool        _enable_python_tool{};
  // Enable the confined file-I/O tools (config "enable_file_tools",
  // default false). Adds read_file / write_file / list_files backed by a
  // FileSandbox rooted at _file_sandbox_root; paths cannot escape it.
  bool        _enable_file_tools{};
  // Workspace root for the file tools. An explicit "file_sandbox_dir"
  // wins; otherwise "file_sandbox" picks the mode: "per-chat" (default) is
  // an ephemeral per-stage temp dir created in initialize() and removed in
  // the destructor (_file_sandbox_ephemeral tracks that); "persistent" is
  // the session sandbox root ($CWD/sandbox), kept across chats.
  std::string _file_sandbox_dir;
  std::string _file_sandbox_mode;      // "per-chat" | "persistent"
  std::string _file_sandbox_root;      // resolved root actually used
  bool        _file_sandbox_ephemeral{};
  std::shared_ptr<FileSandbox> _file_sandbox;
  // Enable the sandboxed shell tool (config "enable_shell_tool", default
  // false). Adds a `run_shell` tool backed by a seatbelt sandbox, sharing
  // the file-tool workspace (_file_sandbox) as its writable root. Executes
  // model-written commands -- a deliberate opt-in like the python tool.
  bool        _enable_shell_tool{};
  // Enable the web tools (config "enable_web_tools", default false). Adds
  // fetch_url / scrape_page. SSRF-guarded: requests to private/localhost
  // targets are refused unless _web_allow_private (config
  // "web_allow_private", default false) is set.
  bool        _enable_web_tools{};
  bool        _web_allow_private{};
  // Allow the sandboxed run_shell / run_python tools to use the per-user
  // system temp (config "allow_system_temp", default false). Off = all temp
  // stays under the workspace/CWD; on = tools that hardcode the system temp
  // (e.g. the macOS `mktemp` CLI) work, at the cost of temp outside the CWD.
  bool        _allow_system_temp{};
  // Fold reasoning (<think>) and tool-call blocks OUT of the streaming
  // out-port (index 1) so a speaking consumer voices only the answer
  // (config "stream_answer_only", default false). Out-port 0 always
  // carries the full text.
  bool        _stream_answer_only{};
  // Out-port 1's chunk target in words (config "stream_words", default
  // 20); 0 flushes every decoded piece -- a reader, not a speaker.
  int         _stream_words{20};
  // Out-port 1's beats carry the reply's live speed (config
  // "stream_speed", default false): the last prefill piece's tokens a
  // second, and the decode's over its last 128 tokens -- with beats of no
  // text while a prompt is read.
  bool        _stream_speed{};
  // The locally-dispatchable tool registry, seeded in initialize() when
  // tools are enabled and supported. Empty otherwise.
  McpToolRegistry _tools;
  // Unset => use family default; set => override.
  std::optional<bool> _disable_thinking;
  // "" | "xhigh" | "medium" | "low" -- Qwen3.8's chat-template control.
  // "" and "medium" both render nothing; see make_chat_template.
  std::string _reasoning_effort;
  // Loaded lazily in initialize(); cleared on shutdown.
  std::shared_ptr<genai::LoadedLanguageModel> _lm;
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Token-sampler knobs, latched once off the OPTIONAL sampler iport (a
  // `sampler-select` source). Defaults are argmax, so an unwired port keeps
  // the historical greedy decoding.
  genai::SamplerParams _sampler_params;
  bool                 _sampler_latched = false;
  // Borrowed media-encoder towers (owned by the LM; cached in
  // initialize()). Null when the checkpoint has no such tower. Used by
  // the media-line turn path: a user line carrying attachment markers
  // decodes each item (FFmpeg) and encodes it through the model's own
  // tower, then splices the embeddings at the marker positions via
  // prefill_multimodal_metal.
  genai::MetalQwenVisionEncoder*   _mvis     = nullptr;
  genai::MetalGemma4VisionEncoder* _mgvis    = nullptr;
  genai::MetalPixtralVisionEncoder* _mpix    = nullptr;
  genai::MetalDeepseekV41Vision*    _mds     = nullptr;
  genai::MetalLfm3VisionEncoder*    _mlfm    = nullptr;
  genai::LmVisionTower*             _mtower  = nullptr;
  genai::Gemma4UnifiedEmbedder*    _mguni    = nullptr;
  genai::MetalAudioEncoder*        _m_audio  = nullptr;
  genai::MetalGemma4AudioEncoder*  _mg_audio = nullptr;
  // MTP speculative-decode opt-out (config "mtp", default true; read in the
  // ctor). Gates the metal MTP fast path; token-exact, so it only changes
  // decode speed. The MLX path has no MTP head, hence no-MLX only.
  bool _mtp_enabled{};
  bool _i8_prefill{};   // LOSSY dynamic-int8 prefill GEMMs (opt-in)
  int  _i8_prefill_tier{2};  // i8_prefill_tier::Tier (token)
  // MTP prefix-seed preference (config "mtp_prefix_seed", default true; read in
  // the ctor, applied to the LM at launch). Decode- vs prefill-throughput.
  bool _mtp_prefix_seed{};
  // Stage-local chat template built in initialize() with the
  // disable_thinking override applied (when set). Falls back to the
  // LM's family-default template when _disable_thinking is unset.
  // Declared AFTER _lm so it destructs first (it borrows the LM's
  // tokenizer).
  std::unique_ptr<genai::ChatTemplate> _chat_tpl;
  // Persistent K/V context across beats; reset on `/clear`. Declared
  // AFTER _lm so it destructs first — its release path dispatches
  // through the LM's MlxRuntime, which must still be alive.
  genai::LoadedLanguageModel::Context _chat_ctx;
#endif
  // True once the BOS token has been prefilled into _chat_ctx. The
  // first turn pushes `<|begin_of_text|>` ahead of the user header;
  // subsequent turns skip it because the cache already starts with
  // BOS. `/clear` flips this back to false.
  bool _seeded = false;
  // What _chat_ctx holds as a CONVERSATION (an unkeyed conversation
  // beat's): its setup's digest, then its messages', one by one. The
  // next such beat reuses it when its own begin with these. False once
  // a plain line has been added.
  std::vector<std::uint64_t> _conv_digests;
  bool                       _conv_valid = false;

  // ---- user interrupt (Ctrl-C / the web UI's Interrupt button) -----
  //
  // initialize() registers a handler with the session's UI delegate;
  // the token unregisters it when the stage dies. The handler runs on
  // the front end's thread, so all it does is raise _interrupt, which
  // the decode loops poll. _generating says whether a turn is actually
  // in flight -- the handler reports that back so a front end can tell
  // a consumed interrupt from one with nothing to act on (the CLI
  // escalates the latter to a process stop).
  //
  // An interrupted turn ends exactly as a model-emitted stop token
  // would: the K/V context keeps everything decoded so far (the
  // conversation stays usable), the assistant turn is closed, and the
  // partial reply goes out on both out-ports as usual.
  std::atomic<bool> _generating{false};
  std::atomic<bool> _interrupt{false};
  // Declared last so it unregisters BEFORE the state its handler
  // touches is destroyed.
  UiInterruptToken  _interrupt_tok;

  // Resolve/create the file-tool workspace root and register the file
  // tools into _tools. Called from initialize() when enable_file_tools is
  // set and the template supports tools. Sets _file_sandbox(_root) and
  // marks _file_sandbox_ephemeral when it created a temp dir.
  void setup_file_sandbox_();
};

}

#endif
