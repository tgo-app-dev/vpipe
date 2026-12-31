#include "stages/multi-chat-stage.h"

#include "common/beat-payload-intf.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/media-decode.h"
#include "common/media-line.h"
#include "common/text-stream-chunk.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/stage-command.h"
#include "stages/chat-context-tree.h"
#include "stages/lm-media-encode.h"
#include "stages/model-memory.h"
#include "stages/model-memory-host.h"
#include "stages/model-registry.h"
#include "stages/sampler-spec.h"
#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/chat-template.h"
#include "generative-models/deepseek-v41/deepseek-v41-config.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/i8-prefill-tier.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/lm-run-memory.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/model-loader.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/speculative-decode.h"
#include "generative-models/spec-batch-ext.h"
#include "generative-models/qwen3/copy-index.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/gemma4/gemma4-unified-embedder.h"
#include "generative-models/qwen3/metal-qwen-vision.h"
#include "generative-models/token-muxer.h"
#include "generative-models/sampler.h"
#include "generative-models/shared/mcp/mcp-tools.h"
#include "generative-models/tokenizer.h"
#include "generative-models/tokenizer-stream.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using namespace std;

namespace vpipe {

namespace {

constexpr SpecExtra kComputeDtypeChoices[] = {
  {spec_key::kChoices, "bf16,f16,f32"},
};
constexpr SpecExtra kEffortChoices[] = {
  {spec_key::kChoices, ",xhigh,high,medium,low,off"},
};
constexpr SpecExtra kI8TierChoices[] = {
  {spec_key::kChoices, "accurate,fast,token,token_plain"},
};
constexpr SpecExtra kSpeculativeChoices[] = {
  {spec_key::kChoices, "auto,on,off"},
};

constexpr string_view kDefaultAgentPrompt =
    "You are sub-agent {index} of {count}, working in parallel with the "
    "others on one part of the request above. Your task:\n{task}\n\n"
    "Work on it alone and answer it directly and completely: your answer "
    "is handed back to the agent that delegated it.";

constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "model: a models-DB key (registered by model-fetch) or an "
          "HF-style model dir",
   .suggest_db = kModelRegistryDb,
   .need_inputs = "text", .need_outputs = "text"},
  {.key = "compute_dtype", .type = ConfigType::String,
   .doc = "bf16 | f16 | f32", .def_str = "bf16",
   .extra = kComputeDtypeChoices},
  {.key = "page_tokens", .type = ConfigType::Int,
   .doc = "K/V page size: a branch shares whole pages and starts its own "
          "on a fresh one, so smaller pages waste less per branch",
   .def_int = 64},
  {.key = "max_pages", .type = ConfigType::Int,
   .doc = "the page pool every client's context draws from (>= 1)",
   .def_int = 1024},
  {.key = "max_new_tokens", .type = ConfigType::Int,
   .doc = "a turn's budget, where a request names none (>= 1)",
   .def_int = 1024},
  {.key = "max_batch", .type = ConfigType::Int,
   .doc = "turns decoded in one batched step at most; more wait (>= 1)",
   .def_int = 16},
  {.key = "max_contexts", .type = ConfigType::Int,
   .doc = "contexts held at most, idle or running, agents included "
          "(each its own state, booked in the plan); idle ones go oldest "
          "first, and past it a request waits and an agent starts later "
          "(>= 1)",
   .def_int = 64},
  {.key = "prefill_chunk", .type = ConfigType::Int,
   .doc = "prompt tokens read between two decode steps: a long prompt is "
          "read in pieces so the turns decoding are not held (>= 16). "
          "Smaller pieces cost prefill speed: on an M5 Ultra 1024 read "
          "Qwen4 at 6.2K tok/s and Muse Glimmer at 1.1K, 4096 at 9.3K / "
          "2.1K (decoders then wait ~0.4 / ~2 s a piece)",
   .def_int = 4096},
  {.key = "system", .type = ConfigType::Text,
   .doc = "the system turn of a conversation started from `text`"},
  {.key = "disable_thinking", .type = ConfigType::Bool,
   .doc = "true: thinking off; false: on; unset: the family's default"},
  {.key = "reasoning_effort", .type = ConfigType::String,
   .doc = "xhigh | high | medium | low | off, where the checkpoint's "
          "template takes one", .extra = kEffortChoices},
  {.key = "share_system", .type = ConfigType::Bool,
   .doc = "keep the system turn as an anchor every conversation under it "
          "branches from, on models that cannot cut a context short of "
          "its end (recurrent layers)", .def_bool = true},
  {.key = "sub_agents", .type = ConfigType::Bool,
   .doc = "offer the model run_agents(tasks): each task decodes in a "
          "branch of the caller's context, batched; the answers are the "
          "call's result", .def_bool = false},
  {.key = "max_agents", .type = ConfigType::Int,
   .doc = "tasks one run_agents call (or a request's `agents`) may fan "
          "out to (1-64)", .def_int = 8},
  {.key = "max_agent_depth", .type = ConfigType::Int,
   .doc = "how deep agents may delegate (1: only the request's own turn "
          "calls run_agents)", .def_int = 1},
  {.key = "max_agent_rounds", .type = ConfigType::Int,
   .doc = "run_agents calls one turn may make", .def_int = 4},
  {.key = "agent_prompt", .type = ConfigType::Text,
   .doc = "a sub-agent's user turn: {task}, {index} (from 1) and {count} "
          "filled in; empty: the stage's"},
  {.key = "batch_invariant", .type = ConfigType::Bool,
   .doc = "decode every step with the batched kernel, a lone turn too, so "
          "a client's reply does not depend on who else is decoding (the "
          "single-row kernel sums in another order: a near tie may go "
          "the other way)", .def_bool = false},
  {.key = "speculative", .type = ConfigType::String,
   .doc = "speculative decoding with the model's drafter (an MTP head, "
          "a DFlash 2 drafter it carries, or draft_model): each turn "
          "decodes a round at a time, its tokens the plain decode's; "
          "where the model verifies several turns' drafts in one forward "
          "their rounds go together. auto: where they do, or the model "
          "has no batched step, else for a lone turn (or while at most "
          "speculative_max_turns turns decode); on: always; off: never",
   .def_str = "auto", .extra = kSpeculativeChoices},
  {.key = "speculative_max_turns", .type = ConfigType::Int,
   .doc = "auto: speculate while at most this many turns decode at once "
          "(0: the rule above)", .def_int = 0},
  {.key = "mtp", .type = ConfigType::Bool,
   .doc = "load the drafter the model carries (an MTP head, a DFlash 2 "
          "drafter beside its GGUF)", .def_bool = true},
  {.key = "draft_model", .type = ConfigType::String,
   .doc = "a DFlash / DFlash 2 drafter for the model (a directory or "
          "registry name); empty: the model's own", .is_path = true},
  {.key = "draft_bits", .type = ConfigType::Int,
   .doc = "draft_model's weights held at 8 or 4 bits (0: as stored)",
   .def_int = 8},
  {.key = "draft_block", .type = ConfigType::Int,
   .doc = "tokens a speculative round verifies (0: the drafter's "
          "measured choice)", .def_int = 0},
  {.key = "stream_words", .type = ConfigType::Int,
   .doc = "out-port 1's chunk: flushed at punctuation past this many "
          "words; 0 = every decoded piece", .def_int = 0},
  {.key = "stream_answer_only", .type = ConfigType::Bool,
   .doc = "out-port 1 carries the answer alone: reasoning and tool-call "
          "blocks folded out (the record keeps them). A request's own "
          "`stream_answer_only` wins", .def_bool = false},
  {.key = "stream_speed", .type = ConfigType::Bool,
   .doc = "each out-port 1 beat carries `speed`: {phase, prefill_tps "
          "(the last prompt piece read), prefill_done, prefill_total, "
          "decode_tps (the request's own, over its last 128 tokens), "
          "decoded, batch_decode_tps (every turn decoding together), "
          "batch}; a beat of no text goes out where none has for 250 ms. "
          "A request's own `stream_speed` wins", .def_bool = false},
  {.key = "memory_limit_mb", .type = ConfigType::Int,
   .doc = "the most the stage may hold in all, MB -- the model's weights "
          "as held, an expert cache, the run arena (every context, the "
          "page pool), the attachments' arena and a drafter: a Mixture "
          "of Experts whose routed experts live in a cache sizes it "
          "within what the rest leaves. A dense model loads whole "
          "regardless. 0: the box's memory", .def_int = 0},
  {.key = "expert_cache_mb", .type = ConfigType::Int,
   .doc = "the routed experts' cache of a Mixture of Experts, MB: at most "
          "this, within memory_limit_mb (text-chat's meaning). 0: the "
          "model's own sizing", .def_int = 0},
  {.key = "far_memory", .type = ConfigType::Object, .required = false,
   .doc = "another machine's memory lent to a Mixture of Experts' expert "
          "cache: {\"transport\", \"params\"} (text-chat's meaning)"},
  {.key = "wire_weights", .type = ConfigType::Bool,
   .doc = "wire (mlock) the model's buffers as they are allocated "
          "(text-chat's meaning); charged to the wired pool",
   .def_bool = true},
  {.key = "mtp_model", .type = ConfigType::String,
   .doc = "a separate MTP drafter (a models-DB key or a directory): the "
          "draft head a model's conversion dropped. Empty: the model's "
          "own", .def_str = "", .suggest_db = kModelRegistryDb},
  {.key = "vision_model", .type = ConfigType::String, .required = false,
   .doc = "a vision tower a checkpoint does not carry (a models-DB key or "
          "a directory): a DeepSeek-V4.1 GGUF's. Empty: the model's own",
   .def_str = "", .suggest_db = kModelRegistryDb},
  {.key = "max_picture_tokens", .type = ConfigType::Int,
   .doc = "the vision tokens a picture may take at most (0 = the "
          "checkpoint's own bound, else >= 256)", .def_int = 0},
  {.key = "video_fps", .type = ConfigType::Real,
   .doc = "frames a second read from a video (> 0)", .def_real = 2.0},
  {.key = "video_max_frames", .type = ConfigType::Int,
   .doc = "frames a video may give at most (1-512)", .def_int = 32},
  {.key = "video_max_seconds", .type = ConfigType::Real,
   .doc = "how far into a video frames are read (> 0)",
   .def_real = 120.0},
  {.key = "ngram_resident", .type = ConfigType::Bool,
   .doc = "a model with an n-gram embedding table read by row from disk "
          "(Qwen4's, Qwen3.8-Flash-Next's -- a GGUF's table file too) "
          "holds it in memory instead, where the box has room beside "
          "the model: prompts no longer wait on the drive",
   .def_bool = false},
  {.key = "i8_prefill", .type = ConfigType::Bool,
   .doc = "int8 prefill GEMMs on matrix cores (LOSSY)", .def_bool = false},
  {.key = "i8_prefill_tier", .type = ConfigType::String,
   .doc = "accurate | fast | token | token_plain", .def_str = "token",
   .extra = kI8TierChoices},
};

const PortSpec kIports[] = {
  {.name = "requests",
   .doc = "OPTIONAL: one request a beat (FlexData object, or a string: a "
          "user turn of no conversation); unwired, requests come as "
          "`chat` commands",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
  {.name = "sampler",
   .doc = "OPTIONAL token-sampler spec (sampler-select), latched once; "
          "unwired = greedy. A request's own `sampler` wins",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};

const PortSpec kOports[] = {
  {.name = "replies",
   .doc = "FlexData record a request {client, request, context, text, "
          "content, tool_calls, finish, prompt_tokens, reused, decoded, "
          "prefill_ms, decode_ms, ctx_pos, agents, rounds}",
   .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
  {.name = "stream",
   .doc = "FlexData {client, request, context, agent, text, "
          "end_of_response} as the replies decode",
   .type = &typeid(FlexDataPayload), .tags = "text", .clock_group = 0},
};

const ConfigKey kChatArgs[] = {
  {.key = "client", .type = ConfigType::String, .doc = "who asks"},
  {.key = "request", .type = ConfigType::String, .doc = "the caller's id"},
  {.key = "context", .type = ConfigType::String,
   .doc = "the conversation's key"},
  {.key = "fork", .type = ConfigType::String,
   .doc = "branch from this context instead"},
  {.key = "messages", .type = ConfigType::Array,
   .doc = "the whole conversation"},
  {.key = "text", .type = ConfigType::Text,
   .doc = "a user turn after the context's end"},
  {.key = "system", .type = ConfigType::Text, .doc = "a new conversation's "
                                                     "system turn"},
  {.key = "tools", .type = ConfigType::Array, .doc = "the host's tools"},
  {.key = "agents", .type = ConfigType::Array,
   .doc = "sub-agent tasks, each in a branch of the prompt"},
  {.key = "max_new_tokens", .type = ConfigType::Int, .doc = "the budget"},
  {.key = "sampler", .type = ConfigType::Object,
   .doc = "a sampler-select spec"},
  // (Any: absent reads as the stage's -- a Bool would arrive filled)
  {.key = "disable_thinking", .type = ConfigType::Any,
   .doc = "bool: this request's thinking mode over the stage's"},
  {.key = "reasoning_effort", .type = ConfigType::String,
   .doc = "xhigh | high | medium | low | off over the stage's (empty: the "
          "stage's)"},
  {.key = "stream_speed", .type = ConfigType::Any,
   .doc = "bool: out-port 1's beats carry `speed` for this request"},
  {.key = "stream_answer_only", .type = ConfigType::Any,
   .doc = "bool: out-port 1 carries this request's answer alone"},
};
const ConfigKey kChatResults[] = {
  {.key = "text", .type = ConfigType::Text, .doc = "the reply"},
  {.key = "finish", .type = ConfigType::String, .doc = "why it ended"},
  {.key = "tool_calls", .type = ConfigType::Array, .doc = "the host's calls"},
  {.key = "agents", .type = ConfigType::Array, .doc = "sub-agents' answers"},
};
const ConfigKey kCancelArgs[] = {
  {.key = "request", .type = ConfigType::String, .doc = "one request"},
  {.key = "client", .type = ConfigType::String, .doc = "all of a client's"},
};
const ConfigKey kReleaseArgs[] = {
  {.key = "context", .type = ConfigType::String, .required = true,
   .doc = "the context to let go"},
};
const ConfigKey kSaveArgs[] = {
  {.key = "context", .type = ConfigType::String, .required = true,
   .doc = "the context to write out"},
  {.key = "path", .type = ConfigType::String, .required = true,
   .doc = "the file (written whole, then moved into place)"},
  {.key = "release", .type = ConfigType::Bool,
   .doc = "let the context go once written", .def_bool = false},
};
const ConfigKey kSaveResults[] = {
  {.key = "tokens", .type = ConfigType::Int, .doc = "its length"},
  {.key = "bytes", .type = ConfigType::Int, .doc = "the file's size"},
};
const ConfigKey kRestoreArgs[] = {
  {.key = "context", .type = ConfigType::String, .required = true,
   .doc = "the key it comes back under"},
  {.key = "path", .type = ConfigType::String, .required = true,
   .doc = "a file `save` wrote for this model"},
};
const ConfigKey kRestoreResults[] = {
  {.key = "tokens", .type = ConfigType::Int, .doc = "its length"},
};
const ConfigKey kCountResult[] = {
  {.key = "count", .type = ConfigType::Int, .doc = "how many"},
};
const ConfigKey kContextsResult[] = {
  {.key = "contexts", .type = ConfigType::Array, .doc = "the tree's nodes"},
  {.key = "pool", .type = ConfigType::Object, .doc = "the page pool"},
};

const CommandSpec kCommands[] = {
  {.name = "chat",
   .doc = "a request (see the stage); answered with its record when it "
          "ends", .args = kChatArgs, .results = kChatResults},
  {.name = "cancel",
   .doc = "end a request, or every request of a client, now",
   .args = kCancelArgs, .results = kCountResult},
  {.name = "contexts",
   .doc = "the context tree and the page pool", .results = kContextsResult},
  {.name = "release",
   .doc = "let a context go (refused while a turn writes it)",
   .args = kReleaseArgs, .results = kCountResult},
  {.name = "save",
   .doc = "write a context out -- its K/V and state, its tokens and "
          "thinking mode -- so it can be let go and read back later "
          "(refused while a turn writes it)",
   .args = kSaveArgs, .results = kSaveResults},
  {.name = "restore",
   .doc = "read a context `save` wrote back under a key (refused where "
          "the key is held)",
   .args = kRestoreArgs, .results = kRestoreResults},
};

const StageSpec kSpec = {
  .type_name    = "multi-chat",
  .doc          = "One language model serving many clients: their turns "
                  "decode together in batched steps, their conversations "
                  "kept as a tree of contexts sharing their pages, and "
                  "the model may fan a turn out to sub-agents decoding in "
                  "parallel branches of it.",
  .display_name = "Multi-client Chat",
  .category     = StageCategory::Text,
  .iports       = kIports,
  .oports       = kOports,
  .attrs        = kAttrs,
  .commands     = kCommands,
};

void
put(FlexData& o, string_view key, FlexData v)
{
  o.as_object().insert_or_assign(key, std::move(v));
}

string
str_of(const FlexData& o, string_view key)
{
  if (!o.is_object()) { return {}; }
  const auto ob = o.as_object();
  if (!ob.contains(key)) { return {}; }
  const FlexData v = ob.at(key);
  if (v.is_string()) { return string(v.as_string()); }
  if (v.is_int()) { return std::to_string(v.as_int()); }
  return {};
}

// `run_agents`, as the Hermes / Qwen function shape.
constexpr string_view kAgentsTool = "run_agents";
string
agents_tool_json()
{
  return "{\"type\":\"function\",\"function\":{\"name\":\"run_agents\","
         "\"description\":\"Run sub-agents in parallel, one per task. Each "
         "sees this whole conversation and works on its task alone; their "
         "answers come back together as this call's result. Use it to "
         "split a request into independent parts.\",\"parameters\":{"
         "\"type\":\"object\",\"properties\":{\"tasks\":{\"type\":\"array\","
         "\"items\":{\"type\":\"string\"},\"description\":\"one "
         "self-contained task per sub-agent\"}},\"required\":[\"tasks\"]}}}";
}

string
fill_agent_prompt(string_view tpl, const string& task, int index, int count)
{
  string out;
  for (size_t i = 0; i < tpl.size();) {
    auto take = [&](string_view tag, const string& v) {
      if (tpl.compare(i, tag.size(), tag) == 0) {
        out += v;
        i += tag.size();
        return true;
      }
      return false;
    };
    if (take("{task}", task) || take("{index}", std::to_string(index))
        || take("{count}", std::to_string(count))) {
      continue;
    }
    out += tpl[i++];
  }
  return out;
}

}  // namespace

// ---------------------------------------------------------------------
// The engine: requests, sequences and the tree
// ---------------------------------------------------------------------

struct MultiChatStage::Engine {
#ifdef VPIPE_BUILD_APPLE_SILICON
  using Ctx = genai::LoadedLanguageModel::Context;

  // A piece of a message: text, or a picture / sound / video by path or
  // by its bytes. `media` indexes the request's media (-1: none, or
  // dropped).
  struct Part {
    enum class K : uint8_t { Text, Image, Audio, Video };
    K                k = K::Text;
    string           text;          // Text
    int              media = -1;
  };

  struct Message {
    string       role, content;     // content: the text parts joined
    vector<Part> parts;
    bool         media = false;
  };

  // One attachment of a request. Its rows (`blocks`: one per picture or
  // clip of sound, one per frame block of a video) are made only where
  // they will be read; a known attachment's counts come from `known`.
  struct Media {
    Part::K                       k = Part::K::Image;
    string                        path;
    vector<uint8_t>               bytes;
    double                        fps = 0;
    int                           max_frames = 0;
    uint64_t                      hash = 0;
    vector<lm_media::MediaItem>   blocks;
    vector<float>                 times;      // video: each block's time
    bool                          encoded = false;
    bool                          dropped = false;
    size_t                        held = 0;   // its rows' bytes, booked
  };

  // A prompt position: text, or row `off` of block `block` of media
  // `media`.
  struct Slot {
    int media = -1;
    int block = 0;
    int off = 0;
  };

  // A rendered prompt: the ids the model reads, the KEYS the tree
  // matches (an attachment's rows are keyed by its content, since its
  // placeholder ids are the same for every picture), and each position's
  // slot.
  struct Prompt {
    vector<int32_t> ids, keys;
    vector<Slot>    slots;
    // the ids rendered since the last sync, as text
    void
    sync()
    {
      while (keys.size() < ids.size()) {
        keys.push_back(ids[keys.size()]);
        slots.push_back(Slot{});
      }
    }
  };

  struct Known {
    vector<array<int, 3>> blocks;   // n_tokens, mh, mw
    vector<float>         times;
  };

  struct Request {
    uint64_t                         n = 0;
    string                           client, rid, key, fork;
    bool                             has_messages = false;
    vector<Message>                  messages;
    Message                          turn;     // `text`, as a user turn
    vector<Media>                    media;
    vector<string>                   warnings;
    bool                             prepared = false;
    string                           text, system, tools_json;
    vector<string>                   agents;
    int                              max_new = 0;
    optional<genai::SamplerParams>   sampler;
    shared_ptr<StageCommand>         cmd;
    bool                             cancelled = false;
    bool                             admitted = false;
    bool                             done = false;
    // the request's own over the stage's
    optional<bool>                   disable_thinking;
    optional<string>                 reasoning_effort;
    optional<bool>                   stream_speed, answer_only;
    string                           mode;     // the thinking mode's key
    const genai::ChatTemplate*       t = nullptr;   // its template
  };

  // The template in use while it lives (a request's, else the stage's).
  struct UseTpl {
    Engine&                    e;
    const genai::ChatTemplate* was;
    UseTpl(Engine& en, const genai::ChatTemplate* t) : e(en), was(en.tpl)
    {
      if (t != nullptr) { e.tpl = t; }
    }
    ~UseTpl() { e.tpl = was; }
  };

  // A request's thinking mode: its key, and its template (the stage's
  // where it asks nothing else). False: the template cannot be made.
  bool
  mode_for(Request* r, string* why)
  {
    const optional<bool> dt = r->disable_thinking.has_value()
                                  ? r->disable_thinking
                                  : st->_disable_thinking;
    const string effort = r->reasoning_effort.value_or(st->_reasoning_effort);
    auto key_of = [](const optional<bool>& d, const string& e) {
      return string(!d.has_value() ? "-" : *d ? "off" : "on") + "|" + e;
    };
    r->mode = key_of(dt, effort);
    if (r->mode == key_of(st->_disable_thinking, st->_reasoning_effort)) {
      r->t = base_tpl.get();
      return true;
    }
    auto it = tpls.find(r->mode);
    if (it == tpls.end()) {
      auto t = genai::make_chat_template(lm->config(), lm->tokenizer(), dt,
                                         effort);
      vector<int32_t> probe;
      if (!t || !t->render_generation_prompt(&probe)) {
        *why = "the chat template cannot render this thinking mode";
        return false;
      }
      it = tpls.emplace(r->mode, std::move(t)).first;
    }
    r->t = it->second.get();
    return true;
  }

  enum class St { Prefill, Decode, Wait, Done };

  struct Seq {
    int                         id = 0;
    shared_ptr<Request>         req;
    int                         node = -1;
    int                         depth = 0;
    int                         agent = -1;      // index in its fan-out
    int                         parent = -1;     // the seq that fanned out
    string                      task;
    bool                        fanout_only = false;   // host `agents`
    St                          st = St::Prefill;
    vector<int32_t>             pending;
    vector<int32_t>             pkeys;     // the tree's keys of `pending`
    vector<Slot>                pslots;    // empty: text alone
    size_t                      off = 0;
    int32_t                     next = -1;
    unique_ptr<genai::Sampler>  sampler;
    genai::ReasoningStream      rs;
    string                      text;      // this round's reply
    string                      full;      // every round's
    string                      stream_buf;
    int                         produced = 0;
    int                         budget = 0;
    int                         rounds = 0;
    string                      finish, error;
    string                      tools_json;
    vector<int>                 children;
    int                         waiting = 0;
    vector<string>              tasks;     // this round's agents' tasks
    size_t                      spawned = 0;   // of them, started
    FlexData                    agents_out = FlexData::make_array();
    vector<McpToolCall>         host_calls;
    int                         prefilled = 0, decoded = 0;
    size_t                      reused = 0;
    double                      prefill_s = 0, decode_s = 0;
    bool                        no_spec = false;   // the drafter cannot
    long                        spec_rounds = 0, drafted = 0, accepted = 0;
    // stream_answer_only: reasoning and tool calls folded out of out-port
    // 1 (made at the first piece, the request's template's markers)
    unique_ptr<text_stream::MetaFilter> filt;
    // stream_speed: the last prompt piece's rate, the decode's over its
    // last 128 tokens, when the last beat went out
    const char*                 phase = "prefill";
    double                      prefill_tps = -1.0;
    int                         prefill_piece = 0;
    int                         prefill_total = 0;
    double                      decode_tps = -1.0;
    int                         round_decoded = 0;
    chrono::steady_clock::time_point dec_t0{}, last_beat{};
    deque<pair<int, chrono::steady_clock::time_point>> dec_at;
  };

  MultiChatStage*                         st = nullptr;
  shared_ptr<genai::LoadedLanguageModel>  lm;
  // The stage's template, and the one in use: a request asking another
  // thinking mode (disable_thinking / reasoning_effort) renders -- and
  // its turns end -- through its own, made once a mode (UseTpl).
  unique_ptr<genai::ChatTemplate>         base_tpl;
  const genai::ChatTemplate*              tpl = nullptr;
  map<string, unique_ptr<genai::ChatTemplate>> tpls;
  map<int, string>                        node_mode;   // node -> its mode
  genai::SamplerParams                    sampler;
  chat::ContextTree                       tree;
  map<int, Ctx>                           ctxs;        // node id -> context
  map<int, string>                        node_tools;  // node id -> tools
  deque<shared_ptr<Request>>              queue;
  map<int, Seq>                           seqs;
  int                                     next_seq = 1;
  uint64_t                                next_req = 1;
  bool                                    cut = false;
  bool                                    batched = false;
  bool                                    spec = false;   // a drafter
  int                                     spec_rows = 0;  // batched verify
  MultiChatStage::SpecCounts              sc;
  MultiChatStage::Throughput              tp;
  bool                                    paged = false;
  map<uint64_t, Known>                    known;
  genai::MetalQwenVisionEncoder*          mvis = nullptr;
  genai::MetalGemma4VisionEncoder*        mgvis = nullptr;
  genai::MetalPixtralVisionEncoder*       mpix = nullptr;
  genai::MetalDeepseekV41Vision*          mds = nullptr;
  genai::MetalLfm3VisionEncoder*          mlfm = nullptr;
  genai::LmVisionTower*                   mtower = nullptr;
  genai::Gemma4UnifiedEmbedder*           mguni = nullptr;
  genai::MetalAudioEncoder*               maudio = nullptr;
  genai::MetalGemma4AudioEncoder*         mgaudio = nullptr;
  vector<int32_t>                         gen_prompt;
  bool                                    media_strips = false;
  bool                                    image_ok = false;
  bool                                    audio_ok = false;
  bool                                    video_ok = false;
  int                                     widest = 0;
  int                                     most_ctxs = 0;
  // The attachments' bytes held -- rows encoded and not yet read, the
  // decoded media an encode holds -- and what `media:<id>` is booked at.
  size_t                                  media_live = 0;
  size_t                                  media_booked = 0;
  size_t                                  media_most = 0;
  long                                    steps = 0;
  vector<pair<unsigned, FlexData>>        out;

  const SessionContextIntf* session() const { return st->session(); }
  string sid() const { return string(st->id()); }

  // ---- requests --------------------------------------------------------

  // An attachment's source: a path, `file://` path or `data:` URL, or
  // base64 bytes.
  bool
  source_of(const FlexData& v, Media* m, string* why) const
  {
    string url;
    if (v.is_string()) {
      url = string(v.as_string());
    } else if (v.is_object()) {
      const auto o = v.as_object();
      for (const char* k : {"path", "file", "url"}) {
        if (o.contains(k) && o.at(k).is_string()) {
          url = string(o.at(k).as_string());
          break;
        }
      }
      for (const char* k : {"image_url", "video_url", "audio_url",
                            "input_audio", "input_image", "source"}) {
        if (url.empty() && o.contains(k)) {
          return source_of(o.at(k), m, why);
        }
      }
      for (const char* k : {"data", "base64"}) {
        if (url.empty() && o.contains(k) && o.at(k).is_string()) {
          auto b = media_line::base64_decode(o.at(k).as_string());
          if (!b) {
            *why = "an attachment's base64 does not decode";
            return false;
          }
          m->bytes = std::move(*b);
          return true;
        }
      }
    }
    if (url.empty()) {
      *why = "an attachment needs a path, a url or base64 data";
      return false;
    }
    if (url.rfind("data:", 0) == 0) {
      const size_t c = url.find(',');
      if (c == string::npos
          || url.substr(0, c).find(";base64") == string::npos) {
        *why = "a data: URL must be base64";
        return false;
      }
      auto b = media_line::base64_decode(string_view(url).substr(c + 1));
      if (!b) {
        *why = "a data: URL's base64 does not decode";
        return false;
      }
      m->bytes = std::move(*b);
      return true;
    }
    if (url.rfind("file://", 0) == 0) { url = url.substr(7); }
    if (url.find("://") != string::npos) {
      *why = fmt("'{}': only local files and data: URLs are read", url)();
      return false;
    }
    m->path = std::move(url);
    return true;
  }

  int
  add_media(Request* r, Media m) const
  {
    r->media.push_back(std::move(m));
    return (int)r->media.size() - 1;
  }

  // A message's content: a string (text-chat's media-line markers
  // included) or an array of parts -- strings, {type: text, text},
  // {type: image | audio | video (or image_url, input_audio, video_url),
  // path | url | data, fps, max_frames}.
  bool
  parse_content(const FlexData& v, Request* r, Message* msg,
                string* why) const
  {
    auto text = [&](string t) {
      if (t.empty()) { return; }
      msg->content += t;
      Part p;
      p.text = std::move(t);
      msg->parts.push_back(std::move(p));
    };
    auto media = [&](Part::K k, Media m) {
      m.k = k;
      Part p;
      p.k = k;
      p.media = add_media(r, std::move(m));
      msg->parts.push_back(std::move(p));
      msg->media = true;
    };
    if (v.is_null()) { return true; }
    if (v.is_string()) {
      const string_view sv = v.as_string();
      if (!media_line::has_media_marker(sv)) {
        text(string(sv));
        return true;
      }
      vector<string> errs;
      auto segs = media_line::parse(sv, &errs);
      for (auto& e : errs) { r->warnings.push_back(e); }
      for (auto& g : segs) {
        if (g.kind == media_line::Segment::Kind::Text) {
          text(std::move(g.text));
          continue;
        }
        Media m;
        if (g.kind == media_line::Segment::Kind::FsPath) {
          m.path = std::move(g.text);
        } else {
          m.bytes = std::move(g.bytes);
        }
        media(g.modality == media_line::Modality::Image ? Part::K::Image
                                                        : Part::K::Audio,
              std::move(m));
      }
      return true;
    }
    if (!v.is_array()) {
      *why = "a message's content is a string or an array of parts";
      return false;
    }
    const auto a = v.as_array();
    for (size_t i = 0; i < a.size(); ++i) {
      const FlexData e = a[i];
      if (e.is_string()) {
        text(string(e.as_string()));
        continue;
      }
      if (!e.is_object()) {
        *why = "a content part is a string or an object";
        return false;
      }
      const string type = str_of(e, "type");
      if (type == "text" || type == "input_text" || type.empty()) {
        text(str_of(e, "text"));
        continue;
      }
      Part::K k;
      if (type == "image" || type == "image_url" || type == "input_image") {
        k = Part::K::Image;
      } else if (type == "audio" || type == "input_audio"
                 || type == "audio_url") {
        k = Part::K::Audio;
      } else if (type == "video" || type == "video_url") {
        k = Part::K::Video;
      } else {
        *why = fmt("a content part of type '{}' (text, image, audio or "
                   "video)", type)();
        return false;
      }
      Media m;
      if (!source_of(e, &m, why)) { return false; }
      if (k == Part::K::Video) {
        if (m.path.empty()) {
          *why = "a video is read from a file: give its path";
          return false;
        }
        const auto o = e.as_object();
        if (o.contains("fps")) { m.fps = o.at("fps").as_real(0); }
        if (o.contains("max_frames")) {
          m.max_frames = (int)o.at("max_frames").as_int(0);
        }
      }
      media(k, std::move(m));
    }
    return true;
  }

  bool
  parse(const FlexData& d, Request* r, string* why) const
  {
    if (d.is_string()) {
      if (!parse_content(d, r, &r->turn, why)) { return false; }
      r->turn.role = "user";
      r->text = r->turn.content;
      if (r->turn.parts.empty()) {
        *why = "an empty request";
        return false;
      }
      return true;
    }
    if (!d.is_object()) {
      *why = "a request is an object or a string";
      return false;
    }
    const auto o = d.as_object();
    r->client = str_of(d, "client");
    r->rid = str_of(d, "request");
    r->key = str_of(d, "context");
    r->fork = str_of(d, "fork");
    if (o.contains("text")) {
      if (!parse_content(o.at("text"), r, &r->turn, why)) { return false; }
      r->turn.role = "user";
      r->text = r->turn.content;
    }
    r->system = str_of(d, "system");
    // (a command's absent arguments come filled with their defaults: a
    // bool key reads as asked only when the caller sent it -- a request
    // beat, or a command whose args carry it)
    if (o.contains("disable_thinking") && o.at("disable_thinking").is_bool()) {
      r->disable_thinking = o.at("disable_thinking").as_bool(false);
    }
    if (o.contains("reasoning_effort")
        && !str_of(d, "reasoning_effort").empty()) {
      const string e = str_of(d, "reasoning_effort");
      if (e != "xhigh" && e != "high" && e != "medium" && e != "low"
          && e != "off") {
        *why = "reasoning_effort must be xhigh, high, medium, low or off";
        return false;
      }
      r->reasoning_effort = e;
    }
    if (o.contains("stream_speed") && o.at("stream_speed").is_bool()) {
      r->stream_speed = o.at("stream_speed").as_bool(false);
    }
    if (o.contains("stream_answer_only")
        && o.at("stream_answer_only").is_bool()) {
      r->answer_only = o.at("stream_answer_only").as_bool(false);
    }
    if (o.contains("max_new_tokens")) {
      r->max_new = (int)o.at("max_new_tokens").as_int(0);
    }
    // (a command's absent arguments come filled with their defaults --
    // an empty array, an empty object -- and read as absent)
    if (o.contains("sampler") && o.at("sampler").is_object()
        && !o.at("sampler").as_object().empty()) {
      r->sampler = genai::parse_sampler_config(o.at("sampler"));
    }
    const bool has_msgs = o.contains("messages")
        && !(o.at("messages").is_array()
             && o.at("messages").as_array().empty());
    if (has_msgs) {
      const FlexData ms = o.at("messages");
      if (!ms.is_array() || ms.as_array().empty()) {
        *why = "\"messages\" must be a non-empty array";
        return false;
      }
      const auto ma = ms.as_array();
      for (size_t i = 0; i < ma.size(); ++i) {
        const FlexData m = ma[i];
        Message msg;
        msg.role = str_of(m, "role");
        if (m.is_object() && m.as_object().contains("content")
            && !parse_content(m.as_object().at("content"), r, &msg, why)) {
          return false;
        }
        if (msg.media && msg.role != "user") {
          *why = "pictures, sound and video go in a user's message";
          return false;
        }
        if (msg.role != "system" && msg.role != "user"
            && msg.role != "assistant" && msg.role != "tool") {
          *why = "a message's role must be system, user, assistant or "
                 "tool";
          return false;
        }
        r->messages.push_back(std::move(msg));
      }
      r->has_messages = true;
    }
    if (o.contains("tools")) {
      const FlexData ts = o.at("tools");
      if (!ts.is_array()) {
        *why = "\"tools\" must be an array";
        return false;
      }
      const auto ta = ts.as_array();
      for (size_t i = 0; i < ta.size(); ++i) {
        const FlexData t = ta[i];
        if (str_of(t, "name").empty()) {
          *why = "each tool needs a \"name\"";
          return false;
        }
        const auto to = t.as_object();
        FlexData fn = FlexData::make_object();
        put(fn, "name", to.at("name"));
        if (to.contains("description")) {
          put(fn, "description", to.at("description"));
        }
        put(fn, "parameters", to.contains("parameters")
                                  ? to.at("parameters")
                                  : FlexData::make_object());
        FlexData spec = FlexData::make_object();
        put(spec, "type", FlexData::make_string("function"));
        put(spec, "function", std::move(fn));
        if (!r->tools_json.empty()) { r->tools_json += "\n"; }
        r->tools_json += spec.to_json();
      }
    }
    if (o.contains("agents")) {
      const FlexData as = o.at("agents");
      if (!as.is_array()) {
        *why = "\"agents\" must be an array of tasks";
        return false;
      }
      const auto aa = as.as_array();
      for (size_t i = 0; i < aa.size(); ++i) {
        const FlexData a = aa[i];
        string task = a.is_string() ? string(a.as_string())
                                    : str_of(a, "task");
        if (task.empty()) {
          *why = "an agent's task is a string (or {task})";
          return false;
        }
        r->agents.push_back(std::move(task));
      }
      if ((int)r->agents.size() > st->_max_agents) {
        *why = fmt("{} agents asked, max_agents is {}", r->agents.size(),
                   st->_max_agents)();
        return false;
      }
    }
    if (r->has_messages && !r->turn.parts.empty()) {
      *why = "a request brings \"messages\" or \"text\", not both";
      return false;
    }
    if (!r->has_messages && r->turn.parts.empty() && r->agents.empty()) {
      *why = "a request needs \"messages\" or \"text\"";
      return false;
    }
    if (r->has_messages && r->agents.empty()) {
      const string& last = r->messages.back().role;
      if (last != "user" && last != "tool") {
        *why = "the last message must be the user's or a tool's";
        return false;
      }
    }
    if (!r->fork.empty() && r->fork == r->key) {
      *why = "\"fork\" and \"context\" name the same context";
      return false;
    }
    return true;
  }

  void
  submit(shared_ptr<Request> r)
  {
    r->n = next_req++;
    if (r->rid.empty()) { r->rid = std::to_string(r->n); }
    queue.push_back(std::move(r));
  }

  // A request refused before it ran: its record, finish "error".
  void
  refuse(const shared_ptr<Request>& r, const string& why)
  {
    session()->warn(fmt("MultiChatStage('{}'): request '{}' of '{}': {}",
                        sid(), r->rid, r->client, why));
    FlexData rec = FlexData::make_object();
    put(rec, "client", FlexData::make_string(r->client));
    put(rec, "request", FlexData::make_string(r->rid));
    put(rec, "context", FlexData::make_string(r->key));
    put(rec, "text", FlexData::make_string(""));
    put(rec, "finish", FlexData::make_string(
        r->cancelled ? "cancelled" : "error"));
    put(rec, "error", FlexData::make_string(why));
    deliver(r, std::move(rec));
  }

  void
  deliver(const shared_ptr<Request>& r, FlexData rec)
  {
    r->done = true;
    for (auto& m : r->media) {
      for (auto& b : m.blocks) {
        b.embeddings = {};
        b.embeddings_host = {};
      }
      let_rows_go_(m);
    }
    if (r->cmd) { r->cmd->reply(rec); }
    out.emplace_back(0u, std::move(rec));
  }


  // ---- attachments -----------------------------------------------------

  // The attachments' bytes in the plan: `media:<id>` revised up to the
  // most held at once, BEFORE a tower makes the rows (the decoded media
  // are noted as they are read).
  void
  media_note_(size_t add, size_t sub)
  {
    media_live = media_live + add - min(sub, media_live + add);
    media_most = max(media_most, media_live);
    if (media_live > media_booked) {
      media_booked = media_live;
      if (auto* mgr = session()->services()->generative_model_manager()) {
        mgr->revise_scratch(MultiChatStage::media_label(sid()),
                            media_booked);
      }
      st->refresh_standing_();
    }
  }

  struct MediaNote {
    Engine* e;
    size_t  n;
    MediaNote(Engine* e_, size_t n_) : e(e_), n(n_) { e->media_note_(n, 0); }
    ~MediaNote() { e->media_note_(0, n); }
    MediaNote(const MediaNote&) = delete;
    MediaNote& operator=(const MediaNote&) = delete;
  };

  // An encode's rows noted while what it decoded is still held (the two
  // at once are its peak); the caller hands them to the attachment.
  size_t last_rows = 0;

  bool
  rows_noted_(const vector<lm_media::MediaItem>& out)
  {
    last_rows = 0;
    for (const auto& b : out) {
      last_rows += ((b.embeddings.byte_size() + 16383) & ~(size_t)16383)
                   + b.embeddings_host.size() * sizeof(float);
    }
    media_note_(last_rows, 0);
    return true;
  }

  void
  hold_rows_(Media& m)
  {
    let_rows_go_(m);
    m.held = last_rows;
    last_rows = 0;
  }

  void
  let_rows_go_(Media& m)
  {
    media_note_(0, m.held);
    m.held = 0;
  }

  static uint64_t
  fnv_(const void* p, size_t n, uint64_t h)
  {
    const auto* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ull;
    }
    return h;
  }

  // The tree's key of row `off` of block `block` of an attachment: a
  // negative id no token has, the same for the same content.
  static int32_t
  media_key_(uint64_t hash, int block, int off)
  {
    uint64_t h = hash ^ ((uint64_t)block * 1000003ull + (uint64_t)off)
                            * 0x9E3779B97F4A7C15ull;
    h ^= h >> 29;
    h *= 0xBF58476D1CE4E5B9ull;
    h ^= h >> 32;
    return -(int32_t)(1 + (h & 0x3FFFFFFF));
  }

  double
  video_fps_(const Media& m) const
  {
    return m.fps > 0 ? m.fps : st->_video_fps;
  }

  int
  video_frames_(const Media& m) const
  {
    const int n = m.max_frames > 0 ? m.max_frames : st->_video_max_frames;
    return std::clamp(n, 1, 512);
  }

  // What the attachment IS: its bytes, or its file's name, size and time
  // (a file changed since is another attachment), and how it is read.
  bool
  hash_(Media& m, string* why) const
  {
    uint64_t h = 1469598103934665603ull;
    const uint8_t k = (uint8_t)m.k;
    h = fnv_(&k, 1, h);
    if (!m.bytes.empty()) {
      h = fnv_(m.bytes.data(), m.bytes.size(), h);
    } else {
      std::error_code ec;
      const auto sz = std::filesystem::file_size(m.path, ec);
      if (ec) {
        *why = fmt("'{}': {}", m.path, ec.message())();
        return false;
      }
      const auto t = std::filesystem::last_write_time(m.path, ec);
      const auto tc = t.time_since_epoch().count();
      h = fnv_(m.path.data(), m.path.size(), h);
      h = fnv_(&sz, sizeof sz, h);
      h = fnv_(&tc, sizeof tc, h);
    }
    if (m.k == Part::K::Video) {
      const double f = video_fps_(m);
      const int n = video_frames_(m);
      const double sec = st->_video_max_seconds;
      h = fnv_(&f, sizeof f, h);
      h = fnv_(&n, sizeof n, h);
      h = fnv_(&sec, sizeof sec, h);
    }
    const int pt = st->_max_picture_tokens;
    m.hash = fnv_(&pt, sizeof pt, h);
    return true;
  }

  // The attachment through the model's own tower.
  bool
  encode_(Media& m, vector<lm_media::MediaItem>* out, vector<float>* times,
          string* why)
  {
    const FFmpegLibraries* libs =
        session()->services()->ffmpeg_libraries();
    out->clear();
    times->clear();
    string err;
    if (m.k == Part::K::Image) {
      auto img = m.bytes.empty()
          ? decode_image_file(libs, m.path, &err)
          : decode_image_bytes(libs, span<const uint8_t>(m.bytes), &err);
      if (!img) {
        *why = "the picture did not decode: " + err;
        return false;
      }
      const MediaNote host(this, img->rgb.size());
      auto it = lm_media::encode_image_item_(
          mvis, mgvis, mguni, mpix, mds, mlfm, mtower, img->rgb.data(),
          img->height, img->width, st->_max_picture_tokens);
      if (!it) {
        *why = "the vision tower returned nothing";
        return false;
      }
      out->push_back(std::move(*it));
      return rows_noted_(*out);
    }
    if (m.k == Part::K::Audio) {
      constexpr int kRate = 16000;   // every audio tower's input rate
      auto au = m.bytes.empty()
          ? decode_audio_file(libs, m.path, kRate, &err)
          : decode_audio_bytes(libs, span<const uint8_t>(m.bytes), kRate,
                               &err);
      if (!au) {
        *why = "the sound did not decode: " + err;
        return false;
      }
      const MediaNote host(this, au->pcm.size() * sizeof(float));
      auto it = lm_media::encode_audio_item_(maudio, mgaudio, mguni,
                                             au->pcm.data(), au->pcm.size(),
                                             kRate);
      if (!it) {
        *why = "the audio tower returned nothing";
        return false;
      }
      out->push_back(std::move(*it));
      return rows_noted_(*out);
    }
    // A video: frames at video_fps, at most video_max_frames of them.
    const double want = video_fps_(m);
    const int cap = video_frames_(m);
    int kept = 0;
    double next_t = 0;
    auto keep = [&](int index, double fps) {
      if (kept >= cap) { return false; }
      const double t = fps > 0 ? index / fps : 0.0;
      if (t + 1e-9 < next_t) { return false; }
      next_t += 1.0 / want;
      ++kept;
      return true;
    };
    auto v = decode_video_frames(libs, m.path, st->_video_max_seconds, 0,
                                 keep, &err);
    if (!v || v->kept.empty()) {
      *why = "the video did not decode" + (err.empty() ? "" : ": " + err);
      return false;
    }
    const MediaNote host(this, v->rgb.size());
    const int H = v->height, W = v->width;
    const size_t plane = (size_t)3 * H * W;
    const int n = (int)v->kept.size();
    auto t_of = [&](int i) {
      return v->fps > 0 ? (float)(v->kept[(size_t)i] / v->fps) : (float)i;
    };
    if (mvis) {
      // a Qwen3-VL tower merges two frames into one block (its temporal
      // patch, as its processor reads a video)
      const int S = std::max(1, mvis->config().spatial_merge);
      for (int i = 0; i < n; i += 2) {
        const int k = std::min(2, n - i);
        auto r = mvis->encode_video(v->rgb.data() + plane * (size_t)i, k, H,
                                    W);
        lm_media::MediaItem it;
        it.kind = genai::MediaChunk::Kind::Image;
        it.embeddings = std::move(r.embeddings);
        it.n_tokens = r.n_tokens;
        it.mh = r.grid_h / S;
        it.mw = r.grid_w / S;
        if (it.n_tokens <= 0 || it.embeddings.empty()) {
          *why = "the vision tower returned nothing for a frame pair";
          return false;
        }
        out->push_back(std::move(it));
        times->push_back(0.5f * (t_of(i) + t_of(i + k - 1)));
      }
      return rows_noted_(*out);
    }
    for (int i = 0; i < n; ++i) {
      // a frame at the budget the video turns give one (~256 tokens)
      auto it = lm_media::encode_image_item_(
          mvis, mgvis, mguni, mpix, mds, mlfm, mtower,
          v->rgb.data() + plane * (size_t)i, H, W, 256);
      if (!it) {
        *why = "the vision tower returned nothing for a frame";
        return false;
      }
      out->push_back(std::move(*it));
      times->push_back(t_of(i));
    }
    return rows_noted_(*out);
  }

  void
  drop_media_(Request* r, Media& m, const string& why) const
  {
    m.dropped = true;
    m.blocks.clear();
    const char* what = m.k == Part::K::Image   ? "picture"
                       : m.k == Part::K::Audio ? "sound"
                                               : "video";
    const string w = fmt("a {} was dropped: {}", what, why)();
    session()->warn(fmt("MultiChatStage('{}'): request '{}': {}", sid(),
                        r->rid, w));
    r->warnings.push_back(w);
  }

  // Every attachment's rows counted -- by the tree's memory of it where
  // it was seen before, else by encoding it now -- or dropped, said.
  void
  prepare_(Request* r)
  {
    if (r->prepared) { return; }
    r->prepared = true;
    for (auto& m : r->media) {
      const bool ok = m.k == Part::K::Image   ? image_ok
                      : m.k == Part::K::Audio ? audio_ok
                                              : video_ok;
      if (!ok) {
        drop_media_(r, m, fmt("the loaded model ('{}') takes no {}",
                              lm->config().architecture,
                              m.k == Part::K::Image   ? "pictures"
                              : m.k == Part::K::Audio ? "sound"
                                                      : "video")());
        continue;
      }
      string why;
      if (!hash_(m, &why)) {
        drop_media_(r, m, why);
        continue;
      }
      auto it = known.find(m.hash);
      if (it != known.end()) {
        m.blocks.clear();
        for (const auto& b : it->second.blocks) {
          lm_media::MediaItem x;
          x.kind = m.k == Part::K::Audio ? genai::MediaChunk::Kind::Audio
                                         : genai::MediaChunk::Kind::Image;
          x.n_tokens = b[0];
          x.mh = b[1];
          x.mw = b[2];
          m.blocks.push_back(std::move(x));
        }
        m.times = it->second.times;
        continue;
      }
      if (!encode_(m, &m.blocks, &m.times, &why)) {
        drop_media_(r, m, why);
        continue;
      }
      m.encoded = true;
      hold_rows_(m);
      remember_(m);
    }
  }

  void
  remember_(const Media& m)
  {
    if (known.size() >= 4096) { known.clear(); }
    Known k;
    for (const auto& b : m.blocks) { k.blocks.push_back({b.n_tokens, b.mh,
                                                         b.mw}); }
    k.times = m.times;
    known[m.hash] = std::move(k);
  }

  // Rows for an attachment the prompt reads (counted, not yet encoded).
  bool
  ensure_encoded_(Media& m, string* why)
  {
    if (m.encoded || m.dropped) { return true; }
    vector<lm_media::MediaItem> b;
    vector<float> t;
    if (!encode_(m, &b, &t, why)) { return false; }
    bool same = b.size() == m.blocks.size();
    for (size_t i = 0; same && i < b.size(); ++i) {
      same = b[i].n_tokens == m.blocks[i].n_tokens;
    }
    if (!same) {
      media_note_(0, last_rows);
      last_rows = 0;
      *why = "an attachment encoded to another size than before";
      return false;
    }
    m.blocks = std::move(b);
    m.encoded = true;
    hold_rows_(m);
    return true;
  }

  // A user's message into the prompt, its attachments on their
  // placeholders. `answered`: the turn the reply follows (its generation
  // prompt comes with it: *gp_done).
  bool
  render_user_(const Request& r, const Message& m, bool answered,
               Prompt* P, bool* gp_done, string* why)
  {
    vector<const Part*> live;
    int videos = 0, others = 0;
    for (const auto& p : m.parts) {
      if (p.k == Part::K::Text || p.media < 0
          || r.media[(size_t)p.media].dropped) {
        continue;
      }
      live.push_back(&p);
      (p.k == Part::K::Video ? videos : others)++;
    }
    const bool first = P->ids.empty();
    if (live.empty()) {
      if (!tpl->render_message("user", m.content, first, &P->ids)) {
        *why = "the chat template cannot render the turn";
        return false;
      }
      P->sync();
      return true;
    }
    vector<int32_t> tmp;
    if (videos > 0) {
      if (videos > 1 || others > 0) {
        *why = "a turn takes one video, and no pictures or sound beside "
               "it";
        return false;
      }
      if (!answered) {
        *why = "a video goes in the turn being answered";
        return false;
      }
      string before, after;
      bool seen = false;
      for (const auto& p : m.parts) {
        if (p.k == Part::K::Text) {
          (seen ? after : before) += p.text;
        } else if (p.k == Part::K::Video) {
          seen = true;
        }
      }
      const Media& v = r.media[(size_t)live[0]->media];
      vector<int> counts;
      for (const auto& b : v.blocks) { counts.push_back(b.n_tokens); }
      bool split = tpl->render_video_prefix(v.times, counts, first, before,
                                            &tmp);
      if (split && !tpl->render_vlm_completion(after, &tmp)) {
        split = false;
      }
      if (!split) {
        tmp.clear();
        tpl->render_user_turn_video(after, v.times, counts, first, before,
                                    &tmp);
      }
      *gp_done = true;
    } else {
      vector<genai::MediaChunk> chunks;
      for (const auto& p : m.parts) {
        genai::MediaChunk c;
        if (p.k == Part::K::Text) {
          c.text = p.text;
        } else if (p.media >= 0 && !r.media[(size_t)p.media].dropped) {
          c.kind = p.k == Part::K::Image ? genai::MediaChunk::Kind::Image
                                         : genai::MediaChunk::Kind::Audio;
          c.n_tokens = r.media[(size_t)p.media].blocks[0].n_tokens;
        } else {
          continue;
        }
        chunks.push_back(std::move(c));
      }
      if (!tpl->render_user_turn_media(
              span<const genai::MediaChunk>(chunks.data(), chunks.size()),
              first, &tmp)) {
        *why = fmt("the '{}' chat template cannot place these "
                   "attachments", tpl->family_name())();
        return false;
      }
      if (answered) {
        *gp_done = true;
      } else {
        // the turn alone: what the template renders less its
        // generation prompt (checked at load to be the same turn)
        vector<int32_t> gp_mode;
        if (tpl != base_tpl.get()) { tpl->render_generation_prompt(&gp_mode); }
        const vector<int32_t>& gp =
            tpl != base_tpl.get() ? gp_mode : gen_prompt;
        const size_t g = gp.size();
        if (!media_strips || tmp.size() < g
            || !std::equal(gp.begin(), gp.end(),
                           tmp.end() - (ptrdiff_t)g)) {
          *why = fmt("the '{}' chat template places pictures and sound "
                     "only in the turn being answered",
                     tpl->family_name())();
          return false;
        }
        tmp.resize(tmp.size() - g);
      }
    }
    // the attachments' rows onto their placeholders, in order
    const int32_t ipad = tpl->image_pad_token_id();
    const int32_t apad = tpl->audio_pad_token_id();
    int32_t vpad = tpl->video_pad_token_id();
    if (vpad < 0) { vpad = ipad; }
    struct Cur {
      vector<int> q;
      size_t k = 0;
      int block = 0, off = 0;
    } ci, ca, cv;
    int total = 0;
    for (const Part* p : live) {
      (p->k == Part::K::Image   ? ci
       : p->k == Part::K::Audio ? ca
                                : cv).q.push_back(p->media);
      for (const auto& b : r.media[(size_t)p->media].blocks) {
        total += b.n_tokens;
      }
    }
    int placed = 0;
    auto take = [&](Cur& c, Slot* sl, int32_t* key) {
      if (c.k >= c.q.size()) { return false; }
      const Media& md = r.media[(size_t)c.q[c.k]];
      *sl = Slot{c.q[c.k], c.block, c.off};
      *key = media_key_(md.hash, c.block, c.off);
      if (++c.off >= md.blocks[(size_t)c.block].n_tokens) {
        c.off = 0;
        if (++c.block >= (int)md.blocks.size()) {
          c.block = 0;
          ++c.k;
        }
      }
      ++placed;
      return true;
    };
    for (int32_t id : tmp) {
      Slot sl;
      int32_t key = id;
      if (!(id == vpad && vpad >= 0 && take(cv, &sl, &key))
          && !(id == ipad && ipad >= 0 && take(ci, &sl, &key))) {
        (void)(id == apad && apad >= 0 && take(ca, &sl, &key));
      }
      P->ids.push_back(id);
      P->keys.push_back(key);
      P->slots.push_back(sl);
    }
    if (placed != total) {
      *why = fmt("the '{}' chat template placed {} of {} attachment rows",
                 tpl->family_name(), placed, total)();
      return false;
    }
    return true;
  }

  // ---- rendering -------------------------------------------------------

  // The system turn: `text` and the tools; with neither, the reasoning
  // instruction alone (often nothing).
  bool
  render_system(string_view text, const string& tools, vector<int32_t>* ids)
  {
    if (!text.empty() || !tools.empty()) {
      return tpl->render_system_message(text, tools, true, ids);
    }
    (void)tpl->render_reasoning_system_turn(ids);
    return true;
  }

  string
  tools_for(const Request& r) const
  {
    string t = r.tools_json;
    if (st->_sub_agents) {
      if (!t.empty()) { t += "\n"; }
      t += agents_tool_json();
    }
    return t;
  }

  // The prompt a request reads -- everything its context will hold before
  // the reply -- and where its system turn ends (0: none rendered). A
  // fan-out's prompt ends after its turns (no generation prompt).
  bool
  render_request(const Request& r, const vector<int32_t>* base, Prompt* P,
                 size_t* sys_len, string* why)
  {
    const bool gen = r.agents.empty();
    bool gp_done = false;
    *sys_len = 0;
    *P = Prompt{};
    if (base != nullptr) {
      P->ids = *base;   // the tree's keys: never read again
      P->sync();
      if (!r.turn.parts.empty()
          && !render_user_(r, r.turn, gen, P, &gp_done, why)) {
        return false;
      }
    } else {
      const string tools = tools_for(r);
      size_t i = 0;
      if (r.has_messages) {
        const bool sys = r.messages[0].role == "system";
        if (!render_system(sys ? string_view(r.messages[0].content)
                               : string_view(),
                           tools, &P->ids)) {
          *why = "the chat template cannot render a system turn";
          return false;
        }
        P->sync();
        if (sys) { i = 1; }
        *sys_len = P->ids.size();
        size_t last_user = 0;
        for (size_t j = 0; j < r.messages.size(); ++j) {
          if (r.messages[j].role == "user") { last_user = j; }
        }
        bool ok = true;
        while (ok && i < r.messages.size()) {
          const auto& m = r.messages[i];
          if (m.role == "tool") {
            vector<string> res;
            while (i < r.messages.size() && r.messages[i].role == "tool") {
              res.push_back(r.messages[i++].content);
            }
            ok = tpl->render_tool_results_message(
                span<const string>(res.data(), res.size()), &P->ids);
            P->sync();
            continue;
          }
          if (m.role == "user") {
            const bool answered = gen && i + 1 == r.messages.size();
            if (!render_user_(r, m, answered, P, &gp_done, why)) {
              return false;
            }
            ++i;
            continue;
          }
          ok = m.role == "assistant"
                   ? tpl->render_assistant_message(m.content, tools,
                                                   i > last_user,
                                                   P->ids.empty(), &P->ids)
                   : tpl->render_message(m.role, m.content, P->ids.empty(),
                                         &P->ids);
          P->sync();
          ++i;
        }
        if (!ok) {
          *why = "the chat template cannot render the conversation";
          return false;
        }
      } else {
        const string& sys = !r.system.empty() ? r.system : st->_system;
        if (!render_system(sys, tools, &P->ids)) {
          *why = "the chat template cannot render a system turn";
          return false;
        }
        P->sync();
        *sys_len = P->ids.size();
        if (!r.turn.parts.empty()
            && !render_user_(r, r.turn, gen, P, &gp_done, why)) {
          return false;
        }
      }
    }
    if (gen && !gp_done) {
      if (!tpl->render_generation_prompt(&P->ids)) {
        *why = "the chat template cannot render a generation prompt";
        return false;
      }
      P->sync();
    }
    return true;
  }

  // ---- the page pool ---------------------------------------------------

  int
  pages_for(int64_t tokens) const
  {
    genai::LoadedLanguageModel::KvPool p;
    if (!lm->kv_pool(&p) || p.page_tokens <= 0) { return 0; }
    // a branch starts its own pages on a fresh one: one page more
    return (int)((tokens + p.page_tokens - 1) / p.page_tokens) + 1;
  }

  // What the turns in flight may still claim.
  int
  outstanding() const
  {
    int n = 0;
    for (const auto& [_, s] : seqs) {
      if (s.st == St::Done || s.st == St::Wait) { continue; }
      const int64_t left = (int64_t)(s.pending.size() - s.off)
                           + max(0, s.budget - s.produced) + 4;
      n += pages_for(left);
    }
    return n;
  }

  int
  free_pages() const
  {
    genai::LoadedLanguageModel::KvPool p;
    return lm->kv_pool(&p) ? (int)p.free_pages : 0;
  }

  void
  drop_node(int id)
  {
    ctxs.erase(id);        // the context's pages go back by refcount
    node_tools.erase(id);
    node_mode.erase(id);
    tree.remove(id);
  }

  // Let nodes nothing needs go -- the least wanted first -- until `need`
  // pages are free beside what the turns in flight still claim, sparing
  // `keep`. False when that cannot be had.
  bool
  make_room(int need, int keep)
  {
    if (!paged) { return true; }
    auto room = [&]() { return free_pages() - outstanding(); };
    if (room() >= need) { return true; }
    for (int id : tree.eviction_order()) {
      if (id == keep) { continue; }
      drop_node(id);
      if (room() >= need) { return true; }
    }
    return room() >= need;
  }

  void
  trim_tree(int keep)
  {
    if ((int)tree.size() <= st->_max_contexts) { return; }
    for (int id : tree.eviction_order()) {
      if ((int)tree.size() <= st->_max_contexts) { break; }
      if (id != keep) { drop_node(id); }
    }
  }

  // ---- admission -------------------------------------------------------

  int
  active_turns() const
  {
    int n = 0;
    for (const auto& [_, s] : seqs) {
      if (s.st == St::Prefill || s.st == St::Decode) { ++n; }
    }
    return n;
  }

  bool
  key_busy(const string& key) const
  {
    const int id = tree.find_key(key);
    if (id < 0) { return false; }
    const auto* n = tree.get(id);
    return n != nullptr && n->busy;
  }

  // Admit what the batch and the pool allow, in arrival order (a request
  // whose context is being written waits behind it).
  void
  admit()
  {
    vector<string> held;
    for (auto it = queue.begin(); it != queue.end();) {
      const shared_ptr<Request> r = *it;
      if (r->cancelled) {
        refuse(r, "cancelled before it ran");
        it = queue.erase(it);
        continue;
      }
      const bool waits_key =
          (!r->key.empty()
           && (key_busy(r->key)
               || find(held.begin(), held.end(), r->key) != held.end()))
          || (!r->fork.empty() && key_busy(r->fork));
      if (waits_key) {
        if (!r->key.empty()) { held.push_back(r->key); }
        ++it;
        continue;
      }
      if (active_turns() >= st->_max_batch) { break; }
      const int res = start(r);
      if (res == 0) {            // waits for room
        if (!r->key.empty()) { held.push_back(r->key); }
        break;
      }
      it = queue.erase(it);
    }
  }

  // Start a request: 1 started, 0 not yet (no room while turns run),
  // -1 refused.
  int
  start(const shared_ptr<Request>& r)
  {
    string why;
    if (r->t == nullptr && !mode_for(r.get(), &why)) {
      refuse(r, why);
      return -1;
    }
    UseTpl use(*this, r->t);
    const int key_node = r->key.empty() ? -1 : tree.find_key(r->key);
    int base = -1;
    if (!r->fork.empty()) {
      base = tree.find_key(r->fork);
      if (base < 0) {
        refuse(r, fmt("no context named '{}' to fork", r->fork)());
        return -1;
      }
    }
    prepare_(r.get());
    Prompt P;
    size_t sys_len = 0;
    bool continues = false;
    // A follow-up of a named conversation (or a fork) reads only its new
    // turn; whole messages are matched against the tree like any prompt.
    if (base < 0 && key_node >= 0 && !r->has_messages) { base = key_node; }
    // A follow-up reads on from turns rendered under one thinking mode:
    // another mode's template would mix two renderings in one context
    // (whole messages are rendered afresh and matched by their tokens).
    if (base >= 0 && !r->has_messages && node_mode.count(base)
        && node_mode[base] != r->mode) {
      refuse(r, fmt("context '{}' was rendered under another thinking "
                    "mode (disable_thinking / reasoning_effort); send its "
                    "conversation as \"messages\" to render it under "
                    "this one", r->fork.empty() ? r->key : r->fork)());
      return -1;
    }
    if (base >= 0 && !r->has_messages) {
      if (!render_request(*r, &tree.get(base)->tokens, &P, &sys_len,
                          &why)) {
        refuse(r, why);
        return -1;
      }
      continues = true;
    } else if (!render_request(*r, nullptr, &P, &sys_len, &why)) {
      refuse(r, why);
      return -1;
    }
    const vector<int32_t>& prompt = P.keys;
    const string tools =
        continues && node_tools.count(base) ? node_tools[base] : tools_for(*r);
    // Where it starts: in place on its own conversation where that is a
    // prefix of the prompt; else the node holding most of it.
    int from = -1;
    size_t len = 0;
    bool whole = true, in_place = false;
    if (key_node >= 0 && (base < 0 || base == key_node)) {
      const auto* kn = tree.get(key_node);
      if (!kn->busy && kn->pins == 0
          && chat::common_prefix(kn->tokens, prompt) == kn->tokens.size()
          && kn->tokens.size() <= prompt.size()) {
        from = key_node;
        len = kn->tokens.size();
        in_place = true;
      }
    }
    if (!in_place && base >= 0 && continues) {
      from = base;
      len = tree.get(base)->tokens.size();
    } else if (!in_place) {
      auto m = tree.best_prefix(prompt, cut);
      // A cut is not taken through an attachment: its rows moved the
      // rotary positions, which a cut context does not carry over.
      if (m.node >= 0 && !m.whole
          && std::any_of(prompt.begin(), prompt.begin() + (ptrdiff_t)m.len,
                         [](int32_t k) { return k < 0; })) {
        m = tree.best_prefix(prompt, false);
      }
      from = m.node;
      len = m.len;
      whole = m.whole;
    }
    if (from >= 0 && len == prompt.size() && r->agents.empty()) {
      // nothing new to read: a reply needs its generation prompt
      len = 0;
      from = -1;
    }
    // the attachments the prompt reads from `len` on, through the towers
    bool media_pending = false;
    for (size_t i = len; i < P.slots.size(); ++i) {
      if (P.slots[i].media < 0) { continue; }
      media_pending = true;
      if (!ensure_encoded_(r->media[(size_t)P.slots[i].media], &why)) {
        refuse(r, why);
        return -1;
      }
    }
    const int budget = r->max_new > 0 ? r->max_new : st->_max_new_tokens;
    const int need = pages_for(
        (int64_t)(prompt.size() - len) + budget
        + (int64_t)r->agents.size() * (budget + 64));
    if (from >= 0) { tree.get(from)->pins++; }
    const bool room = make_room(need, from);
    if (from >= 0) { tree.get(from)->pins--; }
    if (!room) {
      if (active_turns() > 0) { return 0; }
      refuse(r, fmt("needs ~{} K/V pages and the pool has {} free; raise "
                    "max_pages", need, free_pages())());
      return -1;
    }
    // The contexts it makes (its own, an anchor, a first agent) within
    // max_contexts -- every context the stage holds, idle or running.
    const bool anchors = !cut && !in_place && st->_share_system
                         && sys_len > 0 && len < sys_len
                         && sys_len < prompt.size();
    const int want = (in_place ? 0 : 1) + (anchors ? 1 : 0)
                     + (r->agents.empty() ? 0 : 1);
    if (from >= 0) { tree.get(from)->pins++; }
    const int fits = context_room(want, from);
    if (from >= 0) { tree.get(from)->pins--; }
    if (fits < want) {
      if (!seqs.empty()) { return 0; }
      refuse(r, fmt("needs {} contexts and max_contexts is {}", want,
                    st->_max_contexts)());
      return -1;
    }
    // An ANCHOR at the system turn, where the model cannot cut a context
    // short of its end: conversations under one system turn branch from
    // it, so it is read once.
    if (anchors) {
      const int a = make_node("", from, len, whole,
                              span<const int32_t>(P.ids.data(), sys_len),
                              true, tools);
      if (a >= 0) { node_mode[a] = r->mode; }
      if (a >= 0) {
        from = a;
        len = sys_len;
        whole = true;
      }
    }
    int node;
    if (in_place) {
      node = from;
    } else {
      node = make_node(r->key, from, len, whole, {}, false, tools);
      if (node < 0) {
        refuse(r, "no context could be made (the page pool is full?)");
        return -1;
      }
    }
    if (!r->key.empty()) { tree.bind_key(node, r->key); }
    node_mode[node] = r->mode;
    tree.get(node)->busy = true;
    tree.touch(node);
    r->admitted = true;
    Seq& s = new_seq(r, node, 0);
    s.tools_json = tools;
    s.reused = len;
    s.pending.assign(P.ids.begin() + (ptrdiff_t)len, P.ids.end());
    s.pkeys.assign(P.keys.begin() + (ptrdiff_t)len, P.keys.end());
    if (media_pending) {
      s.pslots.assign(P.slots.begin() + (ptrdiff_t)len, P.slots.end());
    }
    s.fanout_only = !r->agents.empty();
    s.budget = budget;
    trim_tree(node);
    return 1;
  }

  // A new node of the tree: a context that holds `len` tokens of `from`
  // (a branch, cut there when it is not the whole) and then reads
  // `extra`. -1 when no context could be made.
  int
  make_node(const string& key, int from, size_t len, bool whole,
            span<const int32_t> extra, bool anchor, const string& tools)
  {
    Ctx c;
    vector<int32_t> toks;
    if (from < 0 || len == 0) {
      c = lm->make_context();
    } else {
      Ctx& p = ctxs.at(from);
      c = whole ? lm->branch(p) : lm->branch_at(p, (int)len);
      toks.assign(tree.get(from)->tokens.begin(),
                  tree.get(from)->tokens.begin() + (ptrdiff_t)len);
    }
    if (!c.valid()) { return -1; }
    if (!extra.empty()) {
      vector<int32_t> rest(extra.begin() + (ptrdiff_t)len, extra.end());
      if (!rest.empty() && lm->prefill(c, rest) < 0) { return -1; }
      toks.insert(toks.end(), rest.begin(), rest.end());
    }
    const int id = tree.add(key, from, std::move(toks), anchor);
    ctxs.emplace(id, std::move(c));
    most_ctxs = max(most_ctxs, (int)ctxs.size());
    node_tools[id] = tools;
    return id;
  }

  Seq&
  new_seq(const shared_ptr<Request>& r, int node, int depth)
  {
    Seq s;
    s.id = next_seq++;
    s.req = r;
    s.node = node;
    s.depth = depth;
    s.sampler = make_unique<genai::Sampler>(r->sampler ? *r->sampler
                                                       : sampler);
    s.rs = genai::make_reasoning_stream(lm->tokenizer());
    const int id = s.id;
    return seqs.emplace(id, std::move(s)).first->second;
  }

  // ---- streaming -------------------------------------------------------

  void
  stream(Seq& s, const string& piece, bool end)
  {
    if (answer_only_(s)) {
      if (!s.filt) {
        const genai::ChatTemplate* t = s.req->t ? s.req->t : tpl;
        const bool tools = !s.tools_json.empty();
        s.filt = make_unique<text_stream::MetaFilter>(
            media_line::kThinkStart, media_line::kThinkEnd,
            tools ? t->tool_call_open_marker() : string_view(),
            tools ? t->tool_call_close_marker() : string_view());
      }
      auto sink = [&](const auto& c) { s.stream_buf.append(c); };
      if (!piece.empty()) { s.filt->feed(piece, sink); }
      if (end) { s.filt->flush(sink); }
    } else {
      s.stream_buf += piece;
    }
    if (!end) {
      if (s.stream_buf.empty()) { return; }
      if (st->_stream_words > 0
          && text_stream::count_words(s.stream_buf) < st->_stream_words) {
        return;
      }
    }
    beat_(s, end, true);
  }

  bool
  answer_only_(const Seq& s) const
  {
    return s.req->answer_only.value_or(st->_stream_answer_only);
  }
  bool
  speed_on_(const Seq& s) const
  {
    return s.req->stream_speed.value_or(st->_stream_speed);
  }

  // One out-port 1 beat: the text gathered (none for a speed beat),
  // `speed` where the request asks for it.
  void
  beat_(Seq& s, bool end, bool with_text)
  {
    FlexData b = FlexData::make_object();
    put(b, "client", FlexData::make_string(s.req->client));
    put(b, "request", FlexData::make_string(s.req->rid));
    put(b, "context", FlexData::make_string(s.req->key));
    put(b, "agent", FlexData::make_int(s.agent));
    put(b, "text", FlexData::make_string(with_text ? s.stream_buf
                                                   : string()));
    put(b, "end_of_response", FlexData::make_bool(end));
    if (speed_on_(s)) {
      FlexData sp = FlexData::make_object();
      put(sp, "phase", FlexData::make_string(s.phase));
      if (s.prefill_tps >= 0.0) {
        put(sp, "prefill_tps", FlexData::make_real(s.prefill_tps));
        put(sp, "prefill_tokens", FlexData::make_int(s.prefill_piece));
      }
      put(sp, "prefill_done", FlexData::make_int(s.prefilled));
      put(sp, "prefill_total", FlexData::make_int(s.prefill_total));
      if (s.decode_tps >= 0.0) {
        put(sp, "decode_tps", FlexData::make_real(s.decode_tps));
      }
      put(sp, "decoded", FlexData::make_int(s.decoded));
      // every turn decoding now, together: their rates summed
      double all = 0.0;
      int n = 0;
      for (const auto& [_, q] : seqs) {
        if (q.st != St::Decode) { continue; }
        ++n;
        if (q.decode_tps > 0.0) { all += q.decode_tps; }
      }
      put(sp, "batch_decode_tps", FlexData::make_real(all));
      put(sp, "batch", FlexData::make_int(n));
      put(b, "speed", std::move(sp));
    }
    if (with_text) { s.stream_buf.clear(); }
    s.last_beat = chrono::steady_clock::now();
    out.emplace_back(1u, std::move(b));
  }

  // A decoded token's time: the request's rate over its last 128 (the
  // round's so far while it has fewer).
  void
  count_token_(Seq& s)
  {
    const auto now = chrono::steady_clock::now();
    ++s.round_decoded;
    s.dec_at.emplace_back(s.round_decoded, now);
    while (s.dec_at.size() > 129) { s.dec_at.pop_front(); }
    const int n0 = s.round_decoded > 128 ? s.dec_at.front().first : 0;
    const auto t0 = s.round_decoded > 128 ? s.dec_at.front().second
                                          : s.dec_t0;
    const double dt = chrono::duration<double>(now - t0).count();
    if (dt > 0.0) { s.decode_tps = (s.round_decoded - n0) / dt; }
  }

  // A turn that sent its reader nothing for 250 ms (reasoning folded out,
  // words gathering, a prompt being read) gets a beat of no text, so the
  // meter moves.
  void
  speed_heartbeats_()
  {
    const auto now = chrono::steady_clock::now();
    for (auto& [_, s] : seqs) {
      if (s.st == St::Done || s.st == St::Wait || !speed_on_(s)) {
        continue;
      }
      if (now - s.last_beat >= chrono::milliseconds(250)) {
        beat_(s, false, false);
      }
    }
  }

  void
  emit_token(Seq& s, int32_t id)
  {
    const string piece = genai::step(lm->tokenizer(), s.rs, id);
    count_token_(s);
    s.text += piece;
    if (!piece.empty()) { stream(s, piece, false); }
  }

  // ---- the scheduler ---------------------------------------------------

  // One pass: admit, read up to prefill_chunk prompt tokens, one decode
  // step over every turn decoding.
  void
  pass()
  {
    admit();
    prefill_pass();
    decode_pass();
    speed_heartbeats_();
    // sequences that ended this pass (an agent's answer is in its
    // parent's record by now)
    vector<int> gone;
    for (auto& [id, s] : seqs) {
      if (s.st == St::Done) { gone.push_back(id); }
    }
    for (int id : gone) { seqs.erase(id); }
  }

  bool
  idle() const
  {
    return queue.empty() && seqs.empty();
  }

  // A prompt with attachments, read in one call: each placeholder takes
  // its row, each picture or frame block its grid; the rows are let go
  // after.
  int32_t
  prefill_media_(Seq& s, Ctx& c)
  {
    Request& r = *s.req;
    vector<genai::TokenRef> refs;
    vector<pair<int, int>> grids;
    refs.reserve(s.pending.size() - s.off);
    for (size_t i = s.off; i < s.pending.size(); ++i) {
      genai::TokenRef t;
      const Slot& sl = s.pslots[i];
      if (sl.media < 0) {
        t.kind = genai::TokenRef::Kind::Text;
        t.text_id = s.pending[i];
        refs.push_back(t);
        continue;
      }
      const auto& b = r.media[(size_t)sl.media].blocks[(size_t)sl.block];
      if (b.kind == genai::MediaChunk::Kind::Audio) {
        t.kind = genai::TokenRef::Kind::AudioTokens;
        t.embeddings_host = &b.embeddings_host;
        t.audio_token_offset = sl.off;
      } else {
        t.kind = genai::TokenRef::Kind::ImageTokens;
        t.text_id = s.pending[i];
        if (!b.embeddings_host.empty()) {
          t.embeddings_host = &b.embeddings_host;
        } else {
          t.embeddings_buf = &b.embeddings;
        }
        t.image_token_offset = sl.off;
        if (sl.off == 0) { grids.emplace_back(b.mh, b.mw); }
      }
      refs.push_back(t);
    }
    const int32_t first = lm->prefill_multimodal_metal(
        c, span<const genai::TokenRef>(refs),
        span<const pair<int, int>>(grids));
    for (auto& m : r.media) {
      if (!m.encoded) { continue; }
      for (auto& b : m.blocks) {
        b.embeddings = {};
        b.embeddings_host.clear();
        b.embeddings_host.shrink_to_fit();
      }
      m.encoded = false;
      let_rows_go_(m);
    }
    return first;
  }

  void
  prefill_pass()
  {
    int budget = st->_prefill_chunk;
    for (auto& [id, s] : seqs) {
      if (budget <= 0) { break; }
      if (s.st != St::Prefill) { continue; }
      if (s.req->cancelled) {
        end_seq(s, "cancelled");
        continue;
      }
      Ctx& c = ctxs.at(s.node);
      const size_t left = s.pending.size() - s.off;
      // attachments read in one call (their rows and grids together)
      const size_t n = s.pslots.empty() ? min(left, (size_t)budget) : left;
      int32_t r = 0;
      if (n > 0) {
        const auto t0 = chrono::steady_clock::now();
        r = s.pslots.empty()
                ? lm->prefill(c, span<const int32_t>(
                                     s.pending.data() + s.off, n))
                : prefill_media_(s, c);
        const double dt = chrono::duration<double>(
            chrono::steady_clock::now() - t0).count();
        s.prefill_s += dt;
        tp.prefill_s += dt;
        tp.prefill_tokens += (long)n;
        s.phase = "prefill";
        s.prefill_piece = (int)n;
        s.prefill_total = s.prefilled + (int)left;
        if (dt > 0.0) { s.prefill_tps = (double)n / dt; }
        if (r < 0) {
          s.error = "the prompt could not be read (the page pool is full)";
          end_seq(s, "error");
          continue;
        }
        const auto& keys = s.pkeys.empty() ? s.pending : s.pkeys;
        auto& toks = tree.get(s.node)->tokens;
        toks.insert(toks.end(), keys.begin() + (ptrdiff_t)s.off,
                    keys.begin() + (ptrdiff_t)(s.off + n));
        s.off += n;
        s.prefilled += (int)n;
        budget -= (int)n;
      }
      if (s.off < s.pending.size()) { continue; }
      // read whole
      if (s.fanout_only) {
        fan_out(s, s.req->agents);
        continue;
      }
      s.sampler->prime(span<const int32_t>(s.pending.data(),
                                           s.pending.size()));
      const auto& lg = lm->last_logits_host();
      s.next = (s.sampler->is_argmax() || lg.empty())
                   ? r
                   : s.sampler->sample(span<const float>(lg.data(),
                                                         lg.size()));
      s.pending.clear();
      s.pkeys.clear();
      s.pslots.clear();
      s.off = 0;
      s.st = St::Decode;
      s.phase = "decode";
      s.round_decoded = 0;
      s.decode_tps = -1.0;
      s.dec_at.clear();
      s.dec_t0 = chrono::steady_clock::now();
      if (speed_on_(s)) { beat_(s, false, false); }
      if ((s.req->t != nullptr ? s.req->t : tpl)
              ->assistant_prompt_opens_thinking()) {
        s.text += string(media_line::kThinkStart);
        stream(s, string(media_line::kThinkStart), false);
      }
    }
  }

  void
  decode_pass()
  {
    // the token each turn sampled last: emitted, then fed (or the turn
    // ends on it)
    vector<int> cand;
    for (auto& [id, s] : seqs) {
      if (s.st != St::Decode) { continue; }
      if (s.req->cancelled) {
        end_seq(s, "cancelled", /*feed_next=*/true);
        continue;
      }
      if (s.next < 0) {
        s.error = "decode failed";
        end_seq(s, "error");
        continue;
      }
      if (tpl->is_stop_token(s.next)) {
        end_seq(s, "stop");
        continue;
      }
      cand.push_back(id);
    }
    // Speculative rounds, a turn at a time (each its own conversation's
    // drafts, verified in one forward): while the drafter is wanted for
    // this many turns; the rest take the batched step.
    const bool spec_now =
        spec && !cand.empty()
        && (st->_speculative == "on"
            || (st->_speculative_max_turns > 0
                    ? (int)cand.size() <= st->_speculative_max_turns
                    // auto: where the turns' rounds verify together,
                    // or there is no batched step to lose; else only
                    // a lone turn (one batched step of n rows costs
                    // about a step, n rounds a verify each)
                    : spec_rows > 0 || !batched || cand.size() == 1));
    vector<int> live;
    // The backend verifies several turns' drafts in one forward: their
    // rounds together, as many turns a verify as two rows each allow.
    if (spec_now && spec_rows > 0) {
      vector<int> sp;
      for (int id : cand) {
        if (!seqs.at(id).no_spec) { sp.push_back(id); }
      }
      const size_t per = (size_t)max(1, spec_rows / 2);
      for (size_t at = 0; at < sp.size(); at += per) {
        const size_t n = min(per, sp.size() - at);
        if (!spec_batch(span<const int>(sp.data() + at, n))) {
          for (size_t i = at; i < at + n; ++i) {
            seqs.at(sp[i]).no_spec = true;
          }
        }
      }
      for (int id : cand) {
        Seq& s = seqs.at(id);
        if (!s.no_spec) { continue; }
        emit_token(s, s.next);
        s.sampler->prime(span<const int32_t>(&s.next, 1));
        ++s.produced;
        ++s.decoded;
        if (s.produced >= s.budget) {
          end_seq(s, "length", /*feed_next=*/true);
          continue;
        }
        live.push_back(id);
      }
      cand.clear();
    }
    for (int id : cand) {
      Seq& s = seqs.at(id);
      if (spec_now && !s.no_spec && spec_round(s)) { continue; }
      emit_token(s, s.next);
      s.sampler->prime(span<const int32_t>(&s.next, 1));
      ++s.produced;
      ++s.decoded;
      if (s.produced >= s.budget) {
        end_seq(s, "length", /*feed_next=*/true);
        continue;
      }
      live.push_back(id);
    }
    for (size_t at = 0; at < live.size(); at += (size_t)st->_max_batch) {
      const size_t n = min(live.size() - at, (size_t)st->_max_batch);
      step(span<const int>(live.data() + at, n));
    }
  }

  // One speculative round of a turn from its sampled token: the drafter
  // proposes, the model verifies in one forward, the agreeing prefix is
  // kept (in the context, emitted) and the verifier's next pick becomes
  // the turn's next token. False when the drafter cannot run for this
  // turn and nothing was touched: the plain decode takes it.
  bool
  spec_round(Seq& s)
  {
    Ctx& c = ctxs.at(s.node);
    const int remaining = s.budget - s.produced;
    if (remaining <= 0) { return false; }
    vector<int32_t> kept;
    const function<bool(span<const int32_t>)> on =
        [&](span<const int32_t> t) {
          kept.insert(kept.end(), t.begin(), t.end());
          return false;   // one round: the others' turns come next
        };
    const function<bool(int32_t)> stop = [&](int32_t t) {
      return tpl->is_stop_token(t);
    };
    auto& hist = tree.get(s.node)->tokens;
    int produced = 0;
    bool stopped = false;
    genai::SpecDecodeResult r;
    const int len0 = c.seq_len();
    const auto t0 = chrono::steady_clock::now();
    const bool ran = lm->spec_generate(
        c, s.next, remaining, s.sampler->params(), stop, on, &produced,
        &stopped, span<const int32_t>(hist.data(), hist.size()),
        st->_draft_block, &r);
    if (!ran && kept.empty() && c.seq_len() == len0) {
      s.no_spec = true;
      ++sc.fallbacks;
      return false;
    }
    const double dt = chrono::duration<double>(
        chrono::steady_clock::now() - t0).count();
    s.decode_s += dt;
    tp.decode_s += dt;
    tp.decode_tokens += (long)kept.size();
    ++steps;
    sc.rounds += r.rounds;
    sc.drafted += r.drafted;
    sc.accepted += r.accepted;
    s.spec_rounds += r.rounds;
    s.drafted += r.drafted;
    s.accepted += r.accepted;
    sc.tokens += (long)kept.size();
    const int32_t next =
        (int32_t)bag::integer(r.extra, genai::spec_decode::kNextToken, -1);
    spec_finish_(s, kept, next, stopped, /*prime=*/true);
    return true;
  }

  // Turns' rounds verified in one forward (spec-batch-ext.h). False when
  // nothing ran: the turns are untouched.
  bool
  spec_batch(span<const int> ids)
  {
    vector<genai::LmSpecTurn> turns(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      Seq& s = seqs.at(ids[i]);
      turns[i].ctx = ctxs.at(s.node).id();
      turns[i].anchor = s.next;
      turns[i].history = tree.get(s.node)->tokens;
      turns[i].max_tokens = s.budget - s.produced;
      turns[i].sampler = s.sampler.get();
    }
    const function<bool(int32_t)> stop = [&](int32_t t) {
      return tpl->is_stop_token(t);
    };
    const auto t0 = chrono::steady_clock::now();
    const bool ok = lm->spec_round_batch(turns.data(), (int)turns.size(),
                                         stop, st->_draft_block);
    const double dt = chrono::duration<double>(
        chrono::steady_clock::now() - t0).count();
    bool any = false;
    for (const auto& u : turns) { any = any || u.ran; }
    if (!ok && !any) {
      sc.fallbacks += (long)ids.size();
      return false;
    }
    ++steps;
    ++sc.rounds;
    widest = max(widest, (int)ids.size());
    tp.decode_s += dt;
    for (size_t i = 0; i < ids.size(); ++i) {
      Seq& s = seqs.at(ids[i]);
      const auto& u = turns[i];
      s.decode_s += dt;
      if (!u.ran) {
        s.next = -1;
        s.error = "decode failed";
        end_seq(s, "error");
        continue;
      }
      sc.drafted += u.drafted;
      sc.accepted += (long)u.kept.size() - 1;
      s.spec_rounds += 1;
      s.drafted += u.drafted;
      s.accepted += (long)u.kept.size() - 1;
      sc.tokens += (long)u.kept.size();
      tp.decode_tokens += (long)u.kept.size();
      // (the round primed the sampler with what it kept)
      spec_finish_(s, u.kept, u.next, u.hit_stop, /*prime=*/false);
    }
    return true;
  }

  // A round's kept tokens into the turn (in the context already) and
  // emitted; the verifier's next pick becomes its next token, or the
  // turn ends (a stop, its budget).
  void
  spec_finish_(Seq& s, const vector<int32_t>& kept, int32_t next,
               bool stopped, bool prime)
  {
    auto& hist = tree.get(s.node)->tokens;
    for (int32_t t : kept) {
      hist.push_back(t);
      emit_token(s, t);
      if (prime) { s.sampler->prime(span<const int32_t>(&t, 1)); }
      ++s.produced;
      ++s.decoded;
    }
    if (stopped) {
      s.next = next;
      end_seq(s, "stop");
    } else if (s.produced >= s.budget) {
      // every kept token is in the context already: nothing to feed
      s.next = next;
      end_seq(s, "length");
    } else if (kept.empty() || next < 0) {
      s.next = -1;
      s.error = "decode failed";
      end_seq(s, "error");
    } else {
      s.next = next;
    }
  }

  void
  step(span<const int> ids)
  {
    const auto t0 = chrono::steady_clock::now();
    const int vocab = lm->config().vocab_size;
    vector<Ctx*> cs;
    vector<int32_t> toks;
    for (int id : ids) {
      Seq& s = seqs.at(id);
      cs.push_back(&ctxs.at(s.node));
      toks.push_back(s.next);
    }
    vector<float> logits;
    bool ok = false;
    // One row takes the single-row decode -- unless every step is to be
    // the batched kernel's (batch_invariant), so a client's reply is
    // the same whoever else is decoding.
    if (batched && (ids.size() > 1 || st->_batch_invariant)) {
      ok = lm->m_batched_decode_step(span<Ctx*>(cs.data(), cs.size()),
                                     span<const int32_t>(toks.data(),
                                                         toks.size()),
                                     logits)
           && logits.size() == ids.size() * (size_t)vocab;
      if (!ok) {
        session()->warn(fmt("MultiChatStage('{}'): the batched step "
                            "failed; decoding the turns one by one",
                            sid()));
        batched = false;
      }
    }
    widest = max(widest, (int)ids.size());
    ++steps;
    for (size_t i = 0; i < ids.size(); ++i) {
      Seq& s = seqs.at(ids[i]);
      int32_t nx;
      if (ok) {
        nx = s.sampler->sample(span<const float>(
            logits.data() + i * (size_t)vocab, (size_t)vocab));
      } else {
        nx = lm->next_token(*cs[i], toks[i]);
        const auto& lg = lm->last_logits_host();
        if (nx >= 0 && !s.sampler->is_argmax() && !lg.empty()) {
          nx = s.sampler->sample(span<const float>(lg.data(), lg.size()));
        }
      }
      tree.get(s.node)->tokens.push_back(toks[i]);
      s.next = nx;
    }
    const double dt = chrono::duration<double>(
        chrono::steady_clock::now() - t0).count();
    for (int id : ids) { seqs.at(id).decode_s += dt; }
    tp.decode_s += dt;
    tp.decode_tokens += (long)ids.size();
  }

  // A turn's round ends: its close committed to the context, then its
  // calls followed (run_agents fans out) or the turn finished.
  void
  end_seq(Seq& s, const string& why, bool feed_next = false)
  {
    UseTpl use(*this, s.req->t);
    Ctx& c = ctxs.at(s.node);
    const bool decoding = s.st == St::Decode;
    if (decoding) {
      vector<int32_t> tail;
      if (feed_next && s.next >= 0 && !tpl->is_stop_token(s.next)) {
        tail.push_back(s.next);
      }
      const int32_t close = tpl->assistant_close_token_id();
      if (close >= 0
          && (feed_next || !tpl->stop_token_continues_turn(s.next))) {
        tail.push_back(close);
      }
      tpl->render_turn_separator(&tail);
      if (!tail.empty() && lm->prefill(c, tail) >= 0) {
        auto& toks = tree.get(s.node)->tokens;
        toks.insert(toks.end(), tail.begin(), tail.end());
      }
      // kept for the next turn: what it held to speculate goes back
      if (spec) { lm->trim_context(c); }
    }
    s.full += s.text;
    if (decoding && why == "stop" && !s.tools_json.empty()) {
      const auto calls = tpl->parse_tool_calls(
          media_line::reply_without_thinking(s.text), s.tools_json);
      vector<string> tasks;
      bool agents_call = false;
      s.host_calls.clear();
      for (const auto& cl : calls) {
        if (cl.name != kAgentsTool) {
          s.host_calls.push_back(cl);
          continue;
        }
        agents_call = true;
        const FlexData a = FlexData::from_json(cl.arguments_json);
        if (a.is_object() && a.as_object().contains("tasks")
            && a.as_object().at("tasks").is_array()) {
          const FlexData ta = a.as_object().at("tasks");
          for (size_t i = 0; i < ta.as_array().size(); ++i) {
            const FlexData t = ta.as_array()[i];
            if (t.is_string() && !t.as_string().empty()) {
              tasks.emplace_back(t.as_string());
            }
          }
        }
      }
      if (!s.host_calls.empty()) {
        finish(s, "tool_calls");
        return;
      }
      if (agents_call && st->_sub_agents
          && s.depth < st->_max_agent_depth
          && s.rounds < st->_max_agent_rounds && !tasks.empty()) {
        if ((int)tasks.size() > st->_max_agents) {
          tasks.resize((size_t)st->_max_agents);
        }
        s.text.clear();
        fan_out(s, tasks);
        return;
      }
    }
    finish(s, why);
  }

  // Room for `want` more contexts: idle nodes dropped, least recently
  // used first (never `keep`), until the tree holds max_contexts with
  // them. How many fit.
  int
  context_room(int want, int keep, int for_seq = -1)
  {
    // a request's `agents` kept a first agent's room from its admission
    int cap = st->_max_contexts;
    for (const auto& [id, q] : seqs) {
      if (id != for_seq && q.fanout_only && q.st == St::Prefill) { --cap; }
    }
    if ((int)tree.size() + want > cap) {
      for (int id : tree.eviction_order()) {
        if ((int)tree.size() + want <= cap) { break; }
        if (id != keep) { drop_node(id); }
      }
    }
    return std::clamp(cap - (int)tree.size(), 0, want);
  }

  // Agent `i` of `p`'s round: a branch of `p`'s context reading its task.
  bool
  spawn_agent(int pid, size_t i)
  {
    Seq& p = seqs.at(pid);
    const int pnode = p.node;
    const int depth = p.depth + 1;
    const int count = (int)p.tasks.size();
    const string agent_tpl = st->_agent_prompt.empty()
                                 ? string(kDefaultAgentPrompt)
                                 : st->_agent_prompt;
    string turn = fill_agent_prompt(agent_tpl, p.tasks[i], (int)i + 1,
                                    count);
    if (depth >= st->_max_agent_depth) {
      turn += "\n\nDo not call tools.";
    }
    vector<int32_t> ids;
    UseTpl use(*this, p.req->t);
    const auto& ptoks = tree.get(pnode)->tokens;
    if (!tpl->render_message("user", turn, ptoks.empty(), &ids)
        || !tpl->render_generation_prompt(&ids)) {
      return false;
    }
    const string tools = p.tools_json;
    const int budget = p.budget;
    const shared_ptr<Request> req = p.req;
    const string task = p.tasks[i];
    const int node = make_node("", pnode, ptoks.size(), true, {}, false,
                               tools);
    if (node < 0) { return false; }
    node_mode[node] = req->mode;
    tree.get(node)->busy = true;
    Seq& a = new_seq(req, node, depth);
    a.parent = pid;
    a.agent = (int)i;
    a.task = task;
    a.pending = std::move(ids);
    a.budget = budget;
    a.tools_json = tools;
    seqs.at(pid).children.push_back(a.id);
    return true;
  }

  // The agents of `p`'s round still to start, as far as max_contexts
  // allows; one that cannot start answers that it did not run.
  void
  spawn_agents(int pid)
  {
    Seq& p = seqs.at(pid);
    const int left = (int)(p.tasks.size() - p.spawned);
    if (left <= 0) { return; }
    tree.get(p.node)->pins++;
    const int room = context_room(left, p.node, pid);
    if (auto* n = tree.get(seqs.at(pid).node)) { n->pins--; }
    for (int k = 0; k < room; ++k) {
      Seq& q = seqs.at(pid);
      const size_t i = q.spawned++;
      if (!spawn_agent(pid, i)) { not_run_(pid, i, "could not start"); }
    }
  }

  // An agent that did not run: its answer says so, as a finished one's.
  void
  not_run_(int pid, size_t i, const string& why)
  {
    Seq& p = seqs.at(pid);
    FlexData o = FlexData::make_object();
    put(o, "task", FlexData::make_string(p.tasks[i]));
    put(o, "text", FlexData::make_string(""));
    put(o, "answer", FlexData::make_string("(not run: " + why + ")"));
    put(o, "decoded", FlexData::make_int(0));
    put(o, "finish", FlexData::make_string("error"));
    put(o, "depth", FlexData::make_int(p.depth + 1));
    p.agents_out.as_array().push_back(std::move(o));
    --p.waiting;
  }

  // Each task decodes in a branch of `s`'s context; `s` waits. As many
  // start as max_contexts leaves room for, the rest as they finish; with
  // no room at all, the tasks answer that they did not run.
  void
  fan_out(Seq& s, const vector<string>& tasks)
  {
    s.st = St::Wait;
    const int pid = s.id;
    s.tasks = tasks;
    s.spawned = 0;
    s.children.clear();
    s.waiting = (int)tasks.size();
    (void)make_room(pages_for((int64_t)tasks.size() * (s.budget + 64)),
                    s.node);
    spawn_agents(pid);
    Seq& p = seqs.at(pid);
    if (p.children.empty()) {
      // nothing runs: every task answers so, and the round goes on
      while (p.spawned < p.tasks.size()) {
        not_run_(pid, p.spawned++, fmt("max_contexts ({}) is reached",
                                       st->_max_contexts)());
      }
      round_done_(pid);
    }
  }

  void
  finish(Seq& s, const string& why)
  {
    UseTpl use(*this, s.req->t);
    s.finish = why;
    s.st = St::Done;
    if (auto* n = tree.get(s.node)) {
      n->busy = false;
      tree.touch(s.node);
    }
    if (s.parent >= 0) {
      join_child(s);
      return;
    }
    stream(s, "", true);
    FlexData rec = FlexData::make_object();
    const Request& r = *s.req;
    put(rec, "client", FlexData::make_string(r.client));
    put(rec, "request", FlexData::make_string(r.rid));
    put(rec, "context", FlexData::make_string(r.key));
    put(rec, "text", FlexData::make_string(s.full));
    const string content = media_line::reply_without_thinking(s.full);
    put(rec, "content", FlexData::make_string(
        tpl->sanitize_output(content)));
    FlexData calls = FlexData::make_array();
    for (const auto& c : s.host_calls) {
      FlexData o = FlexData::make_object();
      put(o, "name", FlexData::make_string(c.name));
      put(o, "arguments", FlexData::make_string(c.arguments_json));
      calls.as_array().push_back(std::move(o));
    }
    put(rec, "tool_calls", std::move(calls));
    put(rec, "finish", FlexData::make_string(why));
    if (!s.error.empty()) {
      put(rec, "error", FlexData::make_string(s.error));
    }
    put(rec, "prompt_tokens", FlexData::make_int(s.prefilled));
    put(rec, "reused", FlexData::make_int((int64_t)s.reused));
    put(rec, "decoded", FlexData::make_int(s.decoded));
    put(rec, "prefill_ms", FlexData::make_int((int64_t)(s.prefill_s * 1e3)));
    put(rec, "decode_ms", FlexData::make_int((int64_t)(s.decode_s * 1e3)));
    const auto* n = tree.get(s.node);
    put(rec, "ctx_pos",
        FlexData::make_int(n != nullptr ? (int64_t)n->tokens.size() : 0));
    put(rec, "agents", s.agents_out);
    put(rec, "rounds", FlexData::make_int(s.rounds));
    // speculative decoding's (text-chat's `rounds` is spec_rounds here:
    // `rounds` above counts sub-agent rounds)
    put(rec, "spec_rounds", FlexData::make_int(s.spec_rounds));
    put(rec, "drafted", FlexData::make_int(s.drafted));
    put(rec, "accepted", FlexData::make_int(s.accepted));
    if (!r.warnings.empty()) {
      FlexData w = FlexData::make_array();
      for (const auto& x : r.warnings) { w.as_array().push_back(x); }
      put(rec, "warnings", std::move(w));
    }
    deliver(s.req, std::move(rec));
  }

  // A sub-agent answered: kept in its parent's record; when the last of
  // a fan-out has, the parent goes on.
  void
  join_child(Seq& a)
  {
    stream(a, "", true);
    auto pit = seqs.find(a.parent);
    if (pit == seqs.end()) { return; }
    Seq& p = pit->second;
    const string answer = a.req ? tpl->sanitize_output(
        media_line::reply_without_thinking(a.full)) : string();
    FlexData o = FlexData::make_object();
    put(o, "task", FlexData::make_string(a.task));
    put(o, "text", FlexData::make_string(a.full));
    put(o, "answer", FlexData::make_string(answer));
    put(o, "decoded", FlexData::make_int(a.decoded));
    put(o, "finish", FlexData::make_string(a.finish));
    put(o, "depth", FlexData::make_int(a.depth));
    if (a.agents_out.as_array().size() > 0) {
      put(o, "agents", a.agents_out);
    }
    p.agents_out.as_array().push_back(std::move(o));
    p.decoded += a.decoded;
    p.prefilled += a.prefilled;
    --p.waiting;
    if (p.spawned < p.tasks.size()) {
      // its context is idle now: the next task takes the room
      spawn_agents(p.id);
    }
    if (p.waiting > 0) { return; }
    round_done_(p.id);
  }

  // Every agent of `pid`'s round answered: the request's record, or the
  // answers as the run_agents call's result and the reply goes on.
  void
  round_done_(int pid)
  {
    Seq& p = seqs.at(pid);
    p.waiting = 0;
    if (p.fanout_only) {
      finish(p, p.req->cancelled ? "cancelled" : "stop");
      return;
    }
    // the answers, as the run_agents call's result, then the reply
    FlexData res = FlexData::make_array();
    {
      const auto all = p.agents_out.as_array();
      for (size_t i = all.size() - p.tasks.size(); i < all.size(); ++i) {
        const FlexData one = all[i];
        const auto oo = one.as_object();
        FlexData e = FlexData::make_object();
        put(e, "task", oo.at("task"));
        put(e, "answer", oo.at("answer"));
        res.as_array().push_back(std::move(e));
      }
    }
    const string json = res.to_json();
    vector<int32_t> ids;
    UseTpl use(*this, p.req->t);
    if (!tpl->render_tool_results_message(span<const string>(&json, 1),
                                          &ids)
        || !tpl->render_generation_prompt(&ids)) {
      p.error = "the chat template cannot render the agents' answers";
      finish(p, "error");
      return;
    }
    p.children.clear();
    p.tasks.clear();
    p.spawned = 0;
    p.rounds++;
    p.pending = std::move(ids);
    p.pkeys.clear();
    p.pslots.clear();
    p.off = 0;
    p.produced = 0;
    p.st = St::Prefill;
    if (auto* n = tree.get(p.node)) { n->busy = true; }
  }

  // ---- commands --------------------------------------------------------

  int
  cancel(const string& rid, const string& client)
  {
    int n = 0;
    auto match = [&](const Request& r) {
      return (!rid.empty() && r.rid == rid)
             || (rid.empty() && !client.empty() && r.client == client);
    };
    for (auto& r : queue) {
      if (!r->cancelled && match(*r)) {
        r->cancelled = true;
        ++n;
      }
    }
    for (auto& [_, s] : seqs) {
      if (s.parent < 0 && !s.req->cancelled && match(*s.req)) {
        s.req->cancelled = true;
        ++n;
      }
    }
    return n;
  }

  FlexData
  contexts() const
  {
    FlexData r = FlexData::make_object();
    FlexData arr = FlexData::make_array();
    for (int id : tree.ids()) {
      const auto* n = tree.get(id);
      FlexData o = FlexData::make_object();
      put(o, "id", FlexData::make_int(id));
      put(o, "key", FlexData::make_string(n->key));
      put(o, "parent", FlexData::make_int(n->parent));
      put(o, "tokens", FlexData::make_int((int64_t)n->tokens.size()));
      put(o, "busy", FlexData::make_bool(n->busy));
      put(o, "anchor", FlexData::make_bool(n->anchor));
      auto it = ctxs.find(id);
      put(o, "exclusive_pages", FlexData::make_int(
          it != ctxs.end() ? lm->exclusive_pages(it->second) : -1));
      arr.as_array().push_back(std::move(o));
    }
    put(r, "contexts", std::move(arr));
    FlexData pool = FlexData::make_object();
    genai::LoadedLanguageModel::KvPool p;
    const size_t kv = lm->kv_bytes();
    if (lm->kv_pool(&p)) {
      put(pool, "page_tokens", FlexData::make_int(p.page_tokens));
      put(pool, "max_pages", FlexData::make_int(p.max_pages));
      put(pool, "free_pages", FlexData::make_int(p.free_pages));
      put(pool, "in_use", FlexData::make_int(p.in_use));
    }
    // What the stage holds: the K/V and every context's state as the
    // pools grew (kv_bytes), and what the plan books for it.
    put(pool, "kv_bytes", FlexData::make_int((int64_t)kv));
    put(r, "memory", st->memory_figures_());
    put(r, "pool", std::move(pool));
    put(r, "can_cut", FlexData::make_bool(cut));
    put(r, "batched", FlexData::make_bool(batched));
    return r;
  }

  // `save`: the context under `key` written out -- the model's K/V and
  // state (LoadedLanguageModel::save_context) with the tree's tokens,
  // tools and thinking mode -- and, with `rel`, let go.
  bool
  save(const string& key, const string& path, bool rel, FlexData* res,
       string* why)
  {
    const int id = tree.find_key(key);
    if (id < 0) {
      *why = fmt("no context named '{}'", key)();
      return false;
    }
    const auto* n = tree.get(id);
    if (n->busy || n->pins > 0) {
      *why = fmt("context '{}' is in use by a turn", key)();
      return false;
    }
    FlexData meta = FlexData::make_object();
    put(meta, "format", FlexData::make_string(kSavedFormat));
    FlexData toks = FlexData::make_array();
    for (int32_t t : n->tokens) {
      toks.as_array().push_back(FlexData::make_int(t));
    }
    put(meta, "tokens", std::move(toks));
    put(meta, "tools", FlexData::make_string(
        node_tools.count(id) ? node_tools[id] : string()));
    put(meta, "mode", FlexData::make_string(
        node_mode.count(id) ? node_mode[id] : string()));
    std::error_code ec;
    if (const auto dir = std::filesystem::path(path).parent_path();
        !dir.empty()) {
      std::filesystem::create_directories(dir, ec);
    }
    string err;
    if (!lm->save_context(ctxs.at(id), path, meta.to_json(), &err)) {
      *why = err;
      return false;
    }
    const auto bytes = std::filesystem::file_size(path, ec);
    *res = FlexData::make_object();
    put(*res, "tokens", FlexData::make_int((int64_t)n->tokens.size()));
    put(*res, "bytes", FlexData::make_int(ec ? 0 : (int64_t)bytes));
    if (rel) { drop_node(id); }
    return true;
  }

  // `restore`: a context `save` wrote, back under `key`.
  bool
  restore(const string& key, const string& path, FlexData* res,
          string* why)
  {
    if (tree.find_key(key) >= 0) {
      *why = fmt("context '{}' is held (release it first)", key)();
      return false;
    }
    if (context_room(1, -1) < 1) {
      *why = "max_contexts are in use by turns";
      return false;
    }
    string meta_json, err;
    Ctx c = lm->load_context(path, &meta_json, &err);
    if (!c.valid()) {
      *why = err;
      return false;
    }
    const FlexData meta = FlexData::from_json(meta_json);
    if (!meta.is_object() || str_of(meta, "format") != kSavedFormat
        || !meta.as_object().contains("tokens")
        || !meta.as_object().at("tokens").is_array()) {
      *why = fmt("{} was not written by a multi-chat stage", path)();
      return false;
    }
    vector<int32_t> toks;
    {
      const FlexData ta = meta.as_object().at("tokens");
      const auto a = ta.as_array();
      toks.reserve(a.size());
      for (size_t i = 0; i < a.size(); ++i) {
        toks.push_back((int32_t)FlexData(a[i]).as_int(0));
      }
    }
    if ((int)toks.size() != c.seq_len()) {
      *why = fmt("{} holds {} tokens, its tree {}", path, c.seq_len(),
                 toks.size())();
      return false;
    }
    const int id = tree.add(key, -1, std::move(toks), false);
    ctxs.emplace(id, std::move(c));
    node_tools[id] = str_of(meta, "tools");
    node_mode[id] = str_of(meta, "mode");
    tree.touch(id);
    most_ctxs = max(most_ctxs, (int)ctxs.size());
    *res = FlexData::make_object();
    put(*res, "tokens",
        FlexData::make_int((int64_t)tree.get(id)->tokens.size()));
    return true;
  }
  static constexpr const char* kSavedFormat = "vpipe.multi-chat-context/1";

  bool
  release(const string& key)
  {
    const int id = tree.find_key(key);
    if (id < 0) { return false; }
    const auto* n = tree.get(id);
    if (n->busy || n->pins > 0) { return false; }
    drop_node(id);
    return true;
  }

  // Everything in flight ends (the pipeline stops).
  void
  stop_all()
  {
    for (auto& r : queue) { r->cancelled = true; }
    while (!queue.empty()) {
      auto r = queue.front();
      queue.pop_front();
      refuse(r, "the pipeline stopped");
    }
    // agents first: their parents end without them
    for (auto& [_, a] : seqs) {
      if (a.parent >= 0 && a.st != St::Done) {
        a.st = St::Done;
        if (auto* n = tree.get(a.node)) { n->busy = false; }
      }
    }
    for (auto& [_, s] : seqs) {
      if (s.parent < 0 && s.st != St::Done) {
        s.req->cancelled = true;
        s.full += s.text;
        s.text.clear();
        finish(s, "stopped");
      }
    }
    seqs.clear();
  }
#endif
};

// ---------------------------------------------------------------------
// The stage
// ---------------------------------------------------------------------

MultiChatStage::MultiChatStage(const SessionContextIntf* s, string id,
                               vector<InEdge> iports, FlexData config)
  : TypedStage<MultiChatStage>(s, std::move(id), std::move(iports),
                               std::move(config))
{
  allocate_oports(kSpec.oports.size());
  _hf_dir = attr_str("hf_dir");
  _compute_dtype = attr_str("compute_dtype");
  auto pos = [&](const char* key, int64_t lo, int64_t hi) {
    const int64_t v = attr_int(key);
    if (v < lo || v > hi) {
      fail_config(fmt("MultiChatStage('{}'): {} must be {} .. {} (got {})",
                      this->id(), key, lo, hi, v));
    }
    return v;
  };
  _page_tokens = (int)pos("page_tokens", 1, 4096);
  _max_pages = (uint32_t)pos("max_pages", 1, 1 << 24);
  _max_new_tokens = (int)pos("max_new_tokens", 1, 1 << 20);
  _max_batch = (int)pos("max_batch", 1, 256);
  _max_contexts = (int)pos("max_contexts", 1, 4096);
  _prefill_chunk = (int)pos("prefill_chunk", 16, 1 << 20);
  _max_agents = (int)pos("max_agents", 1, 64);
  _max_agent_depth = (int)pos("max_agent_depth", 1, 8);
  _max_agent_rounds = (int)pos("max_agent_rounds", 1, 64);
  _stream_words = (int)pos("stream_words", 0, 1000);
  _max_picture_tokens = (int)pos("max_picture_tokens", 0, 1 << 20);
  if (_max_picture_tokens > 0 && _max_picture_tokens < 256) {
    fail_config(fmt("MultiChatStage('{}'): max_picture_tokens must be 0 "
                    "or >= 256 (got {})", this->id(), _max_picture_tokens));
  }
  _video_max_frames = (int)pos("video_max_frames", 1, 512);
  _video_fps = attr_real("video_fps");
  _video_max_seconds = attr_real("video_max_seconds");
  if (!(_video_fps > 0) || !(_video_max_seconds > 0)) {
    fail_config(fmt("MultiChatStage('{}'): video_fps and video_max_seconds "
                    "must be > 0", this->id()));
  }
  _system = attr_str("system");
  _share_system = attr_bool("share_system");
  _sub_agents = attr_bool("sub_agents");
  _batch_invariant = attr_bool("batch_invariant");
  _speculative = attr_str("speculative");
  if (_speculative != "auto" && _speculative != "on"
      && _speculative != "off") {
    fail_config(fmt("MultiChatStage('{}'): speculative must be auto, on "
                    "or off (got '{}')", this->id(), _speculative));
  }
  _speculative_max_turns = (int)attr_int("speculative_max_turns");
  _mtp = attr_bool("mtp");
  _draft_model = attr_str("draft_model");
  _draft_bits = (int)attr_int("draft_bits");
  if (_draft_bits != 0 && _draft_bits != 4 && _draft_bits != 8) {
    fail_config(fmt("MultiChatStage('{}'): draft_bits must be 0, 4 or 8",
                    this->id()));
  }
  _draft_block = (int)attr_int("draft_block");
  _agent_prompt = attr_str("agent_prompt");
  _i8_prefill = attr_bool("i8_prefill");
  _ngram_resident = attr_bool("ngram_resident");
  _stream_answer_only = attr_bool("stream_answer_only");
  _stream_speed = attr_bool("stream_speed");
  _memory_limit_mb = attr_int("memory_limit_mb");
  _expert_cache_mb = attr_int("expert_cache_mb");
  if (_memory_limit_mb < 0 || _expert_cache_mb < 0) {
    fail_config(fmt("MultiChatStage('{}'): memory_limit_mb and "
                    "expert_cache_mb must be 0 or more", this->id()));
  }
  _wire_weights = attr_bool("wire_weights");
  _mtp_model = attr_str("mtp_model");
  _vision_model = attr_str("vision_model");
  if (this->config().is_object()
      && this->config().as_object().contains("far_memory")) {
    _far_memory = this->config().as_object().at("far_memory");
    if (!_far_memory.is_object()) {
      fail_config(fmt("MultiChatStage('{}'): far_memory is an object "
                      "{{transport, params}}", this->id()));
    }
  }
  _reasoning_effort = attr_str("reasoning_effort");
  if (!_reasoning_effort.empty() && _reasoning_effort != "xhigh"
      && _reasoning_effort != "high" && _reasoning_effort != "medium"
      && _reasoning_effort != "low" && _reasoning_effort != "off") {
    fail_config(fmt("MultiChatStage('{}'): reasoning_effort must be xhigh, "
                    "high, medium, low or off (got '{}')", this->id(),
                    _reasoning_effort));
  }
  {
    const string t = attr_str("i8_prefill_tier");
#ifdef VPIPE_BUILD_APPLE_SILICON
    const int tier = genai::i8_prefill_tier::parse(t);
#else
    const int tier = 2;
#endif
    if (tier < 0) {
      fail_config(fmt("MultiChatStage('{}'): i8_prefill_tier must be "
                      "accurate, fast, token or token_plain (got '{}')",
                      this->id(), t));
    } else {
      _i8_prefill_tier = tier;
    }
  }
  if (this->config().is_object()
      && this->config().as_object().contains("disable_thinking")) {
    _disable_thinking =
        this->config().as_object().at("disable_thinking").as_bool(false);
  }
  _eng = make_unique<Engine>();
  _eng->st = this;
}

MultiChatStage::~MultiChatStage()
{
  drop_standing_();
}

const StageSpec&
MultiChatStage::spec() const noexcept
{
  return kSpec;
}

VPIPE_REGISTER_STAGE(MultiChatStage)
VPIPE_REGISTER_SPEC(MultiChatStage, kSpec)

int
MultiChatStage::widest_step() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->widest : 0;
#else
  return 0;
#endif
}

long
MultiChatStage::decode_steps() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->steps : 0;
#else
  return 0;
#endif
}

void
MultiChatStage::reset_run_state()
{
  _sampler_latched = false;
}

StageMemory
MultiChatStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const string dir = resolve_model_dir(session(), _hf_dir);
  m.hold(dir, model_memory::dir_weights_bytes(dir));
  return m;
}

// The contexts held at most: max_contexts counts every one, idle or
// running, agents included -- a request waits, and an agent starts later,
// where it would pass it.
int
MultiChatStage::booked_contexts() const noexcept
{
  return _max_contexts;
}

std::size_t
MultiChatStage::run_bytes(int contexts) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty()) { return 0; }
  return genai::lm_run_bytes(session(),
                             resolve_model_dir(session(), _hf_dir),
                             run_shape_(contexts));
#else
  (void)contexts;
  return 0;
#endif
}

std::size_t
MultiChatStage::media_launch_bytes() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty()) { return 0; }
  genai::ModelLoader loader(session());
  const auto mcfg =
      loader.load_config(resolve_model_dir(session(), _hf_dir));
  if (!mcfg.has_value() || mcfg->hidden <= 0 || !mcfg->vision.present) {
    return 0;
  }
  auto pages = [](size_t n) { return (n + 16383) & ~(size_t)16383; };
  const size_t row = (size_t)mcfg->hidden * 2;   // f16 rows
  // a picture at 16.7 MP (32-px cells), or the stage's own bound
  const size_t ptok = _max_picture_tokens > 0 ? (size_t)_max_picture_tokens
                                              : (size_t)16384;
  const size_t picture = ptok * 1024 * 3 + pages(ptok * row);
  // a video: its frames decoded at 1080p, a block of rows a pair
  const size_t f = (size_t)_video_max_frames;
  const size_t fpx = (size_t)1920 * 1080;
  const size_t video = f * fpx * 3 + ((f + 1) / 2) * pages(fpx / 1024 * row);
  return std::max(picture, video);
#else
  return 0;
#endif
}

std::size_t
MultiChatStage::media_held() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->media_live : 0;
#else
  return 0;
#endif
}

std::size_t
MultiChatStage::media_most() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->media_most : 0;
#else
  return 0;
#endif
}

std::size_t
MultiChatStage::media_booked() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->media_booked : 0;
#else
  return 0;
#endif
}

MultiChatStage::SpecCounts
MultiChatStage::spec_counts() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->sc : SpecCounts{};
#else
  return {};
#endif
}

MultiChatStage::Throughput
MultiChatStage::throughput() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->tp : Throughput{};
#else
  return {};
#endif
}

std::string
MultiChatStage::spec_drafter() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng && _eng->spec ? _eng->lm->spec_drafter() : std::string();
#else
  return {};
#endif
}

#ifdef VPIPE_BUILD_APPLE_SILICON
genai::LmRunShape
MultiChatStage::run_shape_(int contexts) const
{
  genai::LmRunShape run;
  run.page_tokens = _page_tokens;
  run.max_pages = _max_pages;
  run.kv_tokens = (int64_t)_page_tokens * (int64_t)_max_pages;
  run.contexts = contexts;
  run.i8_prefill = _i8_prefill;
  run.i8_tier = _i8_prefill_tier;
  // a speculative decode: each context's speculative state (the GDN
  // ring's shadow slots, an MTP head's context; DFlash taps), the
  // drafter the model carries in its weights and run
  const bool may = spec_allowed_() &&
                   (_mtp || !_draft_model.empty() || !_mtp_model.empty());
  run.one_pass = may;
  // The engine cuts every prompt to prefill_chunk -- but a picture's
  // rows go in whole (and with a drafter the model does not cut them):
  // the larger of the two
  run.prompt_rows = _prefill_chunk;
  run.spec_contexts = 0;
  if (may) {
    genai::ModelLoader loader(session());
    const auto mcfg =
        loader.load_config(resolve_model_dir(session(), _hf_dir));
    if (mcfg.has_value() && mcfg->vision.present) {
      run.prompt_rows = std::max<int64_t>(
          run.prompt_rows,
          _max_picture_tokens > 0 ? _max_picture_tokens : 16384);
    }
    // A turn's speculative state (a GDN ring's shadow slots) is made at
    // its first round and given back when it ends (end_seq), so the
    // contexts holding it at once are the turns that speculated and are
    // still decoding. Every decoding turn where every turn speculates
    // ("on", a batched verify, a model with no batched step); else a
    // turn speculates only while at most k decode (k from
    // speculative_max_turns, 1 for auto) -- and of turns holding it at
    // once, the one that speculated last saw every other decoding then,
    // so at most k hold it.
    const std::string arch = mcfg.has_value() ? mcfg->architecture : "";
    const bool every =
        _speculative == "on" || genai::qwen4_hc_architecture(arch) ||
        genai::lm_family(arch) == genai::LmFamily::kMuseGlimmer;
    run.spec_contexts =
        every ? contexts
              : std::min(contexts, std::max(_speculative_max_turns, 1));
    // a batched round takes at most half the backend's verify rows of
    // turns (spec_batch's `per`), and the hyper-connection path gives a
    // round's ring slots back once it settles
    if (genai::qwen4_hc_architecture(arch)) {
      run.spec_contexts = std::min(run.spec_contexts,
                                   genai::MetalQwenModel::kHcBatchRows / 2);
    }
  }
  run.draft_head = may && _draft_model.empty() &&
                   !own_draft_dir_(resolve_model_dir(session(), _hf_dir))
                        .empty();
  return run;
}
#endif

std::size_t
MultiChatStage::copy_lane_bytes_() const
{
  // The exec's context-copy index (a speculative round verifies the
  // tokens that followed an earlier occurrence of a turn's tail) a
  // decoding turn, on the host: its whole conversation, at most the
  // pool's tokens.
  return (std::size_t)std::min(_max_batch, _max_contexts) *
         (std::size_t)_page_tokens * _max_pages *
         genai::CopyIndex::kBytesPerToken;
}

std::size_t
MultiChatStage::spec_launch_bytes() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  // A DFlash drafter keeps one context cache per conversation it drafts
  // for (as many as it may keep aside, besides the one its run counts)
  if (!spec_allowed_() || _hf_dir.empty()) { return 0; }
  const std::string dir = resolve_model_dir(session(), _hf_dir);
  const std::string dd = !_draft_model.empty()
                             ? resolve_model_dir(session(), _draft_model)
                             : _mtp ? own_draft_dir_(dir) : std::string();
  if (dd.empty()) { return 0; }       // no drafter: no speculation
  // (an MTP head keeps no caches, but its turns copy too)
  const auto dc = genai::DFlashConfig::from_dir(dd);
  if (!dc.has_value()) { return copy_lane_bytes_(); }
  const int kept = std::min(std::max(_max_contexts - 1, 0),
                            kDrafterKeptContexts);
  return (std::size_t)kept * genai::MetalDFlashDrafter::context_cache_bytes(
             *dc, _page_tokens * (int)_max_pages) +
         copy_lane_bytes_();
#else
  return 0;
#endif
}

// Whether the stage loads a drafter and speculates at all. `auto` on a
// Mixture of Experts whose expert cache will hold under half its routed
// experts (a cache within memory_limit_mb / expert_cache_mb, or a box too
// small for them) does not: a verified draft's rows pick experts of
// their own, so a round reads more of them from the SSD than it saves.
// MEASURED on Qwen4 AD-Q4_K_M (M5 Ultra), speculative against plain at 1
// / 4 clients: a 20 GB limit (the cache 8% of the experts) 12.4 / 25.2
// tok/s against 29.0 / 35.4 -- the drafter's bookings taking another 2.8
// GB from the cache; a 48 GB limit (92%, 97-99% hits) 101.7 / 211.2
// against 95.8 / 175.4. `on` speculates anyway. Decided once, before the
// load, as the loader will size the cache.
bool
MultiChatStage::spec_allowed_() const
{
  if (_speculative == "off") { return false; }
  if (_speculative == "on") { return true; }
  if (_auto_spec.has_value()) { return *_auto_spec; }
  // (asked while deciding -- run_shape_ below -- it reads as off, so the
  // run is sized without a drafter)
  _auto_spec = false;
  _expert_share = expert_cache_share_();
  _auto_spec = _expert_share >= kSpecExpertShare;
  return *_auto_spec;
}

// The share of a Qwen-family MoE's routed experts its cache will hold:
// the loader's own sizing (MetalQwenModel::lm_expert_cache_bytes) within
// the model's limit, beside its run; 1 for a dense model, or every
// expert resident.
double
MultiChatStage::expert_cache_share_() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (_hf_dir.empty() || session() == nullptr) { return 1.0; }
  const string dir = resolve_model_dir(session(), _hf_dir);
  genai::ModelLoader loader(session());
  const auto mcfg = loader.load_config(dir);
  if (!mcfg.has_value()) { return 1.0; }
  const auto qc = genai::MetalQwenModel::config_from(*mcfg);
  if (!qc.is_moe()) { return 1.0; }
  auto w = genai::MetalLlamaWeights::open_model(dir);
  if (!w) { return 1.0; }
  const size_t nat = w->is_gguf()
                         ? genai::MetalQwenModel::gguf_native_expert_bytes(
                               dir, qc)
                         : 0;
  const size_t held =
      nat > 0 ? nat : genai::MetalQwenModel::routed_expert_bytes(*w, qc);
  if (held == 0) { return 1.0; }
  const size_t run = genai::lm_run_bytes(session(), dir,
                                         run_shape_(booked_contexts()));
  const size_t cache = genai::MetalQwenModel::lm_expert_cache_bytes(
      session(), dir, qc, run, model_limit_bytes_(),
      (size_t)_expert_cache_mb << 20,
      session()->services() ? session()->services()->metal_compute()
                            : nullptr);
  return cache > 0 && cache < held ? (double)cache / (double)held : 1.0;
#else
  return 1.0;
#endif
}

std::string
MultiChatStage::vision_dir_(const std::string& dir) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (!_vision_model.empty()) {
    return resolve_model_dir(session(), _vision_model);
  }
  return genai::DeepseekV41Config::vision_dir(dir);
#else
  (void)dir;
  return {};
#endif
}

// memory_limit_mb less what the stage books beside the model -- the
// vision tower's encode, the attachments' arena, the speculative caches,
// a named drafter's weights -- so the model's own sizing (its expert
// cache) comes after them; 0 where no limit is set. (The run arena is
// inside the model's limit: lm_claims and the loader both count it.)
std::size_t
MultiChatStage::model_limit_bytes_() const
{
  if (_memory_limit_mb <= 0) { return 0; }
  const std::size_t limit = (std::size_t)_memory_limit_mb << 20;
  std::size_t beside = media_launch_bytes() + spec_launch_bytes();
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (!_hf_dir.empty()) {
    // the tower's encode, as lm_claims books it (no limit asked)
    const string dir = resolve_model_dir(session(), _hf_dir);
    for (const auto& c : model_memory::lm_claims(
             session(), dir, id(), run_shape_(booked_contexts()), 0,
             _max_picture_tokens, 0, 0, _ngram_resident, vision_dir_(dir))) {
      string label;
      size_t bytes = 0;
      if (c.kind == model_memory::kScratchKind
          && model_memory::scratch_key_parts(c.key, &label, &bytes)
          && label.rfind("vision:", 0) == 0) {
        beside += bytes;
      }
    }
  }
#endif
  if (spec_allowed_() && !_draft_model.empty()) {
    beside += model_memory::dir_weights_bytes(
        resolve_model_dir(session(), _draft_model));
  }
  constexpr std::size_t kLeast = (std::size_t)64 << 20;
  return limit > beside + kLeast ? limit - beside : kLeast;
}

std::string
MultiChatStage::own_draft_dir_(const std::string& dir) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Muse Glimmer's DFlash 2 drafter: a dflash-*.gguf beside the model's
  // GGUF or in the dflash/ folder there
  if (genai::MetalMuseGlimmerModel::is_muse_gguf(dir)) {
    return genai::MetalMuseGlimmerModel::find_drafter(
        genai::find_gguf_in_dir(dir));
  }
#endif
  (void)dir;
  return {};
}

int
MultiChatStage::most_contexts() const noexcept
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  return _eng ? _eng->most_ctxs : 0;
#else
  return 0;
#endif
}

// What the stage holds and books, by use: the model's weights as the
// plan counts them (an expert cache within its limit), a named
// drafter's, the run arena (every context's state, the page pool, the
// forward's scratch), the vision tower's encode, the attachments, the
// speculative caches; `kv_bytes` what the K/V and state pools grew to.
FlexData
MultiChatStage::memory_figures_() const
{
  FlexData m = FlexData::make_object();
#ifdef VPIPE_BUILD_APPLE_SILICON
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (mgr == nullptr || _hf_dir.empty()) { return m; }
  const string dir = resolve_model_dir(session(), _hf_dir);
  auto mb = [&](string_view k, size_t v) {
    m.as_object().insert_or_assign(k, FlexData::make_int((int64_t)v));
  };
  // every checkpoint the stage claims (a GGUF's model, tower and drafter
  // files are claims of their own), as the plan counts it now
  const string dd = _draft_model.empty()
                        ? string()
                        : resolve_model_dir(session(), _draft_model);
  size_t w = 0, dw = 0;
  for (const auto& [k, b] : standing_weights_()) {
    (!dd.empty() && k == dd ? dw : w) += b;
  }
  mb("weights", w);
  if (!dd.empty()) { mb("draft_weights", dw); }
  mb("run", mgr->declared_scratch(genai::lm_run_label(dir)));
  mb("vision", mgr->declared_scratch("vision:" + id()));
  mb("media", mgr->declared_scratch(media_label(id())));
  mb("spec", mgr->declared_scratch(spec_label(id())));
  if (_eng && _eng->lm) { mb("kv_bytes", _eng->lm->kv_bytes()); }
  mb("limit", (size_t)_memory_limit_mb << 20);
#endif
  return m;
}

// The stage's holdings kept on the manager's books past other launches'
// plans (GenerativeModelManager::hold_standing): a graph on a lane of its
// own keeps running while a picture's graph launches on another, and
// that launch must count what this one holds, as it counts a model kept
// warm. Refreshed as the bookings are revised; dropped when the graph
// stops.
void
MultiChatStage::refresh_standing_() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (mgr == nullptr || _hf_dir.empty()) { return; }
  using H = genai::GenerativeModelManager::StandingHolding;
  const string dir = resolve_model_dir(session(), _hf_dir);
  vector<H> w, a;
  for (auto& [k, b] : standing_weights_()) { w.push_back(H{k, b}); }
  for (const string& l : {genai::lm_run_label(dir), "vision:" + id(),
                          media_label(id()), spec_label(id())}) {
    if (const size_t b = mgr->declared_scratch(l); b > 0) {
      a.push_back(H{l, b});
    }
  }
  mgr->hold_standing("multi-chat:" + id(), std::move(w), std::move(a));
#endif
}

// The checkpoints the stage claims, each at what the plan counts for it
// now (its claims' keys: a folder, or a GGUF's files one by one).
std::vector<std::pair<std::string, std::size_t>>
MultiChatStage::standing_weights_() const
{
  vector<pair<string, size_t>> w;
#ifdef VPIPE_BUILD_APPLE_SILICON
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (mgr == nullptr) { return w; }
  for (const auto& c : declare_resources()) {
    if (c.kind != model_memory::kWeightsKind || c.key.empty()) { continue; }
    bool seen = false;
    for (const auto& h : w) { seen |= h.first == c.key; }
    if (!seen) { w.emplace_back(c.key, mgr->planned_weight_bytes(c.key)); }
  }
#endif
  return w;
}

void
MultiChatStage::drop_standing_() const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  if (auto* mgr = session()
                      ? session()->services()->generative_model_manager()
                      : nullptr) {
    mgr->drop_standing("multi-chat:" + id());
  }
#endif
}

vector<ResourceClaim>
MultiChatStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // The model and what it runs in: the whole page pool, every context
  // the tree and the turns in flight may hold (each its own state), the
  // prefill and decode scratch.
  // Under memory_limit_mb the model holds what the stage's other
  // bookings leave (model_limit_bytes_), its expert cache sized there.
  const string dir = resolve_model_dir(session(), _hf_dir);
  auto out = model_memory::lm_claims(
      session(), dir, id(), run_shape_(booked_contexts()), 0,
      _max_picture_tokens, model_limit_bytes_(),
      (std::size_t)_expert_cache_mb << 20, _ngram_resident,
      vision_dir_(dir));
  for (auto& c : model_memory::scratch_claims(media_label(id()),
                                              media_launch_bytes(), {})) {
    out.push_back(std::move(c));
  }
  if (spec_allowed_() && !_draft_model.empty()) {
    // (a drafter's GGUF booked as served: over, never short)
    for (auto& c : model_memory::weight_claims(
             {resolve_model_dir(session(), _draft_model)})) {
      out.push_back(std::move(c));
    }
  }
  for (auto& c : model_memory::scratch_claims(spec_label(id()),
                                              spec_launch_bytes(), {})) {
    out.push_back(std::move(c));
  }
  return out;
#else
  return {};
#endif
}

Job
MultiChatStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
#ifdef VPIPE_BUILD_APPLE_SILICON
  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (!mgr) {
    session()->error(fmt("MultiChatStage('{}'): no GenerativeModelManager",
                         id()));
    co_return;
  }
  genai::LoadSpec spec;
  spec.hf_dir = resolve_model_dir(session(), _hf_dir);
  spec.compute_dtype = _compute_dtype;
  spec.page_tokens = _page_tokens;
  spec.max_pages = _max_pages;
  if (_ngram_resident) {
    bag::set_flag(spec.extra, genai::load_spec::kNgramResident, true);
  }
  // the host's memory keys, as text-chat passes them
  if (_wire_weights) {
    bag::set_flag(spec.extra, genai::load_spec::kWireWeights, true);
  }
  if (const size_t lim = model_limit_bytes_(); lim > 0) {
    bag::set_integer(spec.extra, genai::load_spec::kMemoryLimitMb,
                     (int64_t)(lim >> 20));
  }
  if (_expert_cache_mb > 0) {
    bag::set_integer(spec.extra, genai::load_spec::kExpertCacheMb,
                     _expert_cache_mb);
  }
  if (_far_memory.is_object()) {
    bag::set(spec.extra, genai::load_spec::kFarMemory, _far_memory);
  }
  if (const string vd = vision_dir_(spec.hf_dir); !vd.empty()) {
    bag::set_text(spec.extra, genai::load_spec::kVisionDir, vd);
  }
  if (spec_allowed_()) {
    if (!_mtp_model.empty()) {
      bag::set_text(spec.extra, genai::load_spec::kMtpDir,
                    resolve_model_dir(session(), _mtp_model));
    } else if (!_draft_model.empty()) {
      bag::set_text(spec.extra, genai::load_spec::kDraftDir,
                    resolve_model_dir(session(), _draft_model));
      bag::set_integer(spec.extra, genai::load_spec::kDraftBits,
                       _draft_bits);
    } else if (_mtp && !own_draft_dir_(spec.hf_dir).empty()) {
      // a drafter the model carries but loads only when asked: the
      // model's own directory named as its MTP drafter
      bag::set_text(spec.extra, genai::load_spec::kMtpDir, spec.hf_dir);
    }
  }
  session()->info(fmt("MultiChatStage('{}'): loading model from '{}' "
                      "(page_tokens={}, max_pages={})", id(), _hf_dir,
                      _page_tokens, _max_pages));
  auto lm = mgr->load(spec);
  if (!lm || !lm->valid()) {
    session()->error(fmt("MultiChatStage('{}'): failed to load model from "
                         "'{}'", id(), _hf_dir));
    co_return;
  }
  lm->request_i8_prefill(_i8_prefill, mgr->launch_epoch(), _i8_prefill_tier);
  auto tpl = genai::make_chat_template(lm->config(), lm->tokenizer(),
                                       _disable_thinking, _reasoning_effort);
  vector<int32_t> probe;
  if (!tpl || !tpl->render_generation_prompt(&probe)) {
    session()->error(fmt("MultiChatStage('{}'): the '{}' chat template "
                         "cannot render conversations message by message "
                         "(ChatML / Qwen families can)", id(),
                         tpl ? string(tpl->family_name())
                             : string("<none>")));
    co_return;
  }
  {
    vector<int32_t> pr;
    const string one = "{}";
    if (_sub_agents && tpl->supports_tools()
        && !tpl->render_tool_results_message(span<const string>(&one, 1),
                                             &pr)) {
      session()->warn(fmt("MultiChatStage('{}'): the '{}' chat template "
                          "keeps a tool round inside the model's turn; "
                          "sub_agents (run_agents) is off for it (a "
                          "request's `agents` still fan out)", id(),
                          tpl->family_name()));
      _sub_agents = false;
    }
  }
  if (_sub_agents && !tpl->supports_tools()) {
    session()->warn(fmt("MultiChatStage('{}'): sub_agents is set but the "
                        "'{}' chat template has no tool calling; the "
                        "model cannot call run_agents (a request's "
                        "`agents` still fan out)", id(),
                        tpl->family_name()));
    _sub_agents = false;
  }
  _eng = make_unique<Engine>();
  _eng->st = this;
  _eng->lm = std::move(lm);
  _eng->base_tpl = std::move(tpl);
  _eng->tpl = _eng->base_tpl.get();
  _eng->cut = _eng->lm->can_branch_at();
  {
    // speculative decoding: a drafter loaded, and wanted
    const string d = _eng->lm->spec_drafter();
    _eng->spec = spec_allowed_() && !d.empty()
                 && (d != genai::spec_decode::kDrafterMtp || _mtp
                     || !_mtp_model.empty());
    // a DFlash drafter: a cache per conversation it drafts for, booked
    // at what one holds (`spec:<id>`)
    const int kept = _eng->spec
        ? std::min(std::max(_max_contexts - 1, 0), kDrafterKeptContexts)
        : 0;
    const size_t one = _eng->lm->set_drafter_contexts(kept);
    // ...and where this stage claimed the drafter by its file, what it
    // holds past that (its scratch, a wider held format)
    size_t over = 0;
    if (_eng->spec && !_draft_model.empty()) {
      const size_t held = _eng->lm->drafter_held_bytes();
      const size_t claimed = model_memory::dir_weights_bytes(
          resolve_model_dir(session(), _draft_model));
      over = held > claimed ? held - claimed : 0;
    }
    mgr->revise_scratch(spec_label(id()),
                        (size_t)kept * one + over +
                            (_eng->spec ? copy_lane_bytes_() : 0));
    if (_eng->spec) {
      _eng->spec_rows = _eng->lm->spec_batch_rows();
      session()->info(fmt("MultiChatStage('{}'): speculative decoding "
                          "with the {} drafter ({})", id(), d,
                          _speculative == "on"
                              ? string("every turn")
                              : _speculative_max_turns > 0
                                    ? fmt("while at most {} turns decode",
                                          _speculative_max_turns)()
                                    : string("auto")));
    } else if (_speculative == "auto" && !spec_allowed_()) {
      session()->info(fmt("MultiChatStage('{}'): no speculative decoding: "
                          "the expert cache holds {:.0f}% of the routed "
                          "experts, and a draft's rows would read more of "
                          "them than it saves (speculative: on to "
                          "speculate anyway)", id(), _expert_share * 100));
    } else if (_speculative == "on") {
      session()->warn(fmt("MultiChatStage('{}'): speculative is on but "
                          "the model has no drafter{}", id(),
                          d.empty() ? string("") : " (mtp is off)"));
    }
  }
  _eng->media_booked = media_launch_bytes();
  {
    Engine& e = *_eng;
    genai::LoadedLanguageModel& m = *e.lm;
    e.mvis = m.metal_vision_encoder();
    e.mgvis = m.metal_gemma4_vision_encoder();
    e.mpix = m.metal_pixtral_vision_encoder();
    e.mds = m.metal_deepseek_v41_vision();
    e.mlfm = m.metal_lfm3_vision();
    e.mtower = m.vision_tower();
    e.mguni = m.gemma4_unified_embedder();
    e.maudio = m.metal_audio_encoder();
    e.mgaudio = m.metal_gemma4_audio_encoder();
    const auto& t = *e.tpl;
    e.image_ok = t.image_pad_token_id() >= 0
                 && (e.mvis || e.mgvis || e.mpix || e.mds || e.mlfm
                     || e.mtower || (e.mguni && e.mguni->has_vision()));
    e.audio_ok = t.audio_pad_token_id() >= 0
                 && (e.maudio || e.mgaudio
                     || (e.mguni && e.mguni->has_audio()));
    e.video_ok = e.image_ok;
    // an earlier turn with attachments is the answered turn's rendering
    // less its generation prompt -- where the template's turns are that
    t.render_generation_prompt(&e.gen_prompt);
    vector<int32_t> a, b;
    t.render_user_turn("x", false, &a);
    (void)t.render_message("user", "x", false, &b);
    b.insert(b.end(), e.gen_prompt.begin(), e.gen_prompt.end());
    e.media_strips = !e.gen_prompt.empty() && a == b;
  }
  _eng->batched = _eng->lm->m_batched_decode_supported();
  genai::LoadedLanguageModel::KvPool pool;
  _eng->paged = _eng->lm->kv_pool(&pool);
  refresh_standing_();
  session()->info(fmt(
      "MultiChatStage('{}'): ready -- {} decode, contexts {} ({}), {}",
      id(), _eng->batched ? "batched" : "one-by-one",
      _eng->cut ? "cut at any token (every layer's state is its pages)"
                : "branched at their ends (a recurrent layer's state "
                  "cannot be cut)",
      _eng->paged ? fmt("{} pages of {} tokens", pool.max_pages,
                        pool.page_tokens)()
                  : string("no page pool: kept by count"),
      _sub_agents ? "sub-agents offered" : "no sub-agent tool"));
  session()->info(fmt(
      "MultiChatStage('{}'): attachments -- pictures {}, sound {}, video "
      "{}{}", id(), _eng->image_ok ? "yes" : "no",
      _eng->audio_ok ? "yes" : "no", _eng->video_ok ? "yes" : "no",
      _eng->image_ok || _eng->audio_ok
          ? (_eng->media_strips ? " (in any user turn)"
                                : " (in the turn being answered)")
          : ""));
#else
  session()->error(fmt("MultiChatStage('{}'): needs an apple-silicon build",
                       id()));
#endif
  co_return;
}

Job
MultiChatStage::process(RuntimeContext& ctx)
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  Engine& e = *_eng;
  if (!e.lm) {
    // no model: refuse what comes, until the inputs end
    while (auto cmd = ctx.try_command()) {
      cmd->fail("the model did not load");
    }
    if (!ctx.iport_connected(0) || ctx.eos(0)) {
      ctx.signal_done();
      co_return;
    }
    auto b = co_await ctx.read(0);
    if (!b) { ctx.signal_done(); }
    co_return;
  }
  if (!_sampler_latched && ctx.num_iports() >= 2 && ctx.iport_connected(1)) {
    auto sb = co_await ctx.read(1);
    _sampler_latched = true;
    bool ok = false;
    const auto p = sampler_params_from_beat(
        sb.get(), session(), "MultiChatStage('" + id() + "')", &ok);
    if (ok) { e.sampler = p; }
  }
  const bool wired = ctx.iport_connected(0);
  for (;;) {
    // ---- what came in ----
    while (wired && ctx.backlog(0) > 0) {
      auto b = co_await ctx.read(0);
      if (!b) { break; }
      auto r = make_shared<Engine::Request>();
      string why;
      const auto* fd = dynamic_cast<const FlexDataPayload*>(b.get());
      if (fd == nullptr || !e.parse(fd->data, r.get(), &why)) {
        e.refuse(r, fd == nullptr ? "a request is a FlexData beat" : why);
        continue;
      }
      e.submit(std::move(r));
    }
    while (auto cmd = ctx.try_command()) {
      const string_view name = cmd->name();
      if (name == "chat") {
        auto r = make_shared<Engine::Request>();
        string why;
        if (!e.parse(cmd->args(), r.get(), &why)) {
          cmd->fail(why);
          continue;
        }
        r->cmd = std::move(cmd);
        e.submit(std::move(r));
      } else if (name == "cancel") {
        FlexData res = FlexData::make_object();
        put(res, "count", FlexData::make_int(
            e.cancel(str_of(cmd->args(), "request"),
                     str_of(cmd->args(), "client"))));
        cmd->reply(std::move(res));
      } else if (name == "contexts") {
        cmd->reply(e.contexts());
      } else if (name == "release") {
        FlexData res = FlexData::make_object();
        put(res, "count", FlexData::make_int(
            e.release(str_of(cmd->args(), "context")) ? 1 : 0));
        cmd->reply(std::move(res));
      } else if (name == "save" || name == "restore") {
        FlexData res;
        string why;
        const FlexData& a = cmd->args();
        const bool ok =
            name == "save"
                ? e.save(str_of(a, "context"), str_of(a, "path"),
                         a.is_object() && a.as_object().contains("release")
                             && a.as_object().at("release").as_bool(false),
                         &res, &why)
                : e.restore(str_of(a, "context"), str_of(a, "path"), &res,
                            &why);
        if (ok) {
          cmd->reply(std::move(res));
        } else {
          cmd->fail(why);
        }
      } else {
        cmd->fail("unknown command");
      }
    }
    if (ctx.stop_requested()) {
      e.stop_all();
      e.out.clear();
      drop_standing_();
      ctx.signal_done();
      co_return;
    }
    // ---- work ----
    if (!e.idle()) { e.pass(); }
    for (auto& [port, d] : e.out) {
      co_await ctx.write(port, make_payload<FlexDataPayload>(std::move(d)));
    }
    e.out.clear();
    if (!e.idle()) { continue; }
    if (wired && ctx.eos(0)) {
      drop_standing_();
      ctx.signal_done();
      co_return;
    }
    vector<unsigned> ports;
    if (wired && !ctx.eos(0)) { ports.push_back(0); }
    co_await ctx.read_any(std::move(ports), true);
    if (!ctx.has_commands() && !wired) {
      drop_standing_();
      ctx.signal_done();
      co_return;
    }
  }
#else
  (void)ctx;
  ctx.signal_done();
  co_return;
#endif
}

}  // namespace vpipe
