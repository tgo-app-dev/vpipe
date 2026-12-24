#include "stages/text-chat-stage.h"

#include "common/beat-payload-intf.h"
#include "common/temp-root.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/media-decode.h"
#include "common/media-line.h"
#include "common/text-stream-chunk.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"
#include "stages/model-memory-host.h"
#include "stages/model-registry.h"
#include "stages/sampler-spec.h"

#ifdef VPIPE_BUILD_APPLE_SILICON
#include "generative-models/chat-template.h"
#include "generative-models/i8-prefill-tier.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/gemma4/gemma4-unified-embedder.h"
#include "generative-models/gemma4/metal-gemma4-audio.h"
#include "generative-models/gemma4/metal-gemma4-vision.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/mistral3/metal-pixtral-vision.h"
#include "generative-models/deepseek-v41/deepseek-v41-config.h"
#include "generative-models/deepseek-v41/metal-deepseek-v41-model-exec.h"
#include "generative-models/deepseek-v41/metal-deepseek-v41-vision.h"
#include "generative-models/inkling2/metal-inkling2-model.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/lfm3/metal-lfm3-vision.h"
#include "generative-models/lm-vision-tower.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/model-loader.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/qwen3/metal-audio-encoder.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/qwen3/metal-qwen-vision.h"
#include "generative-models/shared/dflash-drafter.h"
#include "generative-models/shared/mcp/python-sandbox.h"
#include "generative-models/shared/mcp/shell-tool.h"
#include "generative-models/token-muxer.h"
#include "generative-models/tokenizer.h"
#include "generative-models/tokenizer-stream.h"
#endif
#ifdef VPIPE_BUILD_APPLE_SILICON
#include <cstdlib>   // setenv (metal backend selection)
#endif

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <utility>
#include <span>
#include <vector>

#include <cstdlib>   // mkdtemp
#include <unistd.h>

using namespace std;

namespace vpipe {

namespace {

// ---- a CONVERSATION beat (see the header) -------------------------------

struct ConvMessage {
  string role;      // system | user | assistant | tool
  string content;
  string name;      // a tool message's tool, when given
};

struct Conversation {
  bool                on = false;
  vector<ConvMessage> messages;
  string              tools_json;   // one function spec a line; "" none
  string              key;          // the context's key; "" the stage's
  string              dir;          // where it is saved; "" nowhere
  int                 max_new_tokens = 0;
};

// What a message is, for matching a kept context against the messages a
// beat brings: FNV-1a over its role, name and text. An assistant
// message matches the reply the stage decoded only when the host hands
// it back exactly as out-port 0's `text` gave it.
uint64_t
message_digest(const ConvMessage& m)
{
  uint64_t h = 1469598103934665603ull;
  auto mix = [&h](string_view s) {
    for (unsigned char c : s) {
      h ^= c;
      h *= 1099511628211ull;
    }
    h ^= 0xff;
    h *= 1099511628211ull;
  };
  mix(m.role);
  mix(m.name);
  mix(m.content);
  return h;
}

#ifdef VPIPE_BUILD_APPLE_SILICON
// What frames a conversation without being one of its messages: the
// tools its system turn advertises, and the family's own system and
// generation turns as this stage renders them (the reasoning
// instruction; the empty thinking block of a template with thinking
// off). It LEADS the digests a kept context holds, so a context made
// under another frame -- the host changed its tools, the stage's
// thinking mode was toggled -- is not reused for this one.
uint64_t
setup_digest(const genai::ChatTemplate& tpl, const string& tools_json)
{
  vector<int32_t> ids;
  // With no system message: the tools turn, or the reasoning turn alone
  // (render_system_message renders a conversation's message, an empty
  // one too).
  if (!tools_json.empty()) {
    (void)tpl.render_system_message(string_view(), tools_json,
                                    /*is_first_turn=*/true, &ids);
  } else {
    (void)tpl.render_reasoning_system_turn(&ids);
  }
  (void)tpl.render_generation_prompt(&ids);
  ConvMessage m;
  m.role = "setup";
  m.name = string(tpl.family_name());
  m.content.assign(reinterpret_cast<const char*>(ids.data()),
                   ids.size() * sizeof(int32_t));
  return message_digest(m);
}
#endif

// A kept context's meta: the setup's digest (setup_digest), then the
// digests of the messages it holds.
constexpr string_view kConvMetaHead = "conversation/2";

string
digests_meta(const vector<uint64_t>& d)
{
  string s(kConvMetaHead);
  char buf[24];
  for (uint64_t x : d) {
    std::snprintf(buf, sizeof buf, "\n%016llx",
                  static_cast<unsigned long long>(x));
    s += buf;
  }
  return s;
}

bool
parse_digests_meta(string_view meta, vector<uint64_t>* out)
{
  out->clear();
  if (meta.substr(0, kConvMetaHead.size()) != kConvMetaHead) {
    return false;
  }
  size_t p = kConvMetaHead.size();
  while (p < meta.size()) {
    if (meta[p] != '\n' || p + 17 > meta.size()) { return false; }
    uint64_t v = 0;
    for (size_t i = p + 1; i < p + 17; ++i) {
      const char c = meta[i];
      v <<= 4;
      if (c >= '0' && c <= '9') {
        v |= (uint64_t)(c - '0');
      } else if (c >= 'a' && c <= 'f') {
        v |= (uint64_t)(c - 'a' + 10);
      } else {
        return false;
      }
    }
    out->push_back(v);
    p += 17;
  }
  return true;
}

// Where a keyed context is saved in its host's folder: the key, kept to
// characters any file system takes.
string
context_file(const string& dir, const string& key)
{
  string name;
  for (char c : key) {
    const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
        || (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
    name += ok ? c : '_';
  }
  if (name.empty() || name.front() == '.') { name = "context" + name; }
  return (std::filesystem::path(dir) / (name + ".vctx")).string();
}

// The beat's object read: false (with *why) when it is not a
// conversation this stage can take.
bool
parse_conversation(const FlexData& d, Conversation* c, string* why)
{
  const auto o = d.as_object();
  if (!o.contains("messages")) {
    *why = "an object beat needs \"messages\"";
    return false;
  }
  const FlexData msgs = o.at("messages");
  if (!msgs.is_array() || msgs.as_array().empty()) {
    *why = "\"messages\" must be a non-empty array";
    return false;
  }
  const auto ma = msgs.as_array();
  for (size_t i = 0; i < ma.size(); ++i) {
    const FlexData m = ma[i];
    if (!m.is_object()) {
      *why = "each message must be an object";
      return false;
    }
    const auto mo = m.as_object();
    ConvMessage cm;
    if (mo.contains("role")) { cm.role = string(mo.at("role").as_string()); }
    if (mo.contains("content")) {
      cm.content = string(mo.at("content").as_string());
    }
    if (mo.contains("name")) { cm.name = string(mo.at("name").as_string()); }
    if (cm.role != "system" && cm.role != "user" && cm.role != "assistant"
        && cm.role != "tool") {
      *why = "a message's role must be system, user, assistant or tool, "
             "not '" + cm.role + "'";
      return false;
    }
    c->messages.push_back(std::move(cm));
  }
  const string& last = c->messages.back().role;
  if (last != "user" && last != "tool") {
    *why = "the last message must be the user's or a tool's: the reply "
           "comes after it";
    return false;
  }
  if (o.contains("tools")) {
    const FlexData tools = o.at("tools");
    if (!tools.is_array()) {
      *why = "\"tools\" must be an array";
      return false;
    }
    const auto ta = tools.as_array();
    for (size_t i = 0; i < ta.size(); ++i) {
      const FlexData t = ta[i];
      if (!t.is_object() || !t.as_object().contains("name")) {
        *why = "each tool must be an object with a \"name\"";
        return false;
      }
      // The OpenAI / Hermes function shape Qwen was trained on.
      const auto to = t.as_object();
      FlexData fn = FlexData::make_object();
      {
        auto f = fn.as_object();
        f.insert("name", to.at("name"));
        if (to.contains("description")) {
          f.insert("description", to.at("description"));
        }
        f.insert("parameters", to.contains("parameters")
                                   ? to.at("parameters")
                                   : FlexData::make_object());
      }
      FlexData spec = FlexData::make_object();
      {
        auto so = spec.as_object();
        so.insert("type", FlexData::make_string("function"));
        so.insert("function", std::move(fn));
      }
      if (!c->tools_json.empty()) { c->tools_json += "\n"; }
      c->tools_json += spec.to_json();
    }
  }
  if (o.contains("context")) { c->key = string(o.at("context").as_string()); }
  if (o.contains("context_dir")) {
    c->dir = string(o.at("context_dir").as_string());
  }
  if (o.contains("max_new_tokens")) {
    c->max_new_tokens = (int)o.at("max_new_tokens").as_int(0);
  }
  c->on = true;
  return true;
}

// The reply less its tool-call blocks: what it says in words.
string
reply_words(const string& text, string_view open, string_view close)
{
  string out;
  size_t p = 0;
  while (p < text.size()) {
    const size_t a = open.empty() ? string::npos : text.find(open, p);
    if (a == string::npos) {
      out += text.substr(p);
      break;
    }
    out += text.substr(p, a - p);
    const size_t b = text.find(close, a + open.size());
    if (b == string::npos) { break; }
    p = b + close.size();
  }
  const size_t s = out.find_first_not_of(" \t\r\n");
  if (s == string::npos) { return {}; }
  const size_t e = out.find_last_not_of(" \t\r\n");
  return out.substr(s, e - s + 1);
}

}  // namespace

#ifdef VPIPE_BUILD_APPLE_SILICON
namespace {

// One encoded media attachment of a media-line turn, in chunk order.
// Vision towers hand back native-f16 GPU rows (`embeddings`); the
// gemma4_unified embedder and every audio tower hand back host-f32
// rows (`embeddings_host`). TokenRef borrows whichever is set.
struct MediaItem {
  genai::MediaChunk::Kind     kind = genai::MediaChunk::Kind::Image;
  metal_compute::SharedBuffer embeddings;        // native f16
  std::vector<float>          embeddings_host;   // host f32
  int n_tokens = 0;
  int mh       = 0;   // post-merger grid (images; mROPE)
  int mw       = 0;
};

// Encode one decoded RGB image through whichever vision tower the LM
// carries. Tower priority mirrors visual-qa (gemma-4 e4b tower, then
// the encoder-less 12B unified embedder, then the Qwen metal tower);
// the Pixtral tower is its family's only one.
optional<MediaItem>
encode_image_item_(genai::MetalQwenVisionEncoder*    mvis,
                   genai::MetalGemma4VisionEncoder*  mgvis,
                   genai::Gemma4UnifiedEmbedder*     mguni,
                   genai::MetalPixtralVisionEncoder* mpix,
                   genai::MetalDeepseekV41Vision*    mds,
                   genai::MetalLfm3VisionEncoder*    mlfm,
                   genai::LmVisionTower*             tower,
                   const uint8_t*                    rgb,
                   int                               H,
                   int                               W,
                   int                               max_tokens)
{
  MediaItem m;
  m.kind = genai::MediaChunk::Kind::Image;
  // `max_tokens` (> 0) as pixels for the towers that take a pixel bound:
  // a token covers a cell of `cell` pixels a side.
  auto bound = [max_tokens](std::int64_t cell) -> std::int64_t {
    return max_tokens > 0 ? (std::int64_t)max_tokens * cell * cell : 0;
  };
  if (tower) {
    // A tower behind the generic interface: one f16 row a placeholder.
    auto r = tower->encode(rgb, H, W, bound(tower->cell_pixels()));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mlfm) {
    // LFM3-VL: one row an <|image|> placeholder (f16), 1-D positions;
    // the processor's own pixel bounds, under max_tokens' area.
    auto r = mlfm->encode(
        rgb, H, W,
        bound((std::int64_t)mlfm->config().patch * mlfm->config().merge));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mds) {
    // DeepSeek-V4.1: the image's whole span (start, cells and row breaks,
    // end) as host rows; 1-D positions.
    auto r            = mds->encode(rgb, H, W);
    m.embeddings_host = std::move(r.rows);
    m.n_tokens        = r.n_tokens;
    m.mh              = r.grid_h;
    m.mw              = r.grid_w;
  } else if (mpix) {
    // Rows include the image's [IMG_BREAK] / [IMG_END] rows; the grid
    // is informational (1-D RoPE family).
    auto r = mpix->encode(rgb, H, W, max_tokens > 0 ? max_tokens : -1);
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mgvis) {
    // Its budget is what a picture is scaled TO, up as well as down: held
    // to the still budget, so the bound never grows a picture.
    const int still = mgvis->config().out_length;
    auto r = mgvis->encode(
        rgb, H, W, max_tokens > 0 ? std::min(max_tokens, still) : -1);
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h;
    m.mw         = r.grid_w;
  } else if (mguni && mguni->has_vision()) {
    auto r = mguni->encode_image(rgb, H, W);
    if (!r) {
      return nullopt;
    }
    m.n_tokens        = r->n_tokens;
    m.mh              = r->grid_h;
    m.mw              = r->grid_w;
    m.embeddings_host = std::move(r->rows);
  } else if (mvis) {
    // The Qwen metal tower reports the PRE-merger patch grid.
    const int S  = std::max(1, mvis->config().spatial_merge);
    auto      r  = mvis->encode(
        rgb, H, W, bound((std::int64_t)mvis->config().patch_size * S));
    m.embeddings = std::move(r.embeddings);
    m.n_tokens   = r.n_tokens;
    m.mh         = r.grid_h / S;
    m.mw         = r.grid_w / S;
  } else {
    return nullopt;
  }
  if (m.n_tokens <= 0
      || (m.embeddings.empty() && m.embeddings_host.empty())) {
    return nullopt;
  }
  return m;
}

// Encode one decoded mono-f32 PCM clip through whichever audio tower
// the LM carries. All towers expect 16 kHz.
optional<MediaItem>
encode_audio_item_(genai::MetalAudioEncoder*       ma,
                   genai::MetalGemma4AudioEncoder* mga,
                   genai::Gemma4UnifiedEmbedder*   mguni,
                   const float*                    pcm,
                   size_t                          n_samples,
                   int                             sample_rate)
{
  MediaItem m;
  m.kind = genai::MediaChunk::Kind::Audio;
  if (mga) {
    auto r            = mga->encode(pcm, n_samples, sample_rate);
    m.embeddings_host = std::move(r.embeddings);
    m.n_tokens        = r.n_tokens;
  } else if (mguni && mguni->has_audio()) {
    auto r = mguni->encode_audio(pcm, n_samples);
    if (!r) {
      return nullopt;
    }
    m.embeddings_host = std::move(r->rows);
    m.n_tokens        = r->n_tokens;
  } else if (ma) {
    auto r            = ma->encode(pcm, n_samples, sample_rate);
    m.embeddings_host = std::move(r.embeddings);
    m.n_tokens        = r.n_tokens;
  } else {
    return nullopt;
  }
  if (m.n_tokens <= 0 || m.embeddings_host.empty()) {
    return nullopt;
  }
  return m;
}

}  // namespace
#endif

TextChatStage::TextChatStage(const SessionContextIntf* s,
                             string                    id,
                             vector<InEdge>            iports,
                             FlexData                  config)
  : TypedStage<TextChatStage>(s, std::move(id), std::move(iports),
                              std::move(config))
{
  // Construction must succeed for any config (see Stage::fail_config):
  // a stage must construct so a graph can be built/edited before
  // required fields are supplied. Config problems are recorded via
  // fail_config (first message wins) and deferred to launch.
  // Scalar attribute defaults live in kSpec.attrs; attr_* resolves the
  // configured value else that default.
  _hf_dir        = attr_str("hf_dir");
  _mtp_model     = attr_str("mtp_model");
  _vision_model  = attr_str("vision_model");
  _draft_model   = attr_str("draft_model");
  _draft_block   = static_cast<int>(attr_int("draft_block_size"));
  _draft_bits    = static_cast<int>(attr_int("draft_bits"));
  if (_draft_block < 0 || _draft_block == 1) {
    fail_config(fmt("TextChatStage('{}'): draft_block_size must be 0 "
                    "(adaptive) or >= 2 (got {})", this->id(), _draft_block));
  }
  if (_draft_bits != 0 && _draft_bits != 4 && _draft_bits != 8) {
    fail_config(fmt("TextChatStage('{}'): draft_bits must be 0, 4 or 8 "
                    "(got {})", this->id(), _draft_bits));
  }
  _keep_loaded   = attr_real("keep_loaded");
  _wire_weights  = attr_bool("wire_weights");
  _memory_limit_mb = attr_int("memory_limit_mb");
  if (_memory_limit_mb < 0) {
    fail_config(fmt("TextChatStage('{}'): memory_limit_mb must be 0 (none) "
                    "or more (got {})", this->id(), _memory_limit_mb));
  }
  _expert_cache_mb = attr_int("expert_cache_mb");
  if (_expert_cache_mb < 0) {
    fail_config(fmt("TextChatStage('{}'): expert_cache_mb must be 0 (the "
                    "model's own) or more (got {})", this->id(),
                    _expert_cache_mb));
  }
  _ngram_resident = attr_bool("ngram_resident");
  _max_picture_tokens = static_cast<int>(attr_int("max_picture_tokens"));
  // Below 256 a tower's own floors (a whole cell on a thin side, Qwen's
  // min_pixels) can pass the bound and the booking; refused there.
  if (_max_picture_tokens < 0 ||
      (_max_picture_tokens > 0 && _max_picture_tokens < 256)) {
    fail_config(fmt("TextChatStage('{}'): max_picture_tokens must be 0 "
                    "(the checkpoint's own bound) or 256 or more (got {})",
                    this->id(), _max_picture_tokens));
  }
  if (this->config().is_object() &&
      this->config().as_object().contains("far_memory")) {
    _far_memory = this->config().as_object().at("far_memory");
  }
  _compute_dtype = attr_str("compute_dtype");
  _page_tokens   = static_cast<int>(attr_int("page_tokens"));
  {
    int64_t v = attr_int("max_pages");
    if (v < 1) {
      fail_config(fmt(
          "TextChatStage('{}'): max_pages must be >= 1 (got {})",
          this->id(), v));
    }
    _max_pages = static_cast<uint32_t>(v);
  }
  {
    int64_t v = attr_int("max_new_tokens");
    if (v < 1) {
      fail_config(fmt(
          "TextChatStage('{}'): max_new_tokens must be >= 1 "
          "(got {})", this->id(), v));
    }
    _max_new_tokens = static_cast<int>(v);
  }
  // Validated here rather than silently downgraded: an unrecognised
  // effort renders as no instruction, which looks exactly like the
  // default and would hide the typo for the life of the pipeline.
  _reasoning_effort = attr_str("reasoning_effort");
  // (Qwen3.8 takes xhigh / medium / low; Qwen4 xhigh / high / low / off.)
  if (!_reasoning_effort.empty() && _reasoning_effort != "xhigh"
      && _reasoning_effort != "high" && _reasoning_effort != "medium"
      && _reasoning_effort != "low" && _reasoning_effort != "off") {
    fail_config(fmt(
        "TextChatStage('{}'): reasoning_effort must be \"xhigh\", "
        "\"high\", \"medium\", \"low\" or \"off\" (got '{}')",
        this->id(), _reasoning_effort));
  }
  _enable_tools = attr_bool("enable_tools");
  _enable_python_tool = attr_bool("enable_python_tool");
  _enable_file_tools = attr_bool("enable_file_tools");
  _enable_shell_tool = attr_bool("enable_shell_tool");
  _file_sandbox_dir = attr_str("file_sandbox_dir");
  _file_sandbox_mode = attr_str("file_sandbox");
  _enable_web_tools = attr_bool("enable_web_tools");
  _web_allow_private = attr_bool("web_allow_private");
  _allow_system_temp = attr_bool("allow_system_temp");
  _stream_answer_only = attr_bool("stream_answer_only");
  _stream_words = static_cast<int>(
      std::max<int64_t>(0, attr_int("stream_words")));
  _stream_speed = attr_bool("stream_speed");

  // disable_thinking is tri-state (unset = family default), with no flat
  // ConfigKey form, so it's read from the config object directly.
  const FlexData& cfg = this->config();
  if (cfg.is_object()) {
    auto root = cfg.as_object();
    if (root.contains("disable_thinking")) {
      _disable_thinking = root.at("disable_thinking").as_bool(false);
    }
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // Sampling is programmed by a `sampler-select` stage on the OPTIONAL
  // sampler iport, latched on the first turn. Unwired => _sampler_params
  // stays at its defaults, which are argmax (text-chat's historical
  // default).
  // MTP speculative-decode head (metal path only): engaged when the loaded
  // model carries one (Qwen3.5-OptiQ / GGUF NextN). Token-exact vs the
  // standard decode path, so this is a perf-only switch; default on, set
  // false to force the pdecode loop.
  _mtp_enabled = attr_bool("mtp");
  _i8_prefill = attr_bool("i8_prefill");
  {
    const std::string t = attr_str("i8_prefill_tier");
    _i8_prefill_tier = t.empty() ? genai::i8_prefill_tier::kDefault
                                 : genai::i8_prefill_tier::parse(t);
    if (_i8_prefill_tier < 0) {
      _i8_prefill_tier = genai::i8_prefill_tier::kDefault;
      fail_config(fmt("TextChatStage('{}'): i8_prefill_tier must be "
                      "'accurate', 'fast', 'token' or 'token_plain' "
                      "(got '{}')", this->id(), t));
    }
  }
  // Prefix-seed the MTP drafter's KV (decode- vs prefill-throughput tradeoff).
  // Default on for chat; applied to the LM at launch (only when MTP is used).
  _mtp_prefix_seed = attr_bool("mtp_prefix_seed");
#endif

  if (_hf_dir.empty()) {
    fail_config(fmt(
        "TextChatStage('{}'): config.hf_dir is required (non-empty "
        "string)", this->id()));
  }

  // Always allocate the per-turn FlexData oport. If the user wires
  // nothing downstream, the runtime allocates an OportBuffer with no
  // cursors and writes are silently dropped, so existing pipelines
  // that treated this as a sink continue to work unchanged.
  allocate_oports(spec().oports.size());
}

namespace {
// The compute precisions the LM loader accepts, for the editor's
// dropdown; the loader stays the authority.
constexpr SpecExtra kComputeDtypeChoices[] = {
  {spec_key::kChoices, "bf16,f16,f32"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "hf_dir", .type = ConfigType::String, .required = true,
   .doc = "model: a models-DB key (registered by model-fetch) or an "
          "HF-style model dir; a DB key wins over a same-named path",
   .suggest_db = kModelRegistryDb,
   // text-chat is a text->text LM: the model must accept text and emit
   // text (so the browser hides ASR/image/audio-out models).
   .need_inputs = "text", .need_outputs = "text"},
  {.key = "compute_dtype", .type = ConfigType::String,
   .doc = "bf16 | f16 | f32", .def_str = "bf16",
   .extra = kComputeDtypeChoices},
  {.key = "page_tokens", .type = ConfigType::Int,
   .doc = "ContextManager K/V page size", .def_int = 512},
  {.key = "max_pages", .type = ConfigType::Int,
   .doc = "per-LM page pool capacity (>= 1)", .def_int = 64},
  {.key = "max_new_tokens", .type = ConfigType::Int,
   .doc = "per-turn generation budget (>= 1)", .def_int = 1024},
  {.key = "disable_thinking", .type = ConfigType::Bool,
   .doc = "override chat-template thinking default", .def_bool = false},
  {.key = "reasoning_effort", .type = ConfigType::String,
   .doc = "how much thinking to ask the model for. Qwen3.8: \"xhigh\", "
          "\"medium\" or \"low\" -- its chat-template control "
          "prepends an instruction paragraph to the system turn (merged "
          "into the tools turn when tools are on), verbatim from the "
          "published template; \"medium\" is the un-instructed "
          "rendering, so it emits nothing, and is the default here (the "
          "reference's own is \"xhigh\"). Qwen4: \"xhigh\", \"high\" "
          "(the default, as the reference's), \"low\" or \"off\" -- "
          "its protocol's \"Reasoning effort is set to ...\" system "
          "turn; \"off\" is thinking off, and disable_thinking reads as "
          "\"off\" there. Ignored, with a warning, when thinking is off "
          "or the checkpoint's template has no such control (Qwen3.5 / "
          "3.6)",
   .def_str = ""},
  {.key = "enable_tools", .type = ConfigType::Bool,
   .doc = "enable MCP tool calling: advertise the built-in tools "
          "(get_current_time) and run any <tool_call> the model emits, "
          "feeding results back for another decode round (ChatML/Qwen "
          "families only)", .def_bool = false},
  {.key = "enable_python_tool", .type = ConfigType::Bool,
   .doc = "add a sandboxed `run_python` tool (seatbelt: no network, "
          "ephemeral scratch fs, home reads blocked, cpu/time limits). "
          "Independent opt-in; either tool flag activates the tool loop. "
          "Executes model-written code -- enable deliberately",
   .def_bool = false},
  {.key = "enable_file_tools", .type = ConfigType::Bool,
   .doc = "add confined read_file / write_file / list_files tools rooted "
          "at file_sandbox_dir (paths cannot escape the root). Any tool "
          "flag activates the tool loop", .def_bool = false},
  {.key = "file_sandbox_dir", .type = ConfigType::String,
   .doc = "explicit workspace root for the file/shell tools; overrides "
          "file_sandbox when set. Empty => use the file_sandbox mode",
   .def_str = ""},
  {.key = "file_sandbox", .type = ConfigType::String,
   .doc = "file/shell tool workspace when file_sandbox_dir is unset: "
          "'per-chat' (an ephemeral per-stage temp dir, wiped at teardown "
          "-- the default) or 'persistent' (the session sandbox root, "
          "$CWD/sandbox, kept across chats)",
   .def_str = "per-chat"},
  {.key = "enable_shell_tool", .type = ConfigType::Bool,
   .doc = "add a sandboxed `run_shell` tool (seatbelt: no network, writes "
          "confined to the file_sandbox_dir workspace, home reads blocked, "
          "cpu/time limits). Shares the workspace with the file tools. "
          "Runs model-written commands -- enable deliberately",
   .def_bool = false},
  {.key = "enable_web_tools", .type = ConfigType::Bool,
   .doc = "add fetch_url / scrape_page tools (http/https GET; SSRF-"
          "guarded: private/localhost targets refused). Any tool flag "
          "activates the tool loop", .def_bool = false},
  {.key = "web_allow_private", .type = ConfigType::Bool,
   .doc = "allow the web tools to reach private/localhost addresses "
          "(disables the SSRF guard) -- for trusted local use only",
   .def_bool = false},
  {.key = "allow_system_temp", .type = ConfigType::Bool,
   .doc = "let the sandboxed run_shell / run_python tools use the per-user "
          "system temp (macOS Darwin temp) as $TMPDIR + a writable root. "
          "Default false confines ALL temp under the workspace/CWD; enable so "
          "tools that hardcode the system temp and ignore $TMPDIR (e.g. the "
          "macOS `mktemp` CLI) work, at the cost of temp files landing outside "
          "the launch CWD",
   .def_bool = false},
  {.key = "stream_answer_only", .type = ConfigType::Bool,
   .doc = "fold reasoning (<think>) and tool-call blocks OUT of the "
          "streaming out-port (index 1) so a speaking consumer (e.g. "
          "text-to-speech) voices only the answer; out-port 0 still "
          "carries the full reply",
   .def_bool = false},
  {.key = "stream_words", .type = ConfigType::Int,
   .doc = "the streaming out-port's (index 1) chunk: flushed at a "
          "sentence/clause punctuation past this many words (hard cap 3x, "
          "at least 60) -- speakable units for text-to-speech; 0 flushes "
          "every decoded piece as it comes, for a reader watching the "
          "reply being written",
   .def_int = 20},
  {.key = "stream_speed", .type = ConfigType::Bool,
   .doc = "each streaming out-port (index 1) beat carries `speed`: "
          "{phase: prefill | decode, prefill_tps -- the last prefill "
          "piece's tokens a second (the prompt whole where the model reads "
          "it in one forward) -- prefill_tokens (that piece's), "
          "prefill_done / prefill_total (the prompt so far), decode_tps -- "
          "over the last 128 tokens decoded, or the round's so far when it "
          "has fewer -- decoded (the round's tokens)}; a prompt being read "
          "sends beats of no text, one a piece, and so does a decode that "
          "sends nothing else for 250 ms (reasoning or a tool call folded "
          "out by stream_answer_only, words gathering for stream_words). "
          "A reader's meter",
   .def_bool = false},
  {.key = "mtp", .type = ConfigType::Bool,
   .doc = "use the MTP speculative-decode head when the model carries one "
          "(token-exact; perf only); false forces the standard decode path",
   .def_bool = true},
  {.key = "wire_weights", .type = ConfigType::Bool,
   .doc = "wire (mlock) the model's buffers as they are allocated, so the "
          "OS compressor never takes the weights mid-read: on a box short "
          "of free memory the first forward otherwise spends tens of "
          "seconds bringing them back. The GPU wires them at first use "
          "anyway; charged to the wired pool",
   .def_bool = true},
  {.key = "memory_limit_mb", .type = ConfigType::Int,
   .doc = "the most the model may hold in all, MB -- its weights as held, "
          "an expert cache, a conversation's state and working memory: a "
          "Mixture of Experts whose routed experts can live in a cache "
          "(DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next) sizes the cache within "
          "it, the rest of the box left to other models; DeepSeek's DSpark "
          "head loads only where every expert is resident within it. A "
          "dense model loads whole regardless. A model kept warm is handed "
          "over at the size it was loaded at. 0: the box's memory",
   .def_int = 0},
  {.key = "expert_cache_mb", .type = ConfigType::Int,
   .doc = "the routed experts' cache of a Mixture of Experts whose experts "
          "can live in one (DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next), MB: "
          "at most this, within memory_limit_mb -- a Qwen MoE's within the "
          "larger of its own sizing and the GPU's working set beside the "
          "rest, DeepSeek's within its own sizing. Smaller leaves room "
          "for a longer context and for the models beside it; larger "
          "decodes faster, fewer experts read "
          "from disk. Every expert stays resident only where all of them "
          "fit within it (DeepSeek's DSpark head with them). A dense model "
          "ignores it; a model kept warm is handed over at the size it "
          "was loaded at. 0: the model's own sizing",
   .def_int = 0},
  {.key = "ngram_resident", .type = ConfigType::Bool,
   .doc = "a model with an n-gram embedding table read by row from disk "
          "(Qwen3.8-Flash-Next's and Qwen4's -- a GGUF's table file too "
          "-- tens of GB) holds it in memory instead: "
          "filled after the load, so loading takes no longer, and a "
          "prompt's rows then come from memory -- the first part of a "
          "long prompt no longer waits on a few hundred thousand disk "
          "reads. Taken only where the model with every expert resident "
          "and the table fit (within memory_limit_mb and expert_cache_mb "
          "too); otherwise the rows are read from disk. Every other model "
          "ignores it; a model kept warm is handed over as it was loaded. "
          "false: from disk",
   .def_bool = false},
  {.key = "far_memory", .type = ConfigType::Object, .required = false,
   .doc = "another machine's memory lent to a Mixture of Experts' expert "
          "cache (generative-models/far-memory.h): {\"transport\": the "
          "name a plugin registered, \"params\": its own bag, passed "
          "through}. The experts selected most often after those the "
          "cache holds are kept there and read back over the link instead "
          "of from disk. One that does not open is said; the model loads "
          "without it. A dense model ignores it; a model kept warm is "
          "handed over as it was loaded"},
  {.key = "keep_loaded", .type = ConfigType::Real,
   .doc = "seconds to keep the model loaded after this stage lets it go "
          "(its graph unloaded): a chat that runs a graph per request "
          "gets it back with no read and no warmup. Renewed after each "
          "reply; released sooner when a launch needs other weights. 0 "
          "unloads it with the graph",
   .def_real = 0.0},
  {.key = "mtp_model", .type = ConfigType::String,
   .doc = "a separate MTP drafter to decode with (a models-DB key or a "
          "directory holding its model.safetensors): the draft head a "
          "model's conversion dropped -- mlx-community's Qwen3.8-27B-MTP-"
          "4bit beside its Qwen3.8-27B-4bit. Empty: the head the model's "
          "own directory carries, if any",
   .def_str = "", .suggest_db = kModelRegistryDb},
  {.key = "vision_model", .type = ConfigType::String, .required = false,
   .doc = "a vision tower a checkpoint does not carry (a models-DB key or "
          "a directory): a DeepSeek-V4.1 GGUF's, the release's ViT, "
          "aligner and image markers with its config.json "
          "(deepseek-ai/DeepSeek-V4.1-Flash-1017-vision). Empty: one "
          "beside the checkpoint, if any",
   .def_str = "", .suggest_db = kModelRegistryDb},
  {.key = "max_picture_tokens", .type = ConfigType::Int,
   .doc = "each picture's vision tokens at most: a larger picture is "
          "resized under it, its shape kept, before its tower reads it -- "
          "and the plan books the tower's encode at that size, not at the "
          "checkpoint's largest picture (a Qwen tower's 16.7 MP, ~5.3 GB "
          "of scratch: 4096 tokens, ~4 MP, books ~1.3 GB), leaving the "
          "rest to the model's expert cache and its peers. Qwen, LFM3-VL, "
          "Inkling, Pixtral and Gemma-4 towers (Gemma-4's at most its own "
          "still budget); DeepSeek-V4.1's and Gemma-4 12B unified's read a "
          "picture at its own size. Exact from 256: 0 the checkpoint's own "
          "bound, 1-255 refused",
   .def_int = 0},
  {.key = "draft_model", .type = ConfigType::String,
   .doc = "a DFlash / DFlash 2 block drafter to decode with (a models-DB "
          "key or its directory): a small model that drafts a block of "
          "tokens from the target's hidden states, which the model then "
          "verifies in one forward -- incoai's Qwen3.8-27B-DFlash2 for "
          "mlx-community's Qwen3.8-27B-4bit, its Qwen3.8-Flash-Next-"
          "DFlash2 for Qwen3.8-Flash-Next, RadixArk's Qwen4-35B-A3B-"
          "Dflash2 for Qwen4-35B-A3B. Greedy output is the model's "
          "own (sampled: its own per-slot samples); perf only. Takes over "
          "from mtp when set. Empty: none",
   .def_str = "", .suggest_db = kModelRegistryDb},
  {.key = "draft_block_size", .type = ConfigType::Int,
   .doc = "tokens a DFlash round verifies (the anchor + drafts, 2 up to "
          "the drafter's trained block). 0 (default) adapts it: each "
          "size's measured round time against the drafts it gets "
          "accepted -- on a GPU without matrix cores a short block wins, "
          "since verifying a row costs nearly a decode step there",
   .def_int = 0},
  {.key = "draft_bits", .type = ConfigType::Int,
   .doc = "the DFlash drafter's in-memory precision: 8 (default) or 4 -- "
          "affine group-64, quantized at load; 4 halves its memory and "
          "draft time for slightly fewer accepted drafts -- or 0 for its "
          "stored bf16",
   .def_int = 8},
  {.key = "mtp_prefix_seed", .type = ConfigType::Bool,
   .doc = "seed the MTP drafter's KV with the prompt at decode start: higher "
          "draft acceptance / decode throughput for a small extra prefill "
          "cost (token-exact; perf only). Default on (chat is decode-bound); "
          "set false to favor prefill throughput. No effect unless mtp is on.",
   .def_bool = true},
  {.key = "i8_prefill", .type = ConfigType::Bool,
   .doc = "accelerated mode (LOSSY): dynamic-int8 prefill GEMMs from 1024 "
          "prompt rows on matrix-core GPUs, at int8 quality (prefill is "
          "NOT token-exact with this on; decode untouched; IGNORED "
          "without NAX matmul2d -- matrix-core GPU + kernels). "
          "i8_prefill_tier says which int8. Default false; env "
          "VPIPE_I8_GEMM overrides.",
   .def_bool = false},
  {.key = "i8_prefill_tier", .type = ConfigType::String,
   .doc = "which int8 i8_prefill runs (the Qwen family -- Qwen3.5 / 3.6 / "
          "3.8, Qwen4, Flash-Next; others keep their own): 'token' "
          "(default: int8 per weight row x per token after a 256-wide "
          "Hadamard rotation, ~1.7-1.9x the 16-bit GEMMs, as close to "
          "the 16-bit prefill as 'accurate' on every model measured), "
          "'accurate' (both operands quantized per call at groups of 64: "
          "~1.1x), 'fast' (groups of 512, rotated: ~1.4x) or "
          "'token_plain' (token unrotated: as fast, less accurate). The "
          "layouts are converted from each weight as it is used, so "
          "nothing more is held. Stages of one launch sharing a model run "
          "the most accurate any of them names. Env VPIPE_I8_TIER "
          "overrides.",
   .def_str = "token"},
};
const PortSpec kIports[] = {
  {.name = "user",
   .doc = "FlexData string: the user's turn text; may embed image/"
          "audio attachments as media-line markers (fs path or "
          "base64), spliced into the prefill via the model's own "
          "vision/audio towers",
   .type = &typeid(FlexDataPayload),
   .tags = "text", .clock_group = 0},
  {.name = "sampler",
   .doc = "OPTIONAL token-sampler spec FlexData (sampler-select). Latched "
          "on the first turn and reused for every later one; unwired = "
          "greedy (argmax) decoding",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "assistant",
   .doc = "FlexData {text,prefill_ms,decode_ms,decoded,prefilled,"
          "ctx_pos, a drafter's drafter,rounds,drafted,accepted} per "
          "turn (downstream optional)",
   .type = &typeid(FlexDataPayload),
   .tags = "text", .clock_group = 0},
  {.name = "stream",
   .doc = "FlexData {text,end_of_response} emitted progressively during "
          "the reply -- one beat ~every 20 words at a sentence/clause "
          "punctuation (English + Chinese); the last beat of a reply sets "
          "end_of_response=true. Feeds a streaming consumer (e.g. "
          "text-to-speech) so it starts before the turn finishes. With "
          "stream_answer_only, reasoning + tool-call spans are folded out; "
          "with stream_speed, each beat carries `speed` (and a prompt "
          "being read, or a decode that sends nothing else for 250 ms, "
          "sends beats of no text) (downstream optional)",
   .type = &typeid(FlexDataPayload),
   .tags = "text", .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "text-chat",
  .doc       = "Conversational LM stage: appends each user turn to a "
               "persistent K/V chat context, streams the assistant reply "
               "to the UI, and emits a FlexData turn record. /clear "
               "resets. Media-line markers in a turn attach images/audio "
               "(decoded via FFmpeg, encoded by the model's own towers); "
               "unsupported modalities warn and drop.",
  .display_name = "Chat",
  .category  = StageCategory::Text,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};
}  // namespace

const StageSpec&
TextChatStage::spec() const noexcept
{
  return kSpec;
}

TextChatStage::~TextChatStage()
{
  // Remove the ephemeral file-tool workspace we created at launch (a
  // caller-supplied file_sandbox_dir is left untouched).
  if (_file_sandbox_ephemeral && !_file_sandbox_root.empty()) {
    std::error_code ec;
    std::filesystem::remove_all(_file_sandbox_root, ec);
  }
}

void
TextChatStage::setup_file_sandbox_()
{
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path root;
  if (!_file_sandbox_dir.empty()) {
    // Caller-supplied workspace: create it if missing, keep it on
    // teardown.
    root = _file_sandbox_dir;
    fs::create_directories(root, ec);
    if (ec) {
      session()->warn(fmt(
          "TextChatStage('{}'): file_sandbox_dir '{}' could not be "
          "created ({}); file/shell tools disabled",
          this->id(), _file_sandbox_dir, ec.message()));
      _enable_file_tools = false;
      _enable_shell_tool = false;
      return;
    }
    _file_sandbox_ephemeral = false;
  } else if (_file_sandbox_mode == "persistent") {
    // Persistent workspace shared across chats: the session's filesystem
    // sandbox root ($CWD/sandbox for the web-ui) -- or $CWD/sandbox
    // literally when the session isn't sandboxed (e.g. the CLI). Kept on
    // teardown.
    fs::path base = session() ? session()->fs_sandbox_root() : fs::path();
    if (base.empty()) {
      base = fs::current_path(ec) / "sandbox";
      ec.clear();
    }
    root = base;
    fs::create_directories(root, ec);
    if (ec) {
      session()->warn(fmt(
          "TextChatStage('{}'): persistent file sandbox '{}' could not be "
          "created ({}); file/shell tools disabled",
          this->id(), root.string(), ec.message()));
      _enable_file_tools = false;
      _enable_shell_tool = false;
      return;
    }
    _file_sandbox_ephemeral = false;
  } else {
    // Ephemeral per-stage workspace under the app temp root (CWD-local).
    const fs::path base = vpipe::temp_root();
    std::string tmpl = (base / "vpipe-chat-ws-XXXXXX").string();
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    if (!::mkdtemp(buf.data())) {
      session()->warn(fmt(
          "TextChatStage('{}'): could not create an ephemeral file "
          "workspace; file/shell tools disabled", this->id()));
      _enable_file_tools = false;
      _enable_shell_tool = false;
      return;
    }
    root = buf.data();
    _file_sandbox_ephemeral = true;
  }
  _file_sandbox = std::make_shared<FileSandbox>(root);
  _file_sandbox_root = _file_sandbox->root().string();
}

void
TextChatStage::reset_run_state()
{
  // Per-launch reset: the stage survives a stop/relaunch, and the
  // select sources upstream re-emit on every launch. Without this the
  // re-emitted beat is never latched and this stage keeps the previous
  // run's selection.
  _sampler_latched = false;
}

void
TextChatStage::renew_warm_()
{
  if (_keep_loaded <= 0 || !_lm || session() == nullptr) { return; }
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->keep_warm(_lm, resolve_model_dir(session(), _hf_dir), _keep_loaded);
  }
}

StageMemory
TextChatStage::declare_memory() const
{
  StageMemory m;
  if (_hf_dir.empty()) { return m; }
  const std::string dir = resolve_model_dir(session(), _hf_dir);
  m.hold(dir, model_memory::dir_weights_bytes(dir));
  // Held for the run, and no smaller form -- see RealtimeVqaStage.
  return m;
}

std::string
TextChatStage::spec_scratch_label_(const std::string& dir)
{
  return "spec-verify:" + dir;
}

genai::LmRunShape
TextChatStage::run_shape_(const std::string& dir) const
{
  // the page pool, a conversation's context and the one parked with the
  // warm model; an MTP head's seed or a DFlash drafter's taps prefill the
  // prompt in one forward
  genai::LmRunShape r;
  r.page_tokens = _page_tokens;
  r.max_pages = _max_pages;
  r.kv_tokens = (std::int64_t)_page_tokens * (std::int64_t)_max_pages;
  r.contexts = 2;
  r.one_pass = _mtp_enabled || !_draft_model.empty();
  r.draft_head = own_draft_head_(dir);
  r.i8_prefill = _i8_prefill;
  r.i8_tier = _i8_prefill_tier;
  return r;
}

bool
TextChatStage::own_draft_head_(const std::string& dir) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  // DeepSeek-V4.1's DSpark (mtp.*): ~8 GB, loaded with `mtp` where it
  // pays -- every expert resident (the model's own rule).
  if (!_mtp_enabled || !_mtp_model.empty() || !_draft_model.empty()) {
    return false;
  }
  // Inkling 2's DSpark: a dspark-*.gguf beside the model's GGUF
  if (const std::string g = genai::find_gguf_in_dir(dir); !g.empty() &&
      !genai::MetalInkling2Model::find_dspark(g).empty()) {
    return true;
  }
  // Muse Glimmer's DFlash 2 drafter: a dflash-*.gguf beside the model's
  // GGUF or in the dflash/ folder there
  if (genai::MetalMuseGlimmerModel::is_muse_gguf(dir) &&
      !genai::MetalMuseGlimmerModel::find_drafter(
          genai::find_gguf_in_dir(dir)).empty()) {
    return true;
  }
  genai::DeepseekV41Config dc;
  std::string err;
  if (!genai::DeepseekV41Config::from_dir(dir, &dc, &err) || dc.n_mtp <= 0 ||
      dc.dspark_block <= 1) {
    return false;
  }
  // what it runs in with the head, the plan's figure (run_shape_)
  genai::LmRunShape r;
  r.page_tokens = _page_tokens;
  r.max_pages = _max_pages;
  r.kv_tokens = (std::int64_t)_page_tokens * (std::int64_t)_max_pages;
  r.contexts = 2;
  r.draft_head = true;
  const std::size_t run = genai::lm_run_bytes(session(), dir, r);
  const auto* sv = session() != nullptr ? session()->services() : nullptr;
  return genai::MetalDeepseekV41ModelExec::dspark_pays(
      session(), dir, run, sv != nullptr ? sv->metal_compute() : nullptr,
      (std::size_t)std::max<std::int64_t>(0, _memory_limit_mb) << 20,
      (std::size_t)std::max<std::int64_t>(0, _expert_cache_mb) << 20,
      vision_dir_(dir));
#else
  (void)dir;
  return false;
#endif
}

std::size_t
TextChatStage::spec_scratch_bytes_(const std::string& dir) const
{
#ifdef VPIPE_BUILD_APPLE_SILICON
  // The rounds' widest: a DFlash block, or MTP's anchor + two drafts.
  if (_draft_model.empty() && !_mtp_enabled) { return 0; }
  // DeepSeek's verify rows fit the forward's own scratch, which its
  // weight claim books (a block's draft scratch with the head)
  if (own_draft_head_(dir)) { return 0; }
  int rows = 0;
  bool mtp = false;
  genai::ModelLoader loader(session());
  const auto mcfg = loader.load_config(dir);
  if (!mcfg.has_value() || mcfg->hidden <= 0) { return 0; }
  if (!_draft_model.empty()) {
    const auto dc = genai::DFlashConfig::from_dir(
        resolve_model_dir(session(), _draft_model));
    rows = dc.has_value() ? dc->block_size : 16;
  } else if (_mtp_enabled) {
    std::error_code ec;
    namespace fs = std::filesystem;
    mtp = !_mtp_model.empty() || mcfg->num_nextn_layers > 0
          || fs::exists(dir + "/mtp.safetensors", ec)
          || fs::exists(dir + "/optiq/mtp.safetensors", ec);
    rows = mtp ? 3 : 0;
  }
  if (rows == 0) { return 0; }
  return genai::MetalQwenModel::verify_scratch_bytes(
      genai::MetalQwenModel::config_from(*mcfg), rows, mtp);
#else
  (void)dir;
  return 0;
#endif
}

std::string
TextChatStage::vision_dir_(const std::string& dir) const
{
  if (!_vision_model.empty()) {
    return resolve_model_dir(session(), _vision_model);
  }
  return genai::DeepseekV41Config::vision_dir(dir);
}

std::vector<ResourceClaim>
TextChatStage::declare_resources() const
{
  if (_hf_dir.empty()) { return {}; }
  std::vector<std::string> dirs{resolve_model_dir(session(), _hf_dir)};
  if (!_draft_model.empty()) {
    dirs.push_back(resolve_model_dir(session(), _draft_model));
  }
  // The LM (streamable when it is a Mixture of Experts; under
  // memory_limit_mb, or with expert_cache_mb, booked at what its cache
  // leaves it holding), what it runs in and its vision tower at the
  // largest picture a turn may bring -- max_picture_tokens' where set, the
  // bound its encode holds every picture to; the drafter whole.
  std::vector<ResourceClaim> out = model_memory::lm_claims(
      session(), dirs[0], id(), run_shape_(dirs[0]), 0, _max_picture_tokens,
      (std::size_t)std::max<std::int64_t>(0, _memory_limit_mb) << 20,
      (std::size_t)std::max<std::int64_t>(0, _expert_cache_mb) << 20,
      _ngram_resident, vision_dir_(dirs[0]));
  if (dirs.size() > 1) {
    // (a drafter's GGUF is booked as served -- its tensors decoded to
    // bf16, about twice its Q8_0 file -- though the drafter holds them
    // re-encoded at draft_bits: over-booked, never short)
    for (auto& c : model_memory::weight_claims({dirs[1]})) {
      out.push_back(std::move(c));
    }
  }
  // A drafter's verify pools its scratch for the model's life (tens of
  // MB on a 27B: the long-context attention's partials, a block's
  // logits). Withdrawn at load when no drafter attaches.
  for (auto& c : model_memory::scratch_claims(
           spec_scratch_label_(dirs[0]), spec_scratch_bytes_(dirs[0]),
           {})) {
    out.push_back(std::move(c));
  }
  return out;
}

Job
TextChatStage::initialize(RuntimeContext& ctx)
{
  (void)ctx;
  // Let the user interrupt a running generation (Ctrl-C on the console,
  // the web UI's Interrupt button). Registered unconditionally -- even
  // on a build/config with no model the handler is harmless, it just
  // never has anything to report. The handler runs on the front end's
  // thread and only raises a flag; the decode loops in process() act on
  // it. Returning false when no turn is in flight is what lets the CLI
  // treat that Ctrl-C as "quit" instead of swallowing it.
  if (session()) {
    _interrupt_tok = session()->register_interrupt_handler(
        "text-chat '" + this->id() + "'",
        [this]() {
          if (!_generating.load(std::memory_order_acquire)) {
            return false;
          }
          _interrupt.store(true, std::memory_order_release);
          return true;
        });
  }
#ifdef VPIPE_BUILD_APPLE_SILICON
  // No-MLX build: the LM subsystem runs on the metal-compute backend.
  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  // All backend work (load, dequantize, forward pass, free) is driven
  // through the LM manager itself (MLX: Session::mlx_runtime() worker;
  // metal: inline on the metal-compute device), so we don't pin any GPU
  // stream here.
  auto* mgr = session() ? session()->services()->generative_model_manager()
                        : nullptr;
  if (!mgr) {
    session()->error(fmt(
        "TextChatStage('{}'): no GenerativeModelManager (is this an "
        "apple-silicon build?)", this->id()));
    co_return;
  }
  genai::LoadSpec spec;
  spec.hf_dir        = resolve_model_dir(session(), _hf_dir);
  spec.compute_dtype = _compute_dtype;
  spec.page_tokens   = _page_tokens;
  spec.max_pages     = _max_pages;
  if (!_mtp_model.empty()) {
    bag::set_text(spec.extra, genai::load_spec::kMtpDir,
                  resolve_model_dir(session(), _mtp_model));
  } else if (own_draft_head_(spec.hf_dir)) {
    // a draft head the model carries but loads only when asked for: the
    // model's own directory named as its MTP drafter
    bag::set_text(spec.extra, genai::load_spec::kMtpDir, spec.hf_dir);
  }
  if (const std::string vd = vision_dir_(spec.hf_dir); !vd.empty()) {
    bag::set_text(spec.extra, genai::load_spec::kVisionDir, vd);
  }
  if (!_draft_model.empty()) {
    bag::set_text(spec.extra, genai::load_spec::kDraftDir,
                  resolve_model_dir(session(), _draft_model));
    bag::set_integer(spec.extra, genai::load_spec::kDraftBits, _draft_bits);
  }
  if (_wire_weights) {
    bag::set_flag(spec.extra, genai::load_spec::kWireWeights, true);
  }
  if (_memory_limit_mb > 0) {
    bag::set_integer(spec.extra, genai::load_spec::kMemoryLimitMb,
                     _memory_limit_mb);
  }
  if (_expert_cache_mb > 0) {
    bag::set_integer(spec.extra, genai::load_spec::kExpertCacheMb,
                     _expert_cache_mb);
  }
  if (_ngram_resident) {
    bag::set_flag(spec.extra, genai::load_spec::kNgramResident, true);
  }
  if (_far_memory.is_object()) {
    bag::set(spec.extra, genai::load_spec::kFarMemory, _far_memory);
  }
  session()->info(fmt(
      "TextChatStage('{}'): loading model from '{}' "
      "(dtype={}, page_tokens={}, max_pages={})",
      this->id(), _hf_dir, _compute_dtype,
      _page_tokens, _max_pages));
  _lm = mgr->load(spec);
  if (!_lm || !_lm->valid()) {
    session()->error(fmt(
        "TextChatStage('{}'): failed to load model from '{}'",
        this->id(), _hf_dir));
    _lm.reset();
    co_return;
  }
  // Kept warm past this graph: the next chat's load is handed this one.
  if (_keep_loaded > 0) { mgr->keep_warm(_lm, spec.hf_dir, _keep_loaded); }
  // No drafter will run: the verify's scratch is never made.
  {
    const std::string d = _lm->spec_drafter();
    if (d.empty()
        || (d == genai::spec_decode::kDrafterMtp && !_mtp_enabled)) {
      mgr->revise_scratch(spec_scratch_label_(spec.hf_dir), 0);
    }
  }
  // Apply the MTP prefix-seed preference before any prefill (no-op unless the
  // model carries a metal MTP head). Chat is decode-bound, so default on.
  if (_mtp_enabled) { _lm->set_mtp_prefix_seed(_mtp_prefix_seed); }
  // Accelerated mode (LOSSY, opt-in): dynamic-int8 prefill GEMMs. No-op on
  // backends without the route; env VPIPE_I8_GEMM overrides either way.
  // Asked off too: a model kept warm is handed over as the last stage left
  // it, so a stage asking for 16 bits after one that asked for int8 would
  // otherwise read in int8. Tagged with the launch: within one, the model
  // runs int8 if ANY stage sharing it asked, whatever the init order.
  _lm->request_i8_prefill(_i8_prefill, mgr->launch_epoch(),
                          _i8_prefill_tier);
  // Cache whichever media-encoder towers this checkpoint carries; the
  // media-line turn path (attachment markers in the user line) uses
  // them to splice image/audio embeddings into the prefill. All null
  // on a text-only checkpoint -- media turns then warn and drop.
  _mvis     = _lm->metal_vision_encoder();
  _mgvis    = _lm->metal_gemma4_vision_encoder();
  _mpix     = _lm->metal_pixtral_vision_encoder();
  _mds      = _lm->metal_deepseek_v41_vision();
  _mlfm     = _lm->metal_lfm3_vision();
  _mtower   = _lm->vision_tower();
  _mguni    = _lm->gemma4_unified_embedder();
  _m_audio  = _lm->metal_audio_encoder();
  _mg_audio = _lm->metal_gemma4_audio_encoder();
  // Acquire the persistent chat context here so every beat reuses the
  // same K/V cache; the conversation history becomes the model's
  // memory. Reset via `/clear` in process().
  _chat_ctx = _lm->make_context();
  if (!_chat_ctx.valid()) {
    session()->error(fmt(
        "TextChatStage('{}'): failed to acquire chat context",
        this->id()));
    _lm.reset();
    co_return;
  }
  // Build stage-local chat template so the disable_thinking override
  // is applied without mutating the LM's shared default template.
  // When the config flag is unset the factory uses the family
  // default (Qwen3-VL: thinking-ON, Qwen3 text-only: OFF, others: n/a).
  _chat_tpl = genai::make_chat_template(
      _lm->config(), _lm->tokenizer(),
      _disable_thinking, _reasoning_effort);
  // An effort that reached no instruction is reported, not dropped: the
  // two ways that happens -- thinking off, or a checkpoint whose template
  // has no such control -- both render identically to not asking, so
  // silence would leave a configured knob looking like it worked.
  if (!_reasoning_effort.empty() && _reasoning_effort != "medium"
      && _chat_tpl) {
    std::vector<std::int32_t> probe;
    if (!_chat_tpl->render_reasoning_system_turn(&probe)) {
      session()->warn(fmt(
          "TextChatStage('{}'): reasoning_effort '{}' has no effect here "
          "-- {}",
          this->id(), _reasoning_effort,
          !_chat_tpl->assistant_prompt_opens_thinking()
              ? "thinking is off, and the reference template gates the "
                "instruction on thinking being on"
              : "this checkpoint's chat template has no reasoning-effort "
                "control"));
    }
  }
  // The effort a checkpoint that takes one gets when none was asked --
  // vpipe's choice, not the reference's, so it is said.
  if (_reasoning_effort.empty() && _chat_tpl
      && !_chat_tpl->reasoning_effort().empty()) {
    session()->info(fmt(
        "TextChatStage('{}'): reasoning effort {}, the default here for "
        "this checkpoint's chat template (Qwen3.8's reference defaults to "
        "xhigh, Qwen4's to high; reasoning_effort sets another)",
        this->id(), _chat_tpl->reasoning_effort()));
  }
  // An effort the template rendered as another (Qwen4: "medium" reads as
  // high; an effort beside disable_thinking reads as off) is said.
  if (!_reasoning_effort.empty() && _chat_tpl
      && !_chat_tpl->reasoning_effort().empty()
      && _chat_tpl->reasoning_effort() != _reasoning_effort
      && _reasoning_effort != "medium") {
    session()->warn(fmt(
        "TextChatStage('{}'): reasoning_effort '{}' renders as '{}' with "
        "this checkpoint's chat template{}",
        this->id(), _reasoning_effort, _chat_tpl->reasoning_effort(),
        !_chat_tpl->assistant_prompt_opens_thinking()
            ? " (thinking is off)" : ""));
  }
  if (!_chat_tpl) {
    session()->warn(fmt(
        "TextChatStage('{}'): no chat template registered for "
        "architecture '{}'; falling back to the LM's default (which "
        "is also null in this case)",
        this->id(), _lm->config().architecture));
  }
  // MCP tools: seed the registry when any tool is enabled and the model's
  // chat template renders the tool-calling scaffold -- the ChatML/Qwen
  // families, and Gemma-4 through its own tool DSL when those tokens are
  // in the vocab. A template without tool support (Llama-3) warns and
  // leaves tools off so the plain chat path is unchanged. The runtime
  // tool gate in process() is `!_tools.empty()`, so both flags feed one
  // registry.
  if (_enable_tools || _enable_python_tool || _enable_file_tools
      || _enable_shell_tool || _enable_web_tools) {
    if (_chat_tpl && _chat_tpl->supports_tools()) {
      if (_enable_tools) {
        _tools = make_builtin_tool_registry();   // get_current_time
      }
      if (_enable_python_tool) {
        PythonSandboxOptions po;
        po.allow_system_temp = _allow_system_temp;
        _tools.add(make_python_tool(po));         // sandboxed run_python
      }
      // The file tools and the shell tool share one workspace, so set it
      // up once when either is on, then register each enabled surface.
      if (_enable_file_tools || _enable_shell_tool) {
        setup_file_sandbox_();
      }
      if (_enable_file_tools && _file_sandbox) {   // read/write/list_files
        add_file_tools(_tools, _file_sandbox);
      }
      if (_enable_shell_tool && _file_sandbox) {   // sandboxed run_shell
        ShellToolOptions so;
        so.workspace = _file_sandbox->root();
        so.allow_system_temp = _allow_system_temp;
        if (session()) {
          for (const auto& w : session()->fs_whitelist()) {
            so.extra_writable.push_back(w);
          }
        }
        _tools.add(make_shell_tool(so));
      }
      if (_enable_web_tools) {                     // fetch_url / scrape_page
        UrlFetchOptions wo;
        wo.allow_private = _web_allow_private;
        _tools.add(make_fetch_url_tool(wo));
        _tools.add(make_scrape_page_tool(wo));
      }
      session()->info(fmt(
          "TextChatStage('{}'): MCP tools enabled ({} tool(s){}{}{}{})",
          this->id(), static_cast<int>(_tools.size()),
          _enable_python_tool ? ", incl. sandboxed python" : "",
          _enable_shell_tool ? ", incl. sandboxed shell" : "",
          (_enable_file_tools || _enable_shell_tool) && _file_sandbox
              ? fmt(", workspace {}", _file_sandbox_root)()
              : std::string(),
          _enable_web_tools ? ", incl. web fetch" : ""));
    } else {
      session()->warn(fmt(
          "TextChatStage('{}'): a tool flag is set but the model's chat "
          "template ('{}') has no tool-calling support; tools disabled",
          this->id(),
          _chat_tpl ? std::string(_chat_tpl->family_name())
                    : std::string("<none>")));
      _enable_tools = false;
      _enable_python_tool = false;
      _enable_file_tools = false;
      _enable_shell_tool = false;
      _enable_web_tools = false;
    }
  }
  _seeded = false;
  session()->info(fmt(
      "TextChatStage('{}'): model ready ({} layers, vocab={}{})",
      this->id(), _lm->config().n_layers,
      _lm->config().vocab_size,
      _disable_thinking.has_value()
          ? (*_disable_thinking ? ", thinking=off" : ", thinking=on")
          : ""));
#else
  session()->error(fmt(
      "TextChatStage('{}'): this build was compiled without "
      "VPIPE_BUILD_APPLE_SILICON; the LLM subsystem is unavailable",
      this->id()));
#endif
  co_return;
}

Job
TextChatStage::process(RuntimeContext& ctx)
{
  auto t = co_await ctx.read(0);
  if (!t) {
    ctx.signal_done();
    co_return;
  }
  // Kept warm from the END of this reply, however it ends.
  struct RenewWarm {
    TextChatStage* self;
    ~RenewWarm() { self->renew_warm_(); }
  } renew{this};

#ifdef VPIPE_BUILD_APPLE_SILICON
  // Latch the token-sampler spec off the OPTIONAL sampler iport, once: the
  // `sampler-select` source emits a single beat at launch, which we cache and
  // reuse for every later turn. Read AFTER the user beat so an unwired-but-
  // declared port never stalls the first turn. Unwired => greedy.
  if (!_sampler_latched && ctx.num_iports() >= 2 && ctx.iport_connected(1)) {
    auto sb = co_await ctx.read(1);
    _sampler_latched = true;   // beat consumed either way; never re-read
    bool ok = false;
    const genai::SamplerParams p = sampler_params_from_beat(
        sb.get(), session(), "TextChatStage('" + this->id() + "')", &ok);
    if (ok) { _sampler_params = p; }
  }
#endif

  // Every input beat must produce exactly one output beat, otherwise
  // a feedback-driven trigger downstream (feedback-rx + feedback-tx)
  // never sees a new beat and the loop deadlocks. All early-exit
  // paths below (no model, wrong payload type, empty text, /clear,
  // prefill failure) emit a minimal FlexData beat carrying the
  // current context position and an empty `text` field.
  auto build_turn_payload =
      [](const std::string& text,
         int64_t prefill_ms,
         int64_t decode_ms,
         int64_t ctx_pos) {
        FlexData fd = FlexData::make_object();
        auto root = fd.as_object();
        root.insert("text", FlexData::make_string(text));
        root.insert("prefill_ms", FlexData::make_int(prefill_ms));
        root.insert("decode_ms", FlexData::make_int(decode_ms));
        root.insert("decoded", FlexData::make_int(0));
        root.insert("ctx_pos", FlexData::make_int(ctx_pos));
        return make_payload<FlexDataPayload>(std::move(fd));
      };

  auto current_ctx_pos = [this]() -> int64_t {
#ifdef VPIPE_BUILD_APPLE_SILICON
    if (_lm && _chat_ctx.valid()) {
      return static_cast<int64_t>(_chat_ctx.seq_len());
    }
#endif
    return 0;
  };

#ifdef VPIPE_BUILD_APPLE_SILICON
  if (!_lm) {
    session()->warn(fmt(
        "TextChatStage('{}'): no model loaded (initialize failed?); "
        "emitting empty turn beat", this->id()));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }
#endif
  // We accept any payload that carries a FlexData string. Everything
  // else gets a single warn and we emit an empty turn beat -- the
  // stage is forgiving so a misconnected pipeline still drains its
  // input AND keeps any feedback loop pumping.
  const auto* fdp = dynamic_cast<const FlexDataPayload*>(t.get());
  if (!fdp) {
    session()->warn(fmt(
        "TextChatStage('{}'): expected FlexDataPayload on in-port "
        "0, got {}", this->id(), t->describe()));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }
  // An OBJECT beat is a CONVERSATION (see the header): every message
  // of it, each turn -- the context kept from the last one reused for
  // what it already holds.
  Conversation conv;
  if (fdp->data.is_object()) {
    string why;
    if (!parse_conversation(fdp->data, &conv, &why)) {
      session()->warn(fmt(
          "TextChatStage('{}'): not a conversation: {}", this->id(), why));
      co_await ctx.write(0,
          build_turn_payload("", 0, 0, current_ctx_pos()));
      co_return;
    }
  } else if (!fdp->data.is_string()) {
    session()->warn(fmt(
        "TextChatStage('{}'): FlexData payload is not a string "
        "(type-discriminator-mismatch)", this->id()));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }
  string user_text = conv.on ? conv.messages.back().content
                             : string(fdp->data.as_string(""));
  if (!conv.on && user_text.empty()) {
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }

#ifdef VPIPE_BUILD_APPLE_SILICON
  // `/clear` resets the chat context's K/V cache. _seeded flips back
  // to false so families that need a session-start token (Llama-3
  // BOS) re-emit it on the next turn; ChatML treats _seeded as a
  // no-op anyway. We still emit a turn beat so any feedback loop
  // sees the cleared ctx_pos and the next iteration fires.
  if (!conv.on && user_text == "/clear") {
    _chat_ctx = _lm->make_context();
    _seeded = false;
    _conv_valid = false;
    session()->info(fmt("[chat cleared]"));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }

  // Build the chat turn appended to the existing context, delegating
  // the model-family-specific token layout (Llama-3 headers vs
  // ChatML, BOS-once vs no-BOS, optional reasoning prefix, etc.) to
  // the LM's ChatTemplate. The first turn passes is_first_turn=true
  // so families that need a session-start token (Llama-3 BOS) emit
  // it exactly once; subsequent turns skip it because the K/V cache
  // already begins with it. `/clear` flips _seeded back to false to
  // re-seed.
  const auto& tok = _lm->tokenizer();
  const genai::ChatTemplate* tpl = _chat_tpl.get();
  if (!tpl) {
    session()->warn(fmt(
        "TextChatStage('{}'): model architecture has no registered "
        "chat template; emitting empty turn beat", this->id()));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }

  // ---- a CONVERSATION: its context, and the messages still to render --
  // The context kept under the beat's key -- the model manager holds it
  // while the model is warm -- else the one saved in the beat's folder
  // when the model went, else (or when the messages do not begin with
  // what it holds) a new one. What it holds is matched message by
  // message (message_digest); the messages after that render ahead of
  // the turn (`conv_ids`), the first system turn advertising the host's
  // tools. The beat's last user message is the turn's own line, below,
  // as a plain beat's is (media markers too); a beat ending in tool
  // results renders them and the generation prompt here.
  vector<int32_t>  conv_ids;
  vector<uint64_t> conv_digests;
  bool             conv_tail_tool = false;
  string           conv_restored;
  int              conv_reused = 0;
  if (!conv.on) {
    // A plain line continues the stage's own context, which then holds
    // no conversation a later beat could match.
    if (!_chat_ctx.valid()) {
      _chat_ctx = _lm->make_context();
      _seeded = false;
    }
    _conv_valid = false;
  } else {
    auto refuse = [&](const string& why) {
      session()->warn(fmt("TextChatStage('{}'): {}", this->id(), why));
    };
    vector<int32_t> probe;
    if (!tpl->render_generation_prompt(&probe)) {
      refuse(fmt("the '{}' chat template cannot render a conversation",
                 tpl->family_name())());
      co_await ctx.write(0,
          build_turn_payload("", 0, 0, current_ctx_pos()));
      co_return;
    }
    conv_digests.push_back(setup_digest(*tpl, conv.tools_json));
    for (const auto& m : conv.messages) {
      conv_digests.push_back(message_digest(m));
    }
    vector<uint64_t> held;
    bool have = false;
    auto* mgr = session()->services()->generative_model_manager();
    if (!conv.key.empty()) {
      genai::LoadedLanguageModel::Context kept;
      string meta;
      if (mgr != nullptr && mgr->take_context(conv.key, _lm, &kept, &meta)
          && parse_digests_meta(meta, &held)) {
        _chat_ctx = std::move(kept);
        have = true;
        conv_restored = "memory";
      } else if (!conv.dir.empty()) {
        const string file = context_file(conv.dir, conv.key);
        std::error_code ec;
        if (std::filesystem::exists(file, ec)) {
          const auto t0 = std::chrono::steady_clock::now();
          string err;
          auto back = _lm->load_context(file, &meta, &err);
          if (back.valid() && parse_digests_meta(meta, &held)) {
            _chat_ctx = std::move(back);
            have = true;
            conv_restored = "disk";
            session()->info(fmt(
                "TextChatStage('{}'): conversation '{}' read back from "
                "disk ({} tokens, {} ms)", this->id(), conv.key,
                _chat_ctx.seq_len(),
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count()));
          } else {
            refuse(fmt("the saved conversation '{}' could not be read "
                       "back ({}); it is prefilled again", conv.key,
                       err)());
          }
          // Read back, or unreadable: the file has had its use.
          std::filesystem::remove(file, ec);
        }
      }
    } else if (_conv_valid && _chat_ctx.valid()) {
      held = _conv_digests;
      have = true;
      conv_restored = "stage";
    }
    // Reused when it holds the same setup and at least one message, all
    // of them the beat's first ones, and the beat brings more.
    if (have && (held.size() < 2 || held.size() >= conv_digests.size()
                 || !std::equal(held.begin(), held.end(),
                                conv_digests.begin()))) {
      have = false;
    }
    size_t k = 0;   // the messages the context holds
    if (have) {
      k = held.size() - 1;
      _seeded = _chat_ctx.seq_len() > 0;
    } else {
      _chat_ctx = _lm->make_context();
      _seeded = false;
      conv_restored = "new";
      if (!_chat_ctx.valid()) {
        refuse("no context could be made for the conversation");
        co_await ctx.write(0,
            build_turn_payload("", 0, 0, current_ctx_pos()));
        co_return;
      }
    }
    _conv_valid = false;
    conv_reused = _chat_ctx.seq_len();
    const size_t n = conv.messages.size();
    conv_tail_tool = conv.messages.back().role == "tool";
    const size_t end = conv_tail_tool ? n : n - 1;
    // The conversation's last user message (a system message past the
    // first counts as one, as DeepSeek-V4.1's encoding counts it): an
    // assistant turn after it is a step of the reply being made, which a
    // family may render apart (render_assistant_message).
    size_t last_user = 0;
    for (size_t j = 0; j < n; ++j) {
      const string& r = conv.messages[j].role;
      if (r == "user" || (r == "system" && j > 0)) { last_user = j; }
    }
    size_t i = k;
    bool ok = true;
    if (k == 0) {
      const bool sys = conv.messages[0].role == "system";
      if (sys || !conv.tools_json.empty()) {
        ok = tpl->render_system_message(
            sys ? string_view(conv.messages[0].content) : string_view(),
            conv.tools_json, /*is_first_turn=*/true, &conv_ids);
        if (sys) { i = 1; }
      }
    }
    while (ok && i < end) {
      const auto& m = conv.messages[i];
      if (m.role == "tool") {
        vector<string> results;
        while (i < end && conv.messages[i].role == "tool") {
          results.push_back(conv.messages[i++].content);
        }
        ok = tpl->render_tool_results_message(
            span<const string>(results.data(), results.size()), &conv_ids);
        continue;
      }
      const bool first = !_seeded && conv_ids.empty();
      ok = m.role == "assistant"
               ? tpl->render_assistant_message(m.content, conv.tools_json,
                                               i > last_user, first,
                                               &conv_ids)
               : tpl->render_message(m.role, m.content, first, &conv_ids);
      ++i;
    }
    if (ok && conv_tail_tool) {
      ok = tpl->render_generation_prompt(&conv_ids);
    }
    if (!ok) {
      refuse(fmt("the '{}' chat template could not render the "
                 "conversation", tpl->family_name())());
      co_await ctx.write(0,
          build_turn_payload("", 0, 0, current_ctx_pos()));
      co_return;
    }
  }
  // A conversation may ask for its own reply budget.
  struct BudgetGuard {
    int* at;
    int  was;
    ~BudgetGuard() { *at = was; }
  } budget_guard{&_max_new_tokens, _max_new_tokens};
  if (conv.on && conv.max_new_tokens > 0) {
    _max_new_tokens = conv.max_new_tokens;
  }

  // ---- media-line markers: processed BEFORE the tokenizer ----------
  // A marker-bearing line decomposes into ordered chunks (text runs +
  // attachments). Each attachment is decoded with FFmpeg to the
  // encoder's native input (RGB u8 [3,H,W] / mono f32 @16 kHz), run
  // through the model's OWN vision/audio tower, and spliced into the
  // prefill at its marker position. A modality the loaded model does
  // not provide -- and any item that fails to decode/encode -- warns
  // and is dropped, keeping the surrounding text.
  vector<genai::MediaChunk> chunks;
  vector<MediaItem>         items;   // encoded media, in chunk order
  if (!conv_tail_tool && media_line::has_media_marker(user_text)) {
    vector<string> perrs;
    auto segs = media_line::parse(user_text, &perrs);
    for (const auto& e : perrs) {
      session()->warn(fmt("TextChatStage('{}'): {}", this->id(), e));
    }
    const bool image_ok = tpl->image_pad_token_id() >= 0
        && (_mvis || _mgvis || _mpix || _mds || _mlfm || _mtower ||
            (_mguni && _mguni->has_vision()));
    const bool audio_ok = tpl->audio_pad_token_id() >= 0
        && (_m_audio || _mg_audio || (_mguni && _mguni->has_audio()));
    const FFmpegLibraries* libs = session()->services()->ffmpeg_libraries();
    for (auto& seg : segs) {
      if (seg.kind == media_line::Segment::Kind::Text) {
        genai::MediaChunk c;
        c.kind = genai::MediaChunk::Kind::Text;
        c.text = std::move(seg.text);
        chunks.push_back(std::move(c));
        continue;
      }
      const bool  is_image =
          seg.modality == media_line::Modality::Image;
      const char* mod_name = is_image ? "image" : "audio";
      if (is_image ? !image_ok : !audio_ok) {
        session()->warn(fmt(
            "TextChatStage('{}'): the loaded model ('{}') does not "
            "support {} input; dropping the attachment",
            this->id(), _lm->config().architecture, mod_name));
        continue;
      }
      const bool from_path =
          seg.kind == media_line::Segment::Kind::FsPath;
      string             derr;
      optional<MediaItem> item;
      if (is_image) {
        auto img = from_path
            ? decode_image_file(libs, seg.text, &derr)
            : decode_image_bytes(
                  libs,
                  span<const uint8_t>(seg.bytes.data(),
                                      seg.bytes.size()),
                  &derr);
        if (img) {
          item = encode_image_item_(_mvis, _mgvis, _mguni, _mpix, _mds,
                                    _mlfm, _mtower,
                                    img->rgb.data(), img->height,
                                    img->width, _max_picture_tokens);
          if (!item) { derr = "vision encode failed"; }
        }
      } else {
        constexpr int kAudioRate = 16000;   // every tower's input rate
        auto au = from_path
            ? decode_audio_file(libs, seg.text, kAudioRate, &derr)
            : decode_audio_bytes(
                  libs,
                  span<const uint8_t>(seg.bytes.data(),
                                      seg.bytes.size()),
                  kAudioRate, &derr);
        if (au) {
          item = encode_audio_item_(_m_audio, _mg_audio, _mguni,
                                    au->pcm.data(), au->pcm.size(),
                                    kAudioRate);
          if (!item) { derr = "audio encode failed"; }
        }
      }
      if (!item) {
        session()->warn(fmt(
            "TextChatStage('{}'): dropping {} attachment{}{}: {}",
            this->id(), mod_name, from_path ? " " : "",
            from_path ? seg.text : string(), derr));
        continue;
      }
      genai::MediaChunk c;
      c.kind = is_image ? genai::MediaChunk::Kind::Image
                        : genai::MediaChunk::Kind::Audio;
      c.n_tokens = item->n_tokens;
      chunks.push_back(std::move(c));
      items.push_back(std::move(*item));
    }
  } else if (!conv_tail_tool) {
    genai::MediaChunk c;
    c.kind = genai::MediaChunk::Kind::Text;
    c.text = user_text;
    chunks.push_back(std::move(c));
  }

  // MCP tools are advertised in a leading system turn (below). On the
  // FIRST turn that system turn carries the session-start token (Gemma's
  // <bos>), so the user turn that follows must NOT emit it again -- pass
  // is_first_turn=false to the user render when a tools system turn will
  // precede it. A no-op for ChatML/Qwen (no session-start token).
  // A conversation's tools are the HOST's: advertised in its system turn
  // above and called back, never run here (see the header).
  const bool tools_active =
      !conv.on && !_tools.empty() && tpl->supports_tools();
  const bool tools_seed   = tools_active && !_seeded;
  const bool user_is_first = !_seeded && !tools_seed && conv_ids.empty();

  vector<int32_t> ids;
  bool have_media = !items.empty();
  if (have_media
      && !tpl->render_user_turn_media(
             span<const genai::MediaChunk>(chunks.data(),
                                           chunks.size()),
             /*is_first_turn=*/user_is_first, &ids)) {
    session()->warn(fmt(
        "TextChatStage('{}'): chat template '{}' cannot render the "
        "mixed media turn; dropping {} attachment(s)",
        this->id(), tpl->family_name(),
        static_cast<int>(items.size())));
    have_media = false;
    items.clear();
    ids.clear();
  }
  if (!conv_tail_tool && !have_media && ids.empty()) {
    // Text-only turn (no markers, or every attachment dropped).
    string text_only;
    for (const auto& c : chunks) {
      if (c.kind == genai::MediaChunk::Kind::Text) {
        text_only += c.text;
      }
    }
    if (text_only.empty()) {
      // The line was attachments only and none survived.
      co_await ctx.write(0,
          build_turn_payload("", 0, 0, current_ctx_pos()));
      co_return;
    }
    tpl->render_user_turn(text_only, /*is_first_turn=*/user_is_first, &ids);
  }

  // ---- MCP tools: advertise them in a leading system turn ----------
  // When tools are enabled (and the family renders the tool scaffold),
  // the very first prompt in a fresh context is prefixed with a system
  // turn declaring the callable tools. Subsequent turns skip it -- the
  // declaration already lives in the K/V cache. After decode we scan
  // the reply for tool-call blocks, run them, and feed the results
  // back for another round (see the tool loop below).
  if (conv.on) {
    // The conversation's messages before the turn's own line.
    ids.insert(ids.begin(), conv_ids.begin(), conv_ids.end());
  } else if (tools_seed) {
    vector<int32_t> sys;
    // The tools turn CARRIES the reasoning-effort instruction when one
    // is set (the template merges them into one system turn, as the
    // published one does), so the reasoning-only branch below is an
    // else -- emitting both would send the instruction twice.
    if (tpl->render_tools_system_turn(_tools.tools_json(),
                                      /*is_first_turn=*/true, &sys)
        && !sys.empty()) {
      ids.insert(ids.begin(), sys.begin(), sys.end());
    }
  } else if (!_seeded) {
    // No tools: the instruction gets a system turn of its own, once per
    // fresh context, ahead of the first user turn. A no-op (and cheap)
    // when no effort is set or the family has no such control.
    vector<int32_t> sys;
    if (tpl->render_reasoning_system_turn(&sys) && !sys.empty()) {
      ids.insert(ids.begin(), sys.begin(), sys.end());
    }
  }

  using clock = std::chrono::steady_clock;

  // Termination reason for a decode round. Surfaced after the round to
  // explain non-natural stops (budget, decode error, page exhaustion,
  // pipeline stop) as a single warn line.
  enum class StopReason {
    StopToken,        // model emitted EOS/EOT -- the normal path
    MaxNewTokens,     // hit the per-turn token budget
    DecodeError,      // step_pipelined / materialize_lazy returned -1
    PipelineStopped,  // ctx.stop_requested() while decoding
    UserInterrupted,  // the user asked to interrupt (Ctrl-C / button)
  };
  // Polled by every decode loop. Raised by the interrupt handler
  // registered in initialize(); cleared when this turn is armed below.
  auto interrupted = [this]() {
    return _interrupt.load(std::memory_order_acquire);
  };
  // Accumulators across the (possibly several) decode rounds a single
  // user beat runs: one base round plus one per tool-call round.
  double     prefill_s_total    = 0.0;
  double     decode_s_total     = 0.0;
  int        prefill_n_total    = 0;
  int        decode_calls_total = 0;
  // A drafter's rounds over the beat (its verify forwards), the draft
  // tokens it offered and those kept: how much it bought.
  std::string spec_drafter;
  long       spec_rounds_total   = 0;
  long       spec_drafted_total  = 0;
  long       spec_accepted_total = 0;
  StopReason reason             = StopReason::StopToken;

  // Stop check + assistant-turn close token come from the same
  // ChatTemplate. The template encapsulates the family-specific
  // stop set (Llama-3: eot/eom/end_of_text; ChatML: im_end/endoftext)
  // so this stage stays family-agnostic.
  auto is_stop =
      [tpl](int32_t id) {
        return tpl->is_stop_token(id);
      };
  const int32_t assistant_close = tpl->assistant_close_token_id();

  // The token the last decode round stopped on (or the last emitted
  // token on a budget cutoff). Lets the tool loop tell a turn-CLOSING
  // stop (<end_of_turn>/eos) from a turn-CONTINUING one (Gemma's
  // <|tool_response>) so the assistant-close commit and the tool-results
  // injection stay in the right order.
  int32_t last_stop_token = -1;

  // ---- streaming out-port (index 1) --------------------------------
  // Emit the assistant reply progressively as {text, end_of_response}
  // beats -- one roughly every ~20 words, cut at a sentence/clause
  // punctuation (English + Chinese) -- so a downstream consumer (e.g.
  // text-to-speech) can begin work before the full turn is decoded.
  // Chunks are accumulated across ALL decode rounds of the turn (mirrors
  // the live UI stream); the last beat of the turn carries
  // end_of_response=true. The per-turn record on out-port 0 is
  // unchanged. write_sync is used because the decode loop is synchronous
  // (no co_await inside it); the default-depth oport ring never
  // backpressures and a closed buffer (teardown) simply ends streaming.
  // Flush at a punctuation past ~`stream_words` words (20 by default),
  // with a hard cap for a runaway clause; 0 = each piece as decoded.
  const int stream_word_target = _stream_words;
  const int stream_word_max    = std::max(60, 3 * _stream_words);
  text_stream::Chunker stream_chunker(stream_word_target, stream_word_max);
  bool stream_alive = true;
  bool streamed_any = false;
  // When stream_answer_only is set, fold reasoning (<think>) and tool-call
  // spans OUT of the streamed text so a speaking consumer voices only the
  // answer. The tool-call markers are only armed when tools are active (a
  // literal marker in ordinary prose must NOT be suppressed otherwise); the
  // thinking markers are the family-agnostic unified pair. The full text
  // still reaches the live UI stream and out-port 0.
  text_stream::MetaFilter stream_filter(
      media_line::kThinkStart, media_line::kThinkEnd,
      tools_active ? tpl->tool_call_open_marker() : std::string_view(),
      tools_active ? tpl->tool_call_close_marker() : std::string_view());
  // The reply's LIVE SPEED (stream_speed): what the last prefill piece
  // read a second, and the decode's tokens a second over its last 128
  // (the round's so far when it has fewer), each beat's as it goes out.
  // `last_beat`: when the last beat of any kind went out.
  struct LiveSpeed {
    const char* phase = "prefill";
    double prefill_tps = -1.0;
    int    prefill_tokens = 0;
    int    prefill_done = 0, prefill_total = 0;
    double decode_tps = -1.0;
    int    decoded = 0;
    clock::time_point last_beat{};
  } live;
  auto stream_emit =
      [&](std::string text, bool end_of_response) {
        if (!stream_alive) { return; }
        live.last_beat = clock::now();
        FlexData fd = FlexData::make_object();
        {
          auto o = fd.as_object();
          o.insert("text", FlexData::make_string(text));
          o.insert("end_of_response",
                   FlexData::make_bool(end_of_response));
          if (_stream_speed) {
            FlexData sp = FlexData::make_object();
            auto so = sp.as_object();
            so.insert("phase", FlexData::make_string(live.phase));
            if (live.prefill_tps >= 0.0) {
              so.insert("prefill_tps",
                        FlexData::make_real(live.prefill_tps));
              so.insert("prefill_tokens",
                        FlexData::make_int(live.prefill_tokens));
            }
            so.insert("prefill_done", FlexData::make_int(live.prefill_done));
            so.insert("prefill_total",
                      FlexData::make_int(live.prefill_total));
            if (live.decode_tps >= 0.0) {
              so.insert("decode_tps", FlexData::make_real(live.decode_tps));
            }
            so.insert("decoded", FlexData::make_int(live.decoded));
            o.insert("speed", std::move(sp));
          }
        }
        stream_alive =
            ctx.write_sync(1, make_payload<FlexDataPayload>(std::move(fd)));
      };
  // Push VISIBLE text into the ~20-word chunker; emit a beat at each
  // punctuation-bounded flush.
  auto stream_consume =
      [&](const std::string& chunk) {
        if (chunk.empty() || !stream_alive) { return; }
        if (stream_word_target == 0) {
          streamed_any = true;
          stream_emit(chunk, /*end_of_response=*/false);
          return;
        }
        if (stream_chunker.push(chunk)) {
          streamed_any = true;
          stream_emit(stream_chunker.take(), /*end_of_response=*/false);
        }
      };
  // Per-token feed: route through the meta-filter when answer-only, else
  // straight into the chunker.
  auto stream_push =
      [&](const std::string& chunk) {
        if (chunk.empty() || !stream_alive) { return; }
        if (_stream_answer_only) {
          stream_filter.feed(chunk, stream_consume);
        } else {
          stream_consume(chunk);
        }
      };
  // Close the stream for the turn: flush the meta-filter's held-back
  // visible tail, then the chunker tail as the final beat with
  // end_of_response=true. When the reply ended exactly on a flush
  // boundary (empty tail) but we streamed earlier beats, emit a closing
  // empty end_of_response beat; a reply that streamed nothing emits none.
  auto stream_finish =
      [&]() {
        if (_stream_answer_only) { stream_filter.flush(stream_consume); }
        if (!stream_chunker.empty()) {
          stream_emit(stream_chunker.take(), /*end_of_response=*/true);
        } else if (streamed_any) {
          stream_emit(std::string(), /*end_of_response=*/true);
        }
      };

  // Decode one assistant turn. `next` is the token prefill predicted for
  // this round (its logits are still in last_logits_host() when a
  // sampled path re-samples below); `prompt_ids` are the round's full
  // prompt ids (sampler priming + pdecode). Streams the reply to the UI,
  // commits the assistant-close token to the K/V cache, accumulates
  // decode timing/token counts, sets `reason`, and returns the decoded
  // text. Called once for the user turn, then once per tool-call round.
  auto decode_turn =
      [&](int32_t next, std::span<const int32_t> prompt_ids)
          -> std::string {
    const auto t_decode_start = clock::now();
    // The round's decode speed (stream_speed): each token decoded and its
    // time, the last 129 kept -- the speed over the last 128 tokens, or
    // over the round's from its start while it has fewer.
    std::deque<std::pair<int, clock::time_point>> dec_at;
    live.phase = "decode";
    live.decoded = 0;
    live.decode_tps = -1.0;
    auto count_token = [&]() {
      if (!_stream_speed) { return; }
      const auto now = clock::now();
      ++live.decoded;
      dec_at.emplace_back(live.decoded, now);
      while (dec_at.size() > 129) { dec_at.pop_front(); }
      const auto& [n0, t0] = live.decoded > 128
                                 ? dec_at.front()
                                 : std::pair<int, clock::time_point>(
                                       0, t_decode_start);
      const double s = std::chrono::duration<double>(now - t0).count();
      if (s > 0.0) { live.decode_tps = (live.decoded - n0) / s; }
    };
    // A DECODE THAT SENDS A READER NOTHING still moves the meter: reasoning
    // or a tool call folded out by stream_answer_only, words gathering for
    // stream_words, a token with no text yet. Each beat carries the speed,
    // so where none has gone out for kSpeedGap a beat of no text does --
    // as each prefill piece does. Most of an agentic turn is such a
    // stretch.
    constexpr auto kSpeedGap = std::chrono::milliseconds(250);
    auto speed_heartbeat = [&]() {
      if (_stream_speed && clock::now() - live.last_beat >= kSpeedGap) {
        stream_emit(std::string(), /*end_of_response=*/false);
      }
    };
    // Stream the assistant's tokens to the user as they are produced via
    // the UI delegate's live text stream (stdout by default; the web-ui
    // console under the web delegate). We also accumulate the full text
    // so the per-turn FlexData beat on out-port 0 carries it.
    auto out_stream = session()->open_text_stream();
    std::string assistant_text;
    // `decoded`: a token the decode wrote (not the thinking marker, nor
    // the prefill's own first token): counted for the live speed.
    auto emit_chunk =
        [&assistant_text, &out_stream, &stream_push, &count_token,
         &speed_heartbeat](const std::string& chunk, bool decoded = true) {
          if (decoded) { count_token(); }
          if (!chunk.empty()) {
            assistant_text += chunk;
            out_stream->write(chunk);
            // Feed the streaming out-port (index 1): same text as the
            // live UI stream, re-chunked into ~20-word punctuation-
            // bounded beats.
            stream_push(chunk);
          }
          // After the text's own beat, if it made one.
          if (decoded) { speed_heartbeat(); }
        };

    auto sd = genai::make_reasoning_stream(tok);
    // Thinking-ON templates (Qwen3/Qwen3-VL) open the reasoning block in
    // the PROMPT (`<think>\n` in the assistant extras), so its start
    // token never streams; emit the unified thinking-start marker
    // ourselves so front ends can fold the reasoning. The CLOSE token is
    // generated by the model and the detokenizer rewrites it to
    // media_line::kThinkEnd (as it does both of Gemma's channel tokens).
    if (tpl->assistant_prompt_opens_thinking()) {
      emit_chunk(string(media_line::kThinkStart), /*decoded=*/false);
    }
    // Per-turn sampler — fresh seen-token set each turn so the
    // repetition / presence penalty rolls over cleanly between
    // conversations. Prime with the prompt ids so the very first
    // sampled token already penalises tokens the user just typed.
    genai::Sampler sampler(_sampler_params);
    sampler.prime(prompt_ids);
    const bool sampled_path = !sampler.is_argmax();
    // For sampled decode, re-sample from the prefill's logits (the
    // forward pass that just ran computed them; last_logits() returns
    // them on the host). The prefill stashed argmax as the next id;
    // we replace that with our sampled choice. For argmax decode we
    // keep `next` as the prefill's argmax.
    if (sampled_path && !is_stop(next)) {
      const auto& pre = _lm->last_logits_host();
      if (!pre.empty()) {
        next = sampler.sample(
            std::span<const float>(pre.data(), pre.size()));
      }
    }
    if (next >= 0 && !is_stop(next)) {
      emit_chunk(genai::step(tok, sd, next), /*decoded=*/false);
      sampler.prime(std::span<const int32_t>(&next, 1));
    }
    reason = StopReason::StopToken;
    if (_max_new_tokens <= 1 && !is_stop(next)) {
      // Degenerate budget: prefill produced one token and we're done.
      reason = StopReason::MaxNewTokens;
    }
    int decode_calls = 0;
    // Metal/no-MLX MTP fast path: the bundled MTP speculative head
    // (mtp.safetensors, present on Qwen3.5-OptiQ) drafts ahead so the verifier
    // accepts multiple tokens per forward -- token-exact vs the pdecode loop
    // (greedy) or decode_pipelined (sampling, the verify samples each position).
    // The prefill's first token was already streamed above (and primes the
    // pipeline); on_tokens drops MTP's echo of it (out_ids[0] == next) and emits
    // the rest, stopping as soon as a stop token is seen. Greedy or sampled,
    // penalties included: the verify's seen-sets start from the prompt as
    // pdecode_begin's does.
    // Speculative decode: a DFlash drafter when one is attached (it was
    // asked for by name), else the MTP head unless `mtp` opts out.
    const std::string drafter = _lm->spec_drafter();
    const bool use_spec = next >= 0 && !is_stop(next) && !drafter.empty() &&
        (drafter != genai::spec_decode::kDrafterMtp || _mtp_enabled);
    if (use_spec) {
      bool first_echo = true;
      bool stopped = false;
      int  produced = 0;
      auto on_toks =
          [&](std::span<const int32_t> toks) -> bool {
            for (int32_t id : toks) {
              if (first_echo) { first_echo = false; continue; }
              emit_chunk(genai::step(tok, sd, id));
              ++decode_calls;
            }
            return !ctx.stop_requested() && !interrupted();
          };
      genai::SpecDecodeResult sres;
      _lm->spec_generate(_chat_ctx, next, _max_new_tokens, _sampler_params,
                         is_stop, on_toks, &produced, &stopped, prompt_ids,
                         _draft_block, &sres);
      if (sres.rounds > 0) {
        spec_drafter = drafter;
        spec_rounds_total += sres.rounds;
        spec_drafted_total += sres.drafted;
        spec_accepted_total += sres.accepted;
        session()->info(fmt(
            "TextChatStage('{}'): {} decode: {} tokens in {} rounds "
            "({:.2f} a round), {}/{} drafts accepted", this->id(), drafter,
            produced, sres.rounds, (double)produced / (double)sres.rounds,
            sres.accepted, sres.drafted));
      }
      if (stopped) {
        reason = StopReason::StopToken;
      } else if (interrupted()) {
        reason = StopReason::UserInterrupted;
      } else if (ctx.stop_requested()) {
        reason = StopReason::PipelineStopped;
      } else {
        reason = StopReason::MaxNewTokens;
      }
    } else {
    // Metal/no-MLX: GPU-resident pipelined decode -- the token chain stays
    // on the GPU (in-stream embed + on-device argmax/sampling, no host logit
    // pull), and committing the NEXT token's forward BEFORE detokenize+emit
    // overlaps the GPU with the host's per-token work. Stop-token / abort /
    // budget semantics are preserved: a step (which appends its input
    // token's KV) is committed only after that token is confirmed not-stop.
    // Falls back to the synchronous next_token loop if the backend can't
    // pipeline (e.g. a Llama metal model without the primitive).
    const bool pipelined = _lm->pdecode_begin(
        _chat_ctx, next, prompt_ids,
        _sampler_params, _max_new_tokens);
    // Run-ahead: when the backend rolls back speculative KV (pdecode_end), keep
    // a SECOND forward in flight so the GPU never idles on the CPU command-
    // buffer encode (it runs the next forward while the host detokenizes AND
    // while the CPU encodes the one after). A stop token's speculative forward
    // is rolled back by pdecode_end. Paged backends without rollback stay
    // strictly one-in-flight (commit only after not-stop).
    const bool runahead = pipelined && _lm->pdecode_supports_runahead();
    if (pipelined) {
      // Kick off the forward for token 1 (input = the first token `next`,
      // already confirmed not-stop above) so the GPU is busy immediately.
      bool committed = (next >= 0 && !is_stop(next) && !ctx.stop_requested())
          ? _lm->pdecode_commit(_chat_ctx) : false;
      // Speculative second forward (input = token 1, not yet read) -> two in
      // flight. Discarded by pdecode_end's rollback if token 1 is a stop.
      if (runahead && committed && _max_new_tokens > 1
          && !ctx.stop_requested()) {
        _lm->pdecode_commit(_chat_ctx);
      }
      for (int i = 1; i < _max_new_tokens; ++i) {
        if (ctx.stop_requested()) { reason = StopReason::PipelineStopped; break; }
        // A user interrupt ends the turn here, exactly where a stop
        // token would: everything decoded so far stays in the K/V
        // cache and the partial reply is emitted normally.
        if (interrupted()) { reason = StopReason::UserInterrupted; break; }
        if (is_stop(next)) { reason = StopReason::StopToken; break; }
        if (!committed) { reason = StopReason::DecodeError; break; }
        next = _lm->pdecode_next(_chat_ctx);
        if (next < 0) { reason = StopReason::DecodeError; break; }
        ++decode_calls;
        // Commit token i+1's forward (input = `next`) BEFORE emit so it runs
        // on the GPU while the host detokenizes + streams token i. Only when
        // `next` is not a stop token (else its KV must not be appended).
        const bool cont = (i + 1 < _max_new_tokens) && !is_stop(next)
            && !ctx.stop_requested() && !interrupted();
        committed = cont ? _lm->pdecode_commit(_chat_ctx) : false;
        if (!is_stop(next)) {
          emit_chunk(genai::step(tok, sd, next));
        } else {
          reason = StopReason::StopToken;
        }
        if (i + 1 == _max_new_tokens && !is_stop(next)) {
          reason = StopReason::MaxNewTokens;
        }
      }
      _lm->pdecode_end(_chat_ctx);
    } else
    // Fallback: synchronous next_token(forced) advances the K/V and returns
    // the position's argmax; sampled decode draws from the host logits.
    for (int i = 1; i < _max_new_tokens; ++i) {
      if (ctx.stop_requested()) {
        reason = StopReason::PipelineStopped;
        break;
      }
      if (interrupted()) {
        reason = StopReason::UserInterrupted;
        break;
      }
      if (is_stop(next)) {
        reason = StopReason::StopToken;
        break;
      }
      const int32_t am = _lm->next_token(_chat_ctx, next);
      if (am < 0) {
        reason = StopReason::DecodeError;
        break;
      }
      ++decode_calls;
      if (sampled_path) {
        const auto& lh = _lm->last_logits_host();
        next = lh.empty()
            ? am
            : sampler.sample(
                  std::span<const float>(lh.data(), lh.size()));
      } else {
        next = am;
      }
      if (next < 0) {
        reason = StopReason::DecodeError;
        break;
      }
      if (!is_stop(next)) {
        emit_chunk(genai::step(tok, sd, next));
      } else {
        reason = StopReason::StopToken;
      }
      if (i + 1 == _max_new_tokens && !is_stop(next)) {
        reason = StopReason::MaxNewTokens;
      }
    }
    }
    const auto t_decode_end = clock::now();
    // Finalize the streamed reply (terminates the line on stdio / closes
    // the console entry in the web UI). Then commit the assistant's
    // end-of-turn marker to the K/V cache so the *next* turn sees a
    // clean turn boundary. Without this, the next prefill would tack the
    // new header straight onto the assistant's last content token and
    // confuse the model on long conversations. The EOT commit is
    // bookkeeping, so it isn't included in the decode tok/s figure.
    out_stream->end();
    // Commit the assistant-close token only for a genuine turn close. A
    // turn-CONTINUING stop (Gemma's <|tool_response>, emitted after a
    // tool call to request the result) leaves the turn OPEN so the
    // tool-results turn resumes it in place; committing <end_of_turn>
    // here would break the single-turn tool exchange.
    last_stop_token = next;
    if (assistant_close >= 0 && !tpl->stop_token_continues_turn(next)) {
      (void)_lm->next_token(_chat_ctx, assistant_close);
    }
    decode_calls_total += decode_calls;
    decode_s_total += std::chrono::duration<double>(
        t_decode_end - t_decode_start).count();
    return assistant_text;
  };

  // Plain-text prefill of a round's prompt ids, timed into the
  // accumulators. Returns the predicted next token (-1 on failure).
  // Round 1 with media uses prefill_multimodal_metal inline instead.
  // A prefill's live speed (stream_speed): each piece as the model reads
  // it -- prefill-progress.h; a beat of no text a piece -- or, where the
  // model reads the prompt in one forward, the prompt whole once read.
  auto speed_beat = [&]() {
    if (_stream_speed) { stream_emit(std::string(), false); }
  };
  auto prefill_timed = [&](int total, const auto& run) -> int32_t {
    if (!_stream_speed) { return run(); }
    live.phase = "prefill";
    live.prefill_done = 0;
    live.prefill_total = total;
    auto last = clock::now();
    int  last_done = 0;
    bool pieces = false;
    const bool told = _lm->set_prefill_progress(
        [&](int done, int of) {
          const auto now = clock::now();
          const double sec = std::chrono::duration<double>(now - last)
                                 .count();
          pieces = true;
          live.prefill_tokens = done - last_done;
          live.prefill_tps = sec > 0.0 ? live.prefill_tokens / sec : -1.0;
          live.prefill_done = done;
          live.prefill_total = of;
          last = now;
          last_done = done;
          speed_beat();
        });
    // LET GO ON EVERY WAY OUT: the callback reads this frame, and the
    // model outlives it -- kept warm, holding a parked conversation,
    // shared with the launch's other stages naming its checkpoint -- while
    // a prefill can THROW (Session::error does, the routed-expert cache's
    // failure among its callers). Cleared only after a return, a throw
    // left the next prefill on the model calling into a dead frame.
    struct Untell {
      genai::LoadedLanguageModel* lm;
      bool on;
      ~Untell()
      {
        if (on) { lm->set_prefill_progress({}); }
      }
    } untell{_lm.get(), told};
    const auto t0 = last;
    const int32_t r = run();
    if (!pieces && r >= 0) {
      const double sec = std::chrono::duration<double>(clock::now() - t0)
                             .count();
      live.prefill_tokens = total;
      live.prefill_tps = sec > 0.0 ? total / sec : -1.0;
      live.prefill_done = total;
      speed_beat();
    }
    return r;
  };
  auto prefill_plain =
      [&](std::span<const int32_t> pids) -> int32_t {
    const auto t0 = clock::now();
    const int32_t n = prefill_timed(static_cast<int>(pids.size()), [&] {
      return _lm->prefill(_chat_ctx, pids);
    });
    const auto t1 = clock::now();
    prefill_s_total += std::chrono::duration<double>(t1 - t0).count();
    prefill_n_total += static_cast<int>(pids.size());
    return n;
  };

  // ---- round 1: prefill (media or plain) + decode ------------------
  // Arm the interrupt handler for this turn. Clearing the flag here
  // (rather than after a turn) means an interrupt that lands between
  // turns is dropped instead of killing the next one. Prefill itself
  // is a single un-splittable call, so an interrupt during it is
  // honoured by the decode loop the moment prefill returns -- which is
  // still the right answer for the user, and lets the handler report
  // the interrupt as consumed rather than falling through to "quit".
  struct TurnGuard {
    std::atomic<bool>* gen;
    ~TurnGuard() { gen->store(false, std::memory_order_release); }
  };
  _interrupt.store(false, std::memory_order_release);
  _generating.store(true, std::memory_order_release);
  TurnGuard turn_guard{&_generating};

  int32_t next;
  if (have_media) {
    const auto t_prefill_start = clock::now();
    // ids -> TokenRefs: each pad id takes the next row of its item
    // (items consumed in chunk order per modality); everything else
    // is a plain text id. One (grid_h, grid_w) per IMAGE item feeds
    // mROPE; audio items contribute no grid (1-D RoPE positions).
    const int32_t image_pad = tpl->image_pad_token_id();
    const int32_t audio_pad = tpl->audio_pad_token_id();
    vector<MediaItem*>       imgs;
    vector<MediaItem*>       auds;
    vector<pair<int, int>>   image_grids;
    for (auto& it : items) {
      if (it.kind == genai::MediaChunk::Kind::Image) {
        imgs.push_back(&it);
        image_grids.emplace_back(it.mh, it.mw);
      } else {
        auds.push_back(&it);
      }
    }
    vector<genai::TokenRef> refs;
    refs.reserve(ids.size());
    size_t ii = 0, ai = 0;
    int    io = 0, ao = 0;
    for (int32_t id : ids) {
      genai::TokenRef r;
      if (image_pad >= 0 && id == image_pad && ii < imgs.size()) {
        r.kind = genai::TokenRef::Kind::ImageTokens;
        r.text_id = id;
        if (!imgs[ii]->embeddings_host.empty()) {
          r.embeddings_host = &imgs[ii]->embeddings_host;
        } else {
          r.embeddings_buf = &imgs[ii]->embeddings;
        }
        r.image_token_offset = io++;
        if (io >= imgs[ii]->n_tokens) { ++ii; io = 0; }
      } else if (audio_pad >= 0 && id == audio_pad
                 && ai < auds.size()) {
        r.kind             = genai::TokenRef::Kind::AudioTokens;
        r.embeddings_host  = &auds[ai]->embeddings_host;
        r.audio_token_offset = ao++;
        if (ao >= auds[ai]->n_tokens) { ++ai; ao = 0; }
      } else {
        r.kind    = genai::TokenRef::Kind::Text;
        r.text_id = id;
      }
      refs.push_back(r);
    }
    next = prefill_timed(static_cast<int>(refs.size()), [&] {
      return _lm->prefill_multimodal_metal(
          _chat_ctx, span<const genai::TokenRef>(refs),
          span<const pair<int, int>>(image_grids));
    });
    const auto t_prefill_end = clock::now();
    prefill_s_total += std::chrono::duration<double>(
        t_prefill_end - t_prefill_start).count();
    prefill_n_total += static_cast<int>(ids.size());
  } else {
    next = prefill_plain(ids);
  }
  if (next < 0) {
    session()->warn(fmt(
        "TextChatStage('{}'): prefill failed (returned -1) after "
        "{} input tokens at ctx_pos={}. Most likely the K/V page "
        "pool (max_pages={}, page_tokens={}) is full -- the running "
        "conversation has outgrown the configured budget. Use "
        "`/clear` to reset the context or relaunch the pipeline "
        "with a larger max_pages. Emitting empty turn beat.",
        this->id(),
        static_cast<int>(ids.size()),
        _chat_ctx.seq_len(),
        _max_pages, _page_tokens));
    co_await ctx.write(0,
        build_turn_payload("", 0, 0, current_ctx_pos()));
    co_return;
  }
  _seeded = true;
  std::string assistant_text = decode_turn(next, ids);

  // ---- tool-call rounds (MCP) --------------------------------------
  // Scan the reply for <tool_call> blocks; run each tool locally, feed
  // the results back as a tool-response turn, and decode again. Repeat
  // until the model answers without calling a tool, or we hit the round
  // cap (a guard against a model that loops on tool calls). The FlexData
  // `text` beat carries the FINAL round's answer; every round streams.
  if (tools_active) {
    constexpr int kMaxToolRounds = 8;
    // Triage helpers: count the family's tool-call open markers, and cap
    // a string for logging (tool code / results can be large). The marker
    // is family-specific ("<tool_call>" for ChatML/Qwen, "<|tool_call>"
    // for Gemma-4) so it comes from the template.
    const string_view call_marker = tpl->tool_call_open_marker();
    auto count_markers = [&call_marker](const string& s) {
      int n = 0;
      for (size_t p = s.find(call_marker); p != string::npos;
           p = s.find(call_marker, p + call_marker.size())) {
        ++n;
      }
      return n;
    };
    auto excerpt = [](const string& s, size_t cap) {
      return s.size() <= cap ? s
                             : s.substr(0, cap) + "...[+"
                                   + std::to_string(s.size() - cap) + "B]";
    };
    // The specs the system turn advertised: what a call's values are
    // typed by.
    const string tools_json = _tools.tools_json();
    int tool_round = 0;
    while (true) {
      // An interrupted turn stops here too: running the tools the
      // model asked for -- and decoding another round on top -- is
      // exactly the work the user just asked us to abandon.
      if (interrupted()) { break; }
      // The calls are the ANSWER's: one the model drafted, or only
      // mentioned, while it reasoned is not a call it made.
      const string answer = media_line::reply_without_thinking(assistant_text);
      const int markers = count_markers(answer);
      const int in_reasoning = count_markers(assistant_text) - markers;
      auto calls = tpl->parse_tool_calls(answer, tools_json);
      // One trace per scan so a tool turn is always followed in the debug
      // log -- both when it fires and when it silently produces nothing.
      session()->log_debug(fmt(
          "TextChatStage('{}'): tool scan (round {}): {} tool-call "
          "marker(s) in the answer ({} in the reasoning, not read), {} "
          "parsed call(s), reply {} chars",
          this->id(), tool_round, markers, in_reasoning,
          static_cast<int>(calls.size()),
          static_cast<int>(assistant_text.size())));
      if (calls.empty()) {
        if (markers > 0) {
          // The model TRIED to call a tool but nothing parsed -- almost
          // always a malformed call (e.g. unescaped quotes inside a
          // `code` argument). This is exactly why such a turn "ends" with
          // no tool result: the raw block is returned verbatim. Make it
          // visible (warn) and dump the offending payload for triage.
          session()->warn(fmt(
              "TextChatStage('{}'): the model emitted {} tool-call "
              "block(s) that did not parse; no tool ran and the raw block "
              "is returned. Enable debug logging to see the payload (a "
              "common cause is malformed arguments).",
              this->id(), markers));
          const size_t a = answer.find(call_marker);
          const string blk = (a == string::npos) ? answer : answer.substr(a);
          session()->log_debug(fmt(
              "TextChatStage('{}'): unparsed tool-call payload: {}",
              this->id(), excerpt(blk, 2000)));
        }
        break;
      }
      if (++tool_round > kMaxToolRounds) {
        session()->warn(fmt(
            "TextChatStage('{}'): reached the tool-call round cap ({}) "
            "in one turn; not running further tool calls.",
            this->id(), kMaxToolRounds));
        break;
      }
      vector<string> results;
      vector<string> tool_names;
      results.reserve(calls.size());
      tool_names.reserve(calls.size());
      for (const auto& c : calls) {
        session()->info(fmt(
            "TextChatStage('{}'): tool call '{}' args {}",
            this->id(), c.name, excerpt(c.arguments_json, 512)));
        string res = _tools.dispatch(c);
        session()->log_debug(fmt(
            "TextChatStage('{}'): tool '{}' returned {} chars: {}",
            this->id(), c.name, static_cast<int>(res.size()),
            excerpt(res, 1000)));
        results.push_back(std::move(res));
        tool_names.push_back(c.name);
      }
      vector<int32_t> tr_ids;
      if (!tpl->render_tool_results_turn(
              span<const string>(tool_names.data(), tool_names.size()),
              span<const string>(results.data(), results.size()),
              &tr_ids)
          || tr_ids.empty()) {
        session()->log_debug(fmt(
            "TextChatStage('{}'): tool-results turn rendered no tokens "
            "(template '{}'); ending the tool loop",
            this->id(), tpl->family_name()));
        break;
      }
      const int32_t tn = prefill_plain(tr_ids);
      if (tn < 0) {
        session()->warn(fmt(
            "TextChatStage('{}'): prefill of the tool-response turn "
            "failed (returned -1) at ctx_pos={}; assistant turn "
            "truncated.", this->id(), _chat_ctx.seq_len()));
        reason = StopReason::DecodeError;
        break;
      }
      session()->log_debug(fmt(
          "TextChatStage('{}'): fed {} tool result(s) back as {} tokens; "
          "decoding round {}", this->id(),
          static_cast<int>(results.size()),
          static_cast<int>(tr_ids.size()), tool_round));
      assistant_text = decode_turn(tn, tr_ids);
    }
  }

  // If the tool loop exited with the assistant turn still OPEN in the
  // K/V cache -- the last decode stopped on a turn-continuing token
  // (Gemma's <|tool_response>) but we stopped feeding tools (no
  // parseable call, the round cap, or a prefill error) -- close it now
  // so the next user turn starts on a clean boundary. A no-op for
  // families whose stop tokens all close the turn, and for turns that
  // ended on a genuine stop (assistant_close already committed).
  if (assistant_close >= 0
      && tpl->stop_token_continues_turn(last_stop_token)) {
    (void)_lm->next_token(_chat_ctx, assistant_close);
  }

  const double prefill_s    = prefill_s_total;
  const double decode_s     = decode_s_total;
  const int    prefill_n    = prefill_n_total;
  const int    decode_calls = decode_calls_total;
  const double prefill_tps =
      prefill_s > 0.0 ? prefill_n / prefill_s : 0.0;
  const double decode_tps =
      decode_s > 0.0 ? decode_calls / decode_s : 0.0;
  // ctx_pos is the context's K/V length AFTER this turn (incl. the
  // just-committed assistant close token) -- how full the
  // max_pages*page_tokens budget is.
  session()->info(fmt(
      "TextChatStage('{}'): prefill {} tok in {:.3f} s = {:.1f} tok/s, "
      "decode {} tok in {:.3f} s = {:.1f} tok/s, ctx_pos {}",
      this->id(),
      prefill_n, prefill_s, prefill_tps,
      decode_calls, decode_s, decode_tps,
      static_cast<std::int64_t>(_chat_ctx.seq_len())));

  // Tell the user *why* the turn ended when it wasn't a natural
  // model-emitted stop token. Silent on the happy path so well-
  // behaved turns stay quiet in the log.
  switch (reason) {
  case StopReason::StopToken:
    break;
  case StopReason::MaxNewTokens:
    session()->warn(fmt(
        "TextChatStage('{}'): hit max_new_tokens budget ({}) before "
        "the model emitted a stop token; assistant turn truncated. "
        "Increase max_new_tokens in the stage config to allow longer "
        "responses.",
        this->id(), _max_new_tokens));
    break;
  case StopReason::DecodeError:
    session()->warn(fmt(
        "TextChatStage('{}'): decode failed mid-generation at "
        "ctx_pos={} after {} of up to {} new tokens. Most likely the "
        "K/V page pool (max_pages={}, page_tokens={}) ran out -- the "
        "conversation has outgrown the configured budget. Use "
        "`/clear` to reset the context or relaunch the pipeline "
        "with a larger max_pages / page_tokens. Assistant turn "
        "truncated.",
        this->id(), _chat_ctx.seq_len(), decode_calls,
        _max_new_tokens, _max_pages, _page_tokens));
    break;
  case StopReason::PipelineStopped:
    session()->warn(fmt(
        "TextChatStage('{}'): pipeline stop requested mid-generation "
        "after {} new tokens; assistant turn truncated.",
        this->id(), decode_calls));
    break;
  case StopReason::UserInterrupted:
    // A deliberate user action, not a fault -- info, not warn. The
    // context keeps the partial turn, so the conversation continues
    // from here as if the model had stopped on its own.
    session()->info(fmt(
        "TextChatStage('{}'): interrupted by the user after {} new "
        "tokens; the partial reply is kept and the conversation "
        "continues.",
        this->id(), decode_calls));
    break;
  }

  // ---- a CONVERSATION's turn ends: its context kept for the next ------
  // Closed as the conversation rendered again reads (ChatML's "\n" after
  // <|im_end|>), so the next beat's messages follow it exactly; then
  // parked under its key with the model -- saved to its folder when the
  // model goes -- or kept by the stage. The reply's tool calls go back
  // to the host, which runs them and sends their results as the next
  // beat's tool messages.
  FlexData conv_calls = FlexData::make_array();
  string   conv_finish;
  int64_t  conv_ctx_pos = current_ctx_pos();
  if (conv.on) {
    if (reason != StopReason::DecodeError && _chat_ctx.valid()) {
      vector<int32_t> sep;
      tpl->render_turn_separator(&sep);
      for (int32_t id : sep) { (void)_lm->next_token(_chat_ctx, id); }
    }
    conv_ctx_pos = current_ctx_pos();
    vector<McpToolCall> calls;
    if (!conv.tools_json.empty()) {
      // The answer's calls, not the reasoning's (as in the tool rounds).
      calls = tpl->parse_tool_calls(
          media_line::reply_without_thinking(assistant_text),
          conv.tools_json);
    }
    {
      auto arr = conv_calls.as_array();
      for (const auto& c : calls) {
        FlexData o = FlexData::make_object();
        {
          auto oo = o.as_object();
          oo.insert("name", FlexData::make_string(c.name));
          oo.insert("arguments", FlexData::make_string(c.arguments_json));
        }
        arr.push_back(std::move(o));
      }
    }
    switch (reason) {
    case StopReason::StopToken:       conv_finish = "stop"; break;
    case StopReason::MaxNewTokens:    conv_finish = "length"; break;
    case StopReason::UserInterrupted: conv_finish = "interrupted"; break;
    case StopReason::PipelineStopped: conv_finish = "stopped"; break;
    case StopReason::DecodeError:     conv_finish = "error"; break;
    }
    if (!calls.empty()) { conv_finish = "tool_calls"; }
    vector<uint64_t> held = conv_digests;
    held.push_back(message_digest(ConvMessage{"assistant", assistant_text,
                                              string()}));
    if (reason == StopReason::DecodeError || !_chat_ctx.valid()) {
      // A context a decode broke off in is not kept: the next beat
      // starts again from its messages.
      _chat_ctx = _lm->make_context();
      _seeded = false;
    } else if (!conv.key.empty()) {
      string spill;
      if (!conv.dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(conv.dir, ec);
        spill = context_file(conv.dir, conv.key);
      }
      // The warm hold renewed FIRST: it runs from the last reply's end,
      // so the host's pause plus this turn may have outlasted it, and a
      // context parked with no hold is saved now, or let go.
      renew_warm_();
      if (auto* mgr = session()->services()->generative_model_manager()) {
        mgr->park_context(conv.key, _lm, std::move(_chat_ctx),
                          digests_meta(held), spill);
      }
      _chat_ctx = genai::LoadedLanguageModel::Context{};
      _seeded = false;
    } else {
      _conv_digests = std::move(held);
      _conv_valid = true;
    }
  }

  // Close the streaming out-port for this turn: the tail text goes out
  // as the final {text, end_of_response=true} beat (before the complete
  // per-turn record on out-port 0, so a consumer sees the reply end).
  stream_finish();

  // Emit the per-turn FlexData object on out-port 0. When nothing is
  // wired downstream the runtime drops this write; when a feedback
  // pair (or any other consumer) is wired, it observes one beat per
  // assistant turn carrying the response plus timing/position
  // metadata.
  FlexData fd = FlexData::make_object();
  {
    auto root = fd.as_object();
    root.insert("text",
        FlexData::make_string(assistant_text));
    root.insert("prefill_ms",
        FlexData::make_int(
            static_cast<int64_t>(prefill_s * 1000.0)));
    root.insert("decode_ms",
        FlexData::make_int(
            static_cast<int64_t>(decode_s * 1000.0)));
    root.insert("decoded", FlexData::make_int(decode_calls_total));
    root.insert("prefilled", FlexData::make_int(prefill_n_total));
    root.insert("ctx_pos", FlexData::make_int(conv_ctx_pos));
    if (spec_rounds_total > 0) {
      root.insert("drafter", FlexData::make_string(spec_drafter));
      root.insert("rounds", FlexData::make_int(spec_rounds_total));
      root.insert("drafted", FlexData::make_int(spec_drafted_total));
      root.insert("accepted", FlexData::make_int(spec_accepted_total));
    }
    if (conv.on) {
      root.insert("content", FlexData::make_string(reply_words(
          assistant_text, tpl->tool_call_open_marker(),
          tpl->tool_call_close_marker())));
      root.insert("tool_calls", std::move(conv_calls));
      root.insert("finish", FlexData::make_string(conv_finish));
      root.insert("reused", FlexData::make_int(conv_reused));
      root.insert("restored", FlexData::make_string(conv_restored));
      root.insert("ctx_bytes", FlexData::make_int(
          static_cast<int64_t>(_lm->kv_bytes())));
    }
  }
  co_await ctx.write(0,
      make_payload<FlexDataPayload>(std::move(fd)));
#else
  (void)user_text;
  // No apple-silicon LLM in this build: still emit a beat so feedback
  // loops don't hang. ctx_pos is 0 because there is no LM / no K/V ctx.
  co_await ctx.write(0,
      build_turn_payload("", 0, 0, 0));
#endif
  co_return;
}

VPIPE_REGISTER_STAGE(TextChatStage)
VPIPE_REGISTER_SPEC(TextChatStage, kSpec)

}
