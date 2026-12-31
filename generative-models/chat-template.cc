#include "generative-models/chat-template.h"

#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/media-line.h"
#include "generative-models/model-loader.h"
#include "generative-models/shared/mcp/mcp-tools.h"
#include "generative-models/tokenizer.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <exception>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vpipe::genai {

namespace {

// Convenience: encode `text` via the tokenizer and append to dst.
void
append_text_(const Tokenizer&            tok,
             std::string_view            text,
             std::vector<std::int32_t>*  dst)
{
  auto piece = tok.encode(std::string(text));
  dst->insert(dst->end(), piece.begin(), piece.end());
}

// Convenience: look up a special token id. Returns -1 when missing,
// which is the same sentinel Tokenizer::special_token_id uses.
std::int32_t
sp_(const Tokenizer& tok, const char* name)
{
  return tok.special_token_id(name);
}

// Push `id` to dst when valid. Returns false if id < 0 so the caller
// can flag a missing-special-token warning at construction time.
bool
push_sp_(std::int32_t                id,
         std::vector<std::int32_t>*  dst)
{
  if (id < 0) {
    return false;
  }
  dst->push_back(id);
  return true;
}

// ---------------------------------------------------------------------
// Gemma-4 tool-calling DSL helpers.
//
// Gemma-4 advertises tools and exchanges calls/results in a bespoke text
// DSL (see the model's chat_template.jinja), NOT the Hermes JSON the
// ChatML families use. String values are wrapped in the special `<|"|>`
// quote token; structural punctuation ({}:,[]) and identifiers are plain
// text. The HF tokenizer BPEs each maximal text run BETWEEN special
// tokens as one unit (e.g. ":{" and "}}" are each single tokens), so we
// MUST accumulate contiguous text and flush it in one append_text_ call
// per run -- splitting a run into several encode() calls can pick
// different BPE merges and drift off the trained token sequence.
// ---------------------------------------------------------------------

// The literal Gemma string-quote token, as it appears in decoded text.
constexpr std::string_view kGemmaQuote = "<|\"|>";

// Accumulates plain text and flushes it as ONE BPE segment, interleaved
// with single special-token ids -- mirrors HF's "split on special
// tokens, BPE each segment" pipeline.
struct GemmaEmit {
  const Tokenizer&           tok;
  std::vector<std::int32_t>* dst;
  std::string                run;

  void text(std::string_view s) { run.append(s); }
  void flush()
  {
    if (!run.empty()) {
      append_text_(tok, run, dst);
      run.clear();
    }
  }
  void sp(std::int32_t id)
  {
    flush();
    if (id >= 0) {
      dst->push_back(id);
    }
  }
  // `<|"|>text<|"|>` -- Gemma's quoted-string form (`q` is the id of the
  // `<|"|>` special token).
  void quoted(std::int32_t q, std::string_view s)
  {
    sp(q);
    text(s);
    sp(q);
  }
};

// Trim ASCII whitespace from both ends of a view.
std::string_view
trim_sv_(std::string_view s)
{
  const std::size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string_view::npos) {
    return {};
  }
  const std::size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

// An added token of a vocab: its literal and id (-1: not in this one).
struct AddedMark {
  std::string_view text;
  std::int32_t     id;
};

// A text run as HF's tokenizer reads it: the added tokens in it split
// out as their single ids, each run between them encoded whole. vpipe's
// encoder does not split added tokens itself, so a `<tool_call>` appended
// as text reaches the model as `<`, `tool`, `_call`, `>` -- not the one
// token it was trained on and decodes. A mark not in the vocab stays
// text.
void
append_split_(const Tokenizer&             tok,
              std::string_view             text,
              std::span<const AddedMark>   marks,
              std::vector<std::int32_t>*   dst)
{
  std::size_t pos = 0;
  while (pos < text.size()) {
    std::size_t      at  = std::string_view::npos;
    const AddedMark* hit = nullptr;
    for (const auto& m : marks) {
      if (m.id < 0 || m.text.empty()) { continue; }
      const std::size_t p = text.find(m.text, pos);
      if (p < at) {
        at  = p;
        hit = &m;
      }
    }
    if (hit == nullptr) {
      append_text_(tok, text.substr(pos), dst);
      return;
    }
    if (at > pos) {
      append_text_(tok, text.substr(pos, at - pos), dst);
    }
    dst->push_back(hit->id);
    pos = at + hit->text.size();
  }
}

// A float as Python's repr spells it, which is json.dumps's: the
// shortest digits that read back, in fixed notation from 1e-4 up to (not
// including) 1e16 -- a whole number keeping its ".0" -- else d.ddde+XX.
// FlexData writes the shortest of fixed and exponent, so 1.0 as `1` and
// 1e15 as `1e+15`, where the template's `tojson` writes `1.0` and
// `1000000000000000.0`.
std::string
py_float_repr_(double v)
{
  if (std::isnan(v)) { return "NaN"; }
  if (std::isinf(v)) { return v < 0 ? "-Infinity" : "Infinity"; }
  if (v == 0.0) { return std::signbit(v) ? "-0.0" : "0.0"; }
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof(buf), v,
                               std::chars_format::scientific);
  std::string_view sci(buf, (std::size_t)(r.ptr - buf));   // -1.25e+03
  std::string out;
  if (sci.front() == '-') {
    out.push_back('-');
    sci.remove_prefix(1);
  }
  const std::size_t ep = sci.find('e');
  std::string digits;
  for (char c : sci.substr(0, ep)) {
    if (c != '.') { digits.push_back(c); }
  }
  int e10 = 0;
  std::from_chars(sci.data() + ep + 1 + (sci[ep + 1] == '+' ? 1 : 0),
                  sci.data() + sci.size(), e10);
  // The value is 0.<digits> x 10^decpt; Python's repr goes to an
  // exponent when decpt <= -4 or decpt > 16.
  const int decpt = e10 + 1;
  const int nd = (int)digits.size();
  if (decpt > -4 && decpt <= 16) {
    if (decpt <= 0) {
      out += "0.";
      out.append((std::size_t)-decpt, '0');
      out += digits;
    } else if (decpt >= nd) {
      out += digits;
      out.append((std::size_t)(decpt - nd), '0');
      out += ".0";
    } else {
      out.append(digits, 0, (std::size_t)decpt);
      out.push_back('.');
      out.append(digits, (std::size_t)decpt, std::string::npos);
    }
    return out;
  }
  out.push_back(digits[0]);
  if (nd > 1) {
    out.push_back('.');
    out.append(digits, 1, std::string::npos);
  }
  const int x = decpt - 1;
  out += x < 0 ? "e-" : "e+";
  const std::string xs = std::to_string(x < 0 ? -x : x);
  if (xs.size() < 2) { out.push_back('0'); }
  out += xs;
  return out;
}

// A JSON value as the HF chat templates' `tojson` writes it -- Python's
// json.dumps with its default separators, `", "` and `": "` -- where
// FlexData writes it compact. Strings, integers and the rest are
// FlexData's own spelling, which is Python's; a float is Python's repr.
void
hf_tojson_(const FlexData& v, std::string* out)
{
  if (v.is_real()) {
    out->append(py_float_repr_(v.get_real()));
    return;
  }
  if (v.is_object()) {
    out->push_back('{');
    bool first = true;
    for (const auto& [k, x] : v.as_object()) {
      if (!first) { out->append(", "); }
      first = false;
      out->append(FlexData::make_string(k).to_json(false));
      out->append(": ");
      hf_tojson_(x, out);
    }
    out->push_back('}');
    return;
  }
  if (v.is_array()) {
    out->push_back('[');
    const auto a = v.as_array();
    for (std::size_t i = 0; i < a.size(); ++i) {
      if (i > 0) { out->append(", "); }
      hf_tojson_(a[i], out);
    }
    out->push_back(']');
    return;
  }
  out->append(v.to_json(false));
}

// Qwen3.5 / 3.6 / 3.8's call format and its reminder, as their
// published chat_template.jinja writes them after `</tools>`.
constexpr std::string_view kQwen35ToolFormat =
    "\n\nIf you choose to call a function ONLY reply in the following "
    "format with NO suffix:\n\n<tool_call>\n<function=example_function_"
    "name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
    "<parameter=example_parameter_2>\nThis is the value for the second "
    "parameter\nthat can span\nmultiple lines\n</parameter>\n</function>"
    "\n</tool_call>\n\n<IMPORTANT>\nReminder:\n- Function calls MUST "
    "follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n- You may provide optional "
    "reasoning for your function call in natural language BEFORE the "
    "function call, but NOT after\n- If there is no function call "
    "available, answer the question like normal with your current "
    "knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>";

// Normalise a JSON-Schema `type` field to Gemma's upper-case type name.
// `type` may be a string ("string") or, for a union type
// (["string","array"]), an array -- we take the first string element (the
// reference macro assumes a scalar type; this keeps a union from breaking
// the render). Empty/other -> "STRING".
std::string
gemma_type_upper_(const FlexData& type_field)
{
  auto up = [](std::string_view s) {
    std::string o(s);
    for (char& c : o) {
      c = static_cast<char>(
          std::toupper(static_cast<unsigned char>(c)));
    }
    return o;
  };
  if (type_field.is_string()) {
    return up(type_field.get_string());
  }
  if (type_field.is_array()) {
    auto arr = type_field.as_array();
    for (const auto& el : arr) {
      if (el.is_string()) {
        return up(el.get_string());
      }
    }
  }
  return "STRING";
}

// Sorted key list of a JSON object (the Jinja `| dictsort`).
std::vector<std::string>
sorted_keys_(const FlexData& obj)
{
  std::vector<std::string> keys;
  if (obj.is_object()) {
    auto o = obj.as_object();
    for (const auto& kv : o) {
      keys.emplace_back(kv.first);
    }
    std::sort(keys.begin(), keys.end());
  }
  return keys;
}

// Render a JSON value in Gemma's argument DSL, mirroring the Jinja
// `format_argument` macro: strings -> `<|"|>s<|"|>`, bool -> true/false,
// numbers -> literal, objects -> `{k:v,...}` (keys dictsorted, escaped
// with `<|"|>` iff escape_keys), arrays -> `[v,...]`.
void
gemma_format_argument_(GemmaEmit& e, std::int32_t q,
                       const FlexData& v, bool escape_keys)
{
  if (v.is_string()) {
    e.quoted(q, v.get_string());
    return;
  }
  if (v.is_bool()) {
    e.text(v.get_bool() ? "true" : "false");
    return;
  }
  if (v.is_object()) {
    e.text("{");
    const std::vector<std::string> keys = sorted_keys_(v);
    auto o = v.as_object();
    bool first = true;
    for (const auto& k : keys) {
      if (!first) { e.text(","); }
      first = false;
      if (escape_keys) { e.quoted(q, k); }
      else             { e.text(k); }
      e.text(":");
      gemma_format_argument_(e, q, o.at(k), escape_keys);
    }
    e.text("}");
    return;
  }
  if (v.is_array()) {
    e.text("[");
    auto a = v.as_array();
    bool first = true;
    for (const auto& item : a) {
      if (!first) { e.text(","); }
      first = false;
      gemma_format_argument_(e, q, item, escape_keys);
    }
    e.text("]");
    return;
  }
  if (v.is_null()) {
    e.text("null");
    return;
  }
  // numbers (int/uint/real): emit the literal JSON form.
  e.text(v.to_json(false));
}

// Forward declaration (properties <-> nested-object recursion).
void gemma_render_property_(GemmaEmit& e, std::int32_t q,
                            const FlexData& prop);

// Render a properties map body: `k1:{...},k2:{...}` for each property,
// keys dictsorted.
void
gemma_render_properties_(GemmaEmit& e, std::int32_t q,
                         const FlexData& properties)
{
  const std::vector<std::string> keys = sorted_keys_(properties);
  auto o = properties.as_object();
  bool first = true;
  for (const auto& k : keys) {
    if (!first) { e.text(","); }
    first = false;
    e.text(k);
    e.text(":");
    gemma_render_property_(e, q, o.at(k));
  }
}

// Render one property's JSON-Schema value as Gemma's `{ ...fields...
// type:<|"|>T<|"|>}` block. Mirrors the per-property body of the Jinja
// `format_parameters` macro for the schema features tools use in
// practice: description, enum (string), nullable, nested object
// (properties + required), and the trailing type.
void
gemma_render_property_(GemmaEmit& e, std::int32_t q,
                       const FlexData& prop)
{
  e.text("{");
  bool add_comma = false;
  auto comma = [&]() {
    if (add_comma) { e.text(","); }
    else           { add_comma = true; }
  };
  std::string type_up = "STRING";
  if (prop.is_object()) {
    auto o = prop.as_object();
    if (o.contains("description")) {
      FlexData d = o.at("description");
      if (d.is_string()) {
        comma();
        e.text("description:");
        e.quoted(q, d.get_string());
      }
    }
    if (o.contains("type")) {
      type_up = gemma_type_upper_(o.at("type"));
    }
    if (type_up == "STRING" && o.contains("enum")) {
      FlexData en = o.at("enum");
      if (en.is_array()) {
        comma();
        e.text("enum:");
        gemma_format_argument_(e, q, en, /*escape_keys=*/true);
      }
    }
    if (o.contains("nullable")) {
      FlexData nu = o.at("nullable");
      if (nu.is_bool() && nu.get_bool()) {
        comma();
        e.text("nullable:true");
      }
    }
    if (type_up == "OBJECT") {
      if (o.contains("properties")) {
        FlexData props = o.at("properties");
        if (props.is_object() && props.as_object().size() > 0) {
          comma();
          e.text("properties:{");
          gemma_render_properties_(e, q, props);
          e.text("}");
        }
      }
      if (o.contains("required")) {
        FlexData req = o.at("required");
        if (req.is_array() && req.as_array().size() > 0) {
          comma();
          e.text("required:[");
          auto ra = req.as_array();
          bool rf = true;
          for (const auto& r : ra) {
            if (!rf) { e.text(","); }
            rf = false;
            if (r.is_string()) { e.quoted(q, r.get_string()); }
          }
          e.text("]");
        }
      }
    }
  }
  comma();
  e.text("type:");
  e.quoted(q, type_up);
  e.text("}");
}

// Render one tool as `<|tool>declaration:NAME{...}<tool|>`. `tool` is one
// function spec in the Hermes/OpenAI shape
// ({"type":"function","function":{name,description,parameters}}), the
// same object McpToolRegistry::tools_json() emits per line.
void
gemma_render_declaration_(GemmaEmit& e, std::int32_t q,
                          std::int32_t tool_open, std::int32_t tool_close,
                          const FlexData& tool)
{
  if (!tool.is_object()) { return; }
  auto to = tool.as_object();
  if (!to.contains("function")) { return; }
  FlexData fn = to.at("function");
  if (!fn.is_object()) { return; }
  auto fo = fn.as_object();
  std::string name;
  if (fo.contains("name") && fo.at("name").is_string()) {
    name = std::string(fo.at("name").get_string());
  }
  std::string desc;
  if (fo.contains("description") && fo.at("description").is_string()) {
    desc = std::string(fo.at("description").get_string());
  }

  e.sp(tool_open);
  e.text("declaration:");
  e.text(name);
  e.text("{description:");
  e.quoted(q, desc);
  if (fo.contains("parameters")) {
    FlexData params = fo.at("parameters");
    if (params.is_object() && params.as_object().size() > 0) {
      auto po = params.as_object();
      e.text(",parameters:{");
      if (po.contains("properties")) {
        FlexData props = po.at("properties");
        if (props.is_object() && props.as_object().size() > 0) {
          e.text("properties:{");
          gemma_render_properties_(e, q, props);
          e.text("},");
        }
      }
      if (po.contains("required")) {
        FlexData req = po.at("required");
        if (req.is_array() && req.as_array().size() > 0) {
          e.text("required:[");
          auto ra = req.as_array();
          bool rf = true;
          for (const auto& r : ra) {
            if (!rf) { e.text(","); }
            rf = false;
            if (r.is_string()) { e.quoted(q, r.get_string()); }
          }
          e.text("],");
        }
      }
      std::string ptype = "OBJECT";
      if (po.contains("type")) {
        ptype = gemma_type_upper_(po.at("type"));
      }
      e.text("type:");
      e.quoted(q, ptype);
      e.text("}");             // close the parameters object
    }
  }
  e.text("}");                 // close the declaration
  e.sp(tool_close);
}

// Parse one Gemma argument-DSL value at s[pos] into `out`; advance pos.
// Grammar: string=<|"|>...<|"|>, {k:v,...}, [v,...], true/false, null,
// number. Object keys are barewords up to ':'. Returns false on
// malformed input.
bool
parse_gemma_dsl_value_(std::string_view s, std::size_t& pos,
                       FlexData* out)
{
  auto skip_ws = [&]() {
    while (pos < s.size()
           && (s[pos] == ' ' || s[pos] == '\t'
               || s[pos] == '\n' || s[pos] == '\r')) {
      ++pos;
    }
  };
  skip_ws();
  if (pos >= s.size()) { return false; }

  // string: <|"|> ... <|"|>
  if (s.compare(pos, kGemmaQuote.size(), kGemmaQuote) == 0) {
    const std::size_t start = pos + kGemmaQuote.size();
    const std::size_t end = s.find(kGemmaQuote, start);
    if (end == std::string_view::npos) { return false; }
    *out = FlexData::make_string(s.substr(start, end - start));
    pos = end + kGemmaQuote.size();
    return true;
  }
  // object: { key:value , ... }
  if (s[pos] == '{') {
    ++pos;
    FlexData obj = FlexData::make_object();
    auto o = obj.as_object();
    skip_ws();
    if (pos < s.size() && s[pos] == '}') {
      ++pos;
      *out = std::move(obj);
      return true;
    }
    while (true) {
      skip_ws();
      const std::size_t kstart = pos;
      while (pos < s.size() && s[pos] != ':' && s[pos] != '}') { ++pos; }
      if (pos >= s.size() || s[pos] != ':') { return false; }
      const std::string_view key = trim_sv_(s.substr(kstart, pos - kstart));
      ++pos;   // consume ':'
      FlexData val;
      if (!parse_gemma_dsl_value_(s, pos, &val)) { return false; }
      if (!key.empty()) {
        o.insert_or_assign(key, std::move(val));
      }
      skip_ws();
      if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
      if (pos < s.size() && s[pos] == '}') { ++pos; break; }
      return false;
    }
    *out = std::move(obj);
    return true;
  }
  // array: [ value , ... ]
  if (s[pos] == '[') {
    ++pos;
    FlexData arr = FlexData::make_array();
    auto a = arr.as_array();
    skip_ws();
    if (pos < s.size() && s[pos] == ']') {
      ++pos;
      *out = std::move(arr);
      return true;
    }
    while (true) {
      FlexData val;
      if (!parse_gemma_dsl_value_(s, pos, &val)) { return false; }
      a.push_back(std::move(val));
      skip_ws();
      if (pos < s.size() && s[pos] == ',') { ++pos; continue; }
      if (pos < s.size() && s[pos] == ']') { ++pos; break; }
      return false;
    }
    *out = std::move(arr);
    return true;
  }
  // scalar: read until , } ] or end, then classify.
  const std::size_t start = pos;
  while (pos < s.size()
         && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') {
    ++pos;
  }
  const std::string_view tok = trim_sv_(s.substr(start, pos - start));
  if (tok == "true")  { *out = FlexData::make_bool(true);  return true; }
  if (tok == "false") { *out = FlexData::make_bool(false); return true; }
  if (tok.empty() || tok == "null") {
    *out = FlexData::make_null();
    return true;
  }
  const bool looks_int =
      tok.find('.') == std::string_view::npos
      && tok.find('e') == std::string_view::npos
      && tok.find('E') == std::string_view::npos;
  try {
    if (looks_int) {
      *out = FlexData::make_int(
          static_cast<std::int64_t>(std::stoll(std::string(tok))));
    } else {
      *out = FlexData::make_real(std::stod(std::string(tok)));
    }
  } catch (const std::exception&) {
    // Not a number -- keep the bareword as a string.
    *out = FlexData::make_string(tok);
  }
  return true;
}

// Extract every `<|tool_call>call:NAME{...}<tool_call|>` block Gemma-4
// emitted, converting each call's argument DSL into a JSON object string
// the dispatcher consumes. Malformed blocks are skipped; an empty result
// means the turn made no tool calls.
std::vector<vpipe::McpToolCall>
parse_gemma_tool_calls_(const std::string& text)
{
  static constexpr std::string_view kOpen  = "<|tool_call>";
  static constexpr std::string_view kClose = "<tool_call|>";
  static constexpr std::string_view kCall  = "call:";
  std::vector<vpipe::McpToolCall> calls;
  std::size_t pos = 0;
  while (true) {
    const std::size_t o = text.find(kOpen, pos);
    if (o == std::string::npos) { break; }
    const std::size_t inner = o + kOpen.size();
    const std::size_t c = text.find(kClose, inner);
    const std::string_view block = (c == std::string::npos)
        ? std::string_view(text).substr(inner)
        : std::string_view(text).substr(inner, c - inner);
    pos = (c == std::string::npos) ? text.size() : c + kClose.size();

    const std::size_t cp = block.find(kCall);
    if (cp == std::string_view::npos) { continue; }
    const std::size_t nstart = cp + kCall.size();
    const std::size_t brace = block.find('{', nstart);
    if (brace == std::string_view::npos) { continue; }
    const std::string_view name =
        trim_sv_(block.substr(nstart, brace - nstart));
    if (name.empty()) { continue; }

    vpipe::McpToolCall call;
    call.name = std::string(name);
    call.arguments_json = "{}";
    std::size_t p = brace;
    FlexData args;
    if (parse_gemma_dsl_value_(block, p, &args) && args.is_object()) {
      call.arguments_json = args.to_json(false);
    }
    calls.push_back(std::move(call));
  }
  return calls;
}

// ---------------------------------------------------------------------
// Llama-3 chat template.
// ---------------------------------------------------------------------
class Llama3ChatTemplate final : public ChatTemplate {
public:
  explicit Llama3ChatTemplate(const Tokenizer& tok)
    : _tok(tok)
    , _bos      (sp_(tok, "<|begin_of_text|>"))
    , _hdr_start(sp_(tok, "<|start_header_id|>"))
    , _hdr_end  (sp_(tok, "<|end_header_id|>"))
    , _eot      (sp_(tok, "<|eot_id|>"))
    , _eom      (sp_(tok, "<|eom_id|>"))
    , _end_text (sp_(tok, "<|end_of_text|>"))
  {}

  void render_user_turn(std::string_view              content,
                        bool                          is_first_turn,
                        std::vector<std::int32_t>*    dst) const override
  {
    // BOS once per session.
    if (is_first_turn) {
      (void)push_sp_(_bos, dst);
    }
    // User turn: header + content + eot.
    (void)push_sp_(_hdr_start, dst);
    append_text_(_tok, "user", dst);
    (void)push_sp_(_hdr_end, dst);
    append_text_(_tok, "\n\n", dst);
    append_text_(_tok, content, dst);
    (void)push_sp_(_eot, dst);
    // Assistant generation-prompt header: model continues from here.
    (void)push_sp_(_hdr_start, dst);
    append_text_(_tok, "assistant", dst);
    (void)push_sp_(_hdr_end, dst);
    append_text_(_tok, "\n\n", dst);
  }

  std::int32_t assistant_close_token_id() const override
  {
    return _eot;
  }

  bool is_stop_token(std::int32_t id) const override
  {
    // -1 lookups never match (guards against missing-tokenizer-tokens
    // turning is_stop_token into "always true").
    if (id < 0) {
      return false;
    }
    return id == _eot || id == _eom || id == _end_text;
  }

  std::string_view family_name() const override { return "llama3"; }

private:
  const Tokenizer& _tok;
  const std::int32_t _bos;
  const std::int32_t _hdr_start;
  const std::int32_t _hdr_end;
  const std::int32_t _eot;
  const std::int32_t _eom;
  const std::int32_t _end_text;
};

// ---------------------------------------------------------------------
// Mistral (Ministral-3 / Mistral3, Tekken vocabulary):
//
//   <s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]        (first turn only)
//   [INST]{user}[/INST]{assistant}</s>[INST]{user}[/INST]...
//
// The checkpoint's chat template puts its own default system message in
// whenever the conversation brings none, and this renders the same one
// (model_config::kDefaultSystemPrompt) with {today} / {yesterday}
// filled as Mistral's serving code fills them -- the Jinja leaves the
// braces literal. An image is N [IMG] placeholders: the Pixtral tower's
// rows include its [IMG_BREAK] / [IMG_END] rows (embedded from the LM's
// own table), so every placeholder takes the next row and the image
// layout needs nothing from the template but the count.
// ---------------------------------------------------------------------
class MistralChatTemplate final : public ChatTemplate {
public:
  MistralChatTemplate(const Tokenizer& tok, std::string system_prompt)
    : _tok(tok)
    , _system(std::move(system_prompt))
    , _bos     (sp_(tok, "<s>"))
    , _eos     (sp_(tok, "</s>"))
    , _inst    (sp_(tok, "[INST]"))
    , _inst_end(sp_(tok, "[/INST]"))
    , _sys     (sp_(tok, "[SYSTEM_PROMPT]"))
    , _sys_end (sp_(tok, "[/SYSTEM_PROMPT]"))
    , _img     (sp_(tok, "[IMG]"))
  {}

  void render_user_turn(std::string_view              content,
                        bool                          is_first_turn,
                        std::vector<std::int32_t>*    dst) const override
  {
    open_(is_first_turn, dst);
    append_text_(_tok, content, dst);
    (void)push_sp_(_inst_end, dst);
  }

  void
  render_user_turn_vlm(std::string_view              content,
                       std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    open_(is_first_turn, dst);
    for (int n : image_token_counts) { images_(n, dst); }
    append_text_(_tok, content, dst);
    (void)push_sp_(_inst_end, dst);
  }

  bool
  render_user_turn_media(std::span<const MediaChunk>   chunks,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio
          || (c.kind == MediaChunk::Kind::Image && _img < 0)) {
        return false;
      }
    }
    open_(is_first_turn, dst);
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        append_text_(_tok, c.text, dst);
      } else {
        images_(c.n_tokens, dst);
      }
    }
    (void)push_sp_(_inst_end, dst);
    return true;
  }

  std::int32_t image_pad_token_id() const noexcept override
  { return _img; }

  bool
  render_vlm_prefix(std::span<const int>          image_token_counts,
                    bool                          is_first_turn,
                    std::vector<std::int32_t>*    dst) const override
  {
    if (_img < 0) { return false; }
    open_(is_first_turn, dst);
    for (int n : image_token_counts) { images_(n, dst); }
    return true;
  }

  bool
  render_vlm_completion(std::string_view              content,
                        std::vector<std::int32_t>*    dst) const override
  {
    append_text_(_tok, content, dst);
    (void)push_sp_(_inst_end, dst);
    return true;
  }

  bool
  render_vlm_prefix_ex(std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::string_view              pre_image_prompt,
                       std::string_view              post_image_prompt,
                       bool                          close_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    if (_img < 0) { return false; }
    open_(is_first_turn, dst);
    append_text_(_tok, pre_image_prompt, dst);
    for (int n : image_token_counts) { images_(n, dst); }
    append_text_(_tok, post_image_prompt, dst);
    if (close_turn) { (void)push_sp_(_inst_end, dst); }
    return true;
  }

  // Video: the frames as a sequence of images, each led by its time
  // (Pixtral has no video training; this is the multi-image form).
  bool
  render_video_prefix(std::span<const float>        frame_timestamps_seconds,
                      std::span<const int>          image_token_counts,
                      bool                          is_first_turn,
                      std::string_view              pre_image_prompt,
                      std::vector<std::int32_t>*    dst) const override
  {
    if (_img < 0
        || frame_timestamps_seconds.size() != image_token_counts.size()) {
      return false;
    }
    open_(is_first_turn, dst);
    append_text_(_tok, pre_image_prompt, dst);
    for (std::size_t i = 0; i < image_token_counts.size(); ++i) {
      char ts[32];
      std::snprintf(ts, sizeof(ts), "<%.1f seconds>",
                    (double)frame_timestamps_seconds[i]);
      append_text_(_tok, ts, dst);
      images_(image_token_counts[i], dst);
    }
    return true;
  }

  bool
  render_video_prefix(std::span<const float>        frame_timestamps_seconds,
                      std::span<const int>          image_token_counts,
                      bool                          is_first_turn,
                      std::vector<std::int32_t>*    dst) const override
  {
    return render_video_prefix(frame_timestamps_seconds,
                               image_token_counts, is_first_turn, {},
                               dst);
  }

  void
  render_user_turn_video(std::string_view              content,
                         std::span<const float>        frame_timestamps_seconds,
                         std::span<const int>          image_token_counts,
                         bool                          is_first_turn,
                         std::string_view              pre_image_prompt,
                         std::vector<std::int32_t>*    dst) const override
  {
    if (!render_video_prefix(frame_timestamps_seconds, image_token_counts,
                             is_first_turn, pre_image_prompt, dst)) {
      render_user_turn(content, is_first_turn, dst);
      return;
    }
    (void)render_vlm_completion(content, dst);
  }

  void
  render_user_turn_video(std::string_view              content,
                         std::span<const float>        frame_timestamps_seconds,
                         std::span<const int>          image_token_counts,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    render_user_turn_video(content, frame_timestamps_seconds,
                           image_token_counts, is_first_turn, {}, dst);
  }

  // The model ends its turn with </s>; committing it closes the turn the
  // way the template's own assistant block does.
  std::int32_t assistant_close_token_id() const override { return _eos; }

  bool is_stop_token(std::int32_t id) const override
  {
    return id >= 0 && id == _eos;
  }

  std::string_view family_name() const override { return "mistral"; }

private:
  // Session start (first turn: <s> + the system turn) and the user open.
  void open_(bool is_first_turn, std::vector<std::int32_t>* dst) const
  {
    if (is_first_turn) {
      (void)push_sp_(_bos, dst);
      if (!_system.empty() && _sys >= 0 && _sys_end >= 0) {
        dst->push_back(_sys);
        append_text_(_tok, with_dates_(_system), dst);
        dst->push_back(_sys_end);
      }
    }
    (void)push_sp_(_inst, dst);
  }

  void images_(int n, std::vector<std::int32_t>* dst) const
  {
    if (_img < 0) { return; }
    dst->insert(dst->end(), (std::size_t)std::max(0, n), _img);
  }

  // {today} / {yesterday} as YYYY-MM-DD in local time.
  static std::string with_dates_(std::string s)
  {
    auto ymd = [](std::time_t t) {
      std::tm tm{};
      localtime_r(&t, &tm);
      char b[16];
      std::strftime(b, sizeof(b), "%Y-%m-%d", &tm);
      return std::string(b);
    };
    const std::time_t now = std::time(nullptr);
    const std::pair<const char*, std::string> subs[] = {
        {"{today}", ymd(now)}, {"{yesterday}", ymd(now - 24 * 3600)}};
    for (const auto& [key, val] : subs) {
      for (std::size_t p = s.find(key); p != std::string::npos;
           p = s.find(key, p + val.size())) {
        s.replace(p, std::strlen(key), val);
      }
    }
    return s;
  }

  const Tokenizer&   _tok;
  const std::string  _system;
  const std::int32_t _bos;
  const std::int32_t _eos;
  const std::int32_t _inst;
  const std::int32_t _inst_end;
  const std::int32_t _sys;
  const std::int32_t _sys_end;
  const std::int32_t _img;
};

// ---------------------------------------------------------------------
// ChatML template (Qwen2.5 family + the structural shape used by
// every later ChatML model).
// ---------------------------------------------------------------------
class ChatMLChatTemplate : public ChatTemplate {
public:
  explicit ChatMLChatTemplate(const Tokenizer& tok)
    : _tok(tok)
    , _im_start  (sp_(tok, "<|im_start|>"))
    , _im_end    (sp_(tok, "<|im_end|>"))
    , _end_of_txt(sp_(tok, "<|endoftext|>"))
  {}

  void render_user_turn(std::string_view              content,
                        bool                          is_first_turn,
                        std::vector<std::int32_t>*    dst) const override
  {
    // ChatML has no session-start token.
    (void)is_first_turn;
    // User turn: <|im_start|>user\n{content}<|im_end|>\n
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "user\n", dst);
    append_text_(_tok, content, dst);
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
    // Assistant generation-prompt header. Vanilla ChatML stops here;
    // model families that prepend additional control tokens override
    // append_assistant_extras_().
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "assistant\n", dst);
    append_assistant_extras_(dst);
  }

  std::int32_t assistant_close_token_id() const override
  {
    // <|im_end|> closes the assistant turn. The model normally emits
    // it as its own stop token; we still return it here so the
    // chat stage commits it on the (rare) max_new_tokens-cutoff path
    // when the model didn't reach the stop on its own.
    return _im_end;
  }

  bool is_stop_token(std::int32_t id) const override
  {
    if (id < 0) {
      return false;
    }
    return id == _im_end || id == _end_of_txt;
  }

  std::string_view family_name() const override { return "chatml"; }

  // ---- Tool / function calling (Hermes/Qwen scheme) ----------------
  bool supports_tools() const noexcept override { return true; }

  bool
  render_tools_system_turn(std::string_view              tools_json,
                           bool                          /*is_first_turn*/,
                           std::vector<std::int32_t>*    dst) const override
  {
    // ChatML has no session-start token; the tools live in a system
    // turn placed before the first user turn. The instruction text
    // mirrors the Qwen tool-use preamble the family was trained on so
    // the model emits well-formed <tool_call> blocks.
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "system\n", dst);
    append_text_(_tok,
        "# Tools\n\nYou may call one or more functions to assist with "
        "the user query.\n\nYou are provided with function signatures "
        "within <tools></tools> XML tags:\n<tools>\n", dst);
    append_text_(_tok, tools_json, dst);
    append_text_(_tok,
        "\n</tools>\n\nFor each function call, return a json object "
        "with function name and arguments within <tool_call></tool_call> "
        "XML tags:\n<tool_call>\n{\"name\": <function-name>, "
        "\"arguments\": <args-json-object>}\n</tool_call>", dst);
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
    return true;
  }

  bool
  render_tool_results_turn(std::span<const std::string>  tool_names,
                           std::span<const std::string>  results,
                           std::vector<std::int32_t>*    dst) const override
  {
    // ChatML keys the result block on <tool_response> wrappers, not the
    // function name, so the parallel names span is unused here.
    (void)tool_names;
    if (results.empty()) {
      return false;
    }
    // Qwen packs every tool result into ONE user turn, each wrapped in
    // <tool_response>...</tool_response>, then opens the assistant turn
    // (with the family's assistant extras, e.g. the Qwen3 <think>
    // preamble) so decoding resumes cleanly.
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "user", dst);
    for (const auto& r : results) {
      append_text_(_tok, "\n<tool_response>\n", dst);
      append_text_(_tok, r, dst);
      append_text_(_tok, "\n</tool_response>", dst);
    }
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "assistant\n", dst);
    append_assistant_extras_(dst);
    return true;
  }

  // ---- a conversation, message by message (Qwen's own template) -----
  bool
  render_system_message(std::string_view           text,
                        std::string_view           tools_json,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    // The family's own system turn first -- the tools advertised (with
    // Qwen3.8's reasoning instruction spliced in), or that instruction
    // alone -- then the host's text spliced in after its header, as the
    // published template puts the system message's content first.
    std::vector<std::int32_t> base;
    const bool have = !tools_json.empty()
        ? render_tools_system_turn(tools_json, is_first_turn, &base)
        : render_reasoning_system_turn(&base);
    if (!have || base.empty()) {
      if (!text.empty()) { render_system_turn_(text, dst); }
      return true;
    }
    if (text.empty()) {
      dst->insert(dst->end(), base.begin(), base.end());
      return true;
    }
    std::vector<std::int32_t> head;
    (void)push_sp_(_im_start, &head);
    append_text_(_tok, "system\n", &head);
    if (base.size() < head.size()
        || !std::equal(head.begin(), head.end(), base.begin())) {
      render_system_turn_(text, dst);
      dst->insert(dst->end(), base.begin(), base.end());
      return true;
    }
    dst->insert(dst->end(), head.begin(), head.end());
    append_text_(_tok, text, dst);
    append_text_(_tok, "\n\n", dst);
    dst->insert(dst->end(), base.begin() + head.size(), base.end());
    return true;
  }

  bool
  render_message(std::string_view           role,
                 std::string_view           content,
                 bool                       is_first_turn,
                 std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;   // ChatML has no session-start token
    if (role == "system") {
      render_system_turn_(content, dst);
      return true;
    }
    if (role != "user" && role != "assistant") { return false; }
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, role == "user" ? "user\n" : "assistant\n", dst);
    if (role == "assistant") {
      append_assistant_extras_(dst);
      // A reply decoded with thinking on carries the stage's unified
      // markers: the opening one stood for the extras' <think> (already
      // rendered), the closing one for </think>.
      std::string text(content);
      for (std::size_t p = text.find(media_line::kThinkStart);
           p != std::string::npos; p = text.find(media_line::kThinkStart)) {
        text.erase(p, media_line::kThinkStart.size());
      }
      for (std::size_t p = text.find(media_line::kThinkEnd);
           p != std::string::npos; p = text.find(media_line::kThinkEnd)) {
        text.replace(p, media_line::kThinkEnd.size(), "</think>");
      }
      append_text_(_tok, text, dst);
    } else {
      append_text_(_tok, content, dst);
    }
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
    return true;
  }

  bool
  render_tool_results_message(std::span<const std::string>  results,
                              std::vector<std::int32_t>*    dst) const override
  {
    if (results.empty()) { return false; }
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "user", dst);
    for (const auto& r : results) {
      append_text_(_tok, "\n<tool_response>\n", dst);
      append_text_(_tok, r, dst);
      append_text_(_tok, "\n</tool_response>", dst);
    }
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
    return true;
  }

  bool
  render_generation_prompt(std::vector<std::int32_t>* dst) const override
  {
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "assistant\n", dst);
    append_assistant_extras_(dst);
    return true;
  }

  void
  render_turn_separator(std::vector<std::int32_t>* dst) const override
  {
    append_text_(_tok, "\n", dst);
  }

protected:
  const Tokenizer& tok_() const noexcept { return _tok; }
  std::int32_t im_start_() const noexcept { return _im_start; }
  std::int32_t im_end_() const noexcept { return _im_end; }

  // A complete standalone system turn:
  //   <|im_start|>system\n{text}<|im_end|>\n
  void
  render_system_turn_(std::string_view           text,
                      std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(_im_start, dst);
    append_text_(_tok, "system\n", dst);
    append_text_(_tok, text, dst);
    (void)push_sp_(_im_end, dst);
    append_text_(_tok, "\n", dst);
  }

  // Override hook. Default (vanilla ChatML, Qwen2.5) emits nothing.
  // Qwen3-family subclasses inject the thinking-disabled
  // `<think>\n\n</think>\n\n` prefix here.
  virtual void
  append_assistant_extras_(std::vector<std::int32_t>* /*dst*/) const
  {}

private:
  const Tokenizer& _tok;
  const std::int32_t _im_start;
  const std::int32_t _im_end;
  const std::int32_t _end_of_txt;
};

// Qwen3-family variant: same ChatML scaffold, but emits either the
// thinking-DISABLED prefix `<think>\n\n</think>\n\n` or the
// thinking-ENABLED prefix `<think>\n` after the assistant header. The
// model's published chat_template.jinja defaults to thinking-on (the
// model produces a reasoning block then a visible answer); the
// `disable_thinking` ctor parameter flips between modes. Default
// here is thinking-OFF so a vanilla text chat stage gets a visible
// answer without parsing out the reasoning block; Qwen3VLChatTemplate
// overrides the default to thinking-ON because the VL variant was
// primarily trained / served with `<think>\n`.
class Qwen3ChatTemplate : public ChatMLChatTemplate {
public:
  explicit Qwen3ChatTemplate(const Tokenizer&    tok,
                             bool                disable_thinking = true,
                             std::string_view    reasoning_effort = {},
                             std::optional<bool> effort_control = {})
    : ChatMLChatTemplate(tok)
    , _disable_thinking(disable_thinking)
    , _effort(resolve_effort_(reasoning_effort, effort_control))
    , _reasoning(reasoning_instructions_(_effort, disable_thinking))
    , _empty_system_turn(effort_control.has_value() && !*effort_control)
    , _think_open (sp_(tok, "<think>"))
    , _think_close(sp_(tok, "</think>"))
    , _call_open  (sp_(tok, "<tool_call>"))
    , _call_close (sp_(tok, "</tool_call>"))
    , _resp_open  (sp_(tok, "<tool_response>"))
    , _resp_close (sp_(tok, "</tool_response>"))
  {}

  std::string_view family_name() const override { return "qwen3-chatml"; }

  bool thinking_disabled() const noexcept { return _disable_thinking; }

  std::string_view reasoning_instructions() const noexcept override
  { return _reasoning; }

  std::string_view reasoning_effort() const noexcept override
  {
    return _disable_thinking ? std::string_view()
                             : std::string_view(_effort);
  }

  bool
  render_reasoning_system_turn(
      std::vector<std::int32_t>* dst) const override
  {
    if (_reasoning.empty() || dst == nullptr) { return false; }
    render_system_turn_(_reasoning, dst);
    return true;
  }

  // ---- Tool / function calling: the family's own XML form ----------
  //
  // Qwen3.5 / 3.6 / 3.8's published template teaches NOT the Hermes JSON
  // the ChatML base advertises but Qwen3-Coder's XML -- `<function=NAME>`
  // and a `<parameter=KEY>` an argument (qwen3_5_tools_system_text) --
  // with the reasoning instruction first and the host's system text
  // after the tools, all ONE system turn: two in a row is not what the
  // model was trained to read. Taught the JSON, the 27B wrote its calls
  // half in each (`["{"name": ...}"]`, `["add_text", {...}]`) and
  // nothing parsed: an agent's first turn ended as a reply with no call
  // in 2-4 of 5 tries.
  bool
  render_tools_system_turn(std::string_view              tools_json,
                           bool                          is_first_turn,
                           std::vector<std::int32_t>*    dst) const override
  {
    (void)is_first_turn;   // ChatML has no session-start token
    render_tools_turn_(tools_json, std::string_view(), dst);
    return true;
  }

  bool
  render_system_message(std::string_view           text,
                        std::string_view           tools_json,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    if (!tools_json.empty()) {
      render_tools_turn_(tools_json, text, dst);
      return true;
    }
    // No tools: the instruction, then the host's text, trimmed, as the
    // template has them. A message that trims to nothing is the
    // instruction alone (3.8), or an empty turn (3.5 / 3.6, whose
    // templates render the message whatever it holds).
    const std::string_view t = trim_sv_(text);
    if (t.empty()) {
      if (_empty_system_turn) {
        render_system_turn_(std::string_view(), dst);
        return true;
      }
      (void)render_reasoning_system_turn(dst);
      return true;
    }
    std::string s;
    if (!_reasoning.empty()) {
      s = _reasoning;
      s += "\n\n";
    }
    s.append(t);
    render_system_turn_(s, dst);
    return true;
  }

  // The results in ONE user turn, each trimmed in `<tool_response>`
  // tags as the template writes them -- the tags their added tokens --
  // then the assistant's header to decode on.
  bool
  render_tool_results_turn(std::span<const std::string>  tool_names,
                           std::span<const std::string>  results,
                           std::vector<std::int32_t>*    dst) const override
  {
    (void)tool_names;   // keyed on the tags, not the function's name
    if (!render_tool_results_message(results, dst)) { return false; }
    return render_generation_prompt(dst);
  }

  bool
  render_tool_results_message(std::span<const std::string>  results,
                              std::vector<std::int32_t>*    dst) const override
  {
    if (results.empty()) { return false; }
    std::string s = "user";
    for (const auto& r : results) {
      s += "\n<tool_response>\n";
      s.append(trim_sv_(r));
      s += "\n</tool_response>";
    }
    (void)push_sp_(im_start_(), dst);
    append_split_(tok_(), s, marks_(), dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return true;
  }

  // A conversation's message with its tags -- `<tool_call>`, `</think>`
  // -- the single tokens HF's tokenizer makes of them: an assistant turn
  // rendered again as the model decoded it, a user's (a host's note
  // showing the call format) as the template's tokenizer reads it.
  bool
  render_message(std::string_view           role,
                 std::string_view           content,
                 bool                       is_first_turn,
                 std::vector<std::int32_t>* dst) const override
  {
    if (role == "user") {
      (void)push_sp_(im_start_(), dst);
      append_text_(tok_(), "user\n", dst);
      append_split_(tok_(), content, marks_(), dst);
      (void)push_sp_(im_end_(), dst);
      append_text_(tok_(), "\n", dst);
      return true;
    }
    if (role != "assistant") {
      return ChatMLChatTemplate::render_message(role, content,
                                                is_first_turn, dst);
    }
    std::string text(content);
    for (std::size_t p = text.find(media_line::kThinkStart);
         p != std::string::npos; p = text.find(media_line::kThinkStart)) {
      text.erase(p, media_line::kThinkStart.size());
    }
    for (std::size_t p = text.find(media_line::kThinkEnd);
         p != std::string::npos; p = text.find(media_line::kThinkEnd)) {
      text.replace(p, media_line::kThinkEnd.size(), "</think>");
    }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "assistant\n", dst);
    append_assistant_extras_(dst);
    append_split_(tok_(), text, marks_(), dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return true;
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view   tools_json = {}) const override
  {
    return vpipe::parse_xml_tool_calls(assistant_text, tools_json);
  }

  // Thinking-ON extras end with `<think>\n`, so generation starts
  // inside the reasoning block; the opening token never streams
  // (it's part of the prompt). See the base-class docs.
  bool assistant_prompt_opens_thinking() const noexcept override
  { return !_disable_thinking; }

protected:
  // Emit the `<think>...` preamble as the SINGLE special-token ids the
  // tokenizer registered for `<think>` (id 248068) and `</think>` (id
  // 248069) on the Qwen3 family. The HF chat_template.jinja renders
  // these as text, but the HF tokenizer pipeline splits added-tokens
  // out before BPE so the model receives the single token ids. Our
  // encoder doesn't segment by added_tokens, so a naive
  // `append_text_(tok, "<think>\n", dst)` would BPE the literal "<",
  // "think", ">" chars and miss the trained boundary entirely --
  // which is exactly what produced the bogus `</think>` echoes in
  // disable_thinking=true output. When the special tokens aren't in
  // the vocab (older Qwen3 dev builds) fall back to the text path.
  void
  append_assistant_extras_(std::vector<std::int32_t>* dst) const override
  {
    if (_disable_thinking) {
      if (_think_open >= 0 && _think_close >= 0) {
        // <think>\n\n</think>\n\n
        dst->push_back(_think_open);
        append_text_(tok_(), "\n\n", dst);
        dst->push_back(_think_close);
        append_text_(tok_(), "\n\n", dst);
      } else {
        append_text_(tok_(), "<think>\n\n</think>\n\n", dst);
      }
    } else {
      if (_think_open >= 0) {
        // <think>\n
        dst->push_back(_think_open);
        append_text_(tok_(), "\n", dst);
      } else {
        append_text_(tok_(), "<think>\n", dst);
      }
    }
  }

private:
  // The paragraphs are the published template's, verbatim -- they are
  // what the checkpoint was tuned against, so paraphrasing them would
  // be sending a different instruction under the same config value.
  //
  // `medium` deliberately resolves to NOTHING: the reference has no
  // branch for it, so medium IS the un-instructed rendering. Anything
  // unrecognised also resolves to nothing here; the stage validates the
  // spelling so a typo is a config error rather than a silent downgrade.
  // The effort the checkpoint's template takes (make_chat_template):
  // none where it has no control, medium -- vpipe's default -- where it
  // has one and none was asked, what was asked where it is unknown.
  static std::string
  resolve_effort_(std::string_view asked, std::optional<bool> control)
  {
    if (control.has_value() && !*control) { return {}; }
    if (control.has_value() && asked.empty()) { return "medium"; }
    return std::string(asked);
  }

  static std::string
  reasoning_instructions_(std::string_view effort, bool disable_thinking)
  {
    // The reference wraps the whole block in `if enable_thinking`, so a
    // thinking-off render carries no instruction whatever was asked for.
    if (disable_thinking) { return {}; }
    if (effort == "xhigh") {
      return "Reasoning effort is set to xhigh. Please think carefully "
             "through the task, validate key assumptions, consider "
             "plausible alternatives, and prioritize correctness, "
             "consistency, and clarity in the final answer.";
    }
    if (effort == "low") {
      return "Reasoning effort is set to low. Keep your thinking brief "
             "and focused, moving directly to the conclusion without "
             "unnecessary elaboration.";
    }
    return {};
  }

  // The family's tool-calling turn: `<|im_start|>system\n`, its text,
  // `<|im_end|>\n` -- the text's tags their added tokens.
  void
  render_tools_turn_(std::string_view           tools_json,
                     std::string_view           system_text,
                     std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(im_start_(), dst);
    append_split_(tok_(),
                  "system\n" + qwen3_5_tools_system_text(
                                   _reasoning, tools_json, system_text),
                  marks_(), dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
  }

  // The added tokens a tool-calling turn's text holds.
  std::array<AddedMark, 6>
  marks_() const noexcept
  {
    return {{{"<tool_call>", _call_open},   {"</tool_call>", _call_close},
             {"<tool_response>", _resp_open},
             {"</tool_response>", _resp_close},
             {"<think>", _think_open},      {"</think>", _think_close}}};
  }

  bool         _disable_thinking;
  std::string  _effort;
  std::string  _reasoning;
  bool         _empty_system_turn;   // Qwen3.5 / 3.6's empty message
  std::int32_t _think_open;
  std::int32_t _think_close;
  std::int32_t _call_open;
  std::int32_t _call_close;
  std::int32_t _resp_open;
  std::int32_t _resp_close;
};

// Qwen3-VL variant: ChatML scaffold + thinking-ENABLED assistant
// extras PLUS multimodal user turn rendering. The Qwen3-VL chat
// template wraps each image's image-pad placeholders inside
// <|vision_start|>...<|vision_end|>:
//
//   <|im_start|>user
//   <|vision_start|><|image_pad|>...<|image_pad|><|vision_end|>
//   <|vision_start|><|image_pad|>...<|image_pad|><|vision_end|>
//   {user text}<|im_end|>
//   <|im_start|>assistant
//   <think>\n
//
// IMPORTANT: VLM uses thinking-ENABLED preamble (`<think>\n`) while
// the text-only Qwen3 template uses thinking-DISABLED
// (`<think>\n\n</think>\n\n`). Qwen3.5-VL appears to have been
// primarily trained / served with thinking-on for multimodal
// prompts — this is what mlx-vlm's `apply_chat_template` produces
// by default. With thinking-OFF the LM intermittently predicts
// <|im_end|> as the very first token for less-saturated images
// (the model can't commit to a final answer in one shot from
// vision-only context, and "no answer needed" is the safest
// argmax). Thinking-on gives the LM a reasoning runway and matches
// the training distribution. Output now contains a visible
// `<think>...</think>` block followed by the final answer; the
// visual-qa stage streams both through to the user.
//
// The image-pad placeholder count per image is set by the vision
// encoder's EncodedImage::n_tokens; the visual-qa stage passes those
// counts into render_user_turn_vlm.
class Qwen3VLChatTemplate final : public Qwen3ChatTemplate {
public:
  explicit Qwen3VLChatTemplate(const Tokenizer&    tok,
                               bool                disable_thinking = false,
                               std::string_view    reasoning_effort = {},
                               std::optional<bool> effort_control = {})
    // Qwen3-VL was primarily trained / served with thinking-ON; pass
    // the inverse default to the Qwen3 base so the family-default for
    // VLM users is `<think>\n`. The base class's
    // append_assistant_extras_ handles both modes uniformly.
    : Qwen3ChatTemplate(tok, disable_thinking, reasoning_effort,
                        effort_control)
    , _vision_start(sp_(tok, "<|vision_start|>"))
    , _vision_end  (sp_(tok, "<|vision_end|>"))
    , _image_pad   (sp_(tok, "<|image_pad|>"))
  {}

  std::string_view family_name() const override
  { return "qwen3-vl-chatml"; }

  std::int32_t image_pad_token_id() const noexcept override
  { return _image_pad; }

  void
  render_user_turn_vlm(std::string_view              content,
                       std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    (void)render_vlm_prefix(image_token_counts, is_first_turn, dst);
    (void)render_vlm_completion(content, dst);
  }

  // Mixed in-line turn: text runs and image blocks in caller order.
  // Qwen3.5-VL has no audio channel, so any Audio chunk rejects the
  // whole render (nothing appended) and the caller falls back.
  bool
  render_user_turn_media(std::span<const MediaChunk>   chunks,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    (void)is_first_turn;   // ChatML has no session-start token
    if (_image_pad < 0) {
      return false;
    }
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio) {
        return false;
      }
    }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) {
          append_text_(tok_(), c.text, dst);
        }
      } else if (c.n_tokens > 0) {
        (void)push_sp_(_vision_start, dst);
        dst->insert(dst->end(),
                    static_cast<std::size_t>(c.n_tokens), _image_pad);
        (void)push_sp_(_vision_end, dst);
      }
    }
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "assistant\n", dst);
    append_assistant_extras_(dst);
    return true;
  }

  // Shared-prefix render. Used by VisualQaStage to prefill the
  // vision block once across questions; pairs with
  // render_vlm_completion.
  bool
  render_vlm_prefix(std::span<const int>          image_token_counts,
                    bool                          /*is_first_turn*/,
                    std::vector<std::int32_t>*    dst) const override
  {
    // <|im_start|>user\n
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    // One vision-wrapped block per image. The image-pad placeholders
    // are dropped in by repeating the id N times; prefill_multimodal
    // overlays vision embeddings at those positions via TokenMuxer's
    // ImageTokens branch.
    for (int n : image_token_counts) {
      if (n <= 0) {
        continue;
      }
      (void)push_sp_(_vision_start, dst);
      if (_image_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n),
                    _image_pad);
      }
      (void)push_sp_(_vision_end, dst);
    }
    return true;
  }

  bool
  render_vlm_completion(std::string_view              content,
                        std::vector<std::int32_t>*    dst) const override
  {
    append_text_(tok_(), content, dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "assistant\n", dst);
    append_assistant_extras_(dst);
    return true;
  }

  // Extended prefix: pre_image_prompt and post_image_prompt sit just
  // outside the vision-wrapped image-pad block; close_turn closes the
  // user turn + opens the assistant turn (no question text in
  // between). This is the shape the visual-qa stage uses when it
  // wants the model to produce a pre-question reply against the
  // image-grounded post-image prompt before fanning out to per-
  // question branches.
  bool
  render_vlm_prefix_ex(
      std::span<const int>          image_token_counts,
      bool                          /*is_first_turn*/,
      std::string_view              pre_image_prompt,
      std::string_view              post_image_prompt,
      bool                          close_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (int n : image_token_counts) {
      if (n <= 0) {
        continue;
      }
      (void)push_sp_(_vision_start, dst);
      if (_image_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n),
                    _image_pad);
      }
      (void)push_sp_(_vision_end, dst);
    }
    if (!post_image_prompt.empty()) {
      append_text_(tok_(), post_image_prompt, dst);
    }
    if (close_turn) {
      (void)push_sp_(im_end_(), dst);
      append_text_(tok_(), "\n", dst);
      (void)push_sp_(im_start_(), dst);
      append_text_(tok_(), "assistant\n", dst);
      append_assistant_extras_(dst);
    }
    return true;
  }

  // Video variant. Each frame's vision-wrapped block is preceded by
  // a `<{seconds:.1f} seconds>` text marker. The marker is encoded
  // by the tokenizer the same way any other text run is -- there's
  // no dedicated timestamp special token -- so the LM sees the same
  // textual cue Qwen3-VL was trained on (Qwen3VLProcessor injects
  // exactly this string before each temporal-merged frame's
  // <|vision_start|>). Caller passes one timestamp per entry in
  // image_token_counts; if the two spans disagree in length we fall
  // back to render_user_turn_vlm (no timestamps).
  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    render_user_turn_video(content, frame_timestamps_seconds,
                           image_token_counts, is_first_turn,
                           std::string_view{}, dst);
  }

  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (!render_video_prefix(frame_timestamps_seconds,
                             image_token_counts, is_first_turn,
                             pre_image_prompt, dst)) {
      render_user_turn_vlm(content, image_token_counts,
                           is_first_turn, dst);
      return;
    }
    (void)render_vlm_completion(content, dst);
  }

  // Shared video prefix: user-turn open + per-frame timestamp marker
  // + vision-wrapped image-pad blocks. NO question text, NO user
  // turn close. Pairs with render_vlm_completion to produce the same
  // token stream as render_user_turn_video. Falls back to false when
  // the per-frame timestamp count disagrees with the image count so
  // the caller can pick a non-split path.
  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    return render_video_prefix(frame_timestamps_seconds,
                               image_token_counts, is_first_turn,
                               std::string_view{}, dst);
  }

  // 5-arg variant: optionally injects `pre_image_prompt` as plaintext
  // BETWEEN the user-role open and the first frame block. The text
  // is encoded the same way render_user_turn_vlm encodes inline text
  // (tokenizer BPE on the raw string), so callers can include
  // arbitrary preamble — e.g. "Here's the summary of the prior
  // scene: ...".
  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          /*is_first_turn*/,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (frame_timestamps_seconds.size() != image_token_counts.size()) {
      return false;
    }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (std::size_t i = 0; i < image_token_counts.size(); ++i) {
      const int n = image_token_counts[i];
      if (n <= 0) {
        continue;
      }
      // Format "<X.Y seconds>" without iostream/std::format to keep
      // the dependency surface flat; one decimal mirrors the HF
      // reference (`f"<{curr_time:.1f} seconds>"`).
      char buf[32];
      std::snprintf(buf, sizeof buf, "<%.1f seconds>",
                    static_cast<double>(frame_timestamps_seconds[i]));
      append_text_(tok_(), buf, dst);
      (void)push_sp_(_vision_start, dst);
      if (_image_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n),
                    _image_pad);
      }
      (void)push_sp_(_vision_end, dst);
    }
    return true;
  }

protected:
  // Exposed for the VLM subclass via inherited accessors (declared
  // private in ChatMLChatTemplate). Forwarder helpers keep the
  // subclass's internals clean.
  std::int32_t im_start_() const noexcept
  {
    return sp_(tok_(), "<|im_start|>");
  }
  std::int32_t im_end_() const noexcept
  {
    return sp_(tok_(), "<|im_end|>");
  }

private:
  const std::int32_t _vision_start;
  const std::int32_t _vision_end;
  const std::int32_t _image_pad;
};

// ---------------------------------------------------------------------
// Qwen4 (Qwen4-35B-A3B and its series), as its reference encoder renders a
// conversation (the repo's encoding_qwen4.py, Qwen4ChatEncoder -- read, not
// run): every conversation OPENS with the effort instruction as a system
// turn of its own -- "Reasoning effort is set to <xhigh | high | low |
// off>." (high by default; thinking off is "off") -- which also carries
// the tools when there are any:
//
//   <|im_start|>system\nReasoning effort is set to high.[\n\n# Tools ...]
//     <|im_end|>\n
//   <|im_start|>system\n{a host's system text}<|im_end|>\n   (its own turn)
//   <|im_start|>user\n{text}<|im_end|>\n
//   <|im_start|>assistant\n<think>{reasoning}</think>{content}
//     [<tool_call>\n<function=NAME>\n...</function>\n</tool_call>]<|im_end|>\n
//   <|im_start|>tool\n{result}\n<|im_end|>\n               (one a result)
//   <|im_start|>assistant\n<think>          to decode on ([</think>]: off)
//
// No newline after `<think>`. A message's DATA -- user text, tool results,
// reasoning, content -- is tokenized with no control tokens recognized
// (the reference's allow_special=False: a literal "<think>" a user writes
// stays text), which is what Tokenizer::encode does; only the scaffolding
// pushes control ids. Pictures are `<|vision_start|>` + the pads +
// `<|vision_end|>`, as Qwen3-VL's; video frames take the same blocks
// behind `<t seconds>` markers.
class Qwen4ChatTemplate final : public ChatMLChatTemplate {
public:
  Qwen4ChatTemplate(const Tokenizer&    tok,
                    std::optional<bool> disable_thinking,
                    std::string_view    reasoning_effort)
    : ChatMLChatTemplate(tok)
    , _effort(resolve_effort_(disable_thinking, reasoning_effort))
    , _instr("Reasoning effort is set to " + _effort + ".")
    , _think_open  (sp_(tok, "<think>"))
    , _think_close (sp_(tok, "</think>"))
    , _call_open   (sp_(tok, "<tool_call>"))
    , _call_close  (sp_(tok, "</tool_call>"))
    , _vision_start(sp_(tok, "<|vision_start|>"))
    , _vision_end  (sp_(tok, "<|vision_end|>"))
    , _image_pad   (sp_(tok, "<|image_pad|>"))
  {}

  std::string_view family_name() const override { return "qwen4-chatml"; }

  // The effort the encoder resolves from the two controls
  // (Qwen4ChatEncoder.THINKING_MAPPING): unasked, high; thinking off,
  // off; an effort that contradicts the thinking switch takes the
  // switch's side (the reference raises -- a stage reports it). vpipe's
  // Qwen3.8 spelling "medium" reads as high.
  static std::string
  resolve_effort_(std::optional<bool> disable_thinking,
                  std::string_view    asked)
  {
    std::string e(asked);
    if (e == "medium") { e = "high"; }
    if (e != "xhigh" && e != "high" && e != "low" && e != "off") {
      e.clear();
    }
    if (disable_thinking.has_value() && *disable_thinking) { return "off"; }
    if (disable_thinking.has_value() && !*disable_thinking &&
        (e.empty() || e == "off")) {
      return "high";
    }
    return e.empty() ? "high" : e;
  }

  std::string_view reasoning_instructions() const noexcept override
  { return _instr; }
  std::string_view reasoning_effort() const noexcept override
  { return _effort; }

  bool
  render_reasoning_system_turn(std::vector<std::int32_t>* dst) const override
  {
    if (dst == nullptr) { return false; }
    render_system_turn_(_instr, dst);
    return true;
  }

  bool assistant_prompt_opens_thinking() const noexcept override
  { return _effort != "off"; }

  std::int32_t image_pad_token_id() const noexcept override
  { return _image_pad; }

  // ---- tools: the instruction's turn, the tools after it -------------
  bool
  render_tools_system_turn(std::string_view              tools_json,
                           bool                          is_first_turn,
                           std::vector<std::int32_t>*    dst) const override
  {
    (void)is_first_turn;
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "system\n", dst);
    append_text_(tok_(), _instr, dst);
    if (!tools_json.empty()) {
      append_text_(tok_(), "\n\n", dst);
      append_tools_(tools_json, dst);
    }
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return true;
  }

  bool
  render_system_message(std::string_view           text,
                        std::string_view           tools_json,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    (void)render_tools_system_turn(tools_json, is_first_turn, dst);
    if (!text.empty()) { render_system_turn_(text, dst); }
    return true;
  }

  bool
  render_message(std::string_view           role,
                 std::string_view           content,
                 bool                       is_first_turn,
                 std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    if (role == "system") {
      render_system_turn_(content, dst);
      return true;
    }
    if (role == "user") {
      (void)push_sp_(im_start_(), dst);
      append_text_(tok_(), "user\n", dst);
      append_text_(tok_(), content, dst);
      (void)push_sp_(im_end_(), dst);
      append_text_(tok_(), "\n", dst);
      return true;
    }
    if (role == "tool") {
      tool_turn_(content, dst);
      return true;
    }
    if (role != "assistant") { return false; }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "assistant\n", dst);
    assistant_body_(content, dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return true;
  }

  bool
  render_tool_results_message(std::span<const std::string>  results,
                              std::vector<std::int32_t>*    dst) const override
  {
    if (results.empty()) { return false; }
    for (const auto& r : results) { tool_turn_(r, dst); }
    return true;
  }

  bool
  render_tool_results_turn(std::span<const std::string>  tool_names,
                           std::span<const std::string>  results,
                           std::vector<std::int32_t>*    dst) const override
  {
    (void)tool_names;
    if (!render_tool_results_message(results, dst)) { return false; }
    return render_generation_prompt(dst);
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view   tools_json = {}) const override
  {
    return vpipe::parse_xml_tool_calls(assistant_text, tools_json);
  }

  // ---- pictures and frames ----------------------------------------
  void
  render_user_turn_vlm(std::string_view              content,
                       std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    (void)render_vlm_prefix(image_token_counts, is_first_turn, dst);
    (void)render_vlm_completion(content, dst);
  }

  bool
  render_user_turn_media(std::span<const MediaChunk>   chunks,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    (void)is_first_turn;
    if (_image_pad < 0) { return false; }
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio) { return false; }
    }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) { append_text_(tok_(), c.text, dst); }
      } else if (c.n_tokens > 0) {
        picture_(c.n_tokens, dst);
      }
    }
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return render_generation_prompt(dst);
  }

  bool
  render_vlm_prefix(std::span<const int>          image_token_counts,
                    bool                          is_first_turn,
                    std::vector<std::int32_t>*    dst) const override
  {
    return render_vlm_prefix_ex(image_token_counts, is_first_turn, {}, {},
                                false, dst);
  }

  bool
  render_vlm_completion(std::string_view              content,
                        std::vector<std::int32_t>*    dst) const override
  {
    append_text_(tok_(), content, dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return render_generation_prompt(dst);
  }

  bool
  render_vlm_prefix_ex(
      std::span<const int>          image_token_counts,
      bool                          /*is_first_turn*/,
      std::string_view              pre_image_prompt,
      std::string_view              post_image_prompt,
      bool                          close_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (int n : image_token_counts) {
      if (n > 0) { picture_(n, dst); }
    }
    if (!post_image_prompt.empty()) {
      append_text_(tok_(), post_image_prompt, dst);
    }
    if (close_turn) {
      (void)push_sp_(im_end_(), dst);
      append_text_(tok_(), "\n", dst);
      (void)render_generation_prompt(dst);
    }
    return true;
  }

  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    render_user_turn_video(content, frame_timestamps_seconds,
                           image_token_counts, is_first_turn,
                           std::string_view{}, dst);
  }

  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (!render_video_prefix(frame_timestamps_seconds, image_token_counts,
                             is_first_turn, pre_image_prompt, dst)) {
      render_user_turn_vlm(content, image_token_counts, is_first_turn, dst);
      return;
    }
    (void)render_vlm_completion(content, dst);
  }

  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    return render_video_prefix(frame_timestamps_seconds, image_token_counts,
                               is_first_turn, std::string_view{}, dst);
  }

  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          /*is_first_turn*/,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (frame_timestamps_seconds.size() != image_token_counts.size()) {
      return false;
    }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (std::size_t i = 0; i < image_token_counts.size(); ++i) {
      const int n = image_token_counts[i];
      if (n <= 0) { continue; }
      char buf[32];
      std::snprintf(buf, sizeof buf, "<%.1f seconds>",
                    static_cast<double>(frame_timestamps_seconds[i]));
      append_text_(tok_(), buf, dst);
      picture_(n, dst);
    }
    return true;
  }

protected:
  // The generation turn's `<think>`, and `</think>` after it with
  // thinking off (the reference's prefill: no newline either way).
  void
  append_assistant_extras_(std::vector<std::int32_t>* dst) const override
  {
    if (!push_sp_(_think_open, dst)) {
      append_text_(tok_(), "<think>", dst);
    }
    if (_effort == "off" && !push_sp_(_think_close, dst)) {
      append_text_(tok_(), "</think>", dst);
    }
  }

private:
  void
  picture_(int n, std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(_vision_start, dst);
    dst->insert(dst->end(), static_cast<std::size_t>(n), _image_pad);
    (void)push_sp_(_vision_end, dst);
  }

  void
  tool_turn_(std::string_view result, std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "tool\n", dst);
    append_text_(tok_(), result, dst);
    append_text_(tok_(), "\n", dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
  }

  // `# Tools` and the call format, a tool a line as the reference's
  // json.dumps writes {"type": "function", "function": {...}} (a bare
  // function wrapped so).
  void
  append_tools_(std::string_view tools_json,
                std::vector<std::int32_t>* dst) const
  {
    append_text_(tok_(),
                 "# Tools\n\nYou may call one or more functions to assist "
                 "with the user query.\n\nYou are provided with function "
                 "signatures within <tools></tools> XML tags:\n<tools>\n",
                 dst);
    std::size_t pos = 0;
    while (pos < tools_json.size()) {
      const std::size_t nl = tools_json.find('\n', pos);
      const std::string_view line = tools_json.substr(
          pos, nl == std::string_view::npos ? std::string_view::npos
                                            : nl - pos);
      pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
      if (trim_sv_(line).empty()) { continue; }
      std::string one;
      try {
        FlexData t = FlexData::from_json(line);
        if (t.is_object()) {
          const auto o = t.as_object();
          const bool typed = o.contains("type") && o.contains("function") &&
                             o.at("type").is_string() &&
                             o.at("type").as_string("") == "function";
          if (!typed) {
            FlexData fn = o.contains("function") ? o.at("function") : t;
            FlexData w = FlexData::make_object();
            auto wo = w.as_object();
            wo.insert_or_assign("type", FlexData::make_string("function"));
            wo.insert_or_assign("function", fn);
            t = w;
          }
        }
        hf_tojson_(t, &one);
      } catch (const std::exception&) {
        one.assign(line);
      }
      append_text_(tok_(), one, dst);
      append_text_(tok_(), "\n", dst);
    }
    append_text_(tok_(),
                 "</tools>\n\nIf you choose to call a function, use exactly "
                 "this format:\n", dst);
    (void)push_sp_(_call_open, dst);
    append_text_(tok_(), "\n", dst);
    append_text_(tok_(),
                 "<function={function-name}>\n<parameter={parameter-name}>"
                 "\n{parameter-value}\n</parameter>\n</function>\n", dst);
    (void)push_sp_(_call_close, dst);
  }

  // An assistant message as the reference renders it: `<think>`, the
  // reasoning (outer whitespace stripped), `</think>`, the content
  // (likewise), then its calls -- each `<tool_call>` + "\n" + its body
  // + `</tool_call>`, with nothing between. The stage's decoded reply
  // reads `{reasoning}<think end>{answer}` (the markers media_line's);
  // a reply with no end marker is all answer.
  void
  assistant_body_(std::string_view content,
                  std::vector<std::int32_t>* dst) const
  {
    std::string text(content);
    for (std::size_t p = text.find(media_line::kThinkStart);
         p != std::string::npos; p = text.find(media_line::kThinkStart)) {
      text.erase(p, media_line::kThinkStart.size());
    }
    std::string reasoning, answer;
    std::size_t te = text.find(media_line::kThinkEnd);
    std::size_t tl = media_line::kThinkEnd.size();
    if (te == std::string::npos) {
      te = text.find("</think>");
      tl = 8;
    }
    if (te != std::string::npos) {
      reasoning = text.substr(0, te);
      answer = text.substr(te + tl);
    } else {
      answer = std::move(text);
    }
    if (!push_sp_(_think_open, dst)) {
      append_text_(tok_(), "<think>", dst);
    }
    append_text_(tok_(), trim_sv_(reasoning), dst);
    if (!push_sp_(_think_close, dst)) {
      append_text_(tok_(), "</think>", dst);
    }
    constexpr std::string_view kOpen = "<tool_call>";
    constexpr std::string_view kClose = "</tool_call>";
    const std::size_t c0 = answer.find(kOpen);
    const std::string_view head =
        c0 == std::string::npos ? std::string_view(answer)
                                : std::string_view(answer).substr(0, c0);
    append_text_(tok_(), trim_sv_(head), dst);
    std::size_t p = c0;
    while (p != std::string::npos) {
      const std::size_t b = p + kOpen.size();
      const std::size_t e = answer.find(kClose, b);
      std::string_view body = std::string_view(answer).substr(
          b, e == std::string::npos ? std::string_view::npos : e - b);
      (void)push_sp_(_call_open, dst);
      if (!body.empty() && body.front() == '\n') {
        append_text_(tok_(), "\n", dst);
        body.remove_prefix(1);
      }
      append_text_(tok_(), body, dst);
      (void)push_sp_(_call_close, dst);
      if (e == std::string::npos) { break; }
      p = answer.find(kOpen, e + kClose.size());
    }
  }

  std::string        _effort;
  std::string        _instr;
  const std::int32_t _think_open;
  const std::int32_t _think_close;
  const std::int32_t _call_open;
  const std::int32_t _call_close;
  const std::int32_t _vision_start;
  const std::int32_t _vision_end;
  const std::int32_t _image_pad;
};

// ---------------------------------------------------------------------
// LFM3-VL (Liquid AI), as its chat_template.jinja renders a conversation:
//
//   <|startoftext|>                         the conversation's first
//   <|im_start|>system\n{system}[\n\n<tools>\n{fn}\n...</tools>]<|im_end|>\n
//   <|im_start|>user\n[<|vision_start|><|image|>x N<|vision_end|>]
//     {text}<|im_end|>\n
//   <|im_start|>assistant\n<think>          thinking on (the default)
//   <|im_start|>assistant\n<think></think>  thinking off
//
// No default system turn (the template writes one only when there is
// text or a tool). A tool is the bare function, json.dumps-spelled, one a
// line (a `defer_loading` one left out); a result is a `tool` turn of its
// own in <tool_response> tags; a call is Qwen3-Coder's XML, parsed as
// Qwen3's is. Video frames take the same vision blocks behind each
// frame's `<t seconds>` marker (the placeholder an image or a video row
// stands in is replaced by the tower's row either way).
class Lfm3ChatTemplate final : public Qwen3ChatTemplate {
public:
  Lfm3ChatTemplate(const Tokenizer& tok, bool disable_thinking)
    : Qwen3ChatTemplate(tok, disable_thinking, std::string_view(),
                        std::optional<bool>(false))
    , _bos         (sp_(tok, "<|startoftext|>"))
    , _vision_start(sp_(tok, "<|vision_start|>"))
    , _vision_end  (sp_(tok, "<|vision_end|>"))
    , _image       (sp_(tok, "<|image|>"))
    , _think_open  (sp_(tok, "<think>"))
    , _think_close (sp_(tok, "</think>"))
    , _resp_open   (sp_(tok, "<tool_response>"))
    , _resp_close  (sp_(tok, "</tool_response>"))
  {}

  std::string_view family_name() const override { return "lfm3"; }

  std::int32_t image_pad_token_id() const noexcept override
  { return _image; }

  void render_user_turn(std::string_view           content,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    bos_(is_first_turn, dst);
    Qwen3ChatTemplate::render_user_turn(content, false, dst);
  }

  bool
  render_user_turn_media(std::span<const MediaChunk>   chunks,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    if (_image < 0) { return false; }
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio) { return false; }
    }
    bos_(is_first_turn, dst);
    open_user_(dst);
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) { append_text_(tok_(), c.text, dst); }
      } else if (c.n_tokens > 0) {
        image_block_(c.n_tokens, dst);
      }
    }
    close_user_(dst);
    return render_generation_prompt(dst);
  }

  void
  render_user_turn_vlm(std::string_view              content,
                       std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    (void)render_vlm_prefix(image_token_counts, is_first_turn, dst);
    (void)render_vlm_completion(content, dst);
  }

  bool
  render_vlm_prefix(std::span<const int>          image_token_counts,
                    bool                          is_first_turn,
                    std::vector<std::int32_t>*    dst) const override
  {
    bos_(is_first_turn, dst);
    open_user_(dst);
    for (int n : image_token_counts) { image_block_(n, dst); }
    return true;
  }

  bool
  render_vlm_completion(std::string_view              content,
                        std::vector<std::int32_t>*    dst) const override
  {
    append_text_(tok_(), content, dst);
    close_user_(dst);
    return render_generation_prompt(dst);
  }

  bool
  render_vlm_prefix_ex(std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::string_view              pre_image_prompt,
                       std::string_view              post_image_prompt,
                       bool                          close_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    bos_(is_first_turn, dst);
    open_user_(dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (int n : image_token_counts) { image_block_(n, dst); }
    if (!post_image_prompt.empty()) {
      append_text_(tok_(), post_image_prompt, dst);
    }
    if (close_turn) {
      close_user_(dst);
      (void)render_generation_prompt(dst);
    }
    return true;
  }

  void
  render_user_turn_video(std::string_view              content,
                         std::span<const float>        frame_timestamps_seconds,
                         std::span<const int>          image_token_counts,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    render_user_turn_video(content, frame_timestamps_seconds,
                           image_token_counts, is_first_turn,
                           std::string_view{}, dst);
  }

  void
  render_user_turn_video(std::string_view              content,
                         std::span<const float>        frame_timestamps_seconds,
                         std::span<const int>          image_token_counts,
                         bool                          is_first_turn,
                         std::string_view              pre_image_prompt,
                         std::vector<std::int32_t>*    dst) const override
  {
    if (!render_video_prefix(frame_timestamps_seconds, image_token_counts,
                             is_first_turn, pre_image_prompt, dst)) {
      render_user_turn_vlm(content, image_token_counts, is_first_turn, dst);
      return;
    }
    (void)render_vlm_completion(content, dst);
  }

  bool
  render_video_prefix(std::span<const float>        frame_timestamps_seconds,
                      std::span<const int>          image_token_counts,
                      bool                          is_first_turn,
                      std::vector<std::int32_t>*    dst) const override
  {
    return render_video_prefix(frame_timestamps_seconds, image_token_counts,
                               is_first_turn, std::string_view{}, dst);
  }

  // The processor's video layout: `<{t:.1f} seconds>` then the frame's
  // vision block, a frame at a time.
  bool
  render_video_prefix(std::span<const float>        frame_timestamps_seconds,
                      std::span<const int>          image_token_counts,
                      bool                          is_first_turn,
                      std::string_view              pre_image_prompt,
                      std::vector<std::int32_t>*    dst) const override
  {
    if (frame_timestamps_seconds.size() != image_token_counts.size()) {
      return false;
    }
    bos_(is_first_turn, dst);
    open_user_(dst);
    if (!pre_image_prompt.empty()) {
      append_text_(tok_(), pre_image_prompt, dst);
    }
    for (std::size_t i = 0; i < image_token_counts.size(); ++i) {
      if (image_token_counts[i] <= 0) { continue; }
      char buf[32];
      std::snprintf(buf, sizeof buf, "<%.1f seconds>",
                    static_cast<double>(frame_timestamps_seconds[i]));
      append_text_(tok_(), buf, dst);
      image_block_(image_token_counts[i], dst);
    }
    return true;
  }

  bool
  render_tools_system_turn(std::string_view              tools_json,
                           bool                          is_first_turn,
                           std::vector<std::int32_t>*    dst) const override
  {
    return render_system_message(std::string_view(), tools_json,
                                 is_first_turn, dst);
  }

  // The system message, then the tools: `{system}\n\n<tools>\n...</tools>`
  // in ONE system turn, the tools' tags their added tokens. Nothing when
  // both are empty (the template writes no system turn then).
  bool
  render_system_message(std::string_view           text,
                        std::string_view           tools_json,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    std::string s(text);
    const std::string tools = tools_block_(tools_json);
    if (!tools.empty()) {
      if (!s.empty()) { s += "\n\n"; }
      s += tools;
    }
    bos_(is_first_turn, dst);
    if (s.empty()) { return true; }
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "system\n", dst);
    append_split_(tok_(), s, marks_(), dst);
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
    return true;
  }

  bool
  render_message(std::string_view           role,
                 std::string_view           content,
                 bool                       is_first_turn,
                 std::vector<std::int32_t>* dst) const override
  {
    if (role == "system") {
      return render_system_message(content, std::string_view(),
                                   is_first_turn, dst);
    }
    bos_(is_first_turn, dst);
    return Qwen3ChatTemplate::render_message(role, content, false, dst);
  }

  // Each result a `tool` turn: <|im_start|>tool\n<tool_response>\n{r}
  // \n</tool_response><|im_end|>\n.
  bool
  render_tool_results_message(std::span<const std::string>  results,
                              std::vector<std::int32_t>*    dst) const override
  {
    if (results.empty()) { return false; }
    for (const auto& r : results) {
      (void)push_sp_(im_start_(), dst);
      append_text_(tok_(), "tool\n", dst);
      (void)push_sp_(_resp_open, dst);
      append_text_(tok_(), "\n", dst);
      append_text_(tok_(), r, dst);
      append_text_(tok_(), "\n", dst);
      (void)push_sp_(_resp_close, dst);
      (void)push_sp_(im_end_(), dst);
      append_text_(tok_(), "\n", dst);
    }
    return true;
  }

  bool
  render_tool_results_turn(std::span<const std::string>  tool_names,
                           std::span<const std::string>  results,
                           std::vector<std::int32_t>*    dst) const override
  {
    (void)tool_names;
    if (!render_tool_results_message(results, dst)) { return false; }
    return render_generation_prompt(dst);
  }

protected:
  // `<think>` opens the reply (thinking on); `<think></think>` closes an
  // empty one (off). No newlines: the template writes none.
  void
  append_assistant_extras_(std::vector<std::int32_t>* dst) const override
  {
    if (_think_open < 0 || _think_close < 0) {
      append_text_(tok_(), thinking_disabled() ? "<think></think>"
                                               : "<think>", dst);
      return;
    }
    dst->push_back(_think_open);
    if (thinking_disabled()) { dst->push_back(_think_close); }
  }

private:
  void bos_(bool first, std::vector<std::int32_t>* dst) const
  {
    if (first && _bos >= 0) { dst->push_back(_bos); }
  }
  void open_user_(std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(im_start_(), dst);
    append_text_(tok_(), "user\n", dst);
  }
  void close_user_(std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(im_end_(), dst);
    append_text_(tok_(), "\n", dst);
  }
  void image_block_(int n, std::vector<std::int32_t>* dst) const
  {
    if (n <= 0) { return; }
    (void)push_sp_(_vision_start, dst);
    if (_image >= 0) { dst->insert(dst->end(), (std::size_t)n, _image); }
    (void)push_sp_(_vision_end, dst);
  }
  // `<tools>\n{fn}\n...\n</tools>`: each host line's function (the
  // `function` object of an OpenAI-style tool, else the line itself), its
  // `defer_loading` key dropped, json.dumps-spelled; a tool marked
  // defer_loading left out. Empty when no tool remains.
  static std::string tools_block_(std::string_view tools_json)
  {
    std::string lines;
    std::size_t pos = 0;
    while (pos < tools_json.size()) {
      const std::size_t nl = tools_json.find('\n', pos);
      const std::string_view line = tools_json.substr(
          pos, nl == std::string_view::npos ? std::string_view::npos
                                            : nl - pos);
      pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
      if (trim_sv_(line).empty()) { continue; }
      std::string one;
      try {
        const FlexData t = FlexData::from_json(line);
        FlexData fn = bag::has(t, "function") ? bag::value(t, "function")
                                              : t;
        if (bag::flag(fn, "defer_loading", false)
            || bag::flag(t, "defer_loading", false)) {
          continue;
        }
        if (fn.is_object()) {
          one.push_back('{');
          bool first = true;
          for (const auto& [k, v] : fn.as_object()) {
            if (k == "defer_loading") { continue; }
            if (!first) { one.append(", "); }
            first = false;
            one.append(FlexData::make_string(k).to_json(false));
            one.append(": ");
            hf_tojson_(v, &one);
          }
          one.push_back('}');
        } else {
          hf_tojson_(fn, &one);
        }
      } catch (const std::exception&) {
        one.assign(line);   // not JSON: as the host wrote it
      }
      if (!lines.empty()) { lines.push_back('\n'); }
      lines += one;
    }
    if (lines.empty()) { return {}; }
    return "<tools>\n" + lines + "\n</tools>";
  }
  std::array<AddedMark, 4> marks_() const noexcept
  {
    return {{{"<tool_response>", _resp_open},
             {"</tool_response>", _resp_close},
             {"<think>", _think_open},
             {"</think>", _think_close}}};
  }

  const std::int32_t _bos;
  const std::int32_t _vision_start;
  const std::int32_t _vision_end;
  const std::int32_t _image;
  const std::int32_t _think_open;
  const std::int32_t _think_close;
  const std::int32_t _resp_open;
  const std::int32_t _resp_close;
};

// ---------------------------------------------------------------------
// Qwen3-ASR template.
//
// Single-turn audio-conditioned chat. The published template emits:
//
//   <|im_start|>system\n{system_prompt}\n<|im_end|>\n
//   <|im_start|>user\n
//     <|audio_start|><|audio_pad|>×N<|audio_end|>
//   <|im_end|>\n
//   <|im_start|>assistant\n
//   [language {lang_hint}<asr_text>]
//
// There's no <think> preamble (ASR is single-pass transcription, not
// reasoning), and no per-turn vision wrapper -- inherits ChatML
// scaffolding for `<|im_start|>...<|im_end|>` framing but overrides
// the entire prompt rendering via `render_asr_prompt`. Stop tokens
// are the standard ChatML pair (im_end + endoftext).
// ---------------------------------------------------------------------
class Qwen3AsrChatTemplate final : public ChatMLChatTemplate {
public:
  explicit Qwen3AsrChatTemplate(const Tokenizer& tok)
    : ChatMLChatTemplate(tok)
    , _audio_start(sp_(tok, "<|audio_start|>"))
    , _audio_end  (sp_(tok, "<|audio_end|>"))
    , _audio_pad  (sp_(tok, "<|audio_pad|>"))
  {}

  std::string_view family_name() const override
  { return "qwen3-asr-chatml"; }

  std::int32_t audio_pad_token_id() const noexcept override
  { return _audio_pad; }

  bool
  render_asr_prompt(std::string_view              system_prompt,
                    int                           audio_token_count,
                    std::string_view              language_hint,
                    std::vector<std::int32_t>*    dst) const override
  {
    if (!dst || audio_token_count <= 0 || _audio_pad < 0) {
      return false;
    }
    const std::int32_t im_start = sp_(tok_(), "<|im_start|>");
    const std::int32_t im_end   = sp_(tok_(), "<|im_end|>");
    if (im_start < 0 || im_end < 0) {
      return false;
    }

    // <|im_start|>system\n{content}\n<|im_end|>\n
    // The mlx-audio reference appends '\n' to a non-empty system
    // prompt; on an empty prompt the section is just
    // "<|im_start|>system\n<|im_end|>\n" with no body line.
    dst->push_back(im_start);
    append_text_(tok_(), "system\n", dst);
    if (!system_prompt.empty()) {
      append_text_(tok_(), system_prompt, dst);
      append_text_(tok_(), "\n", dst);
    }
    dst->push_back(im_end);
    append_text_(tok_(), "\n", dst);

    // <|im_start|>user\n
    //   <|audio_start|><|audio_pad|>×N<|audio_end|>
    // <|im_end|>\n
    dst->push_back(im_start);
    append_text_(tok_(), "user\n", dst);
    if (_audio_start >= 0) {
      dst->push_back(_audio_start);
    }
    for (int i = 0; i < audio_token_count; ++i) {
      dst->push_back(_audio_pad);
    }
    if (_audio_end >= 0) {
      dst->push_back(_audio_end);
    }
    dst->push_back(im_end);
    append_text_(tok_(), "\n", dst);

    // <|im_start|>assistant\n
    // [language {lang_hint}<asr_text>]
    dst->push_back(im_start);
    append_text_(tok_(), "assistant\n", dst);
    if (!language_hint.empty()) {
      // Match the mlx-audio reference. `<asr_text>` is a SPECIAL
      // ADDED token (id 151704 on Qwen3-ASR); BPE-encoding it as
      // text splits "<", "asr_text", ">" into 3+ sub-tokens which
      // the model has never seen in that combination and reacts to
      // by emitting <|im_end|> immediately on long-form clips. Push
      // the single special id directly.
      append_text_(tok_(), "language ", dst);
      append_text_(tok_(), language_hint, dst);
      const std::int32_t asr_text = sp_(tok_(), "<asr_text>");
      if (asr_text >= 0) {
        dst->push_back(asr_text);
      } else {
        // Older Qwen3-ASR fixtures without the added-token entry:
        // fall back to text encoding so at least the chat template
        // remains well-formed.
        append_text_(tok_(), "<asr_text>", dst);
      }
    }
    return true;
  }

protected:
  // Qwen3-ASR has no thinking preamble.
  void
  append_assistant_extras_(std::vector<std::int32_t>* /*dst*/) const override
  {}

private:
  const std::int32_t _audio_start;
  const std::int32_t _audio_end;
  const std::int32_t _audio_pad;
};

// ---------------------------------------------------------------------
// DeepSeek-V4.1 (the release's encoding/encoding.py, chat and thinking
// modes, a conversation's tools):
//
//   <｜begin▁of▁sentence｜>[<｜System｜>{effort}{system}[\n\n{tools}]]
//   <｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>
//   <｜User｜>{user}<｜Assistant｜>(</think> | <think>)
//
// No newlines anywhere: every marker is its own token, and a turn's
// text follows it directly. Chat mode closes the (empty) reasoning
// before the answer; thinking mode opens it, and the first message
// carries the numeric reasoning effort -- "Reasoning Effort: N (range
// 1-100, ...)" -- after a <｜System｜> of its own, whether or not the
// conversation has a system message. An earlier assistant turn, in
// thinking mode, keeps its reasoning -- <think>{reasoning}</think> after
// the header -- where the conversation has tools (encoding.py renders it
// with drop_thinking off then) or the turn follows the last user message
// (a step of the reply being made); else, and always in chat mode, its
// answer alone after </think>. A turn decoded into a context the stage
// keeps holds what it was decoded with.
//
// TOOLS are DSML, the release's own: the system message's "## Tools"
// section (its words, then each function's schema a line, as json.dumps
// writes it), a call as
//
//   {answer}\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n
//   <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜
//   parameter>\n...</｜DSML｜ invoke>\n</｜DSML｜ calls><｜end▁of▁sentence｜>
//
// -- a string as it is, anything else its JSON -- and the results as a
// user turn of <tool_result>...</tool_result> blocks, "\n\n" between
// them. `｜DSML｜`, `<think>` and `</think>` are added tokens wherever
// the template's own text or a turn the model wrote holds them, as HF's
// tokenizer splits them. One step from the reference: a user message
// after a turn's results opens a <｜User｜> of its own, where
// merge_tool_messages() would join it to theirs.

#define VPIPE_DSML_ "\uff5cDSML\uff5c"

// encoding.py's TOOLS_TEMPLATE, around the schemas.
constexpr std::string_view kDsv41ToolsHead =
    "## Tools\n\nYou have access to a set of tools to help answer the "
    "user's question. You can invoke tools by writing a \"<" VPIPE_DSML_
    " calls>\" block like the following:\n\n<" VPIPE_DSML_ " calls>\n<"
    VPIPE_DSML_ " invoke name=\"$TOOL_NAME\">\n<" VPIPE_DSML_ " parameter "
    "name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</"
    VPIPE_DSML_ " parameter>\n...\n</" VPIPE_DSML_ " invoke>\n<" VPIPE_DSML_
    " invoke name=\"$TOOL_NAME2\">\n...\n</" VPIPE_DSML_ " invoke>\n</"
    VPIPE_DSML_ " calls>\n\nString parameters should be specified as is "
    "and set `string=\"true\"`. For all other types (numbers, booleans, "
    "arrays, objects), pass the value in JSON format and set "
    "`string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by "
    "<think>), you MUST output your complete reasoning inside "
    "<think>...</think> BEFORE any tool calls or final response.\n\n"
    "Otherwise, output directly after </think> with tool calls or final "
    "response.\n\n### Available Tool Schemas\n\n";
constexpr std::string_view kDsv41ToolsTail =
    "\n\nYou MUST strictly follow the above defined tool name and "
    "parameter schemas to invoke tool calls.\n";
// The release's grounding markers (encoding.py's _GROUNDING_TOKENS).
constexpr std::array<const char*, 8> kDsv41Grounding = {
    "<\uff5c/polygon\uff5c>", "<\uff5cpolygon\uff5c>",
    "<\uff5c/point\uff5c>",   "<\uff5cpoint\uff5c>",
    "<\uff5c/box\uff5c>",     "<\uff5cbox\uff5c>",
    "<\uff5c/ref\uff5c>",     "<\uff5cref\uff5c>"};
constexpr std::string_view kDsv41CallsOpen = "<" VPIPE_DSML_ " calls>";
constexpr std::string_view kDsv41CallsClose = "</" VPIPE_DSML_ " calls>";
constexpr std::string_view kDsv41Invoke = "<" VPIPE_DSML_ " invoke";
constexpr std::string_view kDsv41InvokeEnd = "</" VPIPE_DSML_ " invoke>";
constexpr std::string_view kDsv41Param = "<" VPIPE_DSML_ " parameter";
constexpr std::string_view kDsv41ParamEnd = "</" VPIPE_DSML_ " parameter>";

#undef VPIPE_DSML_

// A tag's attribute: `key="value"` in `tag`; false when it has none.
bool
dsml_attr_(std::string_view tag, std::string_view key, std::string* out)
{
  const std::string k = std::string(key) + "=\"";
  const std::size_t a = tag.find(k);
  if (a == std::string_view::npos) { return false; }
  const std::size_t b = tag.find('"', a + k.size());
  if (b == std::string_view::npos) { return false; }
  *out = std::string(tag.substr(a + k.size(), b - a - k.size()));
  return true;
}

// The calls a DeepSeek-V4.1 turn wrote in DSML (encoding.py's
// parse_tool_calls), read leniently: invokes outside a calls block, one
// left open at the turn's end, a parameter without its `string` flag. A
// value flagged a string is that string; any other is its JSON, or the
// text as a string when it is not JSON. A parameter named twice: the
// last.
std::vector<vpipe::McpToolCall>
parse_dsv41_tool_calls_(const std::string& text)
{
  constexpr auto npos = std::string::npos;
  const std::string_view all(text);
  std::vector<vpipe::McpToolCall> calls;
  const std::size_t block = text.find(kDsv41CallsOpen);
  std::size_t pos = block == npos ? 0 : block;
  while (true) {
    const std::size_t i = text.find(kDsv41Invoke, pos);
    if (i == npos) { break; }
    const std::size_t gt = text.find('>', i + kDsv41Invoke.size());
    if (gt == npos) { break; }
    const std::size_t end = text.find(kDsv41InvokeEnd, gt);
    const std::size_t stop = end == npos ? text.size() : end;
    pos = end == npos ? text.size() : end + kDsv41InvokeEnd.size();
    std::string name;
    if (!dsml_attr_(all.substr(i, gt - i), "name", &name) ||
        trim_sv_(name).empty()) {
      continue;
    }
    FlexData args = FlexData::make_object();
    std::size_t p = gt + 1;
    while (true) {
      const std::size_t q = text.find(kDsv41Param, p);
      if (q == npos || q >= stop) { break; }
      const std::size_t qg = text.find('>', q + kDsv41Param.size());
      if (qg == npos || qg >= stop) { break; }
      const std::size_t qe = text.find(kDsv41ParamEnd, qg + 1);
      const std::size_t vend = qe == npos || qe > stop ? stop : qe;
      const std::string_view tag = all.substr(q, qg - q);
      const std::string value = text.substr(qg + 1, vend - qg - 1);
      p = vend == stop ? stop : vend + kDsv41ParamEnd.size();
      std::string key, flag;
      if (!dsml_attr_(tag, "name", &key) || key.empty()) { continue; }
      const bool as_string = dsml_attr_(tag, "string", &flag) &&
                             flag == "true";
      FlexData v;
      bool json = false;
      if (!as_string) {
        try {
          v = FlexData::from_json(value);
          json = true;
        } catch (const std::exception&) {
        }
      }
      if (!json) { v = FlexData::make_string(value); }
      args.as_object().insert_or_assign(key, std::move(v));
    }
    vpipe::McpToolCall call;
    call.name = std::string(trim_sv_(name));
    call.arguments_json = args.to_json(false);
    calls.push_back(std::move(call));
  }
  return calls;
}

class DeepseekV41ChatTemplate final : public ChatTemplate {
public:
  DeepseekV41ChatTemplate(const Tokenizer& tok, bool thinking,
                          std::string_view effort)
    : _tok(tok)
    , _bos(sp_(tok, "<\uff5cbegin\u2581of\u2581sentence\uff5c>"))
    , _eos(sp_(tok, "<\uff5cend\u2581of\u2581sentence\uff5c>"))
    , _user(sp_(tok, "<\uff5cUser\uff5c>"))
    , _assistant(sp_(tok, "<\uff5cAssistant\uff5c>"))
    , _system(sp_(tok, "<\uff5cSystem\uff5c>"))
    , _think(sp_(tok, "<think>"))
    , _unthink(sp_(tok, "</think>"))
    , _image(sp_(tok, "<\uff5cdeepseek_image\uff5c>"))
    , _dsml(sp_(tok, "\uff5cDSML\uff5c"))
    , _thinking(thinking)
  {
    for (std::size_t i = 0; i < kDsv41Grounding.size(); ++i) {
      _ground[i] = sp_(tok, kDsv41Grounding[i]);
    }
    // the reference's spellings: an int 1..100 or low / high / max (and
    // Qwen's xhigh / medium, which the chat stages also pass)
    int budget = 75;
    if (effort == "low") {
      budget = 50;
    } else if (effort == "high" || effort == "medium") {
      budget = 75;
    } else if (effort == "max" || effort == "xhigh") {
      budget = 100;
    } else if (!effort.empty()) {
      const int v = std::atoi(std::string(effort).c_str());
      if (v >= 1 && v <= 100) { budget = v; }
    }
    _effort_text = "Reasoning Effort: " + std::to_string(budget) +
                   " (range 1-100, the higher the value, the more "
                   "thorough the reasoning)\n\n";
    _effort = std::to_string(budget);
  }

  std::string_view family_name() const override { return "deepseek-v4.1"; }

  void render_user_turn(std::string_view content, bool is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    open_(is_first_turn, /*system=*/false, dst);
    push_sp_(_user, dst);
    append_text_(_tok, content, dst);
    (void)render_generation_prompt(dst);
  }

  // A turn with images: the blocks joined by blank lines (encoding.py's
  // "\n\n".join of the content blocks), each image its span's worth of
  // <｜deepseek_image｜> -- the tower's rows replace them.
  std::int32_t image_pad_token_id() const noexcept override { return _image; }
  bool render_user_turn_media(std::span<const MediaChunk> chunks,
                              bool is_first_turn,
                              std::vector<std::int32_t>* dst) const override
  {
    for (const MediaChunk& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio ||
          (c.kind == MediaChunk::Kind::Image &&
           (_image < 0 || c.n_tokens <= 0))) {
        return false;
      }
    }
    open_(is_first_turn, false, dst);
    push_sp_(_user, dst);
    bool first = true;
    for (const MediaChunk& c : chunks) {
      if (!first) { append_text_(_tok, "\n\n", dst); }
      first = false;
      if (c.kind == MediaChunk::Kind::Text) {
        append_text_(_tok, c.text, dst);
      } else {
        dst->insert(dst->end(), (std::size_t)c.n_tokens, _image);
      }
    }
    (void)render_generation_prompt(dst);
    return true;
  }

  // The system message, and with tools its "## Tools" section after a
  // blank line -- each function's schema a line, as json.dumps writes it
  // (the host's `{"type": "function", "function": {...}}` lines give the
  // function alone, as tools_from_openai_format does).
  bool render_system_message(std::string_view text,
                             std::string_view tools_json,
                             bool is_first_turn,
                             std::vector<std::int32_t>* dst) const override
  {
    if (!tools_json.empty() && _dsml < 0) { return false; }
    if (is_first_turn) {
      open_(true, /*system=*/true, dst);
    } else {
      push_sp_(_system, dst);
    }
    std::string s(text);
    if (!tools_json.empty()) {
      s += "\n\n";
      s += kDsv41ToolsHead;
      bool first = true;
      std::size_t pos = 0;
      while (pos < tools_json.size()) {
        const std::size_t nl = tools_json.find('\n', pos);
        const std::string_view line = tools_json.substr(
            pos, nl == std::string_view::npos ? std::string_view::npos
                                              : nl - pos);
        pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
        if (trim_sv_(line).empty()) { continue; }
        if (!first) { s.push_back('\n'); }
        first = false;
        try {
          FlexData t = FlexData::from_json(line);
          if (t.is_object() && t.as_object().contains("function")) {
            t = t.as_object().at("function");
          }
          hf_tojson_(t, &s);
        } catch (const std::exception&) {
          s.append(line);   // not JSON: as the host wrote it
        }
      }
      s += kDsv41ToolsTail;
    }
    append_marked_(s, dst);
    return true;
  }

  // A turn's tool results, in call order: a user turn of <tool_result>
  // blocks (encoding.py merges the tool messages into one so).
  bool render_tool_results_message(
      std::span<const std::string> results,
      std::vector<std::int32_t>* dst) const override
  {
    if (results.empty()) { return false; }
    push_sp_(_user, dst);
    std::string s;
    for (std::size_t i = 0; i < results.size(); ++i) {
      if (i > 0) { s += "\n\n"; }
      s += "<tool_result>";
      s += results[i];
      s += "</tool_result>";
    }
    append_text_(_tok, s, dst);
    return true;
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view tools_json = {}) const override
  {
    (void)tools_json;
    return parse_dsv41_tool_calls_(assistant_text);
  }
  std::string_view tool_call_open_marker() const noexcept override
  {
    return kDsv41CallsOpen;
  }
  std::string_view tool_call_close_marker() const noexcept override
  {
    return kDsv41CallsClose;
  }

  bool render_reasoning_system_turn(
      std::vector<std::int32_t>* dst) const override
  {
    // The effort rides the first message (open_); nothing on its own.
    (void)dst;
    return false;
  }

  bool render_message(std::string_view role, std::string_view content,
                      bool is_first_turn,
                      std::vector<std::int32_t>* dst) const override
  {
    if (role == "system") {
      return render_system_message(content, {}, is_first_turn, dst);
    }
    if (role == "user") {
      open_(is_first_turn, false, dst);
      push_sp_(_user, dst);
      append_text_(_tok, content, dst);
      return true;
    }
    if (role == "assistant") {
      return render_assistant_message(content, {}, false, is_first_turn,
                                      dst);
    }
    return false;
  }

  // An earlier turn: the header, its reasoning kept (thinking mode, with
  // tools or after the last user message) or closed, then the answer and
  // its calls as it wrote them. `content` is the turn as the stage decoded
  // it -- `{reasoning}</think>{answer}` in thinking mode -- or the answer
  // alone, as a host may keep it (its reasoning then empty).
  bool render_assistant_message(std::string_view content,
                                std::string_view tools_json,
                                bool after_last_user, bool is_first_turn,
                                std::vector<std::int32_t>* dst)
      const override
  {
    (void)is_first_turn;
    std::string_view reasoning, answer = content;
    const std::size_t e = content.find("</think>");
    if (e != std::string_view::npos) {
      reasoning = content.substr(0, e);
      answer = content.substr(e + 8);
      if (reasoning.starts_with("<think>")) { reasoning.remove_prefix(7); }
    }
    push_sp_(_assistant, dst);
    if (_thinking && (!tools_json.empty() || after_last_user)) {
      push_sp_(_think, dst);
      append_marked_(reasoning, dst);
    }
    push_sp_(_unthink, dst);
    append_marked_(answer, dst);
    push_sp_(_eos, dst);
    return true;
  }

  bool render_generation_prompt(
      std::vector<std::int32_t>* dst) const override
  {
    push_sp_(_assistant, dst);
    push_sp_(_thinking ? _think : _unthink, dst);
    return true;
  }

  std::string_view reasoning_effort() const noexcept override
  {
    return _thinking ? std::string_view(_effort) : std::string_view();
  }
  std::string_view reasoning_instructions() const noexcept override
  {
    return _thinking ? std::string_view(_effort_text) : std::string_view();
  }
  std::int32_t assistant_close_token_id() const override { return _eos; }
  bool is_stop_token(std::int32_t id) const override { return id == _eos; }
  bool assistant_prompt_opens_thinking() const noexcept override
  {
    return _thinking;
  }
  std::string sanitize_output(std::string text) const override
  {
    const auto p = text.find("</think>");
    if (p != std::string::npos) { text.erase(0, p + 8); }
    return text;
  }

private:
  // BOS once, and in thinking mode the effort after a <｜System｜> -- which
  // a system message at index 0 shares (its text follows the effort).
  void open_(bool first, bool system, std::vector<std::int32_t>* dst) const
  {
    if (!first) { return; }
    push_sp_(_bos, dst);
    if (_thinking || system) { push_sp_(_system, dst); }
    if (_thinking) { append_text_(_tok, _effort_text, dst); }
  }

  // Text the template or the model wrote: its DSML and reasoning
  // markers the single tokens HF's tokenizer splits them into, and the
  // eight grounding markers (1214's encoding.py: control tokens in an
  // assistant's content, reasoning and tool arguments only -- a user's
  // or a tool result's text keeps them as text, as it keeps every
  // marker).
  void append_marked_(std::string_view text,
                      std::vector<std::int32_t>* dst) const
  {
    AddedMark marks[3 + kDsv41Grounding.size()] = {
        {"\uff5cDSML\uff5c", _dsml}, {"<think>", _think},
        {"</think>", _unthink}};
    for (std::size_t i = 0; i < kDsv41Grounding.size(); ++i) {
      marks[3 + i] = {kDsv41Grounding[i], _ground[i]};
    }
    append_split_(_tok, text, marks, dst);
  }

  const Tokenizer& _tok;
  const std::int32_t _bos, _eos, _user, _assistant, _system;
  const std::int32_t _think, _unthink, _image, _dsml;
  std::array<std::int32_t, kDsv41Grounding.size()> _ground{};
  const bool _thinking;
  std::string _effort_text, _effort;
};

// ---------------------------------------------------------------------
// Inkling 2 (Thinking Machines), as the chat template its GGUFs carry
// renders a conversation: every message a role token then a content
// token, closed by <|end_message|> --
//
//   [<|message_system|>tool_declare<|content_xml|>{tools}<|end_message|>]
//   [<|message_system|><|content_text|>{system}<|end_message|>]
//   <|message_system|><|content_text|>Thinking effort level: {e}
//     <|end_message|>
//   <|message_user|><|content_text|>{text}<|end_message|>
//   <|message_user|><|content_image|><|unused_200054|> x n<|end_message|>
//
// and an assistant turn its messages (<|content_thinking|> reasoning,
// <|content_text|> answer, `NAME<|content_invoke_tool_json|>{call}` a
// call) then <|content_model_end_sampling|>. There is no generation
// prompt: the model writes its own role and content tokens. An image is
// one message of its own, its placeholder repeated a token a 40 x 40
// cell. The effort message comes once, before the first message that is
// not a system message (vpipe renders it with the first system message,
// the tools declaration, the reasoning system turn or the first image
// prefix).
// ---------------------------------------------------------------------

// json.dumps(v, sort_keys=sort, separators=(",", ":"), ensure_ascii=False)
void
inkling2_json_(const FlexData& v, bool sort, std::string* out)
{
  if (v.is_object()) {
    auto o = v.as_object();
    std::vector<std::string> keys;
    for (const auto& [k, x] : o) {
      (void)x;
      keys.emplace_back(k);
    }
    if (sort) { std::sort(keys.begin(), keys.end()); }
    out->push_back('{');
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (i > 0) { out->push_back(','); }
      inkling2_json_(FlexData::make_string(keys[i]), sort, out);
      out->push_back(':');
      inkling2_json_(o.at(keys[i]), sort, out);
    }
    out->push_back('}');
    return;
  }
  if (v.is_array()) {
    out->push_back('[');
    bool first = true;
    for (const auto& x : v.as_array()) {
      if (!first) { out->push_back(','); }
      first = false;
      inkling2_json_(x, sort, out);
    }
    out->push_back(']');
    return;
  }
  if (v.is_real()) {
    out->append(py_float_repr_(v.get_real()));
    return;
  }
  // strings, integers, booleans, null: FlexData's compact spelling is
  // Python's (non-ASCII kept as is)
  out->append(v.to_json(false));
}

// Python's str() of a float in [0, 1): "0", "0.9", "0.99".
std::string
inkling2_effort_text_(double v)
{
  return v == 0.0 ? std::string("0") : py_float_repr_(v);
}

// Muse Glimmer 1.5 (Meta Superintelligence Labs): its chat_template.jinja
// restated. Every conversation opens with BOS and ONE system message --
// the identity, the knowledge cutoff, today's date, the caller's
// instructions, the tools, "Reasoning strength: N." (low 8, medium 32,
// high 256, xhigh 512; xhigh the template's default) and the recipients
// list -- rendered by whichever system seam the stage calls first
// (render_reasoning_system_turn, render_tools_system_turn,
// render_system_message); a user turn never adds BOS. Messages are
// `<|start|>{role}<|message|>{text}<|eot|>`; the model answers after
// `<|start|>assistant` with ` to=self<|message|>{reasoning}<|eom|>`
// then `<|start|>assistant to=user<|message|>{answer}<|eot|>` (the
// tokenizer's headed decode maps the recipients to the thinking
// markers). Pictures: <|image_start|> <|patch|> x n <|image_end|>. Text
// the caller supplies is escaped as the template escapes it.
class MuseGlimmerChatTemplate final : public ChatTemplate {
public:
  MuseGlimmerChatTemplate(const Tokenizer& tok,
                          std::optional<bool> thinking_off,
                          std::string_view effort)
    : _tok(tok)
    , _bos(sp_(tok, "<|begin_of_text|>"))
    , _eos(sp_(tok, "<|end_of_text|>"))
    , _start(sp_(tok, "<|start|>"))
    , _msg(sp_(tok, "<|message|>"))
    , _eom(sp_(tok, "<|eom|>"))
    , _eot(sp_(tok, "<|eot|>"))
    , _img0(sp_(tok, "<|image_start|>"))
    , _img1(sp_(tok, "<|image_end|>"))
    , _pad(sp_(tok, "<|patch|>"))
  {
    // the template has no "off": thinking off is its least ("low")
    const std::string k(trim_sv_(effort));
    if (thinking_off.value_or(false)) {
      _effort = "low";
    } else if (k == "low" || k == "medium" || k == "high" || k == "xhigh") {
      _effort = k;
    } else if (k == "minimal" || k == "none") {
      _effort = "low";
    } else if (k == "max") {
      _effort = "xhigh";
    } else {
      _effort = "xhigh";
    }
    _strength = _effort == "low" ? 8 : _effort == "medium" ? 32
              : _effort == "high" ? 256 : 512;
  }

  std::string_view family_name() const override { return "muse-glimmer"; }

  void render_user_turn(std::string_view content, bool is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;   // BOS rides the system message
    open_(_user, dst);
    append_text_(_tok, esc_(content), dst);
    push_sp_(_eot, dst);
    gen_(dst);
  }

  std::int32_t image_pad_token_id() const noexcept override { return _pad; }

  void render_user_turn_vlm(std::string_view content,
                            std::span<const int> counts, bool is_first_turn,
                            std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    open_(_user, dst);
    for (int n : counts) { image_(n, dst); }
    append_text_(_tok, esc_(content), dst);
    push_sp_(_eot, dst);
    gen_(dst);
  }

  bool render_user_turn_media(std::span<const MediaChunk> chunks,
                              bool is_first_turn,
                              std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    for (const MediaChunk& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio ||
          (c.kind == MediaChunk::Kind::Image &&
           (_pad < 0 || c.n_tokens <= 0))) {
        return false;
      }
    }
    open_(_user, dst);
    for (const MediaChunk& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) { append_text_(_tok, esc_(c.text), dst); }
      } else {
        image_(c.n_tokens, dst);
      }
    }
    push_sp_(_eot, dst);
    gen_(dst);
    return true;
  }

  bool render_vlm_prefix(std::span<const int> counts, bool is_first_turn,
                         std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    if (_pad < 0) { return false; }
    open_(_user, dst);
    for (int n : counts) { image_(n, dst); }
    return true;
  }
  bool render_vlm_completion(std::string_view content,
                             std::vector<std::int32_t>* dst) const override
  {
    append_text_(_tok, esc_(content), dst);
    push_sp_(_eot, dst);
    gen_(dst);
    return true;
  }
  bool render_video_prefix(std::span<const float> ts,
                           std::span<const int> counts, bool is_first_turn,
                           std::vector<std::int32_t>* dst) const override
  {
    (void)ts;   // a frame is a picture of its own
    return render_vlm_prefix(counts, is_first_turn, dst);
  }

  bool render_reasoning_system_turn(
      std::vector<std::int32_t>* dst) const override
  {
    system_({}, {}, dst);
    return true;
  }
  std::string_view reasoning_effort() const noexcept override
  {
    return _effort;
  }

  bool supports_tools() const noexcept override { return true; }

  bool render_tools_system_turn(std::string_view tools_json,
                                bool is_first_turn,
                                std::vector<std::int32_t>* dst)
      const override
  {
    (void)is_first_turn;
    return system_({}, tools_json, dst);
  }

  bool render_system_message(std::string_view text,
                             std::string_view tools_json,
                             bool is_first_turn,
                             std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    return system_(text, tools_json, dst);
  }

  bool render_message(std::string_view role, std::string_view content,
                      bool is_first_turn,
                      std::vector<std::int32_t>* dst) const override
  {
    if (role == "system") {
      return render_system_message(content, {}, is_first_turn, dst);
    }
    if (role == "user") {
      open_(_user, dst);
      append_text_(_tok, esc_(content), dst);
      push_sp_(_eot, dst);
      return true;
    }
    if (role == "tool") {
      const std::string r(content);
      tool_results_({}, std::span<const std::string>(&r, 1), dst);
      return true;
    }
    if (role == "assistant") {
      return render_assistant_message(content, {}, false, false, dst);
    }
    return false;
  }

  // An earlier turn as the stage decoded it: its reasoning between the
  // thinking markers, then the answer and any calls.
  bool render_assistant_message(std::string_view content,
                                std::string_view tools_json,
                                bool after_last_user, bool is_first_turn,
                                std::vector<std::int32_t>* dst)
      const override
  {
    (void)tools_json;
    (void)after_last_user;
    (void)is_first_turn;
    std::string_view reasoning, answer = content;
    if (answer.starts_with(media_line::kThinkStart)) {
      answer.remove_prefix(media_line::kThinkStart.size());
    }
    const std::size_t e = answer.find(media_line::kThinkEnd);
    if (e != std::string_view::npos) {
      reasoning = answer.substr(0, e);
      answer = answer.substr(e + media_line::kThinkEnd.size());
    }
    const auto calls = parse_calls_(std::string(answer));
    std::string_view text = answer;
    if (const std::size_t c = answer.find(kCallOpen);
        c != std::string_view::npos) {
      text = trim_sv_(answer.substr(0, c));
    }
    if (!reasoning.empty()) {
      header_("self", dst);
      append_text_(_tok, esc_(reasoning), dst);
      push_sp_(_eom, dst);
    }
    if (!calls.empty()) {
      if (!text.empty()) {
        header_("commentary", dst);
        append_text_(_tok, std::string(text), dst);
        push_sp_(_eom, dst);
      }
      for (std::size_t i = 0; i < calls.size(); ++i) {
        header_(esc_header_(calls[i].name), dst);
        append_text_(_tok, call_text_(calls[i]), dst);
        push_sp_(i + 1 == calls.size() ? _eot : _eom, dst);
      }
      return true;
    }
    if (!text.empty() || reasoning.empty()) {
      header_("user", dst);
      append_text_(_tok, std::string(text), dst);
      push_sp_(_eot, dst);
    }
    return true;
  }

  bool render_tool_results_turn(std::span<const std::string> names,
                                std::span<const std::string> results,
                                std::vector<std::int32_t>* dst)
      const override
  {
    if (results.empty()) { return false; }
    tool_results_(names, results, dst);
    gen_(dst);
    return true;
  }
  bool render_tool_results_message(std::span<const std::string> results,
                                   std::vector<std::int32_t>* dst)
      const override
  {
    if (results.empty()) { return false; }
    tool_results_({}, results, dst);
    return true;
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view tools_json = {}) const override
  {
    (void)tools_json;
    return parse_calls_(assistant_text);
  }
  std::string_view tool_call_open_marker() const noexcept override
  {
    return kCallOpen;
  }
  std::string_view tool_call_close_marker() const noexcept override
  {
    return "</atem:function_calls>";
  }

  bool render_generation_prompt(
      std::vector<std::int32_t>* dst) const override
  {
    gen_(dst);
    return true;
  }

  std::int32_t assistant_close_token_id() const override { return _eot; }
  bool is_stop_token(std::int32_t id) const override
  {
    return id == _eot || id == _eos;
  }
  std::string sanitize_output(std::string text) const override
  {
    const auto p = text.find(media_line::kThinkEnd);
    if (p != std::string::npos) {
      text.erase(0, p + media_line::kThinkEnd.size());
    }
    const auto q = text.find(media_line::kThinkStart);
    if (q != std::string::npos) { text.erase(q); }
    return text;
  }

private:
  static constexpr std::string_view kCallOpen = "<atem:function_calls>";
  static constexpr std::string_view kUserRole = "user";
  std::string_view _user = kUserRole;

  // The template's esc(): "<|" broken, as are the bare media tags.
  static std::string esc_(std::string_view v)
  {
    std::string o;
    o.reserve(v.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      if (v.compare(i, 2, "<|") == 0) {
        o += "< |";
        ++i;
      } else if (v.compare(i, 7, "<image>") == 0) {
        o += "< image>";
        i += 6;
      } else if (v.compare(i, 7, "<video>") == 0) {
        o += "< video>";
        i += 6;
      } else {
        o += v[i];
      }
    }
    return o;
  }
  static std::string esc_header_(std::string_view v)
  {
    std::string o = esc_(v);
    for (char& c : o) {
      if (c == '\r' || c == '\n') { c = ' '; }
    }
    return o;
  }
  static std::string esc_attr_(std::string_view v)
  {
    std::string o;
    for (char c : esc_header_(v)) {
      switch (c) {
        case '&': o += "&amp;"; break;
        case '"': o += "&quot;"; break;
        case '\'': o += "&#39;"; break;
        case '<': o += "&lt;"; break;
        case '>': o += "&gt;"; break;
        default: o += c;
      }
    }
    return o;
  }

  void open_(std::string_view role, std::vector<std::int32_t>* dst) const
  {
    push_sp_(_start, dst);
    append_text_(_tok, role, dst);
    push_sp_(_msg, dst);
  }
  void header_(std::string_view recipient,
               std::vector<std::int32_t>* dst) const
  {
    push_sp_(_start, dst);
    append_text_(_tok, "assistant to=" + std::string(recipient), dst);
    push_sp_(_msg, dst);
  }
  void gen_(std::vector<std::int32_t>* dst) const
  {
    push_sp_(_start, dst);
    append_text_(_tok, "assistant", dst);
  }
  void image_(int n, std::vector<std::int32_t>* dst) const
  {
    push_sp_(_img0, dst);
    if (n > 0 && _pad >= 0) { dst->insert(dst->end(), (std::size_t)n, _pad); }
    push_sp_(_img1, dst);
  }

  // One function line of the tool definitions, as the template prints
  // a function tool (not deferred).
  static std::string fn_line_(const FlexData& fn)
  {
    auto o = fn.as_object();
    std::string name = o.contains("name")
        ? std::string(o.at("name").as_string("")) : std::string();
    std::string desc = o.contains("description")
        ? std::string(o.at("description").as_string("")) : std::string();
    std::string p;
    const FlexData params = o.contains("parameters") ? o.at("parameters")
                                                    : FlexData();
    if (!params.is_object() || params.as_object().size() == 0) {
      p = "{\"type\": \"object\", \"properties\": {}, "
          "\"additionalProperties\": false}";
    } else {
      hf_tojson_(params, &p);
      if (!params.as_object().contains("additionalProperties") &&
          !p.empty() && p.back() == '}') {
        p.pop_back();
        p += ", \"additionalProperties\": false}";
      }
    }
    std::string nj, dj;
    hf_tojson_(FlexData::make_string(name), &nj);
    hf_tojson_(FlexData::make_string(desc), &dj);
    return "\n{\"name\": " + esc_(nj) + ", \"description\": " + esc_(dj) +
           ", \"parameters\": " + esc_(p) + "}";
  }

  // The tools part of the system message (render_tool_defs, function
  // tools only); false on a line that is not a tool.
  static bool tool_defs_(std::string_view tools_json, std::string* out,
                         std::string* first_name)
  {
    std::string fns;
    std::size_t pos = 0;
    bool any = false;
    while (pos < tools_json.size()) {
      const std::size_t nl = tools_json.find('\n', pos);
      const std::string_view line = tools_json.substr(
          pos, nl == std::string_view::npos ? std::string_view::npos
                                            : nl - pos);
      pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
      if (trim_sv_(line).empty()) { continue; }
      FlexData t;
      try {
        t = FlexData::from_json(line);
      } catch (const std::exception&) {
        return false;
      }
      if (!t.is_object()) { return false; }
      FlexData fn = t.as_object().contains("function")
                        ? t.as_object().at("function") : t;
      if (!fn.is_object()) { return false; }
      if (!any && fn.as_object().contains("name")) {
        *first_name = std::string(fn.as_object().at("name").as_string(""));
      }
      any = true;
      fns += fn_line_(fn);
    }
    if (!any) { return false; }
    *out =
        "In this environment you have access to a set of tools you can use "
        "to answer the user's question.\n\n"
        "You can invoke a function by writing a \"<atem:function_calls>\" "
        "block like the following:\n"
        "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
        "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE"
        "</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n"
        "String and scalar parameters should be specified as is, while "
        "lists and objects should use JSON format. Note that spaces for "
        "string values are not stripped. The output is not expected to be "
        "valid XML and is parsed with regular expressions.\n"
        "Here are the functions available in JSONSchema format:\n"
        "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n"
        "// Function schemas" + fns + "\n\n"
        "Here are examples of how to call functions in the tool set. To "
        "make parallel tool calls, emit each call as its own message (one "
        "tool call per message) in consecutive messages, as shown below:\n"
        "(If the tool namespace is not specified, invoke the function "
        "directly as `example_function_name_1` rather than "
        "`example_tool_name_1.example_function_name_1`)\n\n"
        "to=example_tool_name_1.example_function_name_1\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1."
        "example_function_name_1\">\n<atem:parameter name=\"example_"
        "parameter_1\">value_1</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls>\n\n"
        "to=example_tool_name_2.example_function_name_2\n\n"
        "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2."
        "example_function_name_2\">\n<atem:parameter name=\"example_"
        "parameter_2\">This is the value for the second parameter\nthat "
        "can span\n\"multiple\" lines\n</atem:parameter>\n<atem:parameter "
        "name=\"example_parameter_3\">value_3</atem:parameter>\n"
        "</atem:invoke>\n</atem:function_calls>\n\n"
        "Tool Use Constraints:\n"
        "You can only invoke one tool call in a single message. To invoke "
        "multiple tools in parallel, emit them across separate messages in "
        "the same assistant turn, one per message.";
    return true;
  }

  // BOS and the system message.
  bool system_(std::string_view instructions, std::string_view tools_json,
               std::vector<std::int32_t>* dst) const
  {
    std::vector<std::string> parts = {
        "You are an open source large language model trained by Meta "
        "Superintelligence Labs",
        "Knowledge cutoff: 2026-02-28."};
    {
      const std::time_t now = std::time(nullptr);
      std::tm tm{};
      localtime_r(&now, &tm);
      char d[32];
      std::strftime(d, sizeof d, "%Y-%m-%d", &tm);
      parts.push_back(std::string("Current date: ") + d + ".");
    }
    std::string ins = esc_(instructions);
    for (const auto& [a, b] :
         {std::pair<const char*, const char*>{"Reasoning effort",
                                              "Reasoning strength"},
          {"Reasoning Effort", "Reasoning Strength"},
          {"reasoning effort", "reasoning strength"},
          {"REASONING EFFORT", "REASONING STRENGTH"}}) {
      for (std::size_t at = ins.find(a); at != std::string::npos;
           at = ins.find(a, at + std::strlen(b))) {
        ins.replace(at, std::strlen(a), b);
      }
    }
    if (!ins.empty()) { parts.push_back(ins); }
    std::string first;
    if (!trim_sv_(tools_json).empty()) {
      std::string defs;
      if (!tool_defs_(tools_json, &defs, &first)) { return false; }
      parts.push_back(defs);
    }
    std::string low = ins;
    for (char& c : low) { c = (char)std::tolower((unsigned char)c); }
    if (low.find("reasoning strength:") == std::string::npos) {
      parts.push_back("Reasoning strength: " + std::to_string(_strength) +
                      ".");
    }
    std::string rec =
        "Use the appropriate recipient for each message:\n\n"
        "- \"self\": private reasoning and tool planning.\n"
        "- \"commentary\": user-visible intermediate updates while the "
        "assistant will continue working, including messages sent to the "
        "user before or between tool calls.\n";
    std::string list = "\"self\", \"commentary\"";
    if (!first.empty()) {
      rec += "- \"tool\" or \"[tool name]\": the name of the tool to "
             "call.\n";
      list += ", \"[func_name] (e.g., " + esc_header_(first) + ")\"";
    }
    rec += "- \"user\": messages that end the assistant turn, such as a "
           "completed response or clarification question that waits for "
           "the user's reply; do not use for pre-tool updates or partial "
           "responses.\n\n# Valid recipients: " + list + ", \"user\".";
    parts.push_back(rec);
    std::string body;
    for (std::size_t i = 0; i < parts.size(); ++i) {
      if (i > 0) { body += "\n\n"; }
      body += parts[i];
    }
    push_sp_(_bos, dst);
    open_("system", dst);
    append_text_(_tok, body, dst);
    push_sp_(_eot, dst);
    return true;
  }

  void tool_results_(std::span<const std::string> names,
                     std::span<const std::string> results,
                     std::vector<std::int32_t>* dst) const
  {
    for (std::size_t i = 0; i < results.size(); ++i) {
      const std::string name = i < names.size() ? names[i] : "tool";
      push_sp_(_start, dst);
      append_text_(_tok, "tool " + esc_header_(name), dst);
      push_sp_(_msg, dst);
      append_text_(_tok, "<tool_output name=\"" + esc_attr_(name) +
                             "\">\n" + esc_(results[i]) +
                             "\n</tool_output>", dst);
      push_sp_(_eot, dst);
    }
  }

  // <atem:function_calls> blocks: each invoke's name and parameters, a
  // value read as JSON where it parses, else as the string it is.
  static std::vector<vpipe::McpToolCall> parse_calls_(const std::string& t)
  {
    std::vector<vpipe::McpToolCall> out;
    static constexpr std::string_view kInv = "<atem:invoke name=\"";
    static constexpr std::string_view kPar = "<atem:parameter name=\"";
    static constexpr std::string_view kParEnd = "</atem:parameter>";
    std::size_t at = 0;
    while ((at = t.find(kInv, at)) != std::string::npos) {
      at += kInv.size();
      const std::size_t q = t.find('"', at);
      if (q == std::string::npos) { break; }
      vpipe::McpToolCall c;
      c.name = t.substr(at, q - at);
      std::size_t end = t.find("</atem:invoke>", q);
      if (end == std::string::npos) { end = t.size(); }
      FlexData args = FlexData::make_object();
      std::size_t p = q;
      while ((p = t.find(kPar, p)) != std::string::npos && p < end) {
        p += kPar.size();
        const std::size_t pq = t.find('"', p);
        if (pq == std::string::npos) { break; }
        const std::string key = t.substr(p, pq - p);
        const std::size_t v0 = t.find('>', pq);
        if (v0 == std::string::npos) { break; }
        std::size_t v1 = t.find(kParEnd, v0);
        if (v1 == std::string::npos || v1 > end) { v1 = end; }
        const std::string val = t.substr(v0 + 1, v1 - v0 - 1);
        FlexData v;
        try {
          v = FlexData::from_json(val);
        } catch (const std::exception&) {
          v = FlexData::make_string(val);
        }
        args.as_object().insert(key, v);
        p = v1;
      }
      c.arguments_json = args.to_json();
      out.push_back(std::move(c));
      at = end;
    }
    return out;
  }

  static std::string call_text_(const vpipe::McpToolCall& tc)
  {
    std::string s = "<atem:function_calls>\n<atem:invoke name=\"" +
                    esc_attr_(tc.name) + "\">\n";
    FlexData args;
    try {
      args = FlexData::from_json(tc.arguments_json.empty()
                                     ? std::string("{}")
                                     : tc.arguments_json);
    } catch (const std::exception&) {
      args = FlexData::make_object();
    }
    if (args.is_object()) {
      for (const auto& [k, v] : args.as_object()) {
        s += "<atem:parameter name=\"" + esc_attr_(std::string(k)) + "\">";
        if (v.is_string()) {
          s += esc_(v.as_string(""));
        } else if (v.is_object() || v.is_array()) {
          std::string j;
          hf_tojson_(v, &j);
          s += esc_(j);
        } else {
          s += v.to_json();
        }
        s += "</atem:parameter>\n";
      }
    }
    return s + "</atem:invoke>\n</atem:function_calls>";
  }

  const Tokenizer& _tok;
  std::int32_t _bos, _eos, _start, _msg, _eom, _eot, _img0, _img1, _pad;
  std::string _effort;
  int _strength = 512;
};

class Inkling2ChatTemplate final : public ChatTemplate {
public:
  Inkling2ChatTemplate(const Tokenizer& tok, std::optional<bool> thinking_off,
                       std::string_view effort)
    : _tok(tok)
    , _user(sp_(tok, "<|message_user|>"))
    , _model(sp_(tok, "<|message_model|>"))
    , _system(sp_(tok, "<|message_system|>"))
    , _tool(sp_(tok, "<|message_tool|>"))
    , _text(sp_(tok, "<|content_text|>"))
    , _image(sp_(tok, "<|content_image|>"))
    , _thinking(sp_(tok, "<|content_thinking|>"))
    , _end(sp_(tok, "<|end_message|>"))
    , _eos(sp_(tok, "<|content_model_end_sampling|>"))
    , _xml(sp_(tok, "<|content_xml|>"))
    , _call(sp_(tok, "<|content_invoke_tool_json|>"))
    , _pad(sp_(tok, "<|unused_200054|>"))
  {
    // the template's effort map; a number in [0, 0.99] as it is; thinking
    // off is the lowest ("none", 0)
    double e = 0.9;
    const std::string k(trim_sv_(effort));
    if (thinking_off.value_or(false)) {
      e = 0.0;
    } else if (k == "none") {
      e = 0.0;
    } else if (k == "minimal") {
      e = 0.1;
    } else if (k == "low") {
      e = 0.2;
    } else if (k == "medium") {
      e = 0.7;
    } else if (k == "high") {
      e = 0.9;
    } else if (k == "xhigh" || k == "max") {
      e = 0.99;
    } else if (!k.empty()) {
      char* endp = nullptr;
      const double v = std::strtod(k.c_str(), &endp);
      if (endp != k.c_str() && std::isfinite(v)) {
        e = std::clamp(v, 0.0, 0.99);
      }
    }
    _effort = inkling2_effort_text_(e);
  }

  std::string_view family_name() const override { return "inkling2"; }

  void render_user_turn(std::string_view content, bool is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;   // the effort is the reasoning turn's
    message_(_user, _text, content, dst);
  }

  std::int32_t image_pad_token_id() const noexcept override { return _pad; }

  void render_user_turn_vlm(std::string_view content,
                            std::span<const int> counts, bool is_first_turn,
                            std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    for (int n : counts) { image_(n, dst); }
    message_(_user, _text, content, dst);
  }

  bool render_user_turn_media(std::span<const MediaChunk> chunks,
                              bool is_first_turn,
                              std::vector<std::int32_t>* dst) const override
  {
    (void)is_first_turn;
    for (const MediaChunk& c : chunks) {
      if (c.kind == MediaChunk::Kind::Audio ||
          (c.kind == MediaChunk::Kind::Image &&
           (_pad < 0 || c.n_tokens <= 0))) {
        return false;
      }
    }
    for (const MediaChunk& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) { message_(_user, _text, c.text, dst); }
      } else {
        image_(c.n_tokens, dst);
      }
    }
    return true;
  }

  // visual-qa / realtime-vqa: the images once, each question after them
  bool render_vlm_prefix(std::span<const int> counts, bool is_first_turn,
                         std::vector<std::int32_t>* dst) const override
  {
    if (_pad < 0) { return false; }
    if (is_first_turn) { effort_(dst); }
    for (int n : counts) { image_(n, dst); }
    return true;
  }
  bool render_vlm_completion(std::string_view content,
                             std::vector<std::int32_t>* dst) const override
  {
    message_(_user, _text, content, dst);
    return true;
  }
  bool render_video_prefix(std::span<const float> ts,
                           std::span<const int> counts, bool is_first_turn,
                           std::vector<std::int32_t>* dst) const override
  {
    (void)ts;   // a frame is a picture of its own
    return render_vlm_prefix(counts, is_first_turn, dst);
  }

  bool render_reasoning_system_turn(
      std::vector<std::int32_t>* dst) const override
  {
    effort_(dst);
    return true;
  }
  std::string_view reasoning_effort() const noexcept override
  {
    return _effort;
  }

  bool supports_tools() const noexcept override { return _call >= 0; }

  bool render_tools_system_turn(std::string_view tools_json,
                                bool is_first_turn,
                                std::vector<std::int32_t>* dst)
      const override
  {
    if (!tools_(tools_json, dst)) { return false; }
    if (is_first_turn) { effort_(dst); }
    return true;
  }

  bool render_system_message(std::string_view text,
                             std::string_view tools_json,
                             bool is_first_turn,
                             std::vector<std::int32_t>* dst) const override
  {
    if (!tools_json.empty() && !tools_(tools_json, dst)) { return false; }
    if (!text.empty() || tools_json.empty()) {
      message_(_system, _text, text, dst);
    }
    if (is_first_turn) { effort_(dst); }
    return true;
  }

  bool render_message(std::string_view role, std::string_view content,
                      bool is_first_turn,
                      std::vector<std::int32_t>* dst) const override
  {
    if (role == "system") {
      return render_system_message(content, {}, is_first_turn, dst);
    }
    if (is_first_turn) { effort_(dst); }
    if (role == "user") {
      message_(_user, _text, content, dst);
      return true;
    }
    if (role == "tool") {
      message_(_tool, _text, content, dst);
      return true;
    }
    if (role == "assistant") {
      return render_assistant_message(content, {}, false, false, dst);
    }
    return false;
  }

  // An earlier turn as the stage decoded it -- its reasoning between the
  // thinking markers, then the answer and its calls -- re-rendered as its
  // messages.
  bool render_assistant_message(std::string_view content,
                                std::string_view tools_json,
                                bool after_last_user, bool is_first_turn,
                                std::vector<std::int32_t>* dst)
      const override
  {
    (void)tools_json;
    (void)after_last_user;
    if (is_first_turn) { effort_(dst); }
    std::string_view reasoning, answer = content;
    if (answer.starts_with(media_line::kThinkStart)) {
      answer.remove_prefix(media_line::kThinkStart.size());
    }
    const std::size_t e = answer.find(media_line::kThinkEnd);
    if (e != std::string_view::npos) {
      reasoning = answer.substr(0, e);
      answer = answer.substr(e + media_line::kThinkEnd.size());
    }
    if (!reasoning.empty()) { message_(_model, _thinking, reasoning, dst); }
    // the calls the answer carries, each a message of its own
    std::string_view text = answer, calls;
    const std::size_t c = _call >= 0 ? answer.find(kCall) : std::string::npos;
    if (c != std::string_view::npos) {
      // back to the call's name, the run the marker follows
      std::size_t b = c;
      while (b > 0 && answer[b - 1] != '\n' && answer[b - 1] != ' ') { --b; }
      text = answer.substr(0, b);
      calls = answer.substr(b);
    }
    if (!text.empty() || (reasoning.empty() && calls.empty())) {
      message_(_model, _text, text, dst);
    }
    for (const vpipe::McpToolCall& tc : parse_calls_(std::string(calls))) {
      push_sp_(_model, dst);
      append_text_(_tok, tc.name, dst);
      push_sp_(_call, dst);
      append_text_(_tok, call_json_(tc), dst);
      push_sp_(_end, dst);
    }
    push_sp_(_eos, dst);
    return true;
  }

  bool render_tool_results_turn(std::span<const std::string> names,
                                std::span<const std::string> results,
                                std::vector<std::int32_t>* dst)
      const override
  {
    if (results.empty()) { return false; }
    for (std::size_t i = 0; i < results.size(); ++i) {
      push_sp_(_tool, dst);
      if (i < names.size()) { append_text_(_tok, names[i], dst); }
      push_sp_(_text, dst);
      append_text_(_tok, results[i], dst);
      push_sp_(_end, dst);
    }
    return true;
  }
  bool render_tool_results_message(std::span<const std::string> results,
                                   std::vector<std::int32_t>* dst)
      const override
  {
    return render_tool_results_turn({}, results, dst);
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view tools_json = {}) const override
  {
    (void)tools_json;
    return parse_calls_(assistant_text);
  }
  std::string_view tool_call_open_marker() const noexcept override
  {
    return kCall;
  }
  std::string_view tool_call_close_marker() const noexcept override
  {
    // never emitted (the role and end tokens decode to nothing): a call
    // runs to the turn's end
    return "<|content_model_end_sampling|>";
  }

  bool render_generation_prompt(
      std::vector<std::int32_t>* dst) const override
  {
    (void)dst;   // the model writes its own role and content tokens
    return true;
  }

  std::int32_t assistant_close_token_id() const override { return _eos; }
  bool is_stop_token(std::int32_t id) const override { return id == _eos; }
  std::string sanitize_output(std::string text) const override
  {
    const auto p = text.find(media_line::kThinkEnd);
    if (p != std::string::npos) {
      text.erase(0, p + media_line::kThinkEnd.size());
    }
    const auto q = text.find(media_line::kThinkStart);
    if (q != std::string::npos) {
      text.erase(q, media_line::kThinkStart.size());
    }
    return text;
  }

private:
  static constexpr std::string_view kCall = "<|content_invoke_tool_json|>";

  void message_(std::int32_t role, std::int32_t kind, std::string_view text,
                std::vector<std::int32_t>* dst) const
  {
    push_sp_(role, dst);
    push_sp_(kind, dst);
    append_text_(_tok, text, dst);
    push_sp_(_end, dst);
  }
  void image_(int n, std::vector<std::int32_t>* dst) const
  {
    push_sp_(_user, dst);
    push_sp_(_image, dst);
    if (n > 0 && _pad >= 0) { dst->insert(dst->end(), (std::size_t)n, _pad); }
    push_sp_(_end, dst);
  }
  void effort_(std::vector<std::int32_t>* dst) const
  {
    message_(_system, _text, "Thinking effort level: " + _effort, dst);
  }

  // The declaration: every spec {description, name, parameters, type},
  // keys sorted, compact (tojson(sort_keys=true, separators=(",", ":"))).
  bool tools_(std::string_view tools_json,
              std::vector<std::int32_t>* dst) const
  {
    if (_xml < 0) { return false; }
    FlexData specs = FlexData::make_array();
    std::size_t pos = 0;
    while (pos < tools_json.size()) {
      const std::size_t nl = tools_json.find('\n', pos);
      const std::string_view line = tools_json.substr(
          pos, nl == std::string_view::npos ? std::string_view::npos
                                            : nl - pos);
      pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
      if (trim_sv_(line).empty()) { continue; }
      FlexData t;
      try {
        t = FlexData::from_json(line);
      } catch (const std::exception&) {
        return false;
      }
      if (!t.is_object()) { return false; }
      const std::string type =
          t.as_object().contains("type")
              ? std::string(t.as_object().at("type").as_string("function"))
              : std::string("function");
      FlexData fn = t.as_object().contains("function")
                        ? t.as_object().at("function") : t;
      if (!fn.is_object()) { return false; }
      auto fo = fn.as_object();
      FlexData spec = FlexData::make_object();
      auto so = spec.as_object();
      so.insert("description", fo.contains("description")
                                   ? fo.at("description")
                                   : FlexData::make_string(""));
      so.insert("name", fo.contains("name") ? fo.at("name")
                                            : FlexData::make_string(""));
      so.insert("parameters", fo.contains("parameters")
                                  ? fo.at("parameters")
                                  : FlexData::make_object());
      so.insert("type", FlexData::make_string(type.empty() ? "function"
                                                           : type));
      specs.as_array().push_back(std::move(spec));
    }
    std::string js;
    inkling2_json_(specs, /*sort=*/true, &js);
    push_sp_(_system, dst);
    append_text_(_tok, "tool_declare", dst);
    push_sp_(_xml, dst);
    append_text_(_tok, js, dst);
    push_sp_(_end, dst);
    return true;
  }

  // {"name":<name>,"args":{<k>:<v>,...}}, keys sorted
  static std::string call_json_(const vpipe::McpToolCall& tc)
  {
    std::string s = "{\"name\":";
    inkling2_json_(FlexData::make_string(tc.name), true, &s);
    s += ",\"args\":";
    FlexData args;
    try {
      args = FlexData::from_json(tc.arguments_json.empty()
                                     ? std::string("{}")
                                     : tc.arguments_json);
    } catch (const std::exception&) {
      args = FlexData::make_object();
    }
    if (!args.is_object()) { args = FlexData::make_object(); }
    std::vector<std::string> keys;
    for (const auto& [k, v] : args.as_object()) {
      (void)v;
      keys.emplace_back(k);
    }
    std::sort(keys.begin(), keys.end());
    s.push_back('{');
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (i > 0) { s.push_back(','); }
      inkling2_json_(FlexData::make_string(keys[i]), false, &s);
      s.push_back(':');
      inkling2_json_(args.as_object().at(keys[i]), false, &s);
    }
    s += "}}";
    return s;
  }

  // Each `<|content_invoke_tool_json|>{...}` of the text: its object's
  // name and args (brace-matched; a call cut short is skipped).
  static std::vector<vpipe::McpToolCall> parse_calls_(const std::string& t)
  {
    std::vector<vpipe::McpToolCall> calls;
    std::size_t pos = 0;
    while (true) {
      const std::size_t m = t.find(kCall, pos);
      if (m == std::string::npos) { break; }
      std::size_t b = t.find('{', m + kCall.size());
      if (b == std::string::npos) { break; }
      int depth = 0;
      bool str = false, esc = false;
      std::size_t e = b;
      for (; e < t.size(); ++e) {
        const char ch = t[e];
        if (str) {
          if (esc) { esc = false; } else if (ch == '\\') { esc = true; }
          else if (ch == '"') { str = false; }
          continue;
        }
        if (ch == '"') { str = true; }
        else if (ch == '{') { ++depth; }
        else if (ch == '}' && --depth == 0) { break; }
      }
      pos = e < t.size() ? e + 1 : t.size();
      if (e >= t.size()) { break; }
      try {
        const FlexData o = FlexData::from_json(t.substr(b, e - b + 1));
        if (!o.is_object() || !o.as_object().contains("name")) { continue; }
        vpipe::McpToolCall call;
        call.name = std::string(o.as_object().at("name").as_string(""));
        call.arguments_json =
            o.as_object().contains("args")
                ? o.as_object().at("args").to_json(false)
                : std::string("{}");
        if (!call.name.empty()) { calls.push_back(std::move(call)); }
      } catch (const std::exception&) {
      }
    }
    return calls;
  }

  const Tokenizer& _tok;
  const std::int32_t _user, _model, _system, _tool, _text, _image,
      _thinking, _end, _eos, _xml, _call, _pad;
  std::string _effort;
};

// ---------------------------------------------------------------------
// Gemma-4 chat template.
//
//   <bos>
//   <start_of_turn>user\n{content}<end_of_turn>\n
//   <start_of_turn>model\n
//
// The role strings ("user" / "model") and the newlines are plain text;
// the turn markers + BOS are special tokens. For the gemma-4 tokenizer
// they decode as <bos>(2), <|turn>(105 == start_of_turn), <turn|>(106
// == end_of_turn). Stop tokens (config eos_token_id): <eos>(1),
// <turn|>(106), <|tool_response>(50).
// ---------------------------------------------------------------------
class GemmaChatTemplate final : public ChatTemplate {
public:
  // `thinking_variant` is used for the gemma4_unified family (12B), whose
  // reasoning is steered at render time: `thinking_on` selects between
  // emitting a leading `<|think|>` system turn (reasoning ON) and pre-filling
  // an empty `<|channel>thought\n<channel|>` on every model turn (reasoning
  // OFF -- meant to make the model skip its own thought block).
  // NOTE: e4b ALSO carries a reasoning channel, but it is constructed plain
  // (thinking_variant=false): the empty-thought prefill makes e4b answer in
  // open meta-reasoning rather than skip it, so consumers that want a clean
  // answer strip the channel post-hoc via sanitize_output() instead.
  explicit GemmaChatTemplate(const Tokenizer& tok,
                             bool             thinking_variant = false,
                             bool             thinking_on      = false)
    : _tok(tok)
    , _bos      (sp_(tok, "<bos>"))
    , _sot      (sp_(tok, "<|turn>"))
    , _eot      (sp_(tok, "<turn|>"))
    , _eos      (sp_(tok, "<eos>"))
    , _tool_open (sp_(tok, "<|tool>"))          // begin tool decl   (46)
    , _tool_close(sp_(tok, "<tool|>"))          // end tool decl     (47)
    , _tool_resp(sp_(tok, "<|tool_response>"))  // tool-result open  (50)
    , _tool_resp_close(sp_(tok, "<tool_response|>"))  // ...close     (51)
    , _quote    (sp_(tok, "<|\"|>"))            // string-quote tok  (52)
    , _boi      (sp_(tok, "<|image>"))    // begin-of-image  (255999)
    , _img_pad  (sp_(tok, "<|image|>"))   // image soft tok  (258880)
    , _eoi      (sp_(tok, "<image|>"))    // end-of-image    (258882)
    , _boa      (sp_(tok, "<|audio>"))    // begin-of-audio  (256000)
    , _aud_pad  (sp_(tok, "<|audio|>"))   // audio soft tok  (258881)
    , _eoa      (sp_(tok, "<audio|>"))    // end-of-audio    (258883)
    , _vid_pad  (sp_(tok, "<|video|>"))   // video soft tok  (258884)
    , _think       (sp_(tok, "<|think|>"))    // enable-reasoning marker (98)
    , _channel_open(sp_(tok, "<|channel>"))   // thought channel open   (100)
    , _channel_close(sp_(tok, "<channel|>"))  // thought channel close  (101)
    , _thinking_variant(thinking_variant)
    , _thinking_on(thinking_on)
  {}

  // Turn opener: <bos> on the first turn, plus -- for the thinking variant
  // with reasoning ON -- a leading `<|turn>system\n<|think|>\n<turn|>\n`
  // block that arms the model's reasoning. Replaces the bare bos push so
  // every render path picks the behaviour up.
  void emit_turn_open_(bool is_first_turn,
                       std::vector<std::int32_t>* dst) const
  {
    if (!is_first_turn) {
      return;
    }
    (void)push_sp_(_bos, dst);
    if (_thinking_variant && _thinking_on && _think >= 0) {
      (void)push_sp_(_sot, dst);
      append_text_(_tok, "system\n", dst);
      (void)push_sp_(_think, dst);
      append_text_(_tok, "\n", dst);
      (void)push_sp_(_eot, dst);
      append_text_(_tok, "\n", dst);
    }
  }

  // Model-turn opener: `<|turn>model\n`, plus -- for the thinking variant
  // with reasoning OFF -- an empty `<|channel>thought\n<channel|>` so the
  // model emits its answer immediately instead of an own reasoning block.
  void emit_model_open_(std::vector<std::int32_t>* dst) const
  {
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "model\n", dst);
    if (_thinking_variant && !_thinking_on
        && _channel_open >= 0 && _channel_close >= 0) {
      (void)push_sp_(_channel_open, dst);
      append_text_(_tok, "thought\n", dst);
      (void)push_sp_(_channel_close, dst);
    }
  }

  void render_user_turn(std::string_view              content,
                        bool                          is_first_turn,
                        std::vector<std::int32_t>*    dst) const override
  {
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    append_text_(_tok, content, dst);
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    emit_model_open_(dst);
  }

  // ---- A conversation, message by message --------------------------
  // The turns render_user_turn writes, one at a time: a system turn
  // (`<|turn>system\n` [<|think|>\n] text, tool declarations
  // `<turn|>\n`), a user turn (`<|turn>user\n` text `<turn|>\n`), a model
  // turn as the stage leaves one in the context it decoded (the model
  // open, its text, `<turn|>\n`), and the generation prompt (the model
  // open). A tool round stays inside its model turn in this family (the
  // model stops on `<|tool_response>` and resumes), so there is no
  // separate tool-results message.
  bool
  render_system_message(std::string_view           text,
                        std::string_view           tools_json,
                        bool                       is_first_turn,
                        std::vector<std::int32_t>* dst) const override
  {
    if (_sot < 0 || _eot < 0) { return false; }
    if (!tools_json.empty() && !supports_tools()) { return false; }
    if (is_first_turn) { (void)push_sp_(_bos, dst); }
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "system\n", dst);
    if (_thinking_variant && _thinking_on && _think >= 0) {
      (void)push_sp_(_think, dst);
      append_text_(_tok, "\n", dst);
    }
    if (!text.empty()) { append_text_(_tok, text, dst); }
    if (!tools_json.empty()) {
      GemmaEmit e{_tok, dst, {}};
      std::size_t pos = 0;
      while (pos < tools_json.size()) {
        const std::size_t nl = tools_json.find('\n', pos);
        const std::string_view line = tools_json.substr(
            pos, nl == std::string_view::npos ? std::string_view::npos
                                              : nl - pos);
        pos = (nl == std::string_view::npos) ? tools_json.size() : nl + 1;
        if (trim_sv_(line).empty()) { continue; }
        FlexData tool;
        try {
          tool = FlexData::from_json(line);
        } catch (const std::exception&) {
          continue;
        }
        gemma_render_declaration_(e, _quote, _tool_open, _tool_close,
                                  tool);
      }
      e.flush();
    }
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    return true;
  }

  bool
  render_message(std::string_view           role,
                 std::string_view           content,
                 bool                       is_first_turn,
                 std::vector<std::int32_t>* dst) const override
  {
    if (_sot < 0 || _eot < 0) { return false; }
    if (role == "system") {
      return render_system_message(content, {}, is_first_turn, dst);
    }
    if (role != "user" && role != "assistant") { return false; }
    emit_turn_open_(is_first_turn, dst);
    if (role == "user") {
      (void)push_sp_(_sot, dst);
      append_text_(_tok, "user\n", dst);
    } else {
      emit_model_open_(dst);
    }
    append_text_(_tok, content, dst);
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    return true;
  }

  bool
  render_generation_prompt(std::vector<std::int32_t>* dst) const override
  {
    if (_sot < 0) { return false; }
    emit_model_open_(dst);
    return true;
  }

  void
  render_turn_separator(std::vector<std::int32_t>* dst) const override
  {
    append_text_(_tok, "\n", dst);
  }

  // ---- VLM surface (image soft tokens) ----------------------------
  std::int32_t image_pad_token_id() const noexcept override
  { return _img_pad; }

  std::int32_t audio_pad_token_id() const noexcept override
  { return _aud_pad; }

  // Gemma-4 video uses a DISTINCT soft token (`<|video|>`, 258884), not
  // the image placeholder (258880). Stages splice frame embeddings at
  // these positions.
  std::int32_t video_pad_token_id() const noexcept override
  { return _vid_pad; }

  // Audio user turn: <bos>(first)<|turn>user\n <|audio>{pad x N}<audio|>
  // {content} <turn|>\n<|turn>model\n.
  void
  render_user_turn_audio(std::string_view              content,
                         int                           n_audio_tokens,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    if (n_audio_tokens > 0) {
      (void)push_sp_(_boa, dst);
      if (_aud_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n_audio_tokens),
                    _aud_pad);
      }
      (void)push_sp_(_eoa, dst);
    }
    append_text_(_tok, content, dst);
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    emit_model_open_(dst);
  }

  void
  render_user_turn_vlm(std::string_view              content,
                       std::span<const int>          image_token_counts,
                       bool                          is_first_turn,
                       std::vector<std::int32_t>*    dst) const override
  {
    (void)render_vlm_prefix(image_token_counts, is_first_turn, dst);
    (void)render_vlm_completion(content, dst);
  }

  // Mixed in-line turn: text runs, image blocks (boi + pad×n + eoi)
  // and audio blocks (boa + pad×n + eoa) in caller order -- Gemma-4
  // is the tree's only image+audio chat family, so both modalities
  // can share one turn. Rejects (nothing appended) when a requested
  // modality's soft tokens are missing from the tokenizer.
  bool
  render_user_turn_media(std::span<const MediaChunk>   chunks,
                         bool                          is_first_turn,
                         std::vector<std::int32_t>*    dst) const override
  {
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Image && _img_pad < 0) {
        return false;
      }
      if (c.kind == MediaChunk::Kind::Audio
          && (_aud_pad < 0 || _boa < 0 || _eoa < 0)) {
        return false;
      }
    }
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    for (const auto& c : chunks) {
      if (c.kind == MediaChunk::Kind::Text) {
        if (!c.text.empty()) {
          append_text_(_tok, c.text, dst);
        }
      } else if (c.n_tokens > 0) {
        const bool img = c.kind == MediaChunk::Kind::Image;
        (void)push_sp_(img ? _boi : _boa, dst);
        dst->insert(dst->end(), static_cast<std::size_t>(c.n_tokens),
                    img ? _img_pad : _aud_pad);
        (void)push_sp_(img ? _eoi : _eoa, dst);
      }
    }
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    emit_model_open_(dst);
    return true;
  }

  // Shared image-block prefix: <bos>(first)<|turn>user\n then one
  // <|image> {pad x n} <image|> block per image. Pairs with
  // render_vlm_completion. The pad placeholders are overlaid with
  // vision embeddings by prefill_multimodal at those positions.
  bool
  render_vlm_prefix(std::span<const int>          image_token_counts,
                    bool                          is_first_turn,
                    std::vector<std::int32_t>*    dst) const override
  {
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    for (int n : image_token_counts) {
      if (n <= 0) {
        continue;
      }
      (void)push_sp_(_boi, dst);
      if (_img_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n), _img_pad);
      }
      (void)push_sp_(_eoi, dst);
    }
    return true;
  }

  bool
  render_vlm_completion(std::string_view              content,
                        std::vector<std::int32_t>*    dst) const override
  {
    append_text_(_tok, content, dst);
    (void)push_sp_(_eot, dst);
    append_text_(_tok, "\n", dst);
    emit_model_open_(dst);
    return true;
  }

  bool
  render_vlm_prefix_ex(
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::string_view              pre_image_prompt,
      std::string_view              post_image_prompt,
      bool                          close_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(_tok, pre_image_prompt, dst);
    }
    for (int n : image_token_counts) {
      if (n <= 0) {
        continue;
      }
      (void)push_sp_(_boi, dst);
      if (_img_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n), _img_pad);
      }
      (void)push_sp_(_eoi, dst);
    }
    if (!post_image_prompt.empty()) {
      append_text_(_tok, post_image_prompt, dst);
    }
    if (close_turn) {
      (void)push_sp_(_eot, dst);
      append_text_(_tok, "\n", dst);
      emit_model_open_(dst);
    }
    return true;
  }

  // ---- VLM video surface ------------------------------------------
  // Mirrors the token-exact image render (render_vlm_prefix) but emits
  // the Gemma video block: one `MM:SS ` text marker + `<|image>`(boi)
  // {video_pad x n} `<image|>`(eoi) per frame, frames separated by a
  // single space ( the HF processor's `" ".join(...)` over per-frame
  // `f"{mm:02d}:{ss:02d} {boi}{video_token*n}{eoi}"` ). Pairs with
  // render_vlm_completion for the question + assistant open.
  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    render_user_turn_video(content, frame_timestamps_seconds,
                           image_token_counts, is_first_turn,
                           std::string_view{}, dst);
  }

  void
  render_user_turn_video(
      std::string_view              content,
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (!render_video_prefix(frame_timestamps_seconds,
                             image_token_counts, is_first_turn,
                             pre_image_prompt, dst)) {
      render_user_turn_vlm(content, image_token_counts,
                           is_first_turn, dst);
      return;
    }
    (void)render_vlm_completion(content, dst);
  }

  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::vector<std::int32_t>*    dst) const override
  {
    return render_video_prefix(frame_timestamps_seconds,
                               image_token_counts, is_first_turn,
                               std::string_view{}, dst);
  }

  bool
  render_video_prefix(
      std::span<const float>        frame_timestamps_seconds,
      std::span<const int>          image_token_counts,
      bool                          is_first_turn,
      std::string_view              pre_image_prompt,
      std::vector<std::int32_t>*    dst) const override
  {
    if (frame_timestamps_seconds.size() != image_token_counts.size()) {
      return false;
    }
    emit_turn_open_(is_first_turn, dst);
    (void)push_sp_(_sot, dst);
    append_text_(_tok, "user\n", dst);
    if (!pre_image_prompt.empty()) {
      append_text_(_tok, pre_image_prompt, dst);
    }
    bool first_frame = true;
    for (std::size_t i = 0; i < image_token_counts.size(); ++i) {
      const int n = image_token_counts[i];
      if (n <= 0) {
        continue;
      }
      // " ".join: a single space precedes every frame block but the
      // first. Each block opens with "MM:SS " (trailing space before
      // boi). int(secs/60):int(secs%60) matches the HF reference's
      // int(secs//60):int(secs%60) for secs >= 0.
      const int isec = static_cast<int>(frame_timestamps_seconds[i]);
      char buf[40];
      std::snprintf(buf, sizeof buf, "%s%02d:%02d ",
                    first_frame ? "" : " ", isec / 60, isec % 60);
      append_text_(_tok, buf, dst);
      first_frame = false;
      (void)push_sp_(_boi, dst);
      if (_vid_pad >= 0) {
        dst->insert(dst->end(), static_cast<std::size_t>(n), _vid_pad);
      }
      (void)push_sp_(_eoi, dst);
    }
    return true;
  }

  // Inline audio block (mixes with the video frames in one user turn): an
  // optional caption + <audio_start> {audio_pad x N} <audio_end>.
  bool
  render_audio_block(std::string_view              caption,
                     int                           n_audio_tokens,
                     std::vector<std::int32_t>*    dst) const override
  {
    if (n_audio_tokens <= 0 || _aud_pad < 0 || _boa < 0 || _eoa < 0) {
      return false;
    }
    if (!caption.empty()) {
      append_text_(_tok, caption, dst);
    }
    (void)push_sp_(_boa, dst);
    dst->insert(dst->end(), static_cast<std::size_t>(n_audio_tokens),
                _aud_pad);
    (void)push_sp_(_eoa, dst);
    return true;
  }

  std::int32_t assistant_close_token_id() const override
  {
    // <end_of_turn> closes the assistant turn (the model normally emits
    // it as its own stop token).
    return _eot;
  }

  bool is_stop_token(std::int32_t id) const override
  {
    if (id < 0) {
      return false;
    }
    return id == _eos || id == _eot || id == _tool_resp;
  }

  // ---- Tool / function calling (Gemma-4 DSL) -----------------------
  // Gemma-4 renders tools in its own `<|tool>declaration:...<tool|>` /
  // `<|tool_call>call:NAME{...}<tool_call|>` /
  // `<|tool_response>response:NAME{...}<tool_response|>` DSL (see the
  // checkpoint's chat_template.jinja), gated on the DSL tokens being in
  // the vocab.
  bool supports_tools() const noexcept override
  {
    return _tool_open >= 0 && _tool_close >= 0 && _tool_resp >= 0
        && _tool_resp_close >= 0 && _quote >= 0;
  }

  std::string_view tool_call_open_marker() const noexcept override
  {
    return "<|tool_call>";
  }

  std::string_view tool_call_close_marker() const noexcept override
  {
    return "<tool_call|>";
  }

  // The model requests a tool result by emitting `<|tool_response>`
  // (id 50, a stop token) right after its tool call; the turn is NOT
  // closed -- it resumes in place once the caller injects the results.
  bool stop_token_continues_turn(std::int32_t id) const noexcept override
  {
    return id >= 0 && id == _tool_resp;
  }

  std::vector<vpipe::McpToolCall>
  parse_tool_calls(const std::string& assistant_text,
                   std::string_view   tools_json = {}) const override
  {
    (void)tools_json;
    return parse_gemma_tool_calls_(assistant_text);
  }

  // Leading system turn advertising the callable tools:
  //   <bos>(first)<|turn>system\n [<|think|>\n if reasoning-on]
  //     <|tool>declaration:...<tool|> (one per tool)
  //   <turn|>\n
  // The tools_json is one Hermes function-spec object per line
  // (McpToolRegistry::tools_json()); each is re-rendered into Gemma's
  // declaration DSL. When reasoning is ON we arm the thought channel in
  // the SAME system turn as the tools (mirroring the Jinja, which merges
  // the two); when OFF the model-open still prefills the empty thought.
  bool
  render_tools_system_turn(std::string_view              tools_json,
                           bool                          is_first_turn,
                           std::vector<std::int32_t>*    dst) const override
  {
    if (!supports_tools() || _sot < 0 || _eot < 0) {
      return false;
    }
    GemmaEmit e{_tok, dst, {}};
    if (is_first_turn) {
      e.sp(_bos);
    }
    e.sp(_sot);
    e.text("system\n");
    if (_thinking_variant && _thinking_on && _think >= 0) {
      e.sp(_think);
      e.text("\n");
    }
    std::size_t pos = 0;
    while (pos < tools_json.size()) {
      const std::size_t nl = tools_json.find('\n', pos);
      const std::string_view line = tools_json.substr(
          pos, nl == std::string_view::npos ? std::string_view::npos
                                            : nl - pos);
      pos = (nl == std::string_view::npos) ? tools_json.size() : nl + 1;
      if (trim_sv_(line).empty()) {
        continue;
      }
      FlexData tool;
      try {
        tool = FlexData::from_json(line);
      } catch (const std::exception&) {
        continue;
      }
      gemma_render_declaration_(e, _quote, _tool_open, _tool_close, tool);
    }
    e.sp(_eot);
    e.text("\n");
    e.flush();
    return true;
  }

  // Tool-results turn. Gemma keeps the whole call/result/answer exchange
  // in ONE model turn: the model stopped on `<|tool_response>` (which is
  // NOT committed to the K/V cache), so we re-emit that opener and append
  // one `response:NAME{...}<tool_response|>` block per result, then let
  // decoding continue in place (NO new `<|turn>model`). A result that is
  // a JSON object renders as a native `{key:value,...}` mapping; anything
  // else falls back to `{value:<|"|>...<|"|>}`.
  bool
  render_tool_results_turn(std::span<const std::string>  tool_names,
                           std::span<const std::string>  results,
                           std::vector<std::int32_t>*    dst) const override
  {
    if (results.empty() || !supports_tools()) {
      return false;
    }
    GemmaEmit e{_tok, dst, {}};
    for (std::size_t i = 0; i < results.size(); ++i) {
      const std::string_view name =
          i < tool_names.size() ? std::string_view(tool_names[i])
                                : std::string_view();
      e.sp(_tool_resp);
      e.text("response:");
      e.text(name);
      e.text("{");
      FlexData parsed;
      bool is_obj = false;
      try {
        parsed = FlexData::from_json(results[i]);
        is_obj = parsed.is_object();
      } catch (const std::exception&) {
      }
      if (is_obj) {
        const std::vector<std::string> keys = sorted_keys_(parsed);
        auto o = parsed.as_object();
        bool first = true;
        for (const auto& k : keys) {
          if (!first) { e.text(","); }
          first = false;
          e.text(k);
          e.text(":");
          gemma_format_argument_(e, _quote, o.at(k),
                                 /*escape_keys=*/false);
        }
      } else {
        e.text("value:");
        FlexData sv = FlexData::make_string(results[i]);
        gemma_format_argument_(e, _quote, sv, /*escape_keys=*/false);
      }
      e.text("}");
      e.sp(_tool_resp_close);
    }
    e.flush();
    return true;
  }

  // Strip the reasoning channel from a decoded turn, mirroring the
  // checkpoint's own `strip_thinking` jinja macro: split on the
  // channel-close marker; for each segment drop everything from a
  // channel-open marker onward, keep the rest; trim. This removes both
  // the `<|channel>`/`<channel|>` markers AND the thought text between
  // them (and a trailing thought left unclosed by a truncated decode),
  // leaving only the user-facing answer.
  std::string sanitize_output(std::string text) const override
  {
    // The stream detokenizer rewrites the channel tokens to the
    // unified vpipe thinking markers, so streamed text carries the
    // marker form; bulk-decoded or externally-sourced text may still
    // carry the raw channel form. Strip both.
    auto strip_blocks = [](std::string in, std::string_view open,
                           std::string_view close) -> std::string {
      if (in.find(open) == std::string::npos) {
        return in;   // common case: nothing to strip
      }
      std::string out;
      out.reserve(in.size());
      const std::string_view tv(in);
      std::size_t start = 0;
      while (true) {
        const std::size_t c = tv.find(close, start);
        const std::string_view seg = (c == std::string_view::npos)
            ? tv.substr(start)
            : tv.substr(start, c - start);
        const std::size_t o = seg.find(open);
        out.append(o == std::string_view::npos ? seg
                                               : seg.substr(0, o));
        if (c == std::string_view::npos) {
          break;
        }
        start = c + close.size();
      }
      return out;
    };
    std::string out = strip_blocks(std::move(text),
                                   "<|channel>", "<channel|>");
    out = strip_blocks(std::move(out), vpipe::media_line::kThinkStart,
                       vpipe::media_line::kThinkEnd);
    const std::size_t b = out.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
      return {};
    }
    const std::size_t e = out.find_last_not_of(" \t\r\n");
    return out.substr(b, e - b + 1);
  }

  std::string_view family_name() const override { return "gemma"; }

private:
  const Tokenizer&   _tok;
  const std::int32_t _bos;
  const std::int32_t _sot;
  const std::int32_t _eot;
  const std::int32_t _eos;
  const std::int32_t _tool_open;       // <|tool> (46)
  const std::int32_t _tool_close;      // <tool|> (47)
  const std::int32_t _tool_resp;       // <|tool_response> (50)
  const std::int32_t _tool_resp_close; // <tool_response|> (51)
  const std::int32_t _quote;           // <|"|> (52)
  const std::int32_t _boi;
  const std::int32_t _img_pad;
  const std::int32_t _eoi;
  const std::int32_t _boa;
  const std::int32_t _aud_pad;
  const std::int32_t _eoa;
  const std::int32_t _vid_pad;
  const std::int32_t _think;          // <|think|> (98); -1 if absent
  const std::int32_t _channel_open;   // <|channel> (100)
  const std::int32_t _channel_close;  // <channel|> (101)
  const bool         _thinking_variant;
  const bool         _thinking_on;
};

}

std::string
qwen3_5_tools_system_text(std::string_view reasoning,
                          std::string_view tools_json,
                          std::string_view system_text)
{
  std::string s;
  if (!reasoning.empty()) {
    s.append(reasoning);
    s.append("\n\n");
  }
  s.append("# Tools\n\nYou have access to the following functions:\n\n"
           "<tools>");
  // A tool a line, each as the template's `tojson` writes it.
  std::size_t pos = 0;
  while (pos < tools_json.size()) {
    const std::size_t nl = tools_json.find('\n', pos);
    const std::string_view line = tools_json.substr(
        pos, nl == std::string_view::npos ? std::string_view::npos
                                          : nl - pos);
    pos = nl == std::string_view::npos ? tools_json.size() : nl + 1;
    if (trim_sv_(line).empty()) { continue; }
    s.push_back('\n');
    try {
      hf_tojson_(FlexData::from_json(line), &s);
    } catch (const std::exception&) {
      s.append(line);   // not JSON: as the host wrote it
    }
  }
  s.append("\n</tools>");
  s.append(kQwen35ToolFormat);
  const std::string_view t = trim_sv_(system_text);
  if (!t.empty()) {
    s.append("\n\n");
    s.append(t);
  }
  return s;
}

std::unique_ptr<ChatTemplate>
make_chat_template(const std::string&    architecture,
                   const Tokenizer&      tokenizer,
                   std::optional<bool>   disable_thinking,
                   std::string_view      reasoning_effort,
                   std::optional<bool>   effort_control)
{
  // Only the Qwen3 family carries a reasoning-effort control; every
  // other branch below ignores it, and the stage warns when it was set
  // on a family that cannot use it rather than dropping it silently.
  // Llama family (and ALSO Qwen2 dense / Mistral 7B variants, which
  // all use the Llama-3 header tokens because their tokenizers extend
  // the Llama vocab). Mirror the dispatch table used by
  // make_model_exec_ in loaded-language-model.cc so the chat template
  // tracks the exec class.
  if (architecture == "LlamaForCausalLM"
      || architecture == "MistralForCausalLM") {
    // Llama-3 has no thinking concept; ignore the flag.
    return std::make_unique<Llama3ChatTemplate>(tokenizer);
  }
  // Qwen2 dense uses vanilla ChatML; Qwen3.5 layers the
  // thinking flag on top.
  if (architecture == "Qwen2ForCausalLM") {
    return std::make_unique<ChatMLChatTemplate>(tokenizer);
  }
  if (architecture == "Mistral3ForConditionalGeneration") {
    // No system message from the architecture alone; the ModelConfig
    // overload brings the checkpoint's default.
    return std::make_unique<MistralChatTemplate>(tokenizer, std::string());
  }
  if (architecture == "Lfm3VlForConditionalGeneration"
      || architecture == "Lfm3ForCausalLM") {
    // Thinking on by default, as the checkpoint's template renders it.
    return std::make_unique<Lfm3ChatTemplate>(
        tokenizer, disable_thinking.value_or(false));
  }
  if (architecture == "MuseGlimmerForConditionalGeneration") {
    // "xhigh" (its template's default) unless asked.
    return std::make_unique<MuseGlimmerChatTemplate>(
        tokenizer, disable_thinking, reasoning_effort);
  }
  if (architecture == "Inkling2LoopForConditionalGeneration") {
    // The effort the template defaults to (0.9) unless asked.
    return std::make_unique<Inkling2ChatTemplate>(
        tokenizer, disable_thinking, reasoning_effort);
  }
  if (architecture == "DeepseekV41ForCausalLM") {
    // Chat mode by default, as the release's generate.py runs it.
    return std::make_unique<DeepseekV41ChatTemplate>(
        tokenizer, !disable_thinking.value_or(true), reasoning_effort);
  }
  if (architecture == "Qwen3ASRForConditionalGeneration") {
    // ASR is single-pass transcription -- no thinking flag.
    (void)disable_thinking;
    return std::make_unique<Qwen3AsrChatTemplate>(tokenizer);
  }
  if (architecture == "Gemma4ForConditionalGeneration") {
    // e4b IS a reasoning checkpoint (its tokenizer carries
    // <|think|>/<|channel>/<channel|> and it intermittently emits a
    // `<|channel>thought ...<channel|>` block, e.g. on multi-part prompts).
    // We deliberately do NOT prefill an empty thought channel to "disable"
    // it: empirically that makes e4b answer in open meta-reasoning ("The
    // user wants me to ...") instead of the actual content. Instead we keep
    // the plain template and strip any thought channel from the decoded
    // output (sanitize_output, matching the checkpoint's own strip_thinking
    // macro). So the thinking flag does not apply at render time here.
    (void)disable_thinking;
    return std::make_unique<GemmaChatTemplate>(tokenizer);
  }
  if (architecture == "Gemma4UnifiedForConditionalGeneration") {
    // 12B gemma4_unified is a reasoning model. Reasoning is ON only when the
    // caller explicitly clears disable_thinking; the checkpoint's canonical
    // default (and an explicit disable) prefills an empty thought channel so
    // the model skips reasoning. Same `<|turn>` format as e4b otherwise.
    const bool thinking_on =
        disable_thinking.has_value() && !disable_thinking.value();
    return std::make_unique<GemmaChatTemplate>(
        tokenizer, /*thinking_variant=*/true, thinking_on);
  }
  // Qwen4 (model_type qwen4_moe): its own protocol (Qwen4ChatTemplate).
  if (architecture == "Qwen4MoeForConditionalGeneration") {
    return std::make_unique<Qwen4ChatTemplate>(tokenizer, disable_thinking,
                                               reasoning_effort);
  }
  if (architecture == "Qwen3_5ForConditionalGeneration"
      || architecture == "Qwen3_5MoeForConditionalGeneration"
      // Qwen3.8-Flash-Next: the same chat format as Qwen3.8.
      || architecture == "Qwen4ExpForConditionalGeneration") {
    // VLM-capable when the tokenizer ships vision sentinel tokens.
    // Text-only Qwen3 checkpoints don't have <|vision_start|> in
    // their vocab; we fall back to plain Qwen3ChatTemplate so the
    // text-only flow continues to work.
    const bool is_vlm =
        tokenizer.special_token_id("<|vision_start|>") >= 0
        && tokenizer.special_token_id("<|vision_end|>")   >= 0
        && tokenizer.special_token_id("<|image_pad|>")    >= 0;
    if (is_vlm) {
      // Qwen3-VL family default: thinking-ON.
      return std::make_unique<Qwen3VLChatTemplate>(
          tokenizer, disable_thinking.value_or(false), reasoning_effort,
          effort_control);
    }
    // Qwen3 text-only family default: thinking-OFF.
    return std::make_unique<Qwen3ChatTemplate>(
        tokenizer, disable_thinking.value_or(true), reasoning_effort,
        effort_control);
  }
  return nullptr;
}

std::unique_ptr<ChatTemplate>
make_chat_template(const ModelConfig&    config,
                   const Tokenizer&      tokenizer,
                   std::optional<bool>   disable_thinking,
                   std::string_view      reasoning_effort)
{
  if (config.architecture == "Mistral3ForConditionalGeneration") {
    return std::make_unique<MistralChatTemplate>(
        tokenizer,
        bag::text(config.extra, model_config::kDefaultSystemPrompt));
  }
  // Whether the checkpoint's own template takes a reasoning effort, when
  // the loader read one.
  std::optional<bool> effort_control;
  if (bag::has(config.extra, model_config::kReasoningEffortControl)) {
    effort_control =
        bag::flag(config.extra, model_config::kReasoningEffortControl);
  }
  return make_chat_template(config.architecture, tokenizer,
                            disable_thinking, reasoning_effort,
                            effort_control);
}

}
