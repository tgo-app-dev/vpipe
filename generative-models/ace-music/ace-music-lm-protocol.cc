#include "generative-models/ace-music/ace-music-lm-protocol.h"

#include "common/flex-data.h"
#include "common/media-line.h"
#include "generative-models/shared/yaml-subset.h"
#include "generative-models/tokenizer.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>

namespace vpipe::genai::ace_music {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = "[ace-music lm] " + std::move(m); }
  return false;
}

// ---- UTF-8 as Python's str sees it ----

// The code point at `i` and its length; a bad byte reads as itself.
std::uint32_t
cp_at_(const std::string& s, std::size_t i, int* len)
{
  const auto c = (unsigned char)s[i];
  int n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3
                                       : (c >> 3) == 30 ? 4 : 1;
  if (i + (std::size_t)n > s.size()) { n = 1; }
  std::uint32_t v = n == 1 ? c : c & (0xff >> (n + 1));
  for (int k = 1; k < n; ++k) {
    v = (v << 6) | ((unsigned char)s[i + k] & 0x3f);
  }
  *len = n;
  return v;
}

// str.isspace: bidirectional types WS / B / S and category Zs.
bool
py_space_(std::uint32_t c)
{
  return (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x20) ||
         c == 0x85 || c == 0xa0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 ||
         c == 0x202f || c == 0x205f || c == 0x3000;
}

// str.splitlines' boundaries (besides "\r\n", one boundary).
bool
py_linebreak_(std::uint32_t c)
{
  return c == '\n' || c == '\r' || c == 0x0b || c == 0x0c ||
         (c >= 0x1c && c <= 0x1e) || c == 0x85 || c == 0x2028 ||
         c == 0x2029;
}

template <class Pred>
std::string
strip_if_(const std::string& s, Pred p, bool left = true, bool right = true)
{
  std::size_t a = 0, b = s.size();
  if (left) {
    while (a < b) {
      int n;
      const auto c = cp_at_(s, a, &n);
      if (!p(c)) { break; }
      a += (std::size_t)n;
    }
  }
  if (right) {
    while (b > a) {
      std::size_t j = b - 1;
      while (j > a && ((unsigned char)s[j] & 0xc0) == 0x80) { --j; }
      int n;
      const auto c = cp_at_(s, j, &n);
      if (j + (std::size_t)n != b || !p(c)) { break; }
      b = j;
    }
  }
  return s.substr(a, b - a);
}

std::string
py_strip_(const std::string& s)
{
  return strip_if_(s, py_space_);
}

std::vector<std::string>
py_splitlines_(const std::string& s)
{
  std::vector<std::string> out;
  std::size_t start = 0, i = 0;
  while (i < s.size()) {
    int n;
    const auto c = cp_at_(s, i, &n);
    if (py_linebreak_(c)) {
      out.push_back(s.substr(start, i - start));
      i += (std::size_t)n;
      if (c == '\r' && i < s.size() && s[i] == '\n') { ++i; }
      start = i;
    } else {
      i += (std::size_t)n;
    }
  }
  if (start < s.size()) { out.push_back(s.substr(start)); }
  return out;
}

std::size_t
py_len_(const std::string& s)
{
  std::size_t n = 0;
  for (std::size_t i = 0; i < s.size();) {
    int k;
    cp_at_(s, i, &k);
    i += (std::size_t)k;
    ++n;
  }
  return n;
}

std::string
py_prefix_(const std::string& s, std::size_t chars)
{
  std::size_t i = 0, n = 0;
  while (i < s.size() && n < chars) {
    int k;
    cp_at_(s, i, &k);
    i += (std::size_t)k;
    ++n;
  }
  return s.substr(0, i);
}

std::string
lstrip_bom_(std::string s)
{
  while (s.compare(0, 3, "\xef\xbb\xbf") == 0) { s.erase(0, 3); }
  return s;
}

std::string
replace_all_(std::string s, const std::string& a, const std::string& b)
{
  std::size_t i = 0;
  while ((i = s.find(a, i)) != std::string::npos) {
    s.replace(i, a.size(), b);
    i += b.size();
  }
  return s;
}

bool
bidi_mark_(std::uint32_t c)
{
  return c == 0xfeff || (c >= 0x200b && c <= 0x200f) || c == 0x061c ||
         (c >= 0x202a && c <= 0x202e) || (c >= 0x2066 && c <= 0x2069);
}

std::string
strip_line_marks_(const std::string& s)
{
  return py_strip_(strip_if_(py_strip_(s), bidi_mark_));
}

// [\s*\*\s*] in full.
bool
is_star_tag_(const std::string& s)
{
  if (s.size() < 3 || s.front() != '[' || s.back() != ']') { return false; }
  const std::string in = py_strip_(s.substr(1, s.size() - 2));
  return in == "*";
}

// (?:\[\d{1,2}:\d{2}\]\s*)*(?:\[[^]]+\]\s*)+ in full: one or more
// bracketed groups (a timestamp is one too), each followed by spaces.
bool
is_tag_line_(const std::string& s)
{
  std::size_t i = 0;
  int groups = 0;
  while (i < s.size()) {
    if (s[i] != '[') { return false; }
    const std::size_t j = s.find(']', i + 1);
    if (j == std::string::npos || j == i + 1) { return false; }
    i = j + 1;
    ++groups;
    while (i < s.size()) {
      int n;
      const auto c = cp_at_(s, i, &n);
      if (!py_space_(c)) { break; }
      i += (std::size_t)n;
    }
  }
  return groups > 0;
}

// ---- a line's start positions ----
struct Line {
  std::size_t start, end;  // end before the '\n'
};

std::vector<Line>
lines_(const std::string& s)
{
  std::vector<Line> out;
  std::size_t a = 0;
  while (true) {
    const std::size_t e = s.find('\n', a);
    if (e == std::string::npos) {
      out.push_back({a, s.size()});
      break;
    }
    out.push_back({a, e});
    a = e + 1;
  }
  return out;
}

bool
ascii_space_(char c)
{
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' ||
         c == '\v';
}

bool
digits_(const std::string& s)
{
  return !s.empty() && std::all_of(s.begin(), s.end(), [](char c) {
    return c >= '0' && c <= '9';
  });
}

// repr(float).
std::string
py_repr_(double v)
{
  if (std::isnan(v)) { return "nan"; }
  if (std::isinf(v)) { return v > 0 ? "inf" : "-inf"; }
  char buf[64];
  const auto r =
      std::to_chars(buf, buf + sizeof(buf), v, std::chars_format::scientific);
  std::string sci(buf, r.ptr);
  // d[.ddd]e[+-]XX
  const std::size_t e = sci.find('e');
  std::string mant = sci.substr(0, e);
  const int exp = std::atoi(sci.c_str() + e + 1);
  bool neg = false;
  if (!mant.empty() && mant[0] == '-') {
    neg = true;
    mant.erase(0, 1);
  }
  std::string digs;
  for (const char c : mant) {
    if (c != '.') { digs += c; }
  }
  std::string out;
  if (exp >= -5 && exp < 16) {
    if (exp < 0) {
      out = "0." + std::string((std::size_t)(-exp - 1), '0') + digs;
    } else if ((int)digs.size() <= exp + 1) {
      out = digs + std::string((std::size_t)(exp + 1 - (int)digs.size()),
                               '0') + ".0";
    } else {
      out = digs.substr(0, (std::size_t)exp + 1) + "." +
            digs.substr((std::size_t)exp + 1);
    }
  } else {
    out = digs.substr(0, 1);
    if (digs.size() > 1) { out += "." + digs.substr(1); }
    char eb[16];
    std::snprintf(eb, sizeof(eb), "e%c%02d", exp < 0 ? '-' : '+',
                  std::abs(exp));
    out += eb;
  }
  return neg ? "-" + out : out;
}

std::string
value_str_(const FlexData& v)
{
  if (v.is_string()) { return std::string(v.as_string()); }
  if (v.is_bool()) { return v.as_bool() ? "True" : "False"; }
  if (v.is_int()) { return std::to_string(v.as_int()); }
  if (v.is_uint()) { return std::to_string(v.as_uint()); }
  if (v.is_real()) { return py_repr_(v.as_real()); }
  return {};
}

}  // namespace

// ================================================================ prompt

std::string
py_g15(double v)
{
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.15g", v);
  return buf;
}

std::string
py_str(double v)
{
  if (std::isfinite(v) && v == std::floor(v) && std::fabs(v) < 1e18) {
    return std::to_string((long long)v);
  }
  return py_repr_(v);
}

bool
is_instrumental_lyric(const std::string& value)
{
  if (strip_line_marks_(value).empty()) { return true; }
  for (const std::string& line : py_splitlines_(value)) {
    const std::string s = strip_line_marks_(line);
    if (s.empty()) { continue; }
    if (is_star_tag_(s) || is_tag_line_(s)) { continue; }
    return false;
  }
  return true;
}

std::string
prepare_user_prompt(const std::string& caption_in,
                    const std::string& lyrics_in, std::string* err)
{
  const std::string caption = py_strip_(lstrip_bom_(caption_in));
  if (caption.empty()) {
    fail_(err, "LM caption cannot be empty");
    return {};
  }
  std::string ly = lstrip_bom_(lyrics_in);
  ly = replace_all_(ly, "\r\n", "\n");
  ly = replace_all_(ly, "\r", "\n");
  std::string norm;
  const auto lines = py_splitlines_(ly);
  for (std::size_t i = 0; i < lines.size(); ++i) {
    if (i > 0) { norm += "\n"; }
    norm += py_strip_(lines[i]);
  }
  if (is_instrumental_lyric(norm)) { norm = "[Instrumental]"; }
  return py_prefix_("# Caption\n" + caption + "\n\n# Lyric\n" + norm + "\n",
                    4096);
}

std::string
build_chat_prompt(const std::string& user)
{
  static const std::string kSystem =
      "# Instruction\nGenerate audio semantic tokens based on the given "
      "conditions:";
  return "<|im_start|>system\n" + kSystem + "<|im_end|>\n<|im_start|>user\n" +
         user + "<|im_end|>\n<|im_start|>assistant\n";
}

std::string
chat_prompt(const LmRequest& r, bool use_abc, std::string* err)
{
  const std::string user = prepare_user_prompt(r.caption, r.lyrics, err);
  if (user.empty()) { return {}; }
  return build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: " +
                           (use_abc ? "true" : "false"));
}

std::vector<std::pair<std::string, std::string>>
given_fields(const LmRequest& r)
{
  std::vector<std::pair<std::string, std::string>> g;
  const double maximum = r.max_duration > 0 ? r.max_duration : 600.0;
  if (r.bpm > 0) { g.emplace_back("bpm", py_str(r.bpm)); }
  if (r.duration > 0) {
    g.emplace_back("duration", py_g15(std::min(r.duration, maximum)));
  }
  if (!r.keyscale.empty()) { g.emplace_back("keyscale", r.keyscale); }
  if (!r.timesignature.empty()) {
    g.emplace_back("timesignature", r.timesignature);
  }
  return g;
}

std::vector<std::int32_t>
encode_text(const Tokenizer& tok, const std::string& text)
{
  return tokenize(tok, text, 0);
}

std::string
decode_text(const Tokenizer& tok, const std::vector<std::int32_t>& ids)
{
  // vpipe's Tokenizer renders <think> / </think> as its unified markers
  // (common/media-line.h); the protocol reads the literal tags.
  std::string s = tok.decode(ids);
  const auto swap = [&s](std::string_view from, std::string_view to) {
    for (std::size_t at = s.find(from); at != std::string::npos;
         at = s.find(from, at + to.size())) {
      s.replace(at, from.size(), to);
    }
  };
  swap(media_line::kThinkStart, "<think>");
  swap(media_line::kThinkEnd, "</think>");
  return s;
}

// ================================================================ score

std::string
completed_abc_prefix(const std::string& text)
{
  // ^K:[^\n]*\n, the first such line.
  std::size_t hend = std::string::npos;
  for (const Line& l : lines_(text)) {
    if (text.compare(l.start, 2, "K:") == 0 && l.end < text.size()) {
      hend = l.end + 1;
      break;
    }
  }
  if (hend == std::string::npos) { return {}; }
  std::string nb = text.substr(hend);
  // Blank comments, header-like lines and quoted chords, as
  // ^\s*(?:%|[A-Za-z]:).*?$ | "[^"\n]*" | %[^\n]* (multiline).
  std::size_t i = 0;
  while (i < nb.size()) {
    std::size_t end = 0;
    const bool bol = i == 0 || nb[i - 1] == '\n';
    if (bol) {
      std::size_t j = i;
      while (j < nb.size() && ascii_space_(nb[j])) { ++j; }
      std::size_t k = 0;
      if (j < nb.size() && nb[j] == '%') {
        k = j + 1;
      } else if (j + 1 < nb.size() && std::isalpha((unsigned char)nb[j]) &&
                 nb[j + 1] == ':') {
        k = j + 2;
      }
      if (k != 0) {
        const std::size_t e = nb.find('\n', k);
        end = e == std::string::npos ? nb.size() : e;
      }
    }
    if (end == 0 && nb[i] == '"') {
      std::size_t j = i + 1;
      while (j < nb.size() && nb[j] != '"' && nb[j] != '\n') { ++j; }
      if (j < nb.size() && nb[j] == '"') { end = j + 1; }
    }
    if (end == 0 && nb[i] == '%') {
      const std::size_t e = nb.find('\n', i);
      end = e == std::string::npos ? nb.size() : e;
    }
    if (end != 0) {
      std::fill(nb.begin() + (std::ptrdiff_t)i,
                nb.begin() + (std::ptrdiff_t)end, ' ');
      i = end;
    } else {
      ++i;
    }
  }
  // The last \|(?:\||\]|:)? | :\| .
  std::size_t boundary = std::string::npos;
  for (std::size_t p = 0; p < nb.size();) {
    if (nb[p] == '|') {
      std::size_t e = p + 1;
      if (e < nb.size() && (nb[e] == '|' || nb[e] == ']' || nb[e] == ':')) {
        ++e;
      }
      boundary = e;
      p = e;
    } else if (nb[p] == ':' && p + 1 < nb.size() && nb[p + 1] == '|') {
      boundary = p + 2;
      p += 2;
    } else {
      ++p;
    }
  }
  if (boundary == std::string::npos) { return {}; }
  bool note = false;
  for (std::size_t p = 0; p < boundary && !note; ++p) {
    const char c = nb[p];
    note = (c >= 'A' && c <= 'G') || (c >= 'a' && c <= 'g') || c == 'z' ||
           c == 'Z';
  }
  if (!note) { return {}; }
  return text.substr(0, hend + boundary);
}

namespace {

// options.score_metas: the plan's spelling of the score's K:, M:, Q:.
void
score_metas_(const std::string& abc, std::string* key, std::string* metre,
             double* bpm)
{
  for (const Line& l : lines_(abc)) {
    std::string s = abc.substr(l.start, l.end - l.start);
    while (!s.empty() && ascii_space_(s.back())) { s.pop_back(); }
    auto field = [&](const char* tag) -> std::string {
      if (s.compare(0, 2, tag) != 0) { return {}; }
      std::size_t i = 2;
      while (i < s.size() && ascii_space_(s[i])) { ++i; }
      return s.substr(i);
    };
    if (key->empty() && s.compare(0, 2, "K:") == 0) {
      const std::string v = field("K:");
      if (!v.empty() && v[0] >= 'A' && v[0] <= 'G') {
        std::size_t i = 1;
        std::string acc;
        if (i < v.size() && (v[i] == '#' || v[i] == 'b')) {
          acc = v[i] == '#' ? "#" : "\xe2\x99\xad";
          ++i;
        }
        const std::string m = v.substr(i);
        static const char* const kModes[] = {"", "m", "min", "minor",
                                             "maj", "major"};
        bool ok = false, minor = false;
        for (const char* md : kModes) {
          if (m == md) {
            ok = true;
            minor = m == "m" || m == "min" || m == "minor";
          }
        }
        if (ok) {
          *key = std::string(1, v[0]) + acc + (minor ? " minor" : " major");
        }
      }
    }
    if (metre->empty() && s.compare(0, 2, "M:") == 0) {
      const std::string v = field("M:");
      const std::size_t sl = v.find('/');
      if (sl != std::string::npos) {
        const std::string a = py_strip_(v.substr(0, sl));
        const std::string b = py_strip_(v.substr(sl + 1));
        if (digits_(a) && digits_(b) && a == v.substr(0, sl)) {
          *metre = a;
        }
      }
    }
    if (*bpm <= 0 && s.compare(0, 2, "Q:") == 0) {
      const std::string v = field("Q:");
      const std::size_t sl = v.find('/'), eq = v.find('=');
      if (sl != std::string::npos && eq != std::string::npos && sl < eq) {
        const std::string a = v.substr(0, sl);
        const std::string b = py_strip_(v.substr(sl + 1, eq - sl - 1));
        const std::string c = py_strip_(v.substr(eq + 1));
        const std::size_t dot = c.find('.');
        const bool cnum =
            dot == std::string::npos
                ? digits_(c)
                : digits_(c.substr(0, dot)) && digits_(c.substr(dot + 1));
        if (digits_(a) && digits_(b) && cnum && std::atoi(b.c_str()) != 0) {
          const double t = std::strtod(c.c_str(), nullptr) * 4 *
                           std::atoi(a.c_str()) / std::atoi(b.c_str());
          *bpm = t == std::floor(t) ? t : std::round(t * 10) / 10;
        }
      }
    }
  }
}

}  // namespace

bool
validate_request(LmRequest* r, std::string* err)
{
  r->caption = py_strip_(r->caption);
  r->lyrics = py_strip_(r->lyrics);
  if (r->caption.empty() ||
      py_len_(r->caption) + py_len_(r->lyrics) > 4096) {
    return fail_(err, "caption is required and combined text must fit "
                      "4096 characters");
  }
  for (double* d : {&r->duration, &r->max_duration}) {
    if (*d == 0) { continue; }
    if (!std::isfinite(*d) || *d < 0.08) {
      return fail_(err, "durations must be finite and at least 0.08");
    }
    *d = std::min(*d, 600.0);
  }
  if (r->duration > 0 && r->max_duration > 0) {
    r->duration = std::min(r->duration, r->max_duration);
  }
  if (r->bpm != 0 && !(r->bpm >= 0.08 && r->bpm <= 300)) {
    return fail_(err, "bpm must be finite and between 0.08 and 300");
  }
  r->keyscale = py_strip_(r->keyscale);
  r->timesignature = py_strip_(r->timesignature);
  r->score = py_strip_(r->score);
  if (!r->score.empty()) {
    const std::string complete = completed_abc_prefix(r->score + "\n");
    if (complete.empty()) {
      return fail_(err, "the musical score needs a K: header and at least "
                        "one complete bar");
    }
    r->score = complete;
    r->abc = true;
    std::string key, metre;
    double bpm = 0;
    score_metas_(complete, &key, &metre, &bpm);
    if (r->keyscale.empty()) { r->keyscale = key; }
    if (r->timesignature.empty()) { r->timesignature = metre; }
    if (r->bpm == 0) { r->bpm = bpm; }
  }
  for (const LmSampling* s :
       {&r->sampling.plan, &r->sampling.abc, &r->sampling.music}) {
    if (!(s->temperature >= 0.05 && s->temperature <= 2.0) ||
        s->top_k < 1 || s->top_k > 1000 || !(s->top_p >= 0.01) ||
        s->top_p > 1.0 || !(s->penalty >= 1.0) || s->penalty > 2.0 ||
        s->window < 0 || s->window > 100) {
      return fail_(err, "a sampling value is out of its range");
    }
  }
  return true;
}

// ================================================================ plan

std::optional<std::string>
given_plan_prefix(const std::string& text,
                  const std::vector<std::pair<std::string, std::string>>&
                      given)
{
  static const char* const kOrder[] = {"bpm", "caption", "duration",
                                       "keyscale", "language",
                                       "timesignature"};
  auto order = [](const std::string& k) {
    for (int i = 0; i < 6; ++i) {
      if (k == kOrder[i]) { return i; }
    }
    return -1;
  };
  struct Field {
    std::size_t at;
    std::string key, value;
  };
  std::vector<Field> fields;
  for (const Line& l : lines_(text)) {
    std::size_t i = l.start;
    while (i < l.end && ((text[i] >= 'a' && text[i] <= 'z') ||
                         text[i] == '_')) {
      ++i;
    }
    if (i == l.start || i >= l.end || text[i] != ':') { continue; }
    fields.push_back({l.start, text.substr(l.start, i - l.start),
                      py_strip_(text.substr(i + 1, l.end - i - 1))});
  }
  for (const char* key : kOrder) {
    const auto g = std::find_if(given.begin(), given.end(),
                                [&](const auto& p) { return p.first == key; });
    if (g == given.end()) { continue; }
    const auto w = std::find_if(fields.begin(), fields.end(),
                                [&](const Field& f) { return f.key == key; });
    if (w != fields.end() && w->value == g->second) { continue; }
    std::size_t cut;
    if (w != fields.end()) {
      cut = w->at;
    } else {
      cut = std::string::npos;
      for (const Field& f : fields) {
        const int o = order(f.key);
        if (o > order(key)) { cut = std::min(cut, f.at); }
      }
      if (cut == std::string::npos) { cut = text.find("</think>"); }
      if (cut == std::string::npos) { cut = text.size(); }
    }
    return text.substr(0, cut) + key + ": " + g->second + "\n";
  }
  return std::nullopt;
}

bool
parse_plan(const std::string& plan, PlanMeta* out, std::string* err)
{
  std::string body = replace_all_(replace_all_(plan, "<think>", ""),
                                  "</think>", "");
  body = py_strip_(body);
  // A plain scalar may run onto indented lines: fold them as YAML does
  // (one space; an empty line a newline) before the subset reads it.
  std::string folded;
  {
    const auto ls = lines_(body);
    bool blank_run = false;
    for (const Line& l : ls) {
      const std::string line = body.substr(l.start, l.end - l.start);
      const bool indented = !line.empty() && (line[0] == ' ' ||
                                              line[0] == '\t');
      const std::string t = py_strip_(line);
      if (t.empty()) {
        blank_run = true;
        continue;
      }
      if (indented && !folded.empty()) {
        folded += blank_run ? "\\n" : " ";
        folded += t;
      } else {
        if (!folded.empty()) { folded += "\n"; }
        folded += line;
      }
      blank_run = false;
    }
  }
  std::string yerr;
  const FlexData doc = yaml_subset::parse(folded, &yerr);
  if (!doc.is_object()) {
    return fail_(err, "the plan is not a YAML mapping" +
                          (yerr.empty() ? std::string() : ": " + yerr));
  }
  *out = PlanMeta{};
  const auto o = doc.as_object();
  auto get = [&](const char* k, std::string* v) {
    if (!o.contains(k)) { return; }
    const FlexData x = o.at(k);
    if (x.is_null()) { return; }
    const std::string s = value_str_(x);
    if (x.is_string() && (s.empty() || s == "N/A")) { return; }
    *v = s;
  };
  if (o.contains("caption")) {
    const FlexData c = o.at("caption");
    if (c.is_string()) {
      const std::string t = py_strip_(std::string(c.as_string()));
      std::string low;
      for (const char ch : t) { low += (char)std::tolower((unsigned char)ch); }
      if (!t.empty() && low != "n/a" && low != "none" && low != "null") {
        out->caption = t;
      }
    }
  }
  get("bpm", &out->bpm);
  get("keyscale", &out->keyscale);
  get("timesignature", &out->timesignature);
  get("language", &out->language);
  get("duration", &out->duration);
  if (o.contains("duration")) {
    const FlexData d = o.at("duration");
    if (!d.is_null() && !(d.is_string() && (d.as_string().empty() ||
                                            d.as_string() == "N/A"))) {
      out->has_duration = true;
      if (d.is_int() || d.is_uint() || d.is_real()) {
        out->duration_value = d.as_real();
        out->duration_numeric = std::isfinite(out->duration_value);
      } else if (d.is_string()) {
        const std::string t = py_strip_(std::string(d.as_string()));
        char* e = nullptr;
        const double v = std::strtod(t.c_str(), &e);
        if (!t.empty() && e == t.c_str() + t.size() && std::isfinite(v)) {
          out->duration_value = v;
          out->duration_numeric = true;
        }
      }
    }
  }
  return true;
}

std::string
replace_plan_field(const std::string& plan, const std::string& key,
                   const std::string& value)
{
  const std::size_t start = plan.find("<think>") + 7;
  const std::size_t end = plan.find("</think>", start);
  for (const Line& l : lines_(plan)) {
    if (l.start < start || l.end > end) { continue; }
    if (plan.compare(l.start, key.size() + 1, key + ":") != 0) { continue; }
    std::size_t a = l.start + key.size() + 1;
    while (a < l.end && (plan[a] == ' ' || plan[a] == '\t')) { ++a; }
    std::size_t b = l.end;
    const std::size_t hash = plan.find(" #", a);
    if (hash != std::string::npos && hash < b) { b = hash; }
    while (b > a && ascii_space_(plan[b - 1])) { --b; }
    return plan.substr(0, a) + value + plan.substr(b);
  }
  std::string head = plan.substr(0, end);
  while (!head.empty() && ascii_space_(head.back())) { head.pop_back(); }
  return head + "\n" + key + ": " + value + "\n" + plan.substr(end);
}

// ================================================================ sampler

void
dist(const std::vector<float>& logits, const HeadRows& head,
     const LmSampling& s, const std::vector<std::int32_t>& history,
     LmDist* out)
{
  const int n = (int)logits.size();
  std::vector<float> v = logits;
  std::vector<std::int32_t> ids((std::size_t)n);
  {
    int k = 0;
    for (const auto& w : head.windows) {
      for (int id = w.first; id < w.second; ++id) {
        ids[(std::size_t)k++] = id;
      }
    }
  }
  auto index_of = [&](std::int32_t id) {
    int at = 0;
    for (const auto& w : head.windows) {
      if (id >= w.first && id < w.second) { return at + id - w.first; }
      at += w.second - w.first;
    }
    return -1;
  };
  if (s.window > 0 && s.penalty != 1.0 && !history.empty()) {
    std::map<std::int32_t, int> counts;
    const std::size_t from =
        history.size() > (std::size_t)s.window
            ? history.size() - (std::size_t)s.window
            : 0;
    for (std::size_t i = from; i < history.size(); ++i) {
      ++counts[history[i]];
    }
    for (const auto& [id, c] : counts) {
      const int i = index_of(id);
      if (i < 0) { continue; }
      const float f = (float)std::pow(s.penalty, (double)c);
      float& x = v[(std::size_t)i];
      x = x < 0 ? x * f : x / f;
    }
  }
  const float t = (float)std::max(s.temperature, 1e-5);
  float mx = -INFINITY;
  for (float& x : v) {
    x = x / t;
    mx = std::max(mx, x);
  }
  double sum = 0;
  for (float& x : v) {
    x = std::exp(x - mx);
    sum += x;
  }
  const float inv = (float)sum;
  double total = 0;
  for (float& x : v) {
    x = x / inv;
    total += x;
  }
  // THE MAC BACKEND'S RULE (acemusic/backend/mlx/sampled_round.py
  // truncate, after vLLM's kernel): top-k keeps exactly k tokens (ties
  // with the k-th value filled by the lowest ids), and the nucleus is
  // measured against what top-k LEFT, renormalized -- tokens taken from
  // the most likely down while the mass before them is under top_p of the
  // top-k mass, the one crossing it included, ties at the last value
  // again by the lowest ids -- and the draw is over what was taken,
  // renormalized. (The PyTorch backend measures the nucleus against the
  // whole row.) A stable descending order with ties by id gives both
  // tie rules at once.
  (void)total;
  const int limit = std::min(s.top_k > 0 ? s.top_k : n, n);
  std::vector<int> order((std::size_t)n);
  std::iota(order.begin(), order.end(), 0);
  auto better = [&](int a, int b) {
    const float pa = v[(std::size_t)a], pb = v[(std::size_t)b];
    return pa != pb ? pa > pb : ids[(std::size_t)a] < ids[(std::size_t)b];
  };
  std::partial_sort(order.begin(), order.begin() + limit, order.end(),
                    better);
  float top_mass = 0;
  for (int r = 0; r < limit; ++r) {
    top_mass += v[(std::size_t)order[(std::size_t)r]];
  }
  const float bound = (float)s.top_p * top_mass;
  out->ids.clear();
  out->p.clear();
  out->ids.reserve((std::size_t)limit);
  out->p.reserve((std::size_t)limit);
  float cum = 0;
  for (int r = 0; r < limit; ++r) {
    const float p = v[(std::size_t)order[(std::size_t)r]];
    const float before = cum;
    cum += p;
    if (s.top_p < 1.0 && !(before < bound) && r != 0) { break; }
    out->p.push_back(p);
    out->ids.push_back(ids[(std::size_t)order[(std::size_t)r]]);
  }
  double ks = 0;
  for (const float p : out->p) { ks += p; }
  out->ks = ks;
}

std::int32_t
draw(const LmDist& d, std::mt19937_64& rng)
{
  const double u =
      std::uniform_real_distribution<double>(0.0, 1.0)(rng) * d.ks;
  double acc = 0;
  for (std::size_t r = 0; r < d.p.size(); ++r) {
    acc += d.p[r];
    if (u < acc) { return d.ids[r]; }
  }
  return d.ids.back();
}

double
LmDist::prob(std::int32_t id) const
{
  for (std::size_t r = 0; r < ids.size(); ++r) {
    if (ids[r] == id) { return ks > 0 ? (double)p[r] / ks : 0.0; }
  }
  return 0.0;
}

std::int32_t
pick(const std::vector<float>& logits, const HeadRows& head,
     const LmSampling& s, const std::vector<std::int32_t>& history,
     std::mt19937_64& rng)
{
  LmDist d;
  dist(logits, head, s, history, &d);
  return draw(d, rng);
}

namespace {
int g_accept_mutation = 0;
}

void
set_test_accept_mutation(int m)
{
  g_accept_mutation = m;
}

bool
accept_draft(const LmDist& p, const LmDist& q, std::int32_t d, double u,
             std::mt19937_64& rng, std::int32_t* redraw)
{
  const double pd = p.prob(d);
  const double qd = g_accept_mutation == 2 ? 1.0 : q.prob(d);
  if (qd > 0 && u < std::min(1.0, pd / std::max(qd, 1e-9))) {
    return true;
  }
  // norm(max(0, p - q)) over p's ids (q's others give nothing).
  LmDist res;
  res.ids = p.ids;
  res.p.resize(p.ids.size());
  double ks = 0;
  for (std::size_t r = 0; r < p.ids.size(); ++r) {
    const double x = std::max(0.0, p.prob(p.ids[r]) - q.prob(p.ids[r]));
    res.p[r] = (float)x;
    ks += res.p[r];
  }
  res.ks = g_accept_mutation == 1 ? 1.0 : ks;
  *redraw = ks > 0 ? draw(res, rng) : draw(p, rng);
  return false;
}

// ================================================================ drafts

double
DraftChoice::expect(int k) const
{
  double e = 1.0, run = 1.0;
  for (int i = 1; i <= k && i < kArms; ++i) {
    run *= (kept[i] + 1.0) / (tried[i] + 2.0);   // a prior of 1/2
    e += run;
  }
  return e;
}

int
DraftChoice::pick(int most)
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
  zero_run = best == 0 ? zero_run + 1 : 0;
  if (rounds % 8 == 0) {
    // a neighbour, alternately below and above
    const int nb = (rounds / 8) % 2 == 0 ? best - 1 : best + 1;
    if (nb >= 0 && nb <= top) { return nb; }
  }
  return best;
}

void
DraftChoice::note(int nd, double m, int kept_n)
{
  if (nd < 0 || nd >= kArms) { return; }
  // A count's first round is a warm-up (the ring's first verify, the
  // pipelines' first use) and is not timed; the tries after it are
  // averaged plainly, then a moving average.
  if (n[nd] == 1) {
    ms[nd] = m;
  } else if (n[nd] > 1 && n[nd] <= kTries) {
    ms[nd] += (m - ms[nd]) / (double)n[nd];
  } else if (n[nd] > kTries) {
    ms[nd] = ms[nd] * kCostKeep + m * (1.0 - kCostKeep);
  }
  ++n[nd];
  if (nd == 0) { return; }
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

// ================================================================ run

namespace {

enum class Stage { kPlan, kAbc, kMusic };

struct Sampled {
  bool stopped = false;   // else "length"
  std::int32_t stop = -1; // the stop token; -2 the text "</abc>"
};

using Clock = std::chrono::steady_clock;

double
secs_(Clock::time_point a)
{
  return std::chrono::duration<double>(Clock::now() - a).count();
}

using MusicFn = std::function<bool(const std::vector<std::int32_t>&)>;

bool
sample_(MetalAceMusicLm& lm, const Tokenizer& tok, Stage stage,
        const std::vector<std::int32_t>& prefix,
        std::vector<std::int32_t>* ids, std::vector<std::int32_t>* music,
        std::int64_t seed, int limit, const LmSampling& sampling,
        LmStageStats* st, Sampled* out, std::string* err,
        const std::function<bool(const char*, int)>& progress,
        const MusicFn* on_music, const LmDraft& dr, DraftChoice* choice)
{
  *out = Sampled{};
  std::vector<std::int32_t> all = prefix;
  all.insert(all.end(), ids->begin(), ids->end());
  const int remaining =
      std::min(limit - (int)ids->size(), kLmContext - (int)all.size());
  ++st->runs;
  if (remaining <= 0) { return true; }
  // VPIPE_ACE_MUSIC_FIXED_LENGTH=1 (benches): the music stage's head
  // without its stop tokens, so every arm writes the planned length.
  static const bool fixed_length = [] {
    const char* v = std::getenv("VPIPE_ACE_MUSIC_FIXED_LENGTH");
    return v != nullptr && v[0] == '1';
  }();
  const HeadRows head =
      stage == Stage::kPlan  ? HeadRows::plan()
      : stage == Stage::kAbc ? HeadRows::score()
      : fixed_length
          ? HeadRows{{{kMusicFirst, kMusicFirst + kMusicCodes}}}
          : HeadRows::music();
  const char* name = stage == Stage::kPlan  ? "plan"
                     : stage == Stage::kAbc ? "abc"
                                            : "music";
  const int cap = stage == Stage::kPlan  ? dr.cap_plan
                  : stage == Stage::kAbc ? dr.cap_abc
                                         : dr.cap_music;
  // Measured, a stage that found drafting does not pay decodes plain.
  const bool may_give_up = dr.drafts < 0 && dr.least == 0 && choice != nullptr;
  MetalAceMusicDrafter* drafter =
      cap > 0 && dr.drafts != 0 && !(may_give_up && choice->gave_up)
          ? dr.drafter
          : nullptr;
  const bool attached = drafter != nullptr;
  std::vector<std::int32_t> history = *ids;
  std::mt19937_64 rng((std::uint64_t)seed);
  std::vector<float> logits;
  auto t0 = Clock::now();
  if (drafter != nullptr) {
    lm.set_captures(drafter->taps());
    lm.set_capture_host(false);
    if (!drafter->reset((int)all.size() + remaining + kDraftMax + 1,
                        err)) {
      return false;
    }
  }
  if (!lm.prefill(all, head, &logits, err)) { return false; }
  if (drafter != nullptr && !drafter->ingest((int)all.size(), err)) {
    return false;
  }
  st->prefill_tokens += (int)all.size();
  st->prefill_seconds += secs_(t0);
  t0 = Clock::now();
  Tokenizer::StreamDecoder sd = tok.make_stream_decoder();
  std::string text;
  bool ok = true;
  // One drawn token in order: 1 the stage stopped, -1 a failure, else 0.
  auto emit = [&](std::int32_t id) -> int {
    ids->push_back(id);
    ++st->tokens;
    if (progress && !progress(name, (int)ids->size())) {
      return fail_(err, "stopped") ? 1 : -1;
    }
    if (stage == Stage::kMusic) {
      if (id >= kMusicFirst && id < kMusicFirst + kMusicCodes) {
        music->push_back(id - kMusicFirst);
        if (on_music != nullptr && *on_music && !(*on_music)(*music)) {
          return fail_(err, "stopped") ? 1 : -1;
        }
      }
      if (id == kEosId || id == kImEndId) {
        *out = Sampled{true, id};
        return 1;
      }
    } else {
      if (stage == Stage::kAbc) {
        const std::string chunk = tok.step(sd, id);
        const std::size_t from = text.size() > 6 ? text.size() - 6 : 0;
        text += chunk;
        if (text.find("</abc>", from) != std::string::npos) {
          *out = Sampled{true, -2};
          return 1;
        }
      }
      if (id == kEosId || id == kImEndId || id == kThinkEndId) {
        *out = Sampled{true, id};
        return 1;
      }
    }
    return 0;
  };
  // The first token after the prefill is the target's alone.
  std::int32_t last = pick(logits, head, sampling, history, rng);
  history.push_back(last);
  int made = 1;
  int r = emit(last);
  std::vector<std::int32_t> drafts, rows, drawn;
  const bool rejection = dr.acceptance == DraftAcceptance::kRejection;
  std::vector<float> uni;
  std::vector<DraftQ> qs;
  LmDist qd;
  static const bool trace = [] {
    const char* v = std::getenv("VPIPE_ACE_MUSIC_DSPARK_TRACE");
    return v != nullptr && v[0] == '1';
  }();
  while (r == 0 && made < remaining) {
    const int left = remaining - made;   // tokens still to draw
    int k = 0;
    if (drafter != nullptr) {
      const int most = std::min(cap, left - 1);
      k = dr.drafts > 0 ? std::min(dr.drafts, most)
                        : (choice != nullptr ? choice->pick(most) : most);
      k = std::max(k, std::min(dr.least, most));
    }
    const auto r0 = Clock::now();
    if (k == 0) {
      // A held ingest reads the captures this step overwrites.
      if (drafter != nullptr && !drafter->settle(err)) {
        ok = false;
        break;
      }
      if (!lm.step(last, head, &logits, err)) {
        ok = false;
        break;
      }
      ++st->steps;
      st->step_seconds += secs_(r0);
      last = pick(logits, head, sampling, history, rng);
      history.push_back(last);
      // Timed through its draw, as a drafting round is through its rows'.
      if (drafter != nullptr && dr.drafts < 0 && choice != nullptr) {
        choice->note(0, secs_(r0) * 1e3, 0);
      }
      if (drafter != nullptr && may_give_up &&
          choice->zero_run >= DraftChoice::kGiveUp) {
        choice->gave_up = true;
        st->let_go_at = st->tokens;
        drafter = nullptr;
        lm.set_captures({});
        lm.set_capture_host(true);
      }
      if (drafter != nullptr && !drafter->ingest(1, err, true)) {
        ok = false;
        break;
      }
      ++made;
      r = emit(last);
      continue;
    }
    const auto d0 = Clock::now();
    const bool ok_draft =
        rejection
            ? [&] {
                std::uniform_real_distribution<double> U(0.0, 1.0);
                uni.resize((std::size_t)k);
                for (float& x : uni) {
                  x = std::min((float)U(rng), 0.99999994f);
                }
                return drafter->draft_sampled(last, k, head, sampling,
                                              history, uni, &drafts, &qs,
                                              err);
              }()
            : drafter->draft(last, k, head, sampling.penalty,
                             sampling.window, history, &drafts, err);
    if (!ok_draft) {
      ok = false;
      break;
    }
    st->draft_seconds += secs_(d0);
    rows.assign(1, last);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    if (trace) {
      std::fprintf(stderr, "[ace-ds trace] %s @%d k=%d last %d drafts", name,
                   made, k, last);
      for (const auto t : drafts) { std::fprintf(stderr, " %d", t); }
      std::fprintf(stderr, "\n");
    }
    const auto v0 = Clock::now();
    if (!lm.verify(rows, head, &logits, err)) {
      ok = false;
      break;
    }
    st->verify_seconds += secs_(v0);
    const auto a0 = Clock::now();
    const std::size_t w = (std::size_t)head.count();
    std::vector<float> row(w);
    drawn.clear();
    for (int i = 0; i <= k; ++i) {
      std::copy(logits.begin() + (std::ptrdiff_t)(i * w),
                logits.begin() + (std::ptrdiff_t)((i + 1) * w), row.begin());
      if (!rejection) {
        // Exact: each row drawn as the plain decode draws its token, in
        // order; a draft kept while the draw equals it.
        const std::int32_t t = pick(row, head, sampling, history, rng);
        history.push_back(t);
        drawn.push_back(t);
        if (i == k || t != drafts[(std::size_t)i]) { break; }
        continue;
      }
      // Rejection: draft i kept with probability min(1, p / q), else the
      // row redrawn from the residual; every draft kept, the bonus
      // token from the last row's p.
      LmDist pd;
      dist(row, head, sampling, history, &pd);
      if (i == k) {
        const std::int32_t t = draw(pd, rng);
        history.push_back(t);
        drawn.push_back(t);
        break;
      }
      const DraftQ& dq = qs[(std::size_t)i];
      qd.ids = dq.ids;
      qd.p = dq.q;
      qd.ks = 0;
      for (const float x : qd.p) { qd.ks += x; }
      const double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
      std::int32_t t = drafts[(std::size_t)i];
      const bool kept =
          accept_draft(pd, qd, drafts[(std::size_t)i], u, rng, &t);
      history.push_back(t);
      drawn.push_back(t);
      if (!kept) { break; }
    }
    st->accept_seconds += secs_(a0);
    const int keep = (int)drawn.size();
    const auto c0 = Clock::now();
    if (!lm.commit_verify(keep, err) ||
        !drafter->ingest(keep, err, true)) {
      ok = false;
      break;
    }
    st->commit_seconds += secs_(c0);
    ++st->rounds;
    st->drafted += k;
    st->accepted += keep - 1;
    if (dr.drafts < 0 && choice != nullptr) {
      choice->note(k, secs_(r0) * 1e3, keep - 1);
    }
    for (const std::int32_t t : drawn) {
      ++made;
      last = t;
      r = emit(t);
      if (r != 0) { break; }
    }
  }
  if (r < 0) { ok = false; }
  if (drafter != nullptr) {
    std::string serr;
    if (!drafter->settle(&serr) && ok) {
      ok = false;
      if (err != nullptr) { *err = serr; }
    }
  }
  if (attached) {
    lm.set_captures({});
    lm.set_capture_host(true);
  }
  st->decode_seconds += secs_(t0);
  return ok;
}

}  // namespace

bool
run_lm(MetalAceMusicLm& lm, const Tokenizer& tok, const LmRequest& req_in,
       LmResult* out, std::string* err,
       const std::function<bool(const char*, int)>& progress,
       const MusicFn& on_music, const LmDraft& draft)
{
  DraftChoice c_plan, c_abc, c_music;
  LmRequest o = req_in;
  if (!validate_request(&o, err)) { return false; }
  *out = LmResult{};
  const double maximum = o.max_duration > 0 ? o.max_duration : 600.0;
  const std::string chat = chat_prompt(o, o.abc, err);
  if (chat.empty()) { return false; }
  // code_generation_budget(duration or maximum).
  const double budget_s = o.duration > 0 ? o.duration : maximum;
  const int music_limit = (int)std::floor(budget_s * 25.0);
  if (music_limit < 2) {
    return fail_(err, "duration_seconds must allow at least one music-token "
                      "pair");
  }
  const auto given = given_fields(o);
  const auto given_value = [&](const char* k) -> const std::string* {
    for (const auto& g : given) {
      if (g.first == k) { return &g.second; }
    }
    return nullptr;
  };

  // ---- the plan ----
  std::vector<std::int32_t> prefix = encode_text(tok, chat);
  std::vector<std::int32_t> ids, music;
  int attempt = 0;
  std::string plan;
  PlanMeta meta;
  double duration = 0;
  std::string last;  // the last attempt's text, for the refusal
  while (true) {
    if (ids.empty() && given_value("bpm") != nullptr) {
      ids = encode_text(tok, "<think>\nbpm: " + *given_value("bpm") + "\n");
    }
    Sampled sm;
    if (!sample_(lm, tok, Stage::kPlan, prefix, &ids, &music,
                 o.seed + (std::int64_t)attempt * 1000003, 1024,
                 o.sampling.plan, &out->plan_stats, &sm, err, progress,
                 nullptr, draft, &c_plan)) {
      return false;
    }
    if (sm.stopped && sm.stop == kThinkEndId &&
        (ids.empty() || ids.back() != kThinkEndId)) {
      ids.push_back(kThinkEndId);
    }
    std::string why;
    bool good = false;
    {
      const std::string text = decode_text(tok, ids);
      last = text + " [" + std::to_string(ids.size()) + " ids, " +
             (sm.stopped ? "stop " + std::to_string(sm.stop)
                         : std::string("no stop")) + "]";
      const std::size_t m = text.find("</think>");
      if (m == std::string::npos) {
        why = "The language model did not close the plan";
      } else {
        plan = text.substr(0, m + 8);
        const auto forced = given_plan_prefix(plan, given);
        if (forced.has_value()) {
          ids = encode_text(tok, *forced);
          ++out->plan_forced;
          if (out->plan_forced > 64) {
            return fail_(err, "the plan would not take its given fields");
          }
          continue;
        }
        if (!parse_plan(plan, &meta, &why)) {
        } else if (!meta.has_duration || !meta.duration_numeric) {
          why = "CoT duration must be a finite number";
        } else {
          duration = given_value("duration") != nullptr
                         ? meta.duration_value
                         : std::max(30.0, std::min(meta.duration_value,
                                                   600.0));
          good = true;
        }
      }
    }
    if (!good) {
      ++attempt;
      if (attempt >= 5) {
        const std::size_t k = last.size() > 160 ? last.size() - 160 : 0;
        return fail_(err, why + " (the last attempt ended '" +
                              last.substr(k) + "')");
      }
      ids.clear();
      continue;
    }
    break;
  }
  out->plan_attempts = attempt;
  duration = std::min(duration, maximum);
  if (duration != meta.duration_value) {
    if (!(duration > 0) || std::floor(duration * 25) < 2) {
      return fail_(err, "the plan's duration allows no music-token pair");
    }
    plan = replace_plan_field(plan, "duration", py_g15(duration));
    std::string e2;
    if (!parse_plan(plan, &meta, &e2)) { return fail_(err, e2); }
  }
  out->plan = plan;
  out->caption = meta.caption.empty() ? o.caption : meta.caption;
  out->caption_from_plan = !meta.caption.empty();
  out->lyrics = o.lyrics;
  out->metas.bpm = meta.bpm;
  out->metas.timesignature = meta.timesignature;
  out->metas.keyscale = meta.keyscale;
  out->metas.duration_seconds = duration;
  out->language = meta.language;
  if (!(o.abc || o.music)) { return true; }

  // ---- the score ----
  if (!o.score.empty()) {
    out->score = o.score + "\n";
    if (!o.music) { return true; }
    prefix = encode_text(tok, chat + plan + "\n<abc>\n" + o.score +
                                  "\n</abc>" + "\n\n");
  } else if (o.abc) {
    prefix = encode_text(tok, chat + plan + "\n<abc>\n");
    ids.clear();
    Sampled sm;
    if (!sample_(lm, tok, Stage::kAbc, prefix, &ids, &music, o.seed, 8192,
                 o.sampling.abc, &out->abc_stats, &sm, err, progress,
                 nullptr, draft, &c_abc)) {
      return false;
    }
    std::string score = decode_text(tok, ids);
    const std::size_t m = score.find("</abc>");
    if (sm.stopped && sm.stop == -2 && m != std::string::npos &&
        m + 6 != score.size()) {
      score = score.substr(0, m + 6);
      ids = encode_text(tok, score);
    }
    const bool closed = sm.stopped && sm.stop == -2 &&
                        score.size() >= 6 &&
                        score.compare(score.size() - 6, 6, "</abc>") == 0;
    bool use_score = true;
    if (!closed) {
      const std::string complete = completed_abc_prefix(score);
      if (complete.empty()) {
        if (!o.music) { return fail_(err, "The score has no playable bar"); }
        out->score_dropped = true;
        use_score = false;
        const std::string without = chat_prompt(o, false, err);
        prefix = encode_text(tok, without + plan + "\n\n");
      } else {
        out->score_cut = true;
        score = complete + "\n</abc>";
      }
    }
    if (use_score) {
      out->score = score.substr(0, score.size() - 6);
      if (!o.music) { return true; }
      prefix = encode_text(tok, chat + plan + "\n<abc>\n" + score + "\n\n");
    }
  } else {
    prefix = encode_text(tok, chat + plan + "\n\n");
  }

  // ---- the music ----
  ids.clear();
  Sampled sm;
  if (!sample_(lm, tok, Stage::kMusic, prefix, &ids, &music, o.seed + 1,
               music_limit, o.sampling.music, &out->music_stats, &sm, err,
               progress, &on_music, draft, &c_music)) {
    return false;
  }
  if (music.empty()) {
    return fail_(err, "The language model emitted no music tokens");
  }
  out->music_codes = std::move(music);
  return true;
}

}  // namespace vpipe::genai::ace_music
