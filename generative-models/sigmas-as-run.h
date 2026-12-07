#ifndef VPIPE_GENERATIVE_MODELS_SIGMAS_AS_RUN_H
#define VPIPE_GENERATIVE_MODELS_SIGMAS_AS_RUN_H

// A sigma schedule AS RUN -- ComfyUI's SIGMAS -- read and checked in one
// place, so every stage that takes one (scheduler-select's `sigmas`,
// minimax-h3-model-config's `sigmas` / `audio_sigmas`,
// qwen-image-21-model-config's) agrees on what a schedule is.
//
// A schedule is two or more finite sigmas, strictly falling from at most
// 1 to EXACTLY 0. A list that does not end at 0 is refused, never
// completed: in ComfyUI such a list is a partial denoise (SplitSigmas'
// first half), so appending the 0 would add a step to clean that the
// list did not ask for.
//
// Header-only, no genai dependency: a stage that must stay
// backend-agnostic includes it as it includes spec-keys.h. Not installed.

#include <cmath>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/vpipe-format.h"

namespace vpipe {
namespace genai {

// True for a schedule as run; else false with the reason.
inline bool
sigmas_as_run_ok(const std::vector<double>& s, std::string* why = nullptr)
{
  auto no = [&](std::string m) {
    if (why != nullptr) { *why = std::move(m); }
    return false;
  };
  if (s.size() < 2) {
    return no(fmt("{} sigma(s): a schedule needs a start and the "
                  "terminal 0", s.size())());
  }
  for (std::size_t i = 0; i < s.size(); ++i) {
    if (!std::isfinite(s[i]) || s[i] < 0.0) {
      return no(fmt("sigma {} is {}", i, s[i])());
    }
    if (i > 0 && !(s[i] < s[i - 1])) {
      return no(fmt("sigma {} ({}) is not below sigma {} ({}); the "
                    "list must fall strictly", i, s[i], i - 1, s[i - 1])());
    }
  }
  if (s.front() > 1.0) {
    return no(fmt("the first sigma is {}; at most 1", s.front())());
  }
  if (s.back() != 0.0) {
    return no(fmt("the last sigma is {}; a schedule ends at exactly 0 "
                  "(a list without it is a partial denoise, not taken)",
                  s.back())());
  }
  return true;
}

// A schedule as a graph writes it -- "1, 0.9844, ..., 0", commas,
// semicolons or whitespace between, an optional [ ] around it (ComfyUI's
// SIGMAS pasted) -- into `out`, checked by sigmas_as_run_ok(). False
// with the reason, and `out` empty, when a token is not a number or the
// list is not a schedule.
inline bool
parse_sigmas_as_run(std::string_view text, std::vector<double>* out,
                    std::string* why = nullptr)
{
  out->clear();
  std::string t(text);
  for (char& ch : t) {
    if (ch == '[' || ch == ']' || ch == ',' || ch == ';') { ch = ' '; }
  }
  const char* p = t.c_str();
  for (;;) {
    while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') { ++p; }
    if (*p == '\0') { break; }
    char* end = nullptr;
    const double v = std::strtod(p, &end);
    const bool sep = end != p && (*end == '\0' || *end == ' ' ||
                                  *end == '\t' || *end == '\n' ||
                                  *end == '\r');
    if (!sep) {
      if (why != nullptr) {
        // The token alone: up to the next separator.
        std::size_t n = 0;
        while (p[n] != '\0' && p[n] != ' ' && p[n] != '\t' &&
               p[n] != '\n' && p[n] != '\r') {
          ++n;
        }
        *why = fmt("'{}' is not a number", std::string(p, n))();
      }
      out->clear();
      return false;
    }
    out->push_back(v);
    p = end;
  }
  if (!sigmas_as_run_ok(*out, why)) {
    out->clear();
    return false;
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_SIGMAS_AS_RUN_H
