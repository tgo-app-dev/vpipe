#include "generative-models/ace-music/ace-music-params.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"

#include <cmath>
#include <filesystem>

namespace vpipe::genai::ace_music {

namespace {

bool
real_(const FlexData& v, double* out)
{
  if (!v.is_int() && !v.is_real()) { return false; }
  *out = v.as_real(0.0);
  return std::isfinite(*out);
}

// One stage's sampler, "<stage>_temperature" / "_top_k" / "_top_p".
bool
sampling_(const FlexData::ConstObjectView& o, const char* stage, LmSampling* s,
          std::string* err)
{
  const std::string p(stage);
  auto key = [&](const char* k) { return p + "_" + k; };
  double v = 0;
  if (o.contains(key("temperature"))) {
    if (!real_(o.at(key("temperature")), &v) || v < 0.05 || v > 2.0) {
      *err = fmt("{} must be from 0.05 to 2", key("temperature"))();
      return false;
    }
    s->temperature = v;
  }
  if (o.contains(key("top_k"))) {
    const FlexData x = o.at(key("top_k"));
    if (!x.is_int() || x.as_int() < 1 || x.as_int() > 1000) {
      *err = fmt("{} must be an integer from 1 to 1000", key("top_k"))();
      return false;
    }
    s->top_k = (int)x.as_int();
  }
  if (o.contains(key("top_p"))) {
    if (!real_(o.at(key("top_p")), &v) || v < 0.01 || v > 1.0) {
      *err = fmt("{} must be from 0.01 to 1", key("top_p"))();
      return false;
    }
    s->top_p = v;
  }
  return true;
}

}  // namespace

const std::vector<const char*>&
Params::keys()
{
  static const std::vector<const char*> k = {
      "lm", "loop_depth", "score",
      "plan_temperature", "plan_top_k", "plan_top_p",
      "score_temperature", "score_top_k", "score_top_p",
      "music_temperature", "music_top_k", "music_top_p",
      "steps", "redo", "fixed_window", "streaming", "language", "drafter",
      "draft_acceptance"};
  return k;
}

bool
Params::from_flex(const FlexData& fd, Params* out, std::string* err)
{
  Params p;
  std::string e;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (fd.is_null()) {
    *out = p;
    return true;
  }
  if (!fd.is_object()) { return fail("the model config is not an object"); }
  const FlexData::ConstObjectView o = fd.as_object();
  if (o.contains("lm")) {
    const std::string v(o.at("lm").as_string(""));
    bool known = false;
    for (const char* f : kLmFolders) { known = known || v == f; }
    if (!known) {
      return fail(fmt("lm '{}' is not one of lm, lm-mlx-8bit, lm-mlx-4bit",
                      v)());
    }
    p.lm = v;
  }
  if (o.contains("loop_depth")) {
    const FlexData v = o.at("loop_depth");
    if (!v.is_int() || v.as_int() < 1 || v.as_int() > 3) {
      return fail("loop_depth must be 1, 2 or 3");
    }
    p.depth = (int)v.as_int();
  }
  if (o.contains("score")) {
    const FlexData v = o.at("score");
    if (!v.is_bool()) { return fail("score must be true or false"); }
    p.score = v.as_bool() ? 1 : 0;
  }
  if (!sampling_(o, "plan", &p.sampling.plan, &e) ||
      !sampling_(o, "score", &p.sampling.abc, &e) ||
      !sampling_(o, "music", &p.sampling.music, &e)) {
    return fail(e);
  }
  if (o.contains("steps")) {
    const FlexData v = o.at("steps");
    if (!v.is_int() || v.as_int() < 1 || v.as_int() > 100) {
      return fail("steps must be an integer from 1 to 100");
    }
    p.steps = (int)v.as_int();
  }
  if (o.contains("redo")) {
    const FlexData v = o.at("redo");
    const std::int64_t r = v.is_int() ? v.as_int() : -1;
    if (r != 12 && r != 16 && r != 32) {
      return fail("redo must be 12, 16 or 32");
    }
    p.redo = (int)r;
  }
  for (const char* k : {"fixed_window", "streaming"}) {
    if (!o.contains(k)) { continue; }
    const FlexData v = o.at(k);
    if (!v.is_bool()) { return fail(fmt("{} must be true or false", k)()); }
    (k[0] == 'f' ? p.fixed_window : p.streaming) = v.as_bool();
  }
  if (o.contains("language")) {
    const FlexData v = o.at("language");
    if (!v.is_string()) { return fail("language must be a string"); }
    p.language = std::string(v.as_string(""));
  }
  if (o.contains("drafter")) {
    const FlexData v = o.at("drafter");
    const std::string d(v.is_string() ? v.as_string("") : "");
    if (d != "auto" && d != "on" && d != "off") {
      return fail("drafter must be auto, on or off");
    }
    p.drafter = d == "auto" ? -1 : d == "on" ? 1 : 0;
  }
  if (o.contains("draft_acceptance")) {
    const FlexData v = o.at("draft_acceptance");
    const std::string d(v.is_string() ? v.as_string("") : "");
    if (d != "rejection" && d != "exact") {
      return fail("draft_acceptance must be rejection or exact");
    }
    p.draft_exact = d == "exact";
  }
  *out = std::move(p);
  return true;
}

std::string
choose_lm_folder(const std::string& root, const std::string& asked,
                 std::size_t ram, std::string* note)
{
  namespace fs = std::filesystem;
  auto installed = [&](const std::string& f) {
    std::error_code ec;
    const fs::path d = fs::path(root) / f;
    return fs::is_regular_file(d / "config.json", ec) &&
           fs::is_regular_file(d / "tokenizer.json", ec);
  };
  if (!asked.empty() && installed(asked)) { return asked; }
  const std::string pref = ram >= (32ull << 30) ? "lm-mlx-8bit"
                                                : "lm-mlx-4bit";
  std::string pick;
  if (installed(pref)) {
    pick = pref;
  } else {
    for (const char* f : kLmFolders) {
      if (installed(f)) {
        pick = f;
        break;
      }
    }
  }
  if (note != nullptr && !asked.empty() && !pick.empty()) {
    *note = fmt("lm '{}' is not installed under '{}'; taking '{}'", asked,
                root, pick)();
  }
  return pick;
}

}  // namespace vpipe::genai::ace_music
