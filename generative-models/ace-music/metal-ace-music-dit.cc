#include "generative-models/ace-music/metal-ace-music-dit.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/kernel-contract.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/tokenizer.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <regex>
#include <unistd.h>

// The sampler is the reference's float32 arithmetic, product by product:
// no fused multiply-adds.
#pragma clang fp contract(off)

namespace vpipe::genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::FunctionConstants;
using metal_compute::SharedBuffer;
using metal_compute::contract::SteelAttnParams;

namespace {

constexpr std::size_t kPage = 16384;

std::size_t
page_(std::size_t b)
{
  return (std::max<std::size_t>(b, 1) + kPage - 1) / kPage * kPage;
}

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

std::string
strip_(const std::string& s)
{
  const char* ws = " \t\n\r\f\v";
  const std::size_t a = s.find_first_not_of(ws);
  if (a == std::string::npos) { return ""; }
  const std::size_t b = s.find_last_not_of(ws);
  return s.substr(a, b - a + 1);
}

// torch.linspace(start, end, steps) in float32, as its CPU kernel forms
// each point (the first half from the start, the second from the end).
std::vector<float>
linspace_(float start, float end, int steps)
{
  std::vector<float> v((std::size_t)std::max(steps, 0));
  if (steps == 1) { v[0] = start; }
  if (steps < 2) { return v; }
  const float step = (end - start) / (float)(steps - 1);
  const int halfway = steps / 2;
  for (int i = 0; i < steps; ++i) {
    v[(std::size_t)i] = i < halfway ? start + step * (float)i
                                    : end - step * (float)(steps - i - 1);
  }
  return v;
}

// The flow's time nodes: shift u / (1 + (shift - 1) u) over linspace(1, 0).
std::vector<float>
euler_times_(int steps, float shift)
{
  std::vector<float> u = linspace_(1.0f, 0.0f, steps + 1);
  for (float& x : u) { x = shift * x / (1.0f + (shift - 1.0f) * x); }
  return u;
}

// The ab3 weights: Lagrange basis over `nodes`, averaged at the two
// Gauss points of [end, start] (double, as the reference's Python).
std::vector<double>
ab_weights_(const std::vector<double>& nodes, double start, double end)
{
  const double middle = (start + end) / 2, half = (start - end) / 2;
  const double pts[2] = {middle - half / std::sqrt(3.0),
                         middle + half / std::sqrt(3.0)};
  std::vector<double> w(nodes.size());
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    double s = 0;
    for (double x : pts) {
      double v = 1.0;
      for (std::size_t o = 0; o < nodes.size(); ++o) {
        if (o != i) { v *= (x - nodes[o]) / (nodes[i] - nodes[o]); }
      }
      s += v;
    }
    w[i] = s / 2;
  }
  return w;
}

std::size_t
elt_bytes_(const MetalAceMusicDit::Config& c)
{
  (void)c;
  return 2;
}

}  // namespace

// ======================================================================
// conditions

namespace ace_music {

namespace {

std::string
meta_text_(const std::string& v)
{
  const std::string t = strip_(v);
  if (t.empty() || t == "-1" || t == "None" || t == "none" ||
      t == "null" || t == "N/A") {
    return "N/A";
  }
  return t;
}

}  // namespace

std::string
caption_prompt(const std::string& caption, const Metas& m)
{
  std::string ts = meta_text_(m.timesignature);
  if (ts != "N/A") {
    const std::string tag = "time signature";
    std::string r;
    for (std::size_t i = 0; i < ts.size();) {
      if (ts.compare(i, tag.size(), tag) == 0) {
        i += tag.size();
      } else {
        r += ts[i++];
      }
    }
    ts = strip_(r);
    if (ts.empty()) { ts = "N/A"; }
  }
  const long dur = (long)std::ceil(m.duration_seconds);
  const std::string meta = "- bpm: " + meta_text_(m.bpm) +
                           "\n- timesignature: " + ts +
                           "\n- keyscale: " + meta_text_(m.keyscale) +
                           "\n- duration: " + std::to_string(dur) +
                           " seconds\n";
  return "# Instruction\nGenerate audio semantic tokens based on the given "
         "conditions:\n\n# Caption\n" +
         caption + "\n\n# Metas\n" + meta + "<|endoftext|>\n";
}

std::string
lyric_prompt(const std::string& language, const std::string& lyrics)
{
  return "# Languages\n" + language + "\n\n# Lyric\n" + lyrics +
         "<|endoftext|>\n";
}

bool
dit_language(const std::string& planned, const std::string& lyrics,
             std::string* out, std::string* err)
{
  static const std::regex tags(R"(\[[^\]]*\])");
  const std::string words = strip_(std::regex_replace(lyrics, tags, " "));
  if (words.empty()) {
    *out = "zxx";
    return true;
  }
  const std::string first = strip_(planned.substr(0, planned.find(',')));
  if (!first.empty() && first != "unknown" && first != "und" &&
      first != "zxx" && first != "None" && first != "none" &&
      first != "null" && first != "N/A") {
    *out = first;
    return true;
  }
  return fail_(err, "the lyrics' language must be given: the reference "
                    "asks py3langid when the plan names none, which is "
                    "not ported");
}

std::string
song_language(const std::string& given, const std::string& planned,
              const std::string& lyrics, std::string* note)
{
  if (note != nullptr) { note->clear(); }
  std::string z;
  if (dit_language("", lyrics, &z, nullptr) && z == "zxx") { return z; }
  if (!given.empty()) { return given; }
  std::string out;
  if (dit_language(planned, lyrics, &out, nullptr)) { return out; }
  if (note != nullptr) {
    *note = "the lyrics' language was neither given nor planned; sung as "
            "\"en\" (the reference asks py3langid, which is not ported) "
            "-- set `language` (the prompt beat's or "
            "ace-music-model-config's) for another";
  }
  return "en";
}

std::vector<std::int32_t>
tokenize(const Tokenizer& tok, const std::string& text, int max_ids)
{
  constexpr std::size_t kMaxAdded = 64;
  std::vector<std::int32_t> out;
  const std::string_view t(text);
  std::size_t done = 0, i = 0;
  while (i < t.size()) {
    const std::size_t lt = t.find('<', i);
    if (lt == std::string_view::npos) { break; }
    std::size_t best = 0;
    std::int32_t best_id = -1;
    for (std::size_t j = lt + 1; j < t.size() && j - lt < kMaxAdded; ++j) {
      if (t[j] != '>') { continue; }
      const std::int32_t id = tok.special_token_id(t.substr(lt, j - lt + 1));
      if (id >= 0) {
        best = j - lt + 1;
        best_id = id;
      }
    }
    if (best_id < 0) {
      i = lt + 1;
      continue;
    }
    if (lt > done) {
      const auto ids = tok.encode(t.substr(done, lt - done));
      out.insert(out.end(), ids.begin(), ids.end());
    }
    out.push_back(best_id);
    done = i = lt + best;
  }
  if (done < t.size()) {
    const auto ids = tok.encode(t.substr(done));
    out.insert(out.end(), ids.begin(), ids.end());
  }
  if (max_ids > 0 && (int)out.size() > max_ids) {
    out.resize((std::size_t)max_ids);
  }
  return out;
}

bool
DitTimeline::next_window(int available, bool closed, DitWindow* out) const
{
  const int previous = _latent;
  if (available <= previous) { return false; }
  const int overlap = std::min(previous, kContext);
  int target;
  if (_fixed) {
    target = previous - overlap + kWindow;
  } else {
    target = (previous != 0 || _retake) ? previous + kHop : kContext;
  }
  if (!closed && available < target) { return false; }
  const int end = std::min(available, target);
  out->start = previous - overlap;
  out->end = end;
  out->overlap = overlap;
  out->redo = _retake ? 0 : std::min(overlap, _redo);
  out->final = closed && end == available;
  return true;
}

}  // namespace ace_music

// ======================================================================
// config, sizes

std::string
MetalAceMusicDit::dit_dir(const std::string& root)
{
  namespace fs = std::filesystem;
  for (const fs::path& d : {fs::path(root) / "dit", fs::path(root)}) {
    std::error_code ec;
    if (fs::is_regular_file(d / "config.json", ec) &&
        fs::is_regular_file(d / "weights.safetensors", ec)) {
      std::ifstream in(d / "config.json");
      try {
        const FlexData fd = FlexData::from_json(in);
        if (fd.is_object() && fd.as_object().contains("tower")) {
          return d.string();
        }
      } catch (...) {
      }
    }
  }
  return "";
}

namespace {

bool
stack_from_(const FlexData& fd, MetalAceMusicDit::Stack* s,
            std::string* err, const char* what)
{
  if (!fd.is_object()) {
    return fail_(err, std::string("config.json: no ") + what);
  }
  const auto o = fd.as_object();
  auto geti = [&](const char* k, int v) {
    return o.contains(k) ? (int)o.at(k).as_int(v) : v;
  };
  s->hidden = geti("hidden_size", 0);
  s->inter = geti("intermediate_size", 0);
  s->layers = geti("num_hidden_layers", 24);
  s->heads = geti("num_attention_heads", 8);
  s->kv_heads = geti("num_key_value_heads", 2);
  s->head_dim = geti("head_dim", 256);
  s->gdn_k_heads = geti("linear_num_key_heads", 16);
  s->gdn_v_heads = geti("linear_num_value_heads", 16);
  s->gdn_dk = geti("linear_key_head_dim", 128);
  s->gdn_dv = geti("linear_value_head_dim", 128);
  s->conv = geti("linear_conv_kernel_dim", 4);
  s->full_every = geti("full_attention_interval", 4);
  if (o.contains("rms_norm_eps")) {
    s->eps = (float)o.at("rms_norm_eps").as_real(1e-6);
  }
  double partial = 0.25;
  if (o.contains("rope_parameters") && o.at("rope_parameters").is_object()) {
    const FlexData rp = o.at("rope_parameters");
    const auto r = rp.as_object();
    if (r.contains("rope_theta")) {
      s->rope_theta = (float)r.at("rope_theta").as_real(1e7);
    }
    if (r.contains("partial_rotary_factor")) {
      partial = r.at("partial_rotary_factor").as_real(0.25);
    }
  }
  s->rot = (int)std::lround(s->head_dim * partial);
  // What the kernels assume (ace_music_dit.metal and the GDN step).
  if (s->hidden <= 0 || s->inter <= 0 || s->hidden % 256 != 0 ||
      s->head_dim != 256 || s->heads * s->head_dim != 2048 ||
      s->heads % s->kv_heads != 0 || s->gdn_dk != 128 ||
      s->gdn_dv != 128 || s->gdn_k_heads != s->gdn_v_heads ||
      s->gdn_v_heads * s->gdn_dv != 2048 || s->conv < 2 || s->conv > 8 ||
      s->rot <= 0 || s->rot % 64 != 0 || s->full_every < 1) {
    return fail_(err, std::string("config.json: the ") + what +
                          " is not the shape this port runs");
  }
  return true;
}

}  // namespace

bool
MetalAceMusicDit::config_from_dir(const std::string& dir, Config* out,
                                  std::string* err)
{
  Config c;
  std::ifstream in(std::filesystem::path(dir) / "config.json");
  if (!in) { return fail_(err, "no config.json in " + dir); }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (const std::exception& e) {
    return fail_(err, std::string("config.json: ") + e.what());
  }
  if (!fd.is_object()) { return fail_(err, "config.json: not an object"); }
  const auto o = fd.as_object();
  if (!o.contains("tower") || !o.contains("text_tower")) {
    return fail_(err, "config.json: no tower / text_tower");
  }
  if (!stack_from_(o.at("tower"), &c.backbone, err, "backbone")) {
    return false;
  }
  if (!stack_from_(o.at("text_tower"), &c.text, err, "text tower")) {
    return false;
  }
  {
    const FlexData tt = o.at("text_tower");
    const auto t = tt.as_object();
    if (t.contains("vocab_size")) {
      c.vocab = (int)t.at("vocab_size").as_int(c.vocab);
    }
  }
  if (o.contains("sampler") && o.at("sampler").is_object()) {
    const FlexData sd = o.at("sampler");
    const auto sp = sd.as_object();
    if (sp.contains("shift")) {
      c.shift = (float)sp.at("shift").as_real(1.0);
    }
  }
  if (c.backbone.hidden != 2048) {
    return fail_(err, "config.json: a backbone of hidden 2048 is what the "
                      "flow's heads are");
  }
  // Table sizes off the checkpoint.
  const auto wo = MetalLlamaWeights::open_model(dir);
  if (!wo.has_value()) {
    return fail_(err, "cannot open the DiT's weights in " + dir);
  }
  const auto rows_of = [&](const char* name, int* dst, int axis) {
    const auto* i = wo->info(name);
    if (i == nullptr || (int)i->shape.size() <= axis) { return false; }
    *dst = (int)i->shape[(std::size_t)axis];
    return true;
  };
  if (!rows_of("model.embeddings.ace_music_token_embed.weight",
               &c.music_codes, 0) ||
      !rows_of("model.embeddings.ace_music_token_embed.weight",
               &c.music_dim, 1) ||
      !rows_of("model.embeddings.time_embed.weight", &c.time_marks, 0) ||
      !rows_of("model.flow_head.weight", &c.latent, 0) ||
      !rows_of("silence_latents", &c.silence_rows, 1) ||
      !rows_of("prompt_encoder.embed_tokens.weight", &c.vocab, 0)) {
    return fail_(err, "the DiT's checkpoint lacks a table this port reads");
  }
  *out = c;
  return true;
}

void
MetalAceMusicDit::stack_sizes_(const Config& c, const Stack& s,
                               bool backbone, std::vector<std::size_t>* v)
{
  const std::size_t e = elt_bytes_(c);
  const std::size_t H = (std::size_t)s.hidden, I = (std::size_t)s.inter;
  const std::size_t qcols =
      (std::size_t)s.heads * s.head_dim * 2 +
      (std::size_t)2 * s.kv_heads * s.head_dim;
  const std::size_t ao = (std::size_t)s.heads * s.head_dim;
  const std::size_t kd = (std::size_t)s.gdn_k_heads * s.gdn_dk;
  const std::size_t vd = (std::size_t)s.gdn_v_heads * s.gdn_dv;
  const std::size_t gcols = 2 * kd + vd + vd + 2 * (std::size_t)s.gdn_v_heads;
  for (int i = 0; i < s.layers; ++i) {
    v->push_back(H * e);
    v->push_back(H * e);
    // A backbone block projection as its tier holds it (proj_bytes: the
    // 16-bit weight off a holding tier).
    auto pb = [&](std::size_t n, std::size_t k) -> std::size_t {
      return backbone && c.i8_tier >= 0
                 ? (std::size_t)relayvsr::proj_bytes((int)n, (int)k,
                                                     c.i8_tier)
                 : n * k * e;
    };
    if (s.is_full(i)) {
      v->push_back(pb(qcols, H));
      v->push_back(pb(H, ao));
      v->push_back((std::size_t)s.head_dim * e);
      v->push_back((std::size_t)s.head_dim * e);
    } else {
      v->push_back(pb(gcols, H));
      v->push_back(pb(H, vd));
      v->push_back((2 * kd + vd) * (std::size_t)s.conv * e);
      v->push_back((std::size_t)s.gdn_v_heads * 4);
      v->push_back((std::size_t)s.gdn_v_heads * 4);
      v->push_back((std::size_t)s.gdn_dv * e);
    }
    v->push_back(pb(2 * I, H));
    v->push_back(pb(H, I));
    if (backbone && i >= c.refiner_from) {
      const std::size_t w = s.is_full(i) ? ao : kd;
      v->push_back((std::size_t)c.refiner_keys * w * e);
      v->push_back((std::size_t)c.refiner_keys * w * e);
      v->push_back(4);
    }
  }
  v->push_back(H * e);
}

std::uint64_t
MetalAceMusicDit::held_bytes(const Config& c, unsigned parts)
{
  std::vector<std::size_t> v;
  if ((parts & kTowers) != 0) {
    stack_sizes_(c, c.text, false, &v);
    stack_sizes_(c, c.text, false, &v);
  }
  if ((parts & kBackbone) != 0) {
    stack_sizes_(c, c.backbone, true, &v);
    const std::size_t e = elt_bytes_(c);
    const std::size_t D = (std::size_t)c.backbone.hidden;
    const std::size_t Z = (std::size_t)c.latent;
    const std::size_t T = (std::size_t)c.text.hidden;
    for (std::size_t x :
         {D * Z * e + D * e,              // target_proj
          D * Z * e + D * e,              // src_proj
          D * T * e + D * e,              // prompt_proj
          D * T * e + D * e,              // lyric_proj
          D * 4 * D * e + D * e,          // proj_in
          D * (std::size_t)c.music_dim * e,  // ace_music_token_proj
          D * 256 * e + D * e,            // t_embed.mlp.0
          D * D * e + D * e,              // t_embed.mlp.2
          D * D * e + D * e,              // proj_out
          Z * D * e + Z * e,              // flow_head
          2 * D * e,                      // mask_embed
          (std::size_t)c.time_marks * D * e,
          (std::size_t)c.music_codes * c.music_dim * e,
          D * e,                          // the vocal null token
          (std::size_t)c.silence_rows * Z * 4}) {  // silence (host)
      v.push_back(x);
    }
  }
  std::uint64_t t = 0;
  for (std::size_t x : v) { t += x; }
  return t;
}

std::vector<std::size_t>
MetalAceMusicDit::scratch_sizes_(const Config& c, const Stack& s, int rows,
                                 bool backbone)
{
  const std::size_t e = elt_bytes_(c);
  const std::size_t R = (std::size_t)std::max(rows, 1);
  const std::size_t H = (std::size_t)s.hidden;
  const std::size_t kd = (std::size_t)s.gdn_k_heads * s.gdn_dk;
  const std::size_t vd = (std::size_t)s.gdn_v_heads * s.gdn_dv;
  const std::size_t ao = (std::size_t)s.heads * s.head_dim;
  const std::size_t qcols =
      ao * 2 + (std::size_t)2 * s.kv_heads * s.head_dim;
  const std::size_t gcols = 2 * kd + vd + vd + 2 * (std::size_t)s.gdn_v_heads;
  const std::size_t fcols =
      std::max({qcols, gcols, 2 * (std::size_t)s.inter});
  const std::size_t qn = std::max(ao, vd);
  const std::size_t yc = std::max({ao, vd, (std::size_t)s.inter});
  const std::size_t st = (std::size_t)s.gdn_v_heads * s.gdn_dv * s.gdn_dk * 4;
  return {
      page_(R * H * e),                                  // h
      page_(R * H * e),                                  // n
      page_(R * fcols * e),                              // f
      page_(R * (2 * kd + vd) * e),                      // cv
      page_(R * qn * e),                                 // qn
      page_(R * yc * e),                                 // y
      page_(R * H * e),                                  // mix
      page_(backbone ? R * std::max(ao, kd) * e : 0),    // u
      page_(R * (std::size_t)s.gdn_v_heads * 4),         // decay
      page_(R * (std::size_t)s.gdn_v_heads * 4),         // beta
      page_(st),                                         // st0
      page_(st),                                         // st1
      page_((std::size_t)(s.conv - 1) * (2 * kd + vd) * e),  // cst
      page_(R * (std::size_t)(s.rot / 2) * 4),           // cos
      page_(R * (std::size_t)(s.rot / 2) * 4),           // sin
      page_(sizeof(SteelAttnParams)),                    // prm
  };
}

std::uint64_t
MetalAceMusicDit::tower_scratch_bytes(const Config& c, int ids)
{
  std::uint64_t t = 0;
  for (std::size_t x : scratch_sizes_(c, c.text, ids, false)) { t += x; }
  t += page_((std::size_t)std::max(ids, 1) * c.text.hidden *
             elt_bytes_(c));
  return t;
}

namespace {

std::vector<std::size_t>
window_sizes_(const MetalAceMusicDit::Config& c, int text_rows, int frames)
{
  const std::size_t e = 2;
  const std::size_t D = (std::size_t)c.backbone.hidden;
  const std::size_t F = (std::size_t)std::max(frames, 1);
  const std::size_t Z = (std::size_t)c.latent;
  return {
      page_(((std::size_t)text_rows + 1) * D * e),   // _pre
      page_(F * 4 * D * e),                          // _cat
      page_(F * D * e),                              // _music
      page_(256 * e),                                // _t_in
      page_(D * e),                                  // _t_mid
      page_(F * Z * e),                              // _val
      page_(F * std::max(D, (std::size_t)c.music_dim) * e),  // _tgt
      page_(F * Z * e),                              // _vel
      page_(3 * F * 4),                              // _ids
  };
}

}  // namespace

std::uint64_t
MetalAceMusicDit::window_scratch_bytes(const Config& c, int text_rows,
                                       int frames)
{
  std::uint64_t t = 0;
  for (std::size_t x :
       scratch_sizes_(c, c.backbone, text_rows + 2 + frames, true)) {
    t += x;
  }
  for (std::size_t x : window_sizes_(c, text_rows, frames)) { t += x; }
  return t + accel_bytes(c, text_rows + 2 + frames);
}

std::uint64_t
MetalAceMusicDit::accel_bytes(const Config& c, int rows)
{
  const Stack& s = c.backbone;
  std::uint64_t b = 0;
  if (c.i8_tier >= 0) {
    const int H = s.hidden;
    const int kd = s.gdn_k_heads * s.gdn_dk, vd = s.gdn_v_heads * s.gdn_dv;
    const int ao = s.heads * s.head_dim;
    b += relayvsr::Ops::i8_scratch_bytes(
        c.i8_tier, c.autotune, rows,
        {{ao * 2 + 2 * s.kv_heads * s.head_dim, H},
         {H, ao},
         {2 * kd + 2 * vd + 2 * s.gdn_v_heads, H},
         {H, vd},
         {2 * s.inter, H},
         {H, s.inter}});
  }
  if (c.sage_mode() > 0) {
    // Each buffer the prologue makes is a device allocation of its own: a
    // page apiece over the figure.
    b += MetalSageAttention::scratch_bytes(s.heads, s.kv_heads, rows, rows,
                                           s.head_dim, 64, 32,
                                           c.sage_mode() == 2) +
         10u * 16384u;
  }
  return b;
}

int
MetalAceMusicDit::i8_tier() const noexcept
{
  return _cfg.i8_tier;
}

long
MetalAceMusicDit::i8_gemms() const noexcept
{
  const Elt& e = _e[_cfg.bf16 ? 1 : 0];
  return e.ops ? e.ops->i8_gemms() : 0;
}

bool
MetalAceMusicDit::reserve_accel_(int rows, std::string* err)
{
  // With no command buffer in flight: the int8 context's tuning of the
  // shapes it met, then both scratches at the window's rows.
  relayvsr::Ops& ops = *_e[_cfg.bf16 ? 1 : 0].ops;
  if (ops.i8_tier() >= 0) {
    ops.tune_pending();
    const Stack& s = _cfg.backbone;
    const int H = s.hidden;
    const int kd = s.gdn_k_heads * s.gdn_dk, vd = s.gdn_v_heads * s.gdn_dv;
    const int ao = s.heads * s.head_dim;
    const int tier = ops.i8_tier();
    int ka = 0, wn = 0, wk = 0;
    std::int64_t wmax = 0;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {ao * 2 + 2 * s.kv_heads * s.head_dim, H},
             {H, ao},
             {2 * kd + 2 * vd + 2 * s.gdn_v_heads, H},
             {H, vd},
             {2 * s.inter, H},
             {H, s.inter}}) {
      const bool held = relayvsr::held_group(k, tier) != 0;
      const bool acc = !held && k >= 1024;
      if (!held && !acc) { continue; }
      ka = std::max(ka, k);
      if (acc && (std::int64_t)n * k > wmax) {
        wmax = (std::int64_t)n * k;
        wn = n;
        wk = k;
      }
    }
    if (ka > 0 && !ops.reserve_i8(rows, ka, wn, wk)) {
      return fail_(err, "ace-music dit: the int8 GEMMs' scratch did not "
                        "allocate");
    }
  }
  if (_sage) {
    const Stack& s = _cfg.backbone;
    const bool pv8 = _sage->pv8_for(_sage_cfg);
    std::string serr;
    _sage->reserve_pv8(pv8);
    if (!_sage->reserve(s.heads, s.kv_heads, rows, rows, s.head_dim, 64,
                        32, pv8, &serr)) {
      return fail_(err, "ace-music dit: SageAttention's scratch did not "
                        "allocate: " + serr);
    }
  }
  return true;
}

std::uint64_t
MetalAceMusicDit::window_host_bytes(int frames)
{
  // generate(): source, initial, x0, eps, state, value, the velocity, two
  // more in the history, the increment, the half step's pair (padded
  // rows of 128 f32 each), the result; codes and mask (int32).
  const std::uint64_t P = (std::uint64_t)frames + 1;
  return 13 * P * 128 * 4 + 2 * P * 4;
}

// ======================================================================
// load

MetalAceMusicDit::~MetalAceMusicDit() = default;

std::unique_ptr<MetalAceMusicDit>
MetalAceMusicDit::load(std::shared_ptr<WeightSet> ws,
                       metal_compute::MetalCompute* mc, const Config& cfg,
                       unsigned parts, std::string* err)
{
  if (!ws || mc == nullptr) {
    fail_(err, "ace-music dit: no weights or no GPU");
    return nullptr;
  }
  std::unique_ptr<MetalAceMusicDit> m(new MetalAceMusicDit());
  m->_cfg = cfg;
  m->_ws = std::move(ws);
  m->_mc = mc;
  m->_parts = parts & kAll;
  if (!m->init_(m->_parts, err)) { return nullptr; }
  return m;
}

bool
MetalAceMusicDit::load_elt_(bool bf, std::string* err)
{
  Elt& e = _e[bf ? 1 : 0];
  if (e.loaded) { return true; }
  e.ops = std::make_unique<relayvsr::Ops>();
  if (!e.ops->load(_mc, bf, err)) { return false; }
  e.ops->set_flops(&_flops);
  e.lib = _mc->load_library(bf ? "ace_music_dit_bf16" : "ace_music_dit");
  e.lib_gdn = _mc->load_library(bf ? "qwen3_5_gated_delta_bf16"
                                   : "qwen3_5_gated_delta");
  struct F {
    ComputeFunction* fn;
    metal_compute::ComputeLibrary* lib;
    const char* name;
  };
  for (const F& f : {F{&e.fn_rms, &e.lib, "acd_rms_norm"},
                     F{&e.fn_add_rms, &e.lib, "acd_add_rms"},
                     F{&e.fn_attn_qk, &e.lib, "acd_attn_qk"},
                     F{&e.fn_attn_gate, &e.lib, "acd_attn_gate"},
                     F{&e.fn_gdn_qk, &e.lib, "acd_gdn_qk"},
                     F{&e.fn_gated_norm, &e.lib, "acd_gdn_gated_norm"},
                     F{&e.fn_swiglu, &e.lib, "acd_swiglu"},
                     F{&e.fn_silu, &e.lib, "acd_silu"},
                     F{&e.fn_add, &e.lib, "acd_add"},
                     F{&e.fn_copy, &e.lib, "acd_copy_rows"},
                     F{&e.fn_refiner, &e.lib, "acd_refiner"},
                     F{&e.fn_normal, &e.lib, "acd_mlx_normal"},
                     F{&e.fn_conv, &e.lib_gdn,
                       "qwen3_5_gdn_conv1d_silu_rows_f16"},
                     F{&e.fn_step, &e.lib_gdn,
                       "qwen3_5_gated_delta_step_ndv4_f16"}}) {
    *f.fn = f.lib->function(f.name);
    if (!f.fn->valid()) {
      return fail_(err, std::string("ace-music dit: kernel ") + f.name +
                            " is missing");
    }
  }
  e.loaded = true;
  const bool was = _bf;
  _bf = bf;
  const bool ok = attn_fn_(false, 64).valid() && attn_fn_(true, 64).valid();
  _bf = was;
  if (!ok) {
    return fail_(err, "ace-music dit: the head-dim-256 attention kernel "
                      "is missing");
  }
  return true;
}

bool
MetalAceMusicDit::init_(unsigned parts, std::string* err)
{
  _lib_attn = _mc->load_library("attn_steel");
  _nax = _mc->supports_matrix_cores();
  if (_nax) { _lib_attn_nax = _mc->load_library("attn_steel_nax"); }
  // Each element type a stack runs in (MEASURED choices: Config::bf16).
  if ((parts & kBackbone) != 0 && !load_elt_(_cfg.bf16, err)) {
    return false;
  }
  // THE BACKBONE'S TIERS, before any projection loads (a holding tier
  // converts each as it loads). Declined -- no matrix cores, kernels
  // missing -- the tier reads -1 and the backbone stays 16-bit.
  if ((parts & kBackbone) != 0 && _cfg.i8_tier >= 0) {
    relayvsr::Ops& ops = *_e[_cfg.bf16 ? 1 : 0].ops;
    _cfg.i8_tier = ops.set_i8(_cfg.i8_tier, _cfg.autotune) ? ops.i8_tier()
                                                           : -1;
  } else {
    _cfg.i8_tier = -1;
  }
  if ((parts & kBackbone) != 0 && _cfg.sage_attn && _nax) {
    _sage_cfg.enabled = true;
    _sage_cfg.pv8 = _cfg.sage_pv8;
    _sage_cfg.pv8_all_rows = true;
    bool fatal = false;
    _sage = MetalSageAttention::load_for_model(_mc, _cfg.bf16, _sage_cfg,
                                               "ace-music dit", &fatal);
    if (fatal) {
      return fail_(err, "ace-music dit: SageAttention's kernels did not "
                        "load");
    }
    if (_sage && _cfg.backbone.head_dim > _sage->max_head_dim()) {
      // A host whose library predates the head-dim-256 quantizers.
      _sage.reset();
    }
    const bool was = _bf;
    _bf = _cfg.bf16;
    const int modes = !_sage ? 0 : _sage->pv8_for(_sage_cfg) ? 2 : 1;
    for (int r : {64, 65}) {
      if (_sage && !attn_fn_(false, r, modes).valid()) { _sage.reset(); }
    }
    _bf = was;
  }
  if (!_sage) {
    _cfg.sage_attn = false;
    _cfg.sage_pv8 = false;
  } else {
    _cfg.sage_pv8 = _sage->pv8_for(_sage_cfg);
  }
  if ((parts & kTowers) != 0 &&
      (!load_elt_(_cfg.tower_bf16[0], err) ||
       !load_elt_(_cfg.tower_bf16[1], err))) {
    return false;
  }
  if (!_e[0].loaded && !_e[1].loaded && !load_elt_(_cfg.bf16, err)) {
    return false;
  }
  _stream = _mc->make_command_stream();
  _file = (std::filesystem::path(_ws->dir()) / "weights.safetensors")
              .string();
  {
    const int fd = ::open(_file.c_str(), O_RDONLY);
    std::uint64_t hl = 0;
    const bool ok = fd >= 0 && ::pread(fd, &hl, 8, 0) == 8;
    if (fd >= 0) { ::close(fd); }
    if (!ok) { return fail_(err, "ace-music dit: cannot read " + _file); }
    _data0 = 8 + hl;
  }
  if ((parts & kTowers) != 0) {
    _bf = _cfg.tower_bf16[0];
    if (!load_stack_("prompt_encoder.transformer.",
                     "prompt_encoder.norm.weight", _cfg.text, false,
                     &_tower[0], err) ||
        !(_bf = _cfg.tower_bf16[1], true) ||
        !load_stack_("lyrics_encoder.transformer.",
                     "lyrics_encoder.norm.weight", _cfg.text, false,
                     &_tower[1], err)) {
      return false;
    }
  }
  if ((parts & kBackbone) != 0) {
    _bf = _cfg.bf16;
    if (!load_stack_("model.transformer.", "model.final_norm.weight",
                     _cfg.backbone, true, &_back, err)) {
      return false;
    }
    const int D = _cfg.backbone.hidden, Z = _cfg.latent;
    const int T = _cfg.text.hidden;
    _target = lin_("model.target_proj.weight", "model.target_proj.bias", D,
                   Z);
    _src = lin_("model.src_proj.weight", "model.src_proj.bias", D, Z);
    _prompt_p = lin_("model.prompt_proj.weight", "model.prompt_proj.bias",
                     D, T);
    _lyric_p = lin_("model.lyric_proj.weight", "model.lyric_proj.bias", D,
                    T);
    _proj_in = lin_("model.proj_in.weight", "model.proj_in.bias", D, 4 * D);
    _music_p = lin_("model.embeddings.ace_music_token_proj.weight", "", D,
                    _cfg.music_dim);
    _t0 = lin_("model.t_embed.mlp.0.weight", "model.t_embed.mlp.0.bias", D,
               256);
    _t2 = lin_("model.t_embed.mlp.2.weight", "model.t_embed.mlp.2.bias", D,
               D);
    _proj_out = lin_("model.proj_out.weight", "model.proj_out.bias", D, D,
                     true);
    _head = lin_("model.flow_head.weight", "model.flow_head.bias", Z, D);
    _mask_embed = elt_("model.embeddings.mask_embed.weight");
    _time_embed = elt_("model.embeddings.time_embed.weight");
    _music_embed = elt_("model.embeddings.ace_music_token_embed.weight");
    _vocal = elt_("model.vocal_ref_encoder.null_token");
    for (const Lin* l : {&_target, &_src, &_prompt_p, &_lyric_p, &_proj_in,
                         &_music_p, &_t0, &_t2, &_proj_out, &_head}) {
      if (l->w.empty()) {
        return fail_(err, "ace-music dit: a flow projection did not load");
      }
    }
    if (_mask_embed.empty() || _time_embed.empty() ||
        _music_embed.empty() || _vocal.empty()) {
      return fail_(err, "ace-music dit: an embedding table did not load");
    }
    std::vector<std::int64_t> shape;
    if (!relayvsr::read_f32(*_ws, _mc, "silence_latents", &_silence,
                            &shape) ||
        shape.size() != 3 || shape[2] != Z) {
      return fail_(err, "ace-music dit: silence_latents did not load");
    }
    _silence_rows = (int)shape[1];
  }
  return true;
}

metal_compute::SharedBuffer
MetalAceMusicDit::elt_(const std::string& name)
{
  return relayvsr::tensor_elt(*_ws, _mc, name, _bf, "ace-music-dit/");
}

metal_compute::SharedBuffer
MetalAceMusicDit::f32_(const std::string& name)
{
  return _ws->derived("ace-music-dit/f32/" + name, [&]() {
    std::vector<float> v;
    if (!relayvsr::read_f32(*_ws, _mc, name, &v)) { return SharedBuffer{}; }
    return relayvsr::upload_f32(_mc, v);
  });
}

MetalAceMusicDit::Lin
MetalAceMusicDit::lin_(const std::string& w, const std::string& b, int N,
                       int K, bool transpose)
{
  Lin l;
  l.n = N;
  l.k = K;
  if (!b.empty()) { l.b = elt_(b); }
  if (!transpose) {
    l.w = elt_(w);
  } else {
    const bool bf = _bf;
    l.w = _ws->derived(
        std::string("ace-music-dit/") + (bf ? "bf16" : "f16") + "/T/" + w,
        [&]() {
          relayvsr::RawTensor r;
          if (!relayvsr::read_raw(*_ws, _mc, w, &r) ||
              r.n != (std::size_t)N * K) {
            return SharedBuffer{};
          }
          SharedBuffer o = _mc->make_shared_buffer(r.n * 2);
          if (o.empty()) { return o; }
          auto* d = (std::uint16_t*)o.contents();
          // The stored [K, N] (conv [out, in, 1] read as F.linear(x, W.T))
          // as [N, K].
          for (int n = 0; n < N; ++n) {
            for (int k = 0; k < K; ++k) {
              const float v = r.at((std::size_t)k * N + n);
              d[(std::size_t)n * K + k] =
                  bf ? relayvsr::to_bf16(v) : relayvsr::to_f16(v);
            }
          }
          return o;
        });
  }
  return l;
}

MetalAceMusicDit::Lin
MetalAceMusicDit::fused_(const std::string& key,
                         const std::vector<std::string>& names, int K)
{
  const bool bf = _bf;
  Lin l;
  l.k = K;
  int N = 0;
  std::vector<int> rows;
  for (const std::string& nm : names) {
    const auto* i = _ws->src().info(nm);
    if (i == nullptr || i->shape.size() != 2 || i->shape[1] != K) {
      return Lin{};
    }
    rows.push_back((int)i->shape[0]);
    N += (int)i->shape[0];
  }
  l.n = N;
  l.w = _ws->derived(
      std::string("ace-music-dit/") + (bf ? "bf16" : "f16") + "/fused/" +
          key,
      [&]() { return fused_build_(names, N, K); });
  return l;
}

SharedBuffer
MetalAceMusicDit::fused_build_(const std::vector<std::string>& names,
                               int N, int K) const
{
  const bool bf = _bf;
  SharedBuffer o = _mc->make_shared_buffer((std::size_t)N * K * 2);
  if (o.empty()) { return o; }
  auto* d = (std::uint16_t*)o.contents();
  std::size_t at = 0;
  for (const std::string& nm : names) {
    relayvsr::RawTensor r;
    if (!relayvsr::read_raw(*_ws, _mc, nm, &r)) { return SharedBuffer{}; }
    if (at + r.n > (std::size_t)N * K) { return SharedBuffer{}; }
    if (r.kind == relayvsr::RawTensor::Kind::kBF16 && bf) {
      std::memcpy(d + at, r.buf.contents(), r.n * 2);
    } else {
      for (std::size_t i = 0; i < r.n; ++i) {
        const float v = r.at(i);
        d[at + i] = bf ? relayvsr::to_bf16(v) : relayvsr::to_f16(v);
      }
    }
    at += r.n;
  }
  return o;
}

MetalAceMusicDit::Lin
MetalAceMusicDit::block_lin_(const std::string& key,
                             const std::vector<std::string>& names, int N,
                             int K)
{
  // The 16-bit weight as the backbone keeps it without a tier: one
  // tensor as cached, several fused.
  auto dense = [&]() {
    return names.size() == 1 ? lin_(names[0], "", N, K)
                             : fused_(key, names, K);
  };
  relayvsr::Ops& ops = *E().ops;
  if (ops.i8_tier() < 0 || ops.held_gc(K) == 0) { return dense(); }
  // A holding tier: the layout, converted once from the 16-bit weight
  // read uncached (the element-type weight never kept).
  Lin l = ops.make_proj(
      *_ws, "ace-music-dit/i8/" + key + "/", N, K,
      [&]() { return fused_build_(names, N, K); },
      [&]() { return dense().w; }, SharedBuffer{});
  return l;
}

bool
MetalAceMusicDit::load_stack_(const std::string& prefix,
                              const std::string& norm, const Stack& s,
                              bool backbone, StackW* out, std::string* err)
{
  StackW st;
  st.s = s;
  st.backbone = backbone;
  st.bf16 = _bf;
  const int H = s.hidden;
  for (int i = 0; i < s.layers; ++i) {
    const std::string p = prefix + "layers." + std::to_string(i) + ".";
    Layer L;
    L.full = s.is_full(i);
    L.in_norm = elt_(p + "input_layernorm.weight");
    L.post_norm = elt_(p + "post_attention_layernorm.weight");
    if (L.full) {
      const std::string a = p + "self_attn.";
      if (backbone) {
        const int qn = s.heads * s.head_dim * 2 +
                       2 * s.kv_heads * s.head_dim;
        L.qkv = block_lin_(a + "qkv",
                           {a + "q_proj.weight", a + "k_proj.weight",
                            a + "v_proj.weight"},
                           qn, H);
        L.o = block_lin_(a + "o_proj", {a + "o_proj.weight"}, H,
                         s.heads * s.head_dim);
      } else {
        L.qkv = fused_(a + "qkv",
                       {a + "q_proj.weight", a + "k_proj.weight",
                        a + "v_proj.weight"},
                       H);
        L.o = lin_(a + "o_proj.weight", "", H, s.heads * s.head_dim);
      }
      L.q_norm = elt_(a + "q_norm.weight");
      L.k_norm = elt_(a + "k_norm.weight");
      if (!L.qkv.valid() || !L.o.valid() || L.q_norm.empty() ||
          L.k_norm.empty()) {
        return fail_(err, "ace-music dit: attention layer " + p +
                              " did not load");
      }
    } else {
      const std::string a = p + "linear_attn.";
      const std::vector<std::string> in{
          a + "in_proj_qkv.weight", a + "in_proj_z.weight",
          a + "in_proj_b.weight", a + "in_proj_a.weight"};
      const int kd = s.gdn_k_heads * s.gdn_dk;
      const int vd = s.gdn_v_heads * s.gdn_dv;
      if (backbone) {
        L.gdn_in = block_lin_(a + "in", in,
                              2 * kd + 2 * vd + 2 * s.gdn_v_heads, H);
        L.gdn_out = block_lin_(a + "out_proj", {a + "out_proj.weight"}, H,
                               vd);
      } else {
        L.gdn_in = fused_(a + "in", in, H);
        L.gdn_out = lin_(a + "out_proj.weight", "", H, vd);
      }
      L.conv_w = elt_(a + "conv1d.weight");
      L.A_log = f32_(a + "A_log");
      L.dt_bias = f32_(a + "dt_bias");
      L.gdn_norm = elt_(a + "norm.weight");
      if (!L.gdn_in.valid() || !L.gdn_out.valid() || L.conv_w.empty() ||
          L.A_log.empty() || L.dt_bias.empty() || L.gdn_norm.empty()) {
        return fail_(err, "ace-music dit: DeltaNet layer " + p +
                              " did not load");
      }
    }
    const std::vector<std::string> gu{p + "mlp.gate_proj.weight",
                                      p + "mlp.up_proj.weight"};
    if (backbone) {
      L.gate_up = block_lin_(p + "mlp.gate_up", gu, 2 * s.inter, H);
      L.down = block_lin_(p + "mlp.down_proj", {p + "mlp.down_proj.weight"},
                          H, s.inter);
    } else {
      L.gate_up = fused_(p + "mlp.gate_up", gu, H);
      L.down = lin_(p + "mlp.down_proj.weight", "", H, s.inter);
    }
    if (!L.gate_up.valid() || !L.down.valid() || L.in_norm.empty() ||
        L.post_norm.empty()) {
      return fail_(err, "ace-music dit: layer " + p + " did not load");
    }
    if (backbone && i >= _cfg.refiner_from) {
      L.ref_k = elt_(p + "refiner_key");
      L.ref_v = elt_(p + "refiner_value");
      L.ref_scale = f32_(p + "refiner_scale");
      if (L.ref_k.empty() || L.ref_v.empty() || L.ref_scale.empty()) {
        return fail_(err, "ace-music dit: layer " + p +
                              " has no refiner");
      }
    }
    st.layers.push_back(std::move(L));
  }
  st.final_norm = elt_(norm);
  if (st.final_norm.empty()) {
    return fail_(err, "ace-music dit: no " + norm);
  }
  *out = std::move(st);
  return true;
}

namespace {

void
add_sizes_(const MetalAceMusicDit::Config&, std::uint64_t* t,
           std::initializer_list<const SharedBuffer*> bs)
{
  for (const SharedBuffer* b : bs) { *t += b->byte_size(); }
}

}  // namespace

std::uint64_t
MetalAceMusicDit::held() const noexcept
{
  std::uint64_t t = 0;
  auto stack = [&](const StackW& st) {
    for (const Layer& L : st.layers) {
      add_sizes_(_cfg, &t,
                 {&L.in_norm, &L.post_norm, &L.q_norm, &L.k_norm,
                  &L.conv_w, &L.A_log, &L.dt_bias, &L.gdn_norm, &L.ref_k,
                  &L.ref_v, &L.ref_scale});
      for (const Lin* l : {&L.qkv, &L.o, &L.gdn_in, &L.gdn_out,
                           &L.gate_up, &L.down}) {
        t += l->bytes();
      }
    }
    t += st.final_norm.byte_size();
  };
  stack(_tower[0]);
  stack(_tower[1]);
  stack(_back);
  for (const Lin* l : {&_target, &_src, &_prompt_p, &_lyric_p, &_proj_in,
                       &_music_p, &_t0, &_t2, &_proj_out, &_head}) {
    t += l->w.byte_size() + l->b.byte_size();
  }
  add_sizes_(_cfg, &t, {&_mask_embed, &_time_embed, &_music_embed, &_vocal});
  t += _silence.size() * sizeof(float);
  return t;
}

std::uint64_t
MetalAceMusicDit::scratch_held() const noexcept
{
  std::uint64_t t = 0;
  for (const Scratch* sc : {&_tsc, &_bsc}) {
    add_sizes_(_cfg, &t,
               {&sc->h, &sc->n, &sc->f, &sc->cv, &sc->qn, &sc->y, &sc->mix,
                &sc->u, &sc->decay, &sc->beta, &sc->st0, &sc->st1, &sc->cst,
                &sc->cos, &sc->sin, &sc->prm});
  }
  add_sizes_(_cfg, &t,
             {&_pre, &_cat, &_music, &_t_in, &_t_mid, &_val, &_tgt, &_vel,
              &_ids});
  return t;
}

void
MetalAceMusicDit::release_scratch()
{
  _tsc = Scratch{};
  _bsc = Scratch{};
  for (SharedBuffer* b : {&_pre, &_cat, &_music, &_t_in, &_t_mid, &_val,
                          &_tgt, &_vel, &_ids}) {
    *b = SharedBuffer{};
  }
}

void
MetalAceMusicDit::release_towers()
{
  _tower[0] = StackW{};
  _tower[1] = StackW{};
  _tsc = Scratch{};
  _parts &= ~kTowers;
  // The towers' cached / derived entries go with the last holder.
}

// ======================================================================
// scratch

bool
MetalAceMusicDit::ensure_scratch_(Scratch* sc, const Stack& s, int rows,
                                  bool backbone)
{
  if (sc->rows >= rows && !sc->h.empty()) { return true; }
  const std::vector<std::size_t> sz = scratch_sizes_(_cfg, s, rows, backbone);
  SharedBuffer* bs[] = {&sc->h,     &sc->n,    &sc->f,   &sc->cv,
                        &sc->qn,    &sc->y,    &sc->mix, &sc->u,
                        &sc->decay, &sc->beta, &sc->st0, &sc->st1,
                        &sc->cst,   &sc->cos,  &sc->sin, &sc->prm};
  for (std::size_t i = 0; i < sz.size(); ++i) {
    *bs[i] = SharedBuffer{};
    *bs[i] = _mc->make_shared_buffer(sz[i]);
    if (bs[i]->empty()) {
      *sc = Scratch{};
      return false;
    }
  }
  std::memset(sc->st0.contents(), 0, sc->st0.byte_size());
  std::memset(sc->cst.contents(), 0, sc->cst.byte_size());
  sc->rows = rows;
  rope_(sc, s, rows);
  return true;
}

void
MetalAceMusicDit::rope_(Scratch* sc, const Stack& s, int rows)
{
  const int rot = _cfg.rotary_whole_head ? s.head_dim : s.rot;
  const int half = rot / 2;
  // The mutation's whole-head tables need room: rebuild them alone.
  const std::size_t need = (std::size_t)rows * half * 4;
  if (sc->cos.byte_size() < need) {
    sc->cos = _mc->make_shared_buffer(page_(need));
    sc->sin = _mc->make_shared_buffer(page_(need));
  }
  auto* c = (float*)sc->cos.contents();
  auto* sn = (float*)sc->sin.contents();
  for (int i = 0; i < half; ++i) {
    // inv_freq = 1 / base ** (arange(0, dim, 2) / dim), float32.
    const float x = (float)(2 * i) / (float)rot;
    const float inv = 1.0f / std::pow(s.rope_theta, x);
    for (int r = 0; r < rows; ++r) {
      const float a = (float)r * inv;
      c[(std::size_t)r * half + i] = std::cos(a);
      sn[(std::size_t)r * half + i] = std::sin(a);
    }
  }
}

// ======================================================================
// the stacks

void
MetalAceMusicDit::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                        std::size_t x_off, const Lin& l,
                        const SharedBuffer& y, std::size_t y_off, int M,
                        bool block)
{
  // A backbone block projection takes the int8 tier's route (held, or
  // the accurate one's per-call quantization), else the dense GEMM.
  if (block && E().ops->i8_tier() >= 0) {
    E().ops->proj(enc, x, x_off, l, y, y_off, M);
    return;
  }
  E().ops->gemm(enc, x, x_off, l.w, l.b.empty() ? nullptr : &l.b, y, y_off, M,
             l.n, l.k);
}

void
MetalAceMusicDit::add_rms_(ComputeEncoder& enc, Scratch* sc, int rows,
                           int H, const SharedBuffer* y, bool y_rev,
                           const SharedBuffer& w, bool n_rev, int a0,
                           float eps)
{
  enc.set_function(E().fn_add_rms);
  enc.set_buffer(0, sc->h);
  enc.set_buffer(1, y != nullptr ? *y : sc->h);
  enc.set_buffer(2, sc->u);
  enc.set_buffer(3, w);
  enc.set_buffer(4, sc->n);
  enc.set_constant(5, H);
  enc.set_constant(6, eps);
  enc.set_constant(7, rows);
  enc.set_constant(8, y_rev ? 1 : 0);
  enc.set_constant(9, n_rev ? 1 : 0);
  enc.set_constant(10, a0);
  enc.set_constant(11, y != nullptr ? 1 : 0);
  enc.dispatch({(unsigned)(256 * rows), 1, 1}, {256, 1, 1});
}

const ComputeFunction&
MetalAceMusicDit::attn_fn_(bool causal, int rows, int i8)
{
  const int BQ = _nax ? 64 : 32, BK = _nax ? 32 : 16;
  const bool aq = rows % BQ == 0, ak = rows % BK == 0;
  const unsigned key = (causal ? 1u : 0u) | (aq ? 2u : 0u) | (ak ? 4u : 0u) |
                       ((unsigned)i8 << 3);
  auto it = E().attn.find(key);
  if (it == E().attn.end()) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, causal).set_bool(302, false);
    if (i8 > 0) {
      fc.set_bool(sage::kQkInt8Constant, true);
      MetalSageAttention::pv8_constants(fc, i8 >= 2);
    }
    const std::string sfx = _bf ? "_bf16" : "";
    ComputeFunction fn =
        _nax ? _lib_attn_nax.function("attn_steel_nax_h_bd256" + sfx, fc)
             : _lib_attn.function("attn_steel_h_bd256" + sfx, fc);
    it = E().attn.emplace(key, std::move(fn)).first;
  }
  return it->second;
}

void
MetalAceMusicDit::attention_(ComputeEncoder& enc, const StackW& st,
                             const Layer& L, Scratch* sc, int rows,
                             bool causal)
{
  const Stack& s = st.s;
  const int R = rows;
  const int C = L.qkv.n;  // [q|gate x heads | k | v]
  const int k0 = s.heads * s.head_dim * 2;
  const int v0 = k0 + s.kv_heads * s.head_dim;
  const int HI = s.heads * s.head_dim;
  gemm_(enc, sc->n, 0, L.qkv, sc->f, 0, R, st.backbone);
  // q / k norm + rotary.
  const int rot = _cfg.rotary_whole_head ? s.head_dim : s.rot;
  enc.set_function(E().fn_attn_qk);
  enc.set_buffer(0, sc->f);
  enc.set_buffer(1, sc->qn);
  enc.set_buffer(2, L.q_norm);
  enc.set_buffer(3, L.k_norm);
  enc.set_buffer(4, sc->cos);
  enc.set_buffer(5, sc->sin);
  enc.set_constant(6, C);
  enc.set_constant(7, s.heads);
  enc.set_constant(8, k0);
  enc.set_constant(9, rot);
  enc.set_constant(10, s.eps);
  enc.dispatch({32, (unsigned)R, (unsigned)(s.heads + s.kv_heads)},
               {32, 1, 1});
  // The flash attention (steel / NAX), GQA, unmasked or causal.
  const int BQ = _nax ? 64 : 32, BK = _nax ? 32 : 16;
  {
    auto* p = static_cast<SteelAttnParams*>(sc->prm.contents());
    std::memset(p, 0, sizeof(*p));
    p->B = 1;
    p->H = s.heads;
    p->D = s.head_dim;
    p->qL = R;
    p->kL = R;
    p->gqa_factor = s.heads / s.kv_heads;
    p->scale = 1.0f / std::sqrt((float)s.head_dim);
    p->NQ = (R + BQ - 1) / BQ;
    p->NK = (R + BK - 1) / BK;
    p->NQ_aligned = R / BQ;
    p->NK_aligned = R / BK;
    p->qL_rem = R - p->NQ_aligned * BQ;
    p->kL_rem = R - p->NK_aligned * BK;
    p->qL_off = 0;
    p->Q_strides[0] = (std::int64_t)R * HI;
    p->Q_strides[1] = s.head_dim;
    p->Q_strides[2] = HI;
    for (std::int64_t* x : {p->K_strides, p->V_strides}) {
      x[0] = (std::int64_t)R * C;
      x[1] = s.head_dim;
      x[2] = C;
    }
    p->O_strides[0] = (std::int64_t)R * HI;
    p->O_strides[1] = s.head_dim;
    p->O_strides[2] = HI;
  }
  // SAGEATTENTION on the backbone (bidirectional): Q, K (smoothed by its
  // mean) and, with pv8, V quantized into the encoder ahead of the int8
  // flash kernel. Declined -- dense, as without it.
  int i8 = 0;
  if (_sage && st.backbone && !causal) {
    const bool pv8 = _sage->pv8_for(_sage_cfg);
    const MetalSageAttention::Operand qo{&sc->qn, 0, HI, s.head_dim};
    const MetalSageAttention::Operand ko{&sc->f, (std::size_t)k0, C,
                                         s.head_dim};
    const MetalSageAttention::Operand vo{&sc->f, (std::size_t)v0, C,
                                         s.head_dim};
    std::string serr;
    if (_sage->prepare(enc, qo, ko, s.heads, s.kv_heads, R, R, s.head_dim,
                       BQ, BK, _sage_cfg, &serr, &vo) &&
        _sage->pv8_ready() == pv8) {
      i8 = pv8 ? 2 : 1;
    }
  }
  enc.set_function(attn_fn_(causal, R, i8));
  enc.set_buffer(0, sc->qn);
  enc.set_buffer(1, sc->f, (std::size_t)k0 * 2);
  enc.set_buffer(2, sc->f, (std::size_t)v0 * 2);
  enc.set_buffer(3, sc->y);
  enc.set_buffer(4, sc->prm);
  if (i8 > 0) {
    _sage->bind(enc);
    ++_sage_calls;
    if (i8 == 2) { ++_sage_pv8_calls; }
  }
  enc.dispatch({(unsigned)(32 * ((R + BQ - 1) / BQ)),
                (unsigned)(4 * s.heads), 1},
               {32, 4, 1});
  _flops.attention(s.heads,
                   causal ? causal_pairs(R, 0) : (long long)R * R,
                   s.head_dim);
  // times sigmoid(gate)
  enc.set_function(E().fn_attn_gate);
  enc.set_buffer(0, sc->y);
  enc.set_buffer(1, sc->f);
  enc.set_constant(2, C);
  enc.set_constant(3, (unsigned)((std::size_t)R * HI));
  enc.dispatch({(unsigned)((std::size_t)R * HI), 1, 1}, {256, 1, 1});
  gemm_(enc, sc->y, 0, L.o, sc->mix, 0, R, st.backbone);
}

void
MetalAceMusicDit::gdn_(ComputeEncoder& enc, const StackW& st,
                       const Layer& L, Scratch* sc, int rows)
{
  const Stack& s = st.s;
  const int R = rows;
  const int C = L.gdn_in.n;  // [qkv | z | b | a]
  const int kd = s.gdn_k_heads * s.gdn_dk;
  const int vd = s.gdn_v_heads * s.gdn_dv;
  const int cc = 2 * kd + vd;  // conv channels
  gemm_(enc, sc->n, 0, L.gdn_in, sc->f, 0, R, st.backbone);
  // causal conv + SiLU, planar q | k | v
  enc.set_function(E().fn_conv);
  enc.set_buffer(0, sc->cst);
  enc.set_buffer(1, sc->f);
  enc.set_buffer(2, L.conv_w);
  enc.set_buffer(3, sc->cv);
  enc.set_constant(4, R);
  enc.set_constant(5, cc);
  enc.set_constant(6, s.conv);
  enc.set_constant(7, C);
  enc.set_constant(8, kd);
  enc.dispatch({(unsigned)cc, (unsigned)R, 1}, {256, 1, 1});
  const std::size_t kb = (std::size_t)R * kd * 2;
  // L2 norms, decay, beta
  enc.set_function(E().fn_gdn_qk);
  enc.set_buffer(0, sc->cv);
  enc.set_buffer(1, sc->cv, kb);
  enc.set_buffer(2, sc->qn);
  enc.set_buffer(3, sc->f);
  enc.set_buffer(4, L.A_log);
  enc.set_buffer(5, L.dt_bias);
  enc.set_buffer(6, sc->decay);
  enc.set_buffer(7, sc->beta);
  enc.set_constant(8, C);
  enc.set_constant(9, cc + vd);
  enc.set_constant(10, cc + vd + s.gdn_v_heads);
  enc.set_constant(11, s.gdn_v_heads);
  enc.set_constant(12, _cfg.l2_mean ? 1 : 0);
  enc.dispatch({32, (unsigned)R, (unsigned)s.gdn_v_heads}, {32, 1, 1});
  // the recurrence (from a zero state)
  enc.set_function(E().fn_step);
  enc.set_buffer(0, sc->qn);
  enc.set_buffer(1, sc->cv, kb);
  enc.set_buffer(2, sc->cv, 2 * kb);
  enc.set_buffer(3, sc->decay);
  enc.set_buffer(4, sc->beta);
  enc.set_buffer(5, sc->st0);
  enc.set_buffer(6, sc->y);
  enc.set_buffer(7, sc->st1);
  enc.set_constant(8, R);
  enc.set_constant(9, s.gdn_k_heads);
  enc.set_constant(10, s.gdn_v_heads);
  enc.dispatch({32, (unsigned)(s.gdn_dv / 4), (unsigned)s.gdn_v_heads},
               {32, 4, 1});
  // gated norm (into qn: the normed q is spent) and out
  enc.set_function(E().fn_gated_norm);
  enc.set_buffer(0, sc->y);
  enc.set_buffer(1, sc->f);
  enc.set_buffer(2, L.gdn_norm);
  enc.set_buffer(3, sc->qn);
  enc.set_constant(4, C);
  enc.set_constant(5, cc);
  enc.set_constant(6, s.gdn_v_heads);
  enc.set_constant(7, s.eps);
  enc.dispatch({32, (unsigned)R, (unsigned)s.gdn_v_heads}, {32, 1, 1});
  gemm_(enc, sc->qn, 0, L.gdn_out, sc->mix, 0, R, st.backbone);
}

void
MetalAceMusicDit::mlp_(ComputeEncoder& enc, const StackW& st,
                       const Layer& L, Scratch* sc, int rows)
{
  const int I = st.s.inter;
  gemm_(enc, sc->n, 0, L.gate_up, sc->f, 0, rows, st.backbone);
  enc.set_function(E().fn_swiglu);
  enc.set_buffer(0, sc->f);
  enc.set_buffer(1, sc->y);
  enc.set_constant(2, I);
  enc.set_constant(3, (unsigned)((std::size_t)rows * I));
  enc.dispatch({(unsigned)((std::size_t)rows * I), 1, 1}, {256, 1, 1});
  gemm_(enc, sc->y, 0, L.down, sc->mix, 0, rows, st.backbone);
}

bool
MetalAceMusicDit::layer_reversed_(const StackW& st, int i) const
{
  return st.backbone && !_cfg.no_reverse && i % 2 == 1 && !st.s.is_full(i);
}

bool
MetalAceMusicDit::run_stack_(const StackW& st, Scratch* sc, int rows,
                             bool causal, int a0, Capture* capture,
                             std::string* err)
{
  const Stack& s = st.s;
  const int H = s.hidden;
  _bf = st.bf16;
  {
    ComputeEncoder enc = _stream.begin_compute();
    add_rms_(enc, sc, rows, H, nullptr, false, st.layers[0].in_norm,
             layer_reversed_(st, 0), rows, s.eps);
  }
  for (int i = 0; i < s.layers; ++i) {
    const Layer& L = st.layers[(std::size_t)i];
    const bool rev = layer_reversed_(st, i);
    const bool refine = st.backbone && i >= _cfg.refiner_from;
    {
      ComputeEncoder enc = _stream.begin_compute();
      if (L.full) {
        attention_(enc, st, L, sc, rows, causal);
      } else {
        gdn_(enc, st, L, sc, rows);
      }
      if (refine && rows > a0) {
        // q: the attention's normed, rotated q [S, 8, 256]; the
        // DeltaNet's raw post-conv q [S, 16, 128] (scan order).
        const int W = L.full ? s.head_dim : s.gdn_dk;
        const int Hq = L.full ? s.heads : s.gdn_k_heads;
        enc.set_function(E().fn_refiner);
        enc.set_buffer(0, L.full ? sc->qn : sc->cv);
        enc.set_buffer(1, L.ref_k);
        enc.set_buffer(2, L.ref_v);
        enc.set_buffer(3, L.ref_scale);
        enc.set_buffer(4, sc->u);
        enc.set_constant(5, W);
        enc.set_constant(6, Hq);
        enc.set_constant(7, a0);
        enc.set_constant(8, rows);
        enc.set_constant(9, rev ? 1 : 0);
        enc.dispatch({32, (unsigned)(rows - a0), (unsigned)Hq},
                     {32, 1, 1});
        _flops.attention(Hq, (long long)(rows - a0) * _cfg.refiner_keys,
                         W);
      }
      add_rms_(enc, sc, rows, H, &sc->mix, rev, L.post_norm, false,
               refine ? a0 : rows, s.eps);
      mlp_(enc, st, L, sc, rows);
      const bool last = i + 1 == s.layers;
      add_rms_(enc, sc, rows, H, &sc->mix, false,
               last ? st.final_norm : st.layers[(std::size_t)i + 1].in_norm,
               !last && layer_reversed_(st, i + 1), rows, s.eps);
    }
    if (capture != nullptr) {
      _flops.flush(_stream);
      std::string gerr;
      if (!_stream.commit().wait_ok(&gerr)) {
        return fail_(err, "ace-music dit layer: " + gerr);
      }
      std::vector<float> h((std::size_t)rows * H);
      const auto* src = (const std::uint16_t*)sc->h.contents();
      for (std::size_t k = 0; k < h.size(); ++k) {
        h[k] = _bf ? relayvsr::from_bf16(src[k])
                         : relayvsr::from_f16(src[k]);
      }
      capture->layers.push_back(std::move(h));
    }
  }
  return true;
}

// ======================================================================
// conditions on the GPU

bool
MetalAceMusicDit::rows_read_(const std::string& name,
                             const std::int32_t* ids, int n,
                             void* dst) const
{
  const auto* info = _ws->src().info(name);
  if (info == nullptr || info->dtype != "BF16" || info->shape.size() != 2) {
    return false;
  }
  const std::size_t row = (std::size_t)info->shape[1] * 2;
  const int fd = ::open(_file.c_str(), O_RDONLY);
  if (fd < 0) { return false; }
  bool ok = true;
  for (int r = 0; r < n && ok; ++r) {
    if (ids[r] < 0 || ids[r] >= info->shape[0]) {
      ok = false;
      break;
    }
    const off_t at = (off_t)(_data0 + info->offset + (std::uint64_t)ids[r] *
                                                         row);
    ok = ::pread(fd, (char*)dst + (std::size_t)r * row, row, at) ==
         (ssize_t)row;
  }
  ::close(fd);
  return ok;
}

bool
MetalAceMusicDit::encode_text(int which, const std::vector<std::int32_t>& ids,
                              Text* out, std::string* err)
{
  if (which < 0 || which > 1 || _tower[which].layers.empty()) {
    return fail_(err, "ace-music dit: that text tower is not loaded");
  }
  const int n = (int)ids.size();
  if (n == 0) { return fail_(err, "ace-music dit: no ids to encode"); }
  const StackW& st = _tower[which];
  const int H = st.s.hidden;
  _bf = st.bf16;
  _flops.begin();
  if (!ensure_scratch_(&_tsc, st.s, n, false)) {
    return fail_(err, "ace-music dit: out of memory for the tower");
  }
  // The token rows, read by row from the file (the tables are 0.5 GB).
  const std::string table = (which == 0 ? "prompt_encoder"
                                        : "lyrics_encoder") +
                            std::string(".embed_tokens.weight");
  std::vector<std::uint16_t> raw((std::size_t)n * H);
  if (!rows_read_(table, ids.data(), n, raw.data())) {
    return fail_(err, "ace-music dit: cannot read the token rows (an id "
                      "out of range?)");
  }
  auto* h = (std::uint16_t*)_tsc.h.contents();
  for (std::size_t i = 0; i < raw.size(); ++i) {
    h[i] = _bf ? raw[i]
                     : relayvsr::to_f16(relayvsr::from_bf16(raw[i]));
  }
  if (!run_stack_(st, &_tsc, n, true, n, nullptr, err)) { return false; }
  Text t;
  t.n = n;
  t.rows = _mc->make_shared_buffer(page_((std::size_t)n * H * 2));
  if (t.rows.empty()) { return fail_(err, "ace-music dit: out of memory"); }
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(E().fn_copy);
    enc.set_buffer(0, _tsc.n);
    enc.set_buffer(1, t.rows);
    enc.set_buffer(2, _tsc.n);
    enc.set_constant(3, H);
    enc.set_constant(4, H);
    enc.set_constant(5, 0);
    enc.set_constant(6, H);
    enc.set_constant(7, n);
    enc.set_constant(8, 0);
    enc.dispatch({(unsigned)H, (unsigned)n, 1}, {256, 1, 1});
  }
  _flops.flush(_stream);
  std::string gerr;
  if (!_stream.commit().wait_ok(&gerr)) {
    return fail_(err, "ace-music dit tower: " + gerr);
  }
  // Handed over in the backbone's element type; an overflow is said.
  {
    auto* d = (std::uint16_t*)t.rows.contents();
    bool finite = true;
    for (std::size_t i = 0; i < (std::size_t)n * H; ++i) {
      const float v = st.bf16 ? relayvsr::from_bf16(d[i])
                              : relayvsr::from_f16(d[i]);
      finite = finite && std::isfinite(v);
      if (st.bf16 != _cfg.bf16) {
        d[i] = _cfg.bf16 ? relayvsr::to_bf16(v) : relayvsr::to_f16(v);
      }
    }
    if (!finite) {
      return fail_(err, std::string("ace-music dit: the ") +
                            (which == 0 ? "caption" : "lyric") +
                            " tower overflowed in " +
                            (st.bf16 ? "bf16" : "f16"));
    }
  }
  *out = std::move(t);
  return true;
}

MetalAceMusicDit::Text
MetalAceMusicDit::text_from_host(const float* rows, int n) const
{
  Text t;
  const std::size_t N = (std::size_t)n * _cfg.text.hidden;
  t.rows = _mc->make_shared_buffer(page_(N * 2));
  if (t.rows.empty()) { return t; }
  auto* d = (std::uint16_t*)t.rows.contents();
  for (std::size_t i = 0; i < N; ++i) {
    d[i] = _cfg.bf16 ? relayvsr::to_bf16(rows[i])
                     : relayvsr::to_f16(rows[i]);
  }
  t.n = n;
  return t;
}

bool
MetalAceMusicDit::text_to_host(const Text& t, std::vector<float>* out) const
{
  if (t.rows.empty()) { return false; }
  const std::size_t N = (std::size_t)t.n * _cfg.text.hidden;
  out->resize(N);
  const auto* s = (const std::uint16_t*)t.rows.contents();
  for (std::size_t i = 0; i < N; ++i) {
    (*out)[i] = _cfg.bf16 ? relayvsr::from_bf16(s[i])
                          : relayvsr::from_f16(s[i]);
  }
  return true;
}

// ======================================================================
// the flow

bool
MetalAceMusicDit::begin_window_(const Text& prompt, const Text& lyric,
                                int frames, const float* source,
                                const std::int32_t* mask,
                                const std::int32_t* codes,
                                std::string* err)
{
  _bf = _cfg.bf16;
  if (_back.layers.empty()) {
    return fail_(err, "ace-music dit: the backbone is not loaded");
  }
  if (frames <= 0 || prompt.rows.empty() || lyric.rows.empty()) {
    return fail_(err, "ace-music dit: an empty window or condition");
  }
  const int D = _cfg.backbone.hidden, Z = _cfg.latent;
  const int T = _cfg.text.hidden;
  for (int i = 0; i < frames; ++i) {
    if (codes[i] < 0 || codes[i] >= _cfg.music_codes) {
      return fail_(err, "ace-music dit: a music code out of range");
    }
    if (mask[i] != 0 && mask[i] != 1) {
      return fail_(err, "ace-music dit: the chunk mask is 0 or 1");
    }
  }
  _P = prompt.n;
  _L = lyric.n;
  _F = frames;
  _S = _P + _L + 2 + _F;
  _flops.begin();
  if (!ensure_scratch_(&_bsc, _cfg.backbone, _S, true)) {
    return fail_(err, "ace-music dit: out of memory for the window");
  }
  if (!reserve_accel_(_bsc.rows, err)) { return false; }
  {
    const std::vector<std::size_t> sz = window_sizes_(_cfg, _P + _L, _F);
    SharedBuffer* bs[] = {&_pre, &_cat, &_music, &_t_in, &_t_mid,
                          &_val, &_tgt, &_vel,   &_ids};
    for (std::size_t i = 0; i < sz.size(); ++i) {
      if (bs[i]->byte_size() >= sz[i]) { continue; }
      *bs[i] = SharedBuffer{};
      *bs[i] = _mc->make_shared_buffer(sz[i]);
      if (bs[i]->empty()) {
        return fail_(err, "ace-music dit: out of memory for the window");
      }
    }
  }
  // Host inputs: the source rows (rounded once), the three id lists.
  {
    auto* v = (std::uint16_t*)_val.contents();
    for (std::size_t i = 0; i < (std::size_t)_F * Z; ++i) {
      v[i] = _cfg.bf16 ? relayvsr::to_bf16(source[i])
                       : relayvsr::to_f16(source[i]);
    }
    auto* ids = (std::int32_t*)_ids.contents();
    for (int p = 0; p < _F; ++p) {
      ids[p] = mask[p];
      ids[_F + p] = p % 5 == 0 ? std::min(p / 5 + 1, _cfg.time_marks - 1)
                               : 0;
      ids[2 * _F + p] = codes[p];
    }
  }
  auto copy = [&](ComputeEncoder& enc, const SharedBuffer& src,
                  const SharedBuffer& dst, std::size_t ids_off, int ss,
                  int ds, int c0, int cols, int rows, bool has_ids,
                  std::size_t dst_off) {
    enc.set_function(E().fn_copy);
    enc.set_buffer(0, src);
    enc.set_buffer(1, dst, dst_off);
    enc.set_buffer(2, has_ids ? _ids : src, ids_off);
    enc.set_constant(3, ss);
    enc.set_constant(4, ds);
    enc.set_constant(5, c0);
    enc.set_constant(6, cols);
    enc.set_constant(7, rows);
    enc.set_constant(8, has_ids ? 1 : 0);
    enc.dispatch({(unsigned)cols, (unsigned)rows, 1}, {256, 1, 1});
  };
  {
    ComputeEncoder enc = _stream.begin_compute();
    gemm_(enc, prompt.rows, 0, _prompt_p, _pre, 0, _P);
    gemm_(enc, lyric.rows, 0, _lyric_p, _pre, (std::size_t)_P * D * 2, _L);
    copy(enc, _vocal, _pre, 0, D, D, 0, D, 1, false,
         (std::size_t)(_P + _L) * D * 2);
    gemm_(enc, _val, 0, _src, _tgt, 0, _F);
    copy(enc, _tgt, _cat, 0, D, 4 * D, D, D, _F, false, 0);
    copy(enc, _mask_embed, _cat, 0, D, 4 * D, 2 * D, D, _F, true, 0);
    copy(enc, _time_embed, _cat, (std::size_t)_F * 4, D, 4 * D, 3 * D, D,
         _F, true, 0);
    copy(enc, _music_embed, _tgt, (std::size_t)_F * 8, _cfg.music_dim,
         _cfg.music_dim, 0, _cfg.music_dim, _F, true, 0);
    gemm_(enc, _tgt, 0, _music_p, _music, 0, _F);
  }
  (void)T;
  _flops.flush(_stream);
  std::string gerr;
  if (!_stream.commit().wait_ok(&gerr)) {
    return fail_(err, "ace-music dit window: " + gerr);
  }
  return true;
}

bool
MetalAceMusicDit::forward_(const float* value, float t,
                           std::vector<float>* out, Capture* capture,
                           std::string* err)
{
  const int D = _cfg.backbone.hidden, Z = _cfg.latent;
  const int a0 = _P + _L + 2;
  const bool bf = _cfg.bf16;
  _bf = bf;
  _flops.begin();
  {
    auto* v = (std::uint16_t*)_val.contents();
    for (std::size_t i = 0; i < (std::size_t)_F * Z; ++i) {
      v[i] = bf ? relayvsr::to_bf16(value[i]) : relayvsr::to_f16(value[i]);
    }
    // timestep_embedding(t, 256): [cos | sin] of t exp(-ln(1e4) i / 128),
    // float32, then the element type.
    auto* te = (std::uint16_t*)_t_in.contents();
    const float l = std::log(10000.0f);
    for (int i = 0; i < 128; ++i) {
      const float f = std::exp(-l * (float)i / 128.0f);
      const float a = t * f;
      te[i] = bf ? relayvsr::to_bf16(std::cos(a))
                 : relayvsr::to_f16(std::cos(a));
      te[128 + i] = bf ? relayvsr::to_bf16(std::sin(a))
                       : relayvsr::to_f16(std::sin(a));
    }
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    // prefix rows: prompt | lyric | vocal
    enc.set_function(E().fn_copy);
    enc.set_buffer(0, _pre);
    enc.set_buffer(1, _bsc.h);
    enc.set_buffer(2, _pre);
    enc.set_constant(3, D);
    enc.set_constant(4, D);
    enc.set_constant(5, 0);
    enc.set_constant(6, D);
    enc.set_constant(7, _P + _L + 1);
    enc.set_constant(8, 0);
    enc.dispatch({(unsigned)D, (unsigned)(_P + _L + 1), 1}, {256, 1, 1});
    // t_embed
    gemm_(enc, _t_in, 0, _t0, _t_mid, 0, 1);
    enc.set_function(E().fn_silu);
    enc.set_buffer(0, _t_mid);
    enc.set_constant(1, (unsigned)D);
    enc.dispatch({(unsigned)D, 1, 1}, {256, 1, 1});
    gemm_(enc, _t_mid, 0, _t2, _bsc.h, (std::size_t)(a0 - 1) * D * 2, 1);
    // the audio rows
    gemm_(enc, _val, 0, _target, _tgt, 0, _F);
    enc.set_function(E().fn_copy);
    enc.set_buffer(0, _tgt);
    enc.set_buffer(1, _cat);
    enc.set_buffer(2, _tgt);
    enc.set_constant(3, D);
    enc.set_constant(4, 4 * D);
    enc.set_constant(5, 0);
    enc.set_constant(6, D);
    enc.set_constant(7, _F);
    enc.set_constant(8, 0);
    enc.dispatch({(unsigned)D, (unsigned)_F, 1}, {256, 1, 1});
    gemm_(enc, _cat, 0, _proj_in, _bsc.h, (std::size_t)a0 * D * 2, _F);
    enc.set_function(E().fn_add);
    enc.set_buffer(0, _bsc.h, (std::size_t)a0 * D * 2);
    enc.set_buffer(1, _music);
    enc.set_constant(2, (unsigned)((std::size_t)_F * D));
    enc.dispatch({(unsigned)((std::size_t)_F * D), 1, 1}, {256, 1, 1});
  }
  if (capture != nullptr) {
    _flops.flush(_stream);
    std::string gerr;
    if (!_stream.commit().wait_ok(&gerr)) {
      return fail_(err, "ace-music dit pack: " + gerr);
    }
    capture->packed.resize((std::size_t)_S * D);
    const auto* s = (const std::uint16_t*)_bsc.h.contents();
    for (std::size_t i = 0; i < capture->packed.size(); ++i) {
      capture->packed[i] = bf ? relayvsr::from_bf16(s[i])
                              : relayvsr::from_f16(s[i]);
    }
    capture->layers.clear();
  }
  if (!run_stack_(_back, &_bsc, _S, false, a0, capture, err)) {
    return false;
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    gemm_(enc, _bsc.n, (std::size_t)a0 * D * 2, _proj_out, _tgt, 0, _F);
    gemm_(enc, _tgt, 0, _head, _vel, 0, _F);
  }
  _flops.flush(_stream);
  std::string gerr;
  if (!_stream.commit().wait_ok(&gerr)) {
    return fail_(err, "ace-music dit forward: " + gerr);
  }
  out->resize((std::size_t)_F * Z);
  const auto* s = (const std::uint16_t*)_vel.contents();
  for (std::size_t i = 0; i < out->size(); ++i) {
    (*out)[i] = bf ? relayvsr::from_bf16(s[i]) : relayvsr::from_f16(s[i]);
  }
  ++_forwards;
  return true;
}

bool
MetalAceMusicDit::velocity(const Text& prompt, const Text& lyric,
                           int frames, const float* value,
                           const float* source, const std::int32_t* mask,
                           const std::int32_t* codes, float t,
                           std::vector<float>* out, Capture* capture,
                           std::string* err)
{
  if (!begin_window_(prompt, lyric, frames, source, mask, codes, err)) {
    return false;
  }
  return forward_(value, t, out, capture, err);
}

bool
MetalAceMusicDit::generate(const Request& r, std::vector<float>* latent,
                           std::string* err)
{
  if (r.cfg_scale != 1.0f) {
    return fail_(err, "ace-music dit: classifier-free guidance (APG) is "
                      "not ported; cfg_scale must be 1");
  }
  if (r.prompt == nullptr || r.lyric == nullptr || r.codes == nullptr ||
      r.noise == nullptr || r.frames <= 0) {
    return fail_(err, "ace-music dit: an incomplete request");
  }
  if (r.ref_rows < 0 || r.redo < 0 || r.redo > r.ref_rows ||
      r.ref_rows > r.frames || (r.ref_rows > 0 && r.reference == nullptr)) {
    return fail_(err, "ace-music dit: the reference rows do not fit");
  }
  if (_silence.empty()) {
    return fail_(err, "ace-music dit: the backbone is not loaded");
  }
  const int Z = _cfg.latent;
  const int frames = r.frames;
  const int padded = frames + (r.full_context ? frames % 2 : 0);
  const std::size_t N = (std::size_t)padded * Z;
  std::vector<float> source(N);
  for (int i = 0; i < padded; ++i) {
    std::memcpy(source.data() + (std::size_t)i * Z,
                _silence.data() + (std::size_t)(i % _silence_rows) * Z,
                (std::size_t)Z * 4);
  }
  std::vector<std::int32_t> codes((std::size_t)padded), mask((std::size_t)
                                                              padded);
  for (int i = 0; i < padded; ++i) {
    codes[(std::size_t)i] = r.codes[std::min(i, frames - 1)];
    mask[(std::size_t)i] = i < frames ? 1 : 0;
  }
  if (!begin_window_(*r.prompt, *r.lyric, padded, source.data(), mask.data(),
                     codes.data(), err)) {
    return false;
  }
  const int locked = r.ref_rows - r.redo;
  const std::size_t FL = (std::size_t)locked * Z;
  std::vector<float> state(N), value(N), v;
  bool ok = true;
  auto predict = [&](const std::vector<float>& x0,
                     const std::vector<float>& eps, double raw_t,
                     std::vector<float>* vel) {
    const float a = (float)(1 - raw_t), b = (float)raw_t;
    for (std::size_t i = 0; i < N; ++i) { state[i] = a * x0[i] + b * eps[i]; }
    for (std::size_t i = 0; i < FL; ++i) {
      state[i] = a * r.reference[i] + b * r.noise[i];
    }
    for (std::size_t i = 0; i < N; ++i) {
      value[i] = i < (std::size_t)frames * Z ? state[i] : source[i];
    }
    if (ok && !forward_(value.data(), (float)raw_t, vel, nullptr, err)) {
      ok = false;
    }
  };
  // ab3 over the time nodes.
  const std::vector<float> times = euler_times_(_cfg.steps, _cfg.shift);
  std::vector<float> x0(N, 0.0f), eps(N);
  std::memcpy(eps.data(), r.noise, (std::size_t)frames * Z * 4);
  for (std::size_t i = (std::size_t)frames * Z; i < N; ++i) {
    eps[i] = source[i];
  }
  std::vector<std::pair<double, std::vector<float>>> history;
  std::vector<float> st(N), inc(N), hx(N), he(N);
  for (int k = 0; k + 1 < (int)times.size() && ok; ++k) {
    const double t = times[(std::size_t)k];
    const double step = t - (double)times[(std::size_t)k + 1];
    const float a = (float)(1 - t), b = (float)t;
    for (std::size_t i = 0; i < N; ++i) { st[i] = a * x0[i] + b * eps[i]; }
    predict(x0, eps, t, &v);
    if (!ok) { break; }
    history.insert(history.begin(), {t, v});
    if (history.size() > 3) { history.resize(3); }
    if (k == 0) {
      for (std::size_t i = 0; i < N; ++i) {
        hx[i] = st[i] - b * v[i];
        he[i] = st[i] + a * v[i];
      }
      predict(hx, he, t - step / 2, &inc);
      if (!ok) { break; }
    } else {
      std::vector<double> nodes;
      for (const auto& h : history) { nodes.push_back(h.first); }
      const std::vector<double> w = ab_weights_(nodes, t, t - step);
      for (std::size_t i = 0; i < N; ++i) {
        inc[i] = (float)w[0] * history[0].second[i];
      }
      for (std::size_t j = 1; j < history.size(); ++j) {
        const float wj = (float)w[j];
        for (std::size_t i = 0; i < N; ++i) {
          inc[i] = inc[i] + wj * history[j].second[i];
        }
      }
    }
    for (std::size_t i = 0; i < N; ++i) {
      x0[i] = st[i] - b * inc[i];
      eps[i] = st[i] + a * inc[i];
    }
  }
  if (!ok) { return false; }
  latent->assign(x0.begin(), x0.begin() + (std::ptrdiff_t)frames * Z);
  std::memcpy(latent->data(), r.reference, FL * 4);
  if (r.redo > 0) {
    const std::vector<float> blend = linspace_(0.0f, 1.0f, r.redo);
    for (int j = 0; j < r.redo; ++j) {
      const float w = blend[(std::size_t)j];
      for (int c = 0; c < Z; ++c) {
        const std::size_t i = (std::size_t)(locked + j) * Z + c;
        const float s0 = r.reference[i], e = (*latent)[i];
        const float d = e - s0;
        (*latent)[i] = w < 0.5f ? s0 + w * d : e - d * (1.0f - w);
      }
    }
  }
  return true;
}

bool
MetalAceMusicDit::generate_window(const Text& prompt, const Text& lyric,
                                  const std::int32_t* song_codes,
                                  const ace_music::DitWindow& w,
                                  const std::vector<float>& song,
                                  const std::vector<float>& noise,
                                  std::vector<float>* latent,
                                  std::string* err)
{
  const int Z = _cfg.latent;
  if ((std::size_t)(w.start + w.overlap) * Z > song.size()) {
    return fail_(err, "ace-music dit: the window's context is not in the "
                      "song yet");
  }
  if ((std::size_t)w.frames() * Z > noise.size()) {
    return fail_(err, "ace-music dit: too few noise rows for the window");
  }
  Request r;
  r.prompt = &prompt;
  r.lyric = &lyric;
  r.codes = song_codes + w.start;
  r.frames = w.frames();
  r.reference = song.data() + (std::size_t)w.start * Z;
  r.ref_rows = w.overlap;
  r.redo = w.redo;
  r.noise = noise.data();
  r.full_context = false;
  return generate(r, latent, err);
}

bool
MetalAceMusicDit::noise(std::uint64_t seed, int rows,
                        std::vector<float>* out, std::string* err)
{
  const std::size_t n = (std::size_t)rows * _cfg.latent;
  _bf = _e[_cfg.bf16 ? 1 : 0].loaded ? _cfg.bf16 : !_cfg.bf16;
  if (rows <= 0 || n % 2 != 0) {
    return fail_(err, "ace-music dit: noise wants an even count");
  }
  SharedBuffer b = _mc->make_shared_buffer(n * 4);
  if (b.empty()) { return fail_(err, "ace-music dit: out of memory"); }
  const unsigned half = (unsigned)(n / 2);
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(E().fn_normal);
    enc.set_buffer(0, b);
    enc.set_constant(1, (std::uint32_t)(seed >> 32));
    enc.set_constant(2, (std::uint32_t)(seed & 0xffffffffu));
    enc.set_constant(3, half);
    enc.dispatch({half, 1, 1}, {256, 1, 1});
  }
  std::string gerr;
  if (!_stream.commit().wait_ok(&gerr)) {
    return fail_(err, "ace-music dit noise: " + gerr);
  }
  out->resize(n);
  std::memcpy(out->data(), b.contents(), n * 4);
  return true;
}

std::vector<float>
MetalAceMusicDit::channel_major(const std::vector<float>& rows, int frames)
{
  const std::size_t Z = frames > 0 ? rows.size() / (std::size_t)frames : 0;
  std::vector<float> o(rows.size());
  for (int f = 0; f < frames; ++f) {
    for (std::size_t c = 0; c < Z; ++c) {
      o[c * (std::size_t)frames + (std::size_t)f] =
          rows[(std::size_t)f * Z + c];
    }
  }
  return o;
}

}  // namespace vpipe::genai
