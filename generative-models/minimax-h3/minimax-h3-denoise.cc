#include "generative-models/minimax-h3/minimax-h3-denoise.h"

#include "generative-models/minimax-h3/minimax-h3-scheduler.h"
#include "generative-models/krea2/er-sde.h"
#include "generative-models/shared/motion-cache.h"
#include "generative-models/shared/sage-attention.h"
#include "generative-models/spec-keys.h"
#include "common/perf-flops.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

using metal_compute::SharedBuffer;

namespace {

inline std::uint16_t
f32_to_bf16_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float
bf16_to_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

}  // namespace

bool
motion_cache_gathers(const MetalMiniMaxH3Transformer::Config& cfg,
                     int grid_h, int grid_w, int video_rows,
                     int audio_rows, int subsample,
                     MotionCacheGathers* out, std::string* why)
{
  auto no = [&](std::string m) {
    if (why != nullptr) { *why = std::move(m); }
    return false;
  };
  const int ph = cfg.patch_h, pw = cfg.patch_w;
  const int PE = cfg.video_patch_elems();
  const int cells = grid_h * grid_w;
  const int f = std::max(1, subsample);
  if (grid_h <= 0 || grid_w <= 0) {
    return no("the request carries no video grid");
  }
  if (video_rows <= 0 || video_rows % cells != 0) {
    return no(fmt("{} generated rows are not whole {}x{} frames",
                  video_rows, grid_h, grid_w)());
  }
  if (cfg.patch_t != 1) { return no("a temporal patch is not supported"); }
  if ((std::uint64_t)video_rows * (std::uint64_t)PE > 0xffffffffull) {
    return no("the video state is past 32-bit offsets");
  }
  const int lt = video_rows / cells;
  const int H = grid_h * ph, W = grid_w * pw;
  out->channels = cfg.video_channels;
  out->frames   = lt;
  out->plane    = ((H + f - 1) / f) * ((W + f - 1) / f);
  out->video.clear();
  out->video.reserve((std::size_t)out->channels * lt * out->plane);
  for (int c = 0; c < cfg.video_channels; ++c) {
    for (int t = 0; t < lt; ++t) {
      for (int y = 0; y < H; y += f) {
        for (int x = 0; x < W; x += f) {
          const std::size_t row = (std::size_t)t * cells +
                                  (std::size_t)(y / ph) * grid_w +
                                  (std::size_t)(x / pw);
          const std::size_t el =
              ((std::size_t)c * ph + (std::size_t)(y % ph)) * pw +
              (std::size_t)(x % pw);
          out->video.push_back((std::uint32_t)(row * PE + el));
        }
      }
    }
  }
  out->audio.clear();
  const int AC = cfg.audio_channels;
  if (audio_rows > 0 && audio_rows % minimax_h3::kAudioChannels == 0) {
    const int alat = audio_rows / minimax_h3::kAudioChannels;
    for (int ch = 0; ch < minimax_h3::kAudioChannels; ++ch) {
      for (int t = 0; t < alat; t += f) {
        for (int k = 0; k < AC; ++k) {
          out->audio.push_back(
              (std::uint32_t)(((std::size_t)ch * alat + t) * AC + k));
        }
      }
    }
  }
  return true;
}

const char*
step_update_name(StepUpdate u)
{
  switch (u) {
    case StepUpdate::kAuto:         return "auto";
    case StepUpdate::kEuler:        return "euler";
    case StepUpdate::kRenoise:      return "renoise";
    case StepUpdate::kResMultistep: return "res_multistep";
    case StepUpdate::kVelocity:     return "velocity";
    case StepUpdate::kErSde:        return "er_sde";
  }
  return "auto";
}

bool
sampler_choice_from_spec(const FlexData& spec, SamplerChoice* out,
                         std::string* why)
{
  namespace k = sampler_spec;
  *out = SamplerChoice{};
  auto no = [&](std::string m) {
    if (why != nullptr) { *why = std::move(m); }
    out->update = StepUpdate::kAuto;
    return false;
  };
  if (!spec.is_object()) { return no("the beat is not a sampler spec"); }
  const auto o = spec.as_object();
  // A spec with no method names the spec's own default, euler.
  out->method = o.contains(k::kMethod)
      ? std::string(o.at(k::kMethod).as_string("")) : std::string(k::kEuler);
  if (o.contains(k::kSeed)) {
    out->seed = (std::uint64_t)o.at(k::kSeed).as_int(0);
  }
  const std::string& m = out->method;
  if (m == k::kEuler) {
    out->update = StepUpdate::kEuler;
  } else if (m == k::kDmd || m == "dmd_student" || m == "turbo" ||
             m == "lcm") {
    // The DMD student's step is this model's re-noising one: the clean
    // estimate at each sigma, then fresh noise to the next -- which is
    // also ComfyUI's "lcm". The spec's conditioning_sigma shapes ITS
    // schedule; H3 runs its own.
    out->update = StepUpdate::kRenoise;
    if (o.contains(k::kConditioningSigma) &&
        o.at(k::kConditioningSigma).as_real(0.0) != 0.0) {
      out->note = fmt("its conditioning_sigma {} is not read -- minimax-h3 "
                      "runs its own grid",
                      o.at(k::kConditioningSigma).as_real(0.0))();
    }
  } else if (m == k::kResMultistep) {
    out->update = StepUpdate::kResMultistep;
  } else if (m == k::kErSde) {
    out->update = StepUpdate::kErSde;
  } else if (m == k::kHeun || m == k::kDpmpp2m || m == k::kDpmppSde ||
             m == "dpm++_2m" || m == "dpm++_sde") {
    return no(fmt("'{}' is not one minimax-h3 runs: it runs euler, dmd "
                  "(re-noising), res_multistep and er_sde, one forward a "
                  "step each{}", m,
                  m == k::kDpmpp2m || m == "dpm++_2m"
                      ? "" : " -- this one takes two")());
  } else {
    return no(fmt("'{}' is not one minimax-h3 runs: it runs euler, dmd "
                  "(re-noising), res_multistep and er_sde", m)());
  }
  return true;
}

bool
dial_branches_share_a_step(const std::vector<DialBranch>& branches)
{
  int live = 0;
  for (const DialBranch& b : branches) {
    bool any = false;
    for (const std::vector<float>* m : {&b.video, &b.audio}) {
      for (float w : *m) { any = any || w != 0.0f; }
    }
    if (b.steps > 0 && any) { ++live; }
  }
  return live > 1;
}

std::size_t
denoise_host_bytes(const minimax_h3::PackedLayout& L,
                   const MetalMiniMaxH3Transformer::Config& cfg,
                   bool motion_cache, bool preview,
                   const std::vector<DialBranch>* dials,
                   StepUpdate update)
{
  const std::size_t v =
      (std::size_t)L.num_video_rows * (std::size_t)cfg.video_patch_elems();
  const std::size_t a =
      (std::size_t)L.num_audio_rows * (std::size_t)cfg.audio_channels;
  // vel_v / vel_a; rn_v / rn_a or vprev / aprev; MotionCache's rv / ra;
  // preview_x0; the undialled velocity two dial branches blend against.
  std::size_t n = 2 * (v + a);
  if (motion_cache) { n += v + a; }
  if (preview) { n += v; }
  if (dials != nullptr && dial_branches_share_a_step(*dials)) {
    n += v + a;
  }
  // er_sde: each modality's last x0 and first difference, the new
  // difference while a step forms it, and the x0 it is handed.
  if (update == StepUpdate::kErSde) { n += 4 * v + 3 * a; }
  return n * sizeof(float);
}

void
blend_dial_velocity(float* out, const float* base,
                    const std::uint16_t* dialled_bf16, std::size_t rows,
                    std::size_t width, const std::vector<float>& m,
                    int cycle)
{
  if (m.empty() || cycle < 1) { return; }
  const std::size_t groups = m.size() * (std::size_t)cycle;
  if (rows % groups != 0) { return; }
  const std::size_t per = rows / groups;
  for (std::size_t r = 0; r < rows; ++r) {
    const float w = m[(r / per) % m.size()];
    // M 0 is the undialled velocity exactly: nothing to add, and a
    // non-finite dialled row cannot reach it.
    if (w == 0.0f) { continue; }
    float* o = out + r * width;
    const std::uint16_t* d = dialled_bf16 + r * width;
    if (base == nullptr) {
      // torch.lerp: exact at both ends.
      for (std::size_t k = 0; k < width; ++k) {
        const float b = o[k], e = bf16_to_f32_(d[k]);
        o[k] = std::fabs(w) < 0.5f ? b + w * (e - b)
                                   : e - (e - b) * (1.0f - w);
      }
    } else {
      const float* b = base + r * width;
      for (std::size_t k = 0; k < width; ++k) {
        o[k] += w * (bf16_to_f32_(d[k]) - b[k]);
      }
    }
  }
}

std::size_t
drop_rows(void* rows, std::size_t row_bytes, std::size_t n_rows,
          const std::vector<minimax_h3::RowRun>& drop)
{
  auto* p = static_cast<std::uint8_t*>(rows);
  std::size_t to = 0, at = 0;
  auto keep = [&](std::size_t end) {
    if (end > at) {
      std::memmove(p + to * row_bytes, p + at * row_bytes,
                   (end - at) * row_bytes);
      to += end - at;
    }
  };
  for (const minimax_h3::RowRun& r : drop) {
    keep((std::size_t)r.start);
    at = (std::size_t)(r.start + r.count);
  }
  keep(n_rows);
  return to;
}

bool
plan_pin_releases(const std::vector<PinHold>& pins,
                  const std::vector<minimax_h3::Guide>& own_guides,
                  int rows_per_frame, const minimax_h3::PackedLayout& first,
                  const PackGuides& pack,
                  std::vector<minimax_h3::PackedLayout>* layouts,
                  std::vector<LayoutChange>* changes)
{
  std::set<int> ends;
  for (const PinHold& p : pins) {
    if (p.steps > 0) { ends.insert(p.steps); }
  }
  layouts->clear();
  changes->clear();
  // Reserved, so the changes' borrowed layouts stay put.
  layouts->reserve(ends.size());
  for (int end : ends) {
    LayoutChange ch;
    ch.step = end;
    std::vector<minimax_h3::Guide> gs = own_guides;
    // Where the pins still held before this step begin: they are the last
    // of the conditioning video rows.
    int live = 0;
    for (const PinHold& p : pins) {
      live += p.steps == 0 || p.steps >= end ? 1 : 0;
    }
    const minimax_h3::PackedLayout& from =
        layouts->empty() ? first : layouts->back();
    int at = from.num_condition_video_rows - live * rows_per_frame;
    for (const PinHold& p : pins) {
      if (p.steps != 0 && p.steps < end) { continue; }
      if (p.steps == end) {
        ch.drop.push_back({at, rows_per_frame});
      } else {
        gs.push_back({p.frame, 1, 0});
      }
      at += rows_per_frame;
    }
    minimax_h3::PackedLayout next;
    if (!pack(gs, &next)) { return false; }
    layouts->push_back(std::move(next));
    ch.layout = &layouts->back();
    changes->push_back(std::move(ch));
  }
  return true;
}

bool
denoise(const DenoiseRequest& req, std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  // A layout with no audio rows (MiniMax-H3-Image) has no audio state.
  if (req.dit == nullptr || req.layout == nullptr || req.text == nullptr ||
      req.video == nullptr ||
      (req.audio == nullptr && !req.layout->audio_indices.empty())) {
    return fail("denoise: incomplete request");
  }
  const minimax_h3::PackedLayout& L = *req.layout;
  const auto& cfg = req.dit->config();
  const int PE   = cfg.video_patch_elems();
  const int AC   = cfg.audio_channels;
  // Conditioning rows lead each modality's buffer and are never
  // stepped. Video has always had them (a keyframe anchor); AUDIO has
  // them only in `ref2va`, where a reference soundtrack rides through
  // at its own fixed level -- so the audio slice is offset the same way
  // the video slice always was, rather than starting at row 0.
  const int ncond = L.num_condition_video_rows;
  const int nvid  = L.num_video_rows;         // generated rows only
  const int ncaud = L.num_condition_audio_rows;
  const int naud  = L.num_audio_rows;         // generated rows only
  const int vrows = (int)L.video_indices.size();
  const int arows = (int)L.audio_indices.size();
  if (vrows != ncond + nvid) {
    return fail("denoise: layout video_indices does not match "
                "condition + generated rows");
  }
  if (arows != ncaud + naud) {
    return fail("denoise: layout audio_indices does not match "
                "reference + generated rows");
  }
  if (nvid <= 0) { return fail("denoise: nothing to generate"); }
  // A per-frame strength: rows a latent frame.
  const int fs_frames = (int)req.frame_strength.size();
  int fs_tpf = 0;
  if (fs_frames > 0) {
    if (req.refine_sigmas.empty() || req.refine_clean == nullptr ||
        req.refine_noise == nullptr) {
      return fail("denoise: a per-frame strength needs a refine, its "
                  "clean latent and its noise");
    }
    if (nvid % fs_frames != 0) {
      return fail(fmt("denoise: {} per-frame strengths do not divide the "
                      "{} generated video rows", fs_frames, nvid)());
    }
    if (!req.layout_changes.empty()) {
      return fail("denoise: a per-frame strength beside a layout change");
    }
    fs_tpf = nvid / fs_frames;
  }
  // The layouts this one becomes: the same request less conditioning
  // video rows, checked before anything is spent.
  {
    const minimax_h3::PackedLayout* p = &L;
    int from = 0;
    for (const LayoutChange& ch : req.layout_changes) {
      if (ch.layout == nullptr || ch.step <= from) {
        return fail("denoise: a layout change needs a layout and a step "
                    "past the one before it");
      }
      int gone = 0, at = 0;
      for (const minimax_h3::RowRun& r : ch.drop) {
        if (r.start < at || r.count <= 0 ||
            r.start + r.count > p->num_condition_video_rows) {
          return fail("denoise: a layout change drops rows that are not "
                      "conditioning rows");
        }
        at = r.start + r.count;
        gone += r.count;
      }
      const minimax_h3::PackedLayout& n = *ch.layout;
      if (gone == 0 ||
          n.num_condition_video_rows != p->num_condition_video_rows - gone ||
          n.num_video_rows != nvid || n.num_audio_rows != naud ||
          n.num_condition_audio_rows != ncaud ||
          n.num_text_rows != L.num_text_rows ||
          n.video_indices.size() != p->video_indices.size() -
                                        (std::size_t)gone) {
        return fail("denoise: a changed layout is not the one before it "
                    "less the rows it drops");
      }
      p = ch.layout;
      from = ch.step;
    }
  }
  auto layout_at = [&](int i) -> const minimax_h3::PackedLayout& {
    const minimax_h3::PackedLayout* p = &L;
    for (const LayoutChange& ch : req.layout_changes) {
      if (i >= ch.step) { p = ch.layout; }
    }
    return *p;
  };

  MiniMaxH3Scheduler sv(req.video_shift);
  MiniMaxH3Scheduler sa(req.audio_shift);
  std::vector<float> vprev, aprev;
  // A FLOW-MAP adapter conditions each step on where it lands, so the
  // loop hands the DiT (t, r) pairs rather than t alone -- and runs the
  // grid the adapter was distilled on unless the caller named another.
  const bool two_time = req.dit->two_time_active();
  const MetalMiniMaxH3Transformer::FlowMap* fm = req.dit->flow_map();
  const bool refine = !req.refine_sigmas.empty();
  // A refine's audio is HELD (Open-H3-Regenerate-2K: an encoded
  // silence) unless it is a two-stage adapter's second stage.
  const bool hold_audio = refine ? !req.refine_audio : req.hold_audio;
  // The video's sigmas as given, below a refine's (which are the same
  // thing for a refine) and above every other grid.
  const bool given = !refine && !req.video_sigmas.empty();
  const std::vector<float>* grid =
      given ? nullptr
      : !req.sigma_grid.empty() ? &req.sigma_grid
      : (two_time && fm != nullptr && !fm->sigmas.empty()) ? &fm->sigmas
                                                           : nullptr;
  // An adapter's SAMPLING CONTRACT: its grid, shifted in double, and its
  // update. Below an explicit grid and a flow map (load() refuses a
  // contract beside one). VPIPE_H3_RENOISE=0 keeps the grid and steps it
  // by Euler, for the A/B the release says is not equivalent.
  const MetalMiniMaxH3Transformer::SamplingContract* sc =
      grid == nullptr && !given ? req.dit->sampling_contract() : nullptr;
  bool renoise = sc != nullptr && sc->renoise &&
                 !(refine && req.refine_contract ==
                                 DenoiseRequest::RefineContract::kReplaced);
  if (const char* e = std::getenv("VPIPE_H3_RENOISE")) {
    renoise = renoise && std::atoi(e) != 0;
  }
  // `res_multistep` -- the second-order sampler the reference template
  // ships -- against the first-order Euler this loop has always used.
  // Not the default: it changes BOTH modalities' output, and the video
  // at 4 steps is already good. The env var is the dev A/B; a sampler
  // spec asks for it by name.
  bool res_ms =
      !refine && std::getenv("VPIPE_H3_RES_MULTISTEP") != nullptr;
  // An update asked for by name replaces the loop's own choice.
  switch (req.update) {
    case StepUpdate::kAuto: break;
    case StepUpdate::kEuler:
      renoise = false;
      res_ms = false;
      break;
    case StepUpdate::kRenoise:
      renoise = true;
      res_ms = false;
      break;
    case StepUpdate::kResMultistep:
      renoise = false;
      res_ms = true;
      break;
    case StepUpdate::kVelocity:
    case StepUpdate::kErSde:
      renoise = false;
      res_ms = false;
      break;
  }
  const bool er_sde = req.update == StepUpdate::kErSde;
  const bool vel_form = req.update == StepUpdate::kVelocity;
  if (fs_frames > 0 && (renoise || res_ms || two_time)) {
    return fail("denoise: a per-frame strength needs Euler or er_sde (not "
                "a re-noising sampler, res_multistep or a flow map)");
  }
  if (req.step_heads && req.dit->step_heads() <= 0) {
    return fail("denoise: per-step heads asked for and the DiT has none "
                "(set_step_heads)");
  }
  for (int h : req.step_head_of) {
    if (h >= req.dit->step_heads()) {
      return fail(fmt("denoise: output head {} asked for, {} loaded "
                      "(set_step_heads)", h, req.dit->step_heads())());
    }
  }
  // A flow map's velocity is its AVERAGE over the jump to the next sigma,
  // so Euler lands where it was trained to; read as an instantaneous
  // velocity (an x0 estimate, a multistep's history) it lands elsewhere.
  if (two_time && (req.update == StepUpdate::kRenoise ||
                   req.update == StepUpdate::kResMultistep ||
                   req.update == StepUpdate::kErSde)) {
    return fail(fmt("denoise: a flow-map adapter ({}) steps by its jump, "
                    "Euler; it cannot run {}", fm != nullptr ? fm->version
                                                             : "live",
                    step_update_name(req.update))());
  }
  // AnyFlow 2.0 alike: its curvature heads give the velocity's mean
  // over (t, r), not dx/dt at t, and a single-head file learned the
  // release grid's Euler steps (anyflow2_live).
  if (req.dit->anyflow2_live() &&
      (req.update == StepUpdate::kRenoise ||
       req.update == StepUpdate::kResMultistep ||
       req.update == StepUpdate::kErSde)) {
    return fail(fmt("denoise: AnyFlow 2.0 steps by Euler on its grid; it "
                    "cannot run {}", step_update_name(req.update))());
  }
  if (refine) {
    // A flow-map adapter runs here too (Open-H3-Regenerate-2K-IC: the
    // last steps of HyperFlow's grid from the upscaled draft): each step
    // jumps from sigma i to sigma i + 1, so the generated rows carry
    // (1 - sigma_i, 1 - sigma_i+1) -- set_sigmas_as_run's timesteps and
    // endpoints -- and the rows a refine holds, r = t.
    // A TWO-STAGE contract's second stage is a refine of its own draft:
    // allowed, its sigmas the caller's (the contract's tail). So is a
    // second pass under a one-stage one, where the caller says so.
    if (sc != nullptr && sc->split <= 0 &&
        req.refine_contract == DenoiseRequest::RefineContract::kRefused) {
      return fail("denoise: a refine names its own sigmas and cannot run "
                  "an adapter's sampling contract (" + sc->release + ")");
    }
    if (!sv.set_sigmas_as_run(req.refine_sigmas)) {
      return fail(fmt("denoise: the refine's {} sigmas are not a strictly "
                      "decreasing grid from at most 1 to exactly 0",
                      req.refine_sigmas.size())());
    }
    // Its soundtrack stepped on the same sigmas mapped to the audio's
    // shift: ComfyUI's carried audio, (sigma_v / sigma_a) x_audio on the
    // video's schedule, is exactly this Euler on the audio's own.
    if (req.refine_audio &&
        !sa.set_sigmas_mapped(req.refine_sigmas, req.video_shift)) {
      return fail(fmt("denoise: the refine's {} sigmas do not stay a "
                      "strictly decreasing grid mapped to the audio's "
                      "shift ({:.4g} from {:.4g})", req.refine_sigmas.size(),
                      req.audio_shift, req.video_shift)());
    }
  } else if (given) {
    std::string why;
    if (!MiniMaxH3Scheduler::sigmas_ok(req.video_sigmas, &why)) {
      return fail("denoise: the video's sigmas: " + why);
    }
    if (!sv.set_sigmas_mapped(req.video_sigmas, req.video_shift) ||
        !sa.set_sigmas_mapped(req.video_sigmas, req.video_shift)) {
      return fail(fmt("denoise: the video's {} sigmas do not stay a "
                      "strictly decreasing grid mapped to the audio's "
                      "shift ({:.4g} from {:.4g})", req.video_sigmas.size(),
                      req.audio_shift, req.video_shift)());
    }
  } else if (sc != nullptr) {
    // A pi-Flow contract's grid is float32 values shifted in float32.
    const std::vector<float> g32(sc->sigmas.begin(), sc->sigmas.end());
    if (sc->shift_f32 ? !sv.set_sigmas(g32) || !sa.set_sigmas(g32)
                      : !sv.set_sigmas_shifted(sc->sigmas) ||
                            !sa.set_sigmas_shifted(sc->sigmas)) {
      return fail(fmt("denoise: the sampling contract's grid ({} points) "
                      "is not a strictly decreasing 1 -> 0 grid under "
                      "shifts {:.4g}/{:.4g}", sc->sigmas.size(),
                      req.video_shift, req.audio_shift)());
    }
  } else if (grid != nullptr) {
    if (!sv.set_sigmas(*grid) || !sa.set_sigmas(*grid)) {
      return fail(fmt("denoise: the {} sigma grid ({} points) is not a "
                      "strictly decreasing 1 -> 0 grid under shifts "
                      "{:.4g}/{:.4g}",
                      grid == &req.sigma_grid ? "requested" : "adapter's",
                      grid->size(), req.video_shift, req.audio_shift)());
    }
  } else if (req.num_steps < 1 ||
             !sv.set_timesteps(req.num_steps + 1) ||
             !sa.set_timesteps(req.num_steps + 1)) {
    // `num_steps` counts FORWARDS, and the scheduler takes grid POINTS:
    // N steps is the N + 1 points of linspace(1, 0, N + 1), the terminal
    // zero included. See DenoiseRequest::num_steps for why the two differ.
    return fail("denoise: bad step count " + std::to_string(req.num_steps));
  }
  // The audio's own sigmas as run, in place of what the branch above
  // gave it: as many points as the video's, so the steps pair.
  if (!refine && !hold_audio && !req.audio_sigmas.empty()) {
    std::string why;
    if (!MiniMaxH3Scheduler::sigmas_ok(req.audio_sigmas, &why)) {
      return fail("denoise: the audio's sigmas: " + why);
    }
    if (!sa.set_sigmas_as_run(req.audio_sigmas)) {
      return fail(fmt("denoise: the audio's {} sigmas are not a strictly "
                      "decreasing grid from at most 1 to exactly 0",
                      req.audio_sigmas.size())());
    }
    if (sa.num_inference_steps() != sv.num_inference_steps()) {
      // Say what fixed the video's count: a fixed grid does not follow
      // the audio's, so the list must be made to fit it.
      const std::string from =
          given ? std::string("the video's sigmas as given")
          : sc != nullptr ? "the sampling contract of " + sc->release
          : grid == &req.sigma_grid ? std::string("the requested grid")
          : grid != nullptr ? fmt("the flow-map adapter's grid ({})",
                                  fm != nullptr ? fm->version : "live")()
          : fmt("the step count, {}", req.num_steps)();
      return fail(fmt("denoise: the audio's {} sigmas make {} steps, the "
                      "video's schedule {} ({}): give both as many",
                      req.audio_sigmas.size(), sa.num_inference_steps(),
                      sv.num_inference_steps(), from)());
    }
  }
  // The shift collapses duplicate sigmas, and it does so at whichever
  // grid points ITS shift happens to collide -- so the two schedules can
  // come back with different lengths from the same request. Step i of
  // one has to pair with step i of the other, so run the shorter.
  // Held audio runs no schedule.
  const int steps = hold_audio ? sv.num_inference_steps()
                               : std::min(sv.num_inference_steps(),
                                          sa.num_inference_steps());
  if (steps <= 0) { return fail("denoise: empty schedule"); }
  // The video token attention map, at this clip's latent frames.
  std::vector<std::uint8_t> video_map;
  if (req.video_attention.active()) {
    const int tpf = req.video_grid_h * req.video_grid_w;
    if (tpf <= 0 || nvid % tpf != 0) {
      return fail("denoise: a video attention map needs the generated "
                  "video's latent grid");
    }
    std::string why;
    if (!req.video_attention.expand(nvid / tpf, &video_map, &why)) {
      return fail("denoise: " + why);
    }
  }
  // ...and where its pins follow their chunk, rebuilt per layout (a pin
  // let go leaves it) in the step loop below.
  const bool vm_pin_follow = !video_map.empty() &&
                             req.video_attention.pins_follow &&
                             !req.pins.empty();
  const int vm_tpf = req.video_grid_h * req.video_grid_w;
  const int vm_frames = vm_tpf > 0 ? nvid / vm_tpf : 0;
  std::vector<std::uint8_t> vm_pinned;
  int vm_pins = 0, vm_pin_row = 0;
  const minimax_h3::PackedLayout* vm_pin_layout = nullptr;

  metal_compute::MetalCompute* mc = req.dit->metal_compute();
  if (mc == nullptr) { return fail("denoise: no metal-compute"); }
  SharedBuffer vb = mc->make_shared_buffer((std::size_t)vrows * PE * 2);
  // Sized by the TOTAL audio rows, not the generated ones: a `ref2va`
  // request hands in a reference block per soundtrack ahead of them,
  // and the head writes every row it is given.
  SharedBuffer ab = mc->make_shared_buffer((std::size_t)arows * AC * 2);
  if (vb.empty() || (naud > 0 && ab.empty())) {
    return fail("denoise: activation allocation failed");
  }

  // Per-step trace, opt-in: it costs two extra host passes over the
  // velocity and one line of log per step.
  const SessionContextIntf* sess =
      mc != nullptr ? mc->session() : nullptr;
  const bool prof =
      sess != nullptr && std::getenv("VPIPE_H3_DENOISE_PROFILE") != nullptr;

  std::vector<float> uniq, uniq_r;
  std::vector<int>   row_idx;
  // The one place a step's row plan is built, so the bake below and the
  // forward in the loop cannot disagree about it.
  auto plan = [&](int i, std::vector<float>* u, std::vector<float>* ur,
                  std::vector<int>* ri) {
    const float tv = sv.timesteps()[(std::size_t)i];
    // A refine's held audio is clean at every step.
    const float ta = hold_audio ? req.condition_audio_timestep
                                : sa.timesteps()[(std::size_t)i];
    if (two_time) {
      // Held audio stays where it is: r = t.
      const float ra = hold_audio ? ta : sa.endpoints()[(std::size_t)i];
      minimax_h3::build_row_time_pairs(
          layout_at(i), tv, sv.endpoints()[(std::size_t)i], ta, ra,
          req.condition_timestep, u, ur, ri, req.condition_audio_timestep);
    } else {
      minimax_h3::build_row_timesteps(layout_at(i), tv, ta,
                                      req.condition_timestep, u, ri,
                                      req.condition_audio_timestep);
      ur->clear();
    }
  };

  // An AnyFlow 2.0 adapter's curvature heads, folded for each step's
  // interval: the video's (t, r) and the audio's -- a held soundtrack's
  // r = t, a point.
  // VPIPE_H3_ANYFLOW2_HEADS=0 runs the checkpoint's heads in their place:
  // the dev A/B of what the heads do.
  bool basis = false;
  const char* he = std::getenv("VPIPE_H3_ANYFLOW2_HEADS");
  if (req.dit->basis_heads() && (he == nullptr || std::atoi(he) != 0)) {
    std::vector<float> bvt, bvr, bat, bar;
    for (int i = 0; i < steps; ++i) {
      const std::size_t k = (std::size_t)i;
      bvt.push_back(sv.timesteps()[k]);
      bvr.push_back(sv.endpoints()[k]);
      const float ta = hold_audio ? req.condition_audio_timestep
                                  : sa.timesteps()[k];
      bat.push_back(ta);
      bar.push_back(hold_audio ? ta : sa.endpoints()[k]);
    }
    std::string berr;
    if (!req.dit->set_basis_steps(bvt, bvr, bat, bar, &berr)) {
      return fail("denoise: " + berr);
    }
    basis = true;
  }

  // Precompute every step's modulation before the loop, which is the one
  // place that can: the two schedules are fully built by now and the
  // condition timesteps are constants, so every timestep this run will
  // ever ask for is known. That lets the DiT drop the 50 AdaLN
  // projections -- 55% of the 4-bit checkpoint -- and a streaming run
  // stops re-reading them on every step.
  //
  // Advisory. A refusal (a schedule long enough that the tables cost
  // more than they save) is logged and the loop runs exactly as before,
  // because this is a memory optimization and not a correctness step.
  bool baked = false;
  {
    std::vector<std::vector<float>> sched, sched_r;
    sched.reserve((std::size_t)steps);
    for (int i = 0; i < steps; ++i) {
      std::vector<float> u, ur;
      std::vector<int>   ri;
      plan(i, &u, &ur, &ri);
      sched.push_back(std::move(u));
      sched_r.push_back(std::move(ur));
    }
    std::string berr;
    // The A/B. Baking trades a per-step read of 55% of the checkpoint for
    // one up-front read, which is unambiguously less I/O -- but on a
    // passively cooled box less I/O means the GPU stops waiting and
    // starts drawing power, and the clock it loses to that can cost more
    // than the reads. Whether it is a win is therefore a property of the
    // MACHINE, and this switch is how to find out on a given one.
    if (std::getenv("VPIPE_H3_NO_ADALN_BAKE") != nullptr) {
      berr = "disabled by VPIPE_H3_NO_ADALN_BAKE";
      baked = false;
    } else {
      baked = req.dit->bake_adaln(sched, &berr,
                                  two_time ? &sched_r : nullptr);
    }
    if (!baked && sess != nullptr) {
      sess->log_normal(fmt("denoise: AdaLN not baked ({}); running the "
                           "projections per step", berr));
    }
    // A rank of a split DiT holds no AdaLN projection (load() leaves it
    // in the checkpoint): its modulation is the bake's -- or, PRUNED (a
    // pruned checkpoint, or a split training run's, pruned at load), its
    // curve's, which runs any schedule unbaked.
    if (!baked && req.dit->config().tp.active() &&
        !req.dit->config().pruned()) {
      return fail("denoise: a rank of a split DiT needs the AdaLN bake ("
                  + berr + ")");
    }
  }

  // MotionCache: a step whose forward a cached residual predicts well
  // enough runs no forward at all. The window is a fraction of the
  // sampling range mapped through the VIDEO shift -- the schedule the
  // reference's sampler carries, the audio being mapped onto it -- and
  // the estimator reads the generated rows only, through gathers that
  // undo this loop's patch packing.
  motion_cache::Config mcfg = motion_cache::config_from_flex(req.accel);
  // Not on a rank of a split DiT: whether a step's forward is skipped is
  // judged from this rank's own sums, which differ from the others' by
  // rounding -- one rank skipping a forward its peer runs would leave
  // the two out of step at their next exchange.
  if (mcfg.enabled && req.dit->config().tp.active()) {
    mcfg.enabled = false;
    if (sess != nullptr) {
      sess->info(fmt("h3-denoise: MotionCache off on a rank of a split "
                     "DiT"));
    }
  }
  // Nor where a step's velocity is its MEAN over the step's interval (a
  // flow map; AnyFlow 2.0's curvature heads), or a few-step
  // distillation's on its own grid (AnyFlow 2.0 with one head): a
  // residual from one step's forward predicts another's wrongly.
  if (mcfg.enabled && (two_time || req.dit->anyflow2_live())) {
    mcfg.enabled = false;
    if (sess != nullptr) {
      sess->info(fmt("h3-denoise: MotionCache off -- {} steps by its "
                     "own velocity a step",
                     two_time ? "the flow-map adapter" : "AnyFlow 2.0"));
    }
  }
  // Sage's int8 P*V from this step on (sage::Config::pv8_from_step): the
  // steps before, which settle a clip's layout, keep the int8 QK alone.
  // Unsaid, the first quarter of the steps.
  // Steps are counted in the schedule this request continues
  // (schedule_step0): a two-stage refine's first is the draft's last + 1.
  const int step0 = std::max(0, req.schedule_step0);
  const int sched_steps = req.schedule_steps > 0
                              ? std::max(req.schedule_steps,
                                         step0 + req.num_steps)
                              : step0 + req.num_steps;
  const sage::Config sage_cfg = sage::config_from_flex(req.accel);
  const int pv8_from_cfg = sage_cfg.pv8_from_step;
  const int pv8_from =
      pv8_from_cfg >= 0 ? pv8_from_cfg : (sched_steps + 3) / 4;
  if (sess != nullptr && sage_cfg.pv8) {
    sess->info(fmt("h3-denoise: sage_pv8 from step {} of {}{}{}, {}",
                   pv8_from, sched_steps,
                   pv8_from_cfg >= 0 ? "" : " (default)",
                   step0 > 0 ? fmt(" -- this request its steps {}..{}",
                                   step0, step0 + req.num_steps - 1)()
                             : std::string(),
                   sage_cfg.pv8_all_rows ? "every row"
                                         : "the video's rows"));
  }
  motion_cache::Cache mcache;
  if (mcfg.enabled) {
    std::string why;
    MotionCacheGathers mg;
    if (!mcache.begin(
            req.accel,
            motion_cache::percent_to_sigma(mcfg.start, req.video_shift),
            motion_cache::percent_to_sigma(mcfg.end, req.video_shift),
            /*x0_sign=*/1.0f)) {
      why = fmt("the window {:.2f}-{:.2f} is empty", mcfg.start,
                mcfg.end)();
    } else if (!motion_cache_gathers(cfg, req.video_grid_h,
                                     req.video_grid_w, nvid, naud,
                                     mcache.subsample(), &mg, &why)) {
      mcache = motion_cache::Cache();
    }
    if (why.empty()) {
      mcache.set_video(mg.video.data(), mg.channels, mg.frames, mg.plane,
                       (std::size_t)nvid * PE);
      if (!mg.audio.empty()) {
        mcache.set_audio(mg.audio.data(), mg.audio.size(),
                         (std::size_t)naud * AC);
      }
      if (sess != nullptr) {
        sess->info(fmt("h3-denoise: motion_cache on -- {}",
                       mcache.describe()));
      }
    } else if (sess != nullptr) {
      sess->warn(fmt("h3-denoise: motion_cache is OFF for this clip: {}",
                     why));
    }
  }
  // Only a computed step fills these; a reused one is filled by the
  // cache. Held across steps so a reuse has somewhere to land.
  std::vector<float> vel_v((std::size_t)nvid * PE);
  std::vector<float> vel_a((std::size_t)naud * AC);
  // Whether the cached residual covers the audio -- a computed step
  // whose head wrote none leaves nothing to reuse there.
  bool cached_audio = false;
  int forwards = 0, reused_steps = 0, steps_run = 0;
  double forward_s = 0.0;
  const auto t_loop0 = std::chrono::steady_clock::now();

  // DIAL BRANCHES (DialBranch): which run at each step, decided here so
  // the forward count is known before the first one.
  const std::size_t nbr = req.dial_branches.size();
  std::vector<char> br_zero(nbr, 0), br_one(nbr, 0);
  for (std::size_t k = 0; k < nbr; ++k) {
    const DialBranch& b = req.dial_branches[k];
    if (b.shift == nullptr || b.shift->empty()) {
      return fail(fmt("denoise: dial branch '{}' has no shift", b.label)());
    }
    if (b.video.empty() || nvid % (int)b.video.size() != 0) {
      return fail(fmt("denoise: dial branch '{}' weighs {} video latent "
                      "frames, which do not divide the {} generated rows",
                      b.label, b.video.size(), nvid)());
    }
    if (!b.audio.empty() &&
        (std::size_t)naud != (std::size_t)minimax_h3::kAudioChannels *
                                 b.audio.size()) {
      return fail(fmt("denoise: dial branch '{}' weighs {} audio latents "
                      "and the clip generates {} audio rows", b.label,
                      b.audio.size(), naud)());
    }
    bool z = true, o = true;
    for (const std::vector<float>* m : {&b.video, &b.audio}) {
      for (float w : *m) {
        z = z && w == 0.0f;
        o = o && w == 1.0f;
      }
    }
    // An audio that is not generated has no weight to be 1.
    br_zero[k] = z;
    br_one[k] = o && (naud == 0 || !b.audio.empty());
  }
  auto live_at = [&](int i) {
    std::vector<std::size_t> live;
    for (std::size_t k = 0; k < nbr; ++k) {
      if (i < req.dial_branches[k].steps && !br_zero[k]) { live.push_back(k); }
    }
    return live;
  };
  auto alone_at = [&](const std::vector<std::size_t>& live) {
    return live.size() == 1 && br_one[live[0]];
  };
  // A step is one forward, plus one a live branch -- none when one
  // branch alone runs in place of the undialled forward.
  int units_total = 0, units_done = 0, dial_forwards = 0;
  for (int i = 0; i < steps; ++i) {
    const auto live = live_at(i);
    units_total += 1 + (alone_at(live) ? 0 : (int)live.size());
  }
  bool stop_asked = false;
  auto unit_done = [&]() {
    ++units_done;
    if (req.forward_progress &&
        !req.forward_progress(units_done, units_total)) {
      stop_asked = true;
    }
  };
  std::vector<float> base_v, base_a;

  // A preview's clean estimate, filled only on a step that renders one.
  std::vector<float> preview_x0;
  // The re-noising sampler's FRESH NOISE: a stream of its own off the
  // request's seed (the initial noise a caller drew from the same seed
  // is not repeated), drawn each step but the last -- the video's
  // generated rows, then the audio's, as the reference draws them. A
  // SECOND PASS on the contract's grid has another stream: handed its
  // draft's seed it would lay the draft's noise over the larger frame
  // again, row for row from the top.
  std::mt19937_64 rn_rng;
  {
    const bool second = refine && req.refine_contract ==
                                      DenoiseRequest::RefineContract::kGrid;
    std::seed_seq ss{(std::uint32_t)req.seed,
                     (std::uint32_t)(req.seed >> 32),
                     second ? 0x72656e32u : 0x72656e6fu};
    rn_rng.seed(ss);
  }
  std::normal_distribution<float> rn_nd(0.0f, 1.0f);
  std::vector<float> rn_v, rn_a;
  auto draw = [&](std::vector<float>* out, std::size_t n) {
    out->resize(n);
    for (float& v : *out) { v = rn_nd(rn_rng); }
  };
  // er_sde (ComfyUI's): x0 = x + sigma v off the velocity, then the
  // solver's update over the grid's sigmas (a first sigma of 1 offset to
  // its 1e-4 point at the scheduler's shift; the model was asked at the
  // grid's own), fresh noise but on the last step. A per-frame
  // strength's blend reaches it through the velocity (x0 blended).
  genai::ErSdeStepper er_v, er_a;
  std::vector<float> er_x0;
  auto er_step = [&](const MiniMaxH3Scheduler& sch,
                     genai::ErSdeStepper& er, const std::vector<float>& vel,
                     int i, float* x, bool last,
                     std::vector<float>* noise) -> bool {
    std::vector<double> sg(sch.sigmas().begin(), sch.sigmas().end());
    sg = genai::er_sde_offset_first(std::move(sg), sch.shift());
    const double si = sch.sigmas()[(std::size_t)i];
    er_x0.resize(vel.size());
    for (std::size_t k = 0; k < vel.size(); ++k) {
      er_x0[k] = (float)(x[k] + si * vel[k]);
    }
    if (!last) { draw(noise, vel.size()); }
    return er.step(i, sg, x, er_x0.data(), last ? nullptr : noise->data(),
                   vel.size());
  };
  // A DEV PROBE of Sol-Attn's routing, step by step and TEACHER-FORCED:
  // VPIPE_H3_SOL_PROBE="diag:1,1.5,2;exact:1.5,1.75,2" runs every step
  // dense (the trajectory the run keeps), then the same step's input
  // again under each (threshold, tau) arm, and logs each arm's
  // generated-video velocity against the dense one, the share of key
  // blocks it kept and its forward's wall time. The DiT has to have been
  // loaded with sol_attn on (its dense_layers and key block are the
  // config's). Not a mode: a measurement.
  struct SolArm { bool exact; float tau; };
  std::vector<SolArm> sol_probe;
  if (const char* e = std::getenv("VPIPE_H3_SOL_PROBE")) {
    const std::string spec(e);
    std::size_t p0 = 0;
    while (p0 < spec.size()) {
      std::size_t p1 = spec.find(';', p0);
      if (p1 == std::string::npos) { p1 = spec.size(); }
      const std::string part = spec.substr(p0, p1 - p0);
      const std::size_t colon = part.find(':');
      if (colon != std::string::npos) {
        const bool ex = part.compare(0, colon, "exact") == 0;
        std::size_t q0 = colon + 1;
        while (q0 < part.size()) {
          std::size_t q1 = part.find(',', q0);
          if (q1 == std::string::npos) { q1 = part.size(); }
          sol_probe.push_back(
              {ex, std::strtof(part.substr(q0, q1 - q0).c_str(), nullptr)});
          q0 = q1 + 1;
        }
      }
      p0 = p1 + 1;
    }
    if (sess != nullptr) {
      sess->info(fmt("h3-denoise: Sol probe -- every step dense, then {} "
                     "routed arm(s) on the same input", sol_probe.size()));
    }
  }
  // ...and Spark-Attn's: VPIPE_H3_SPARK_PROBE="none:0.05,0.1;qk:0.1;
  // pv8:0.1" runs every step DENSE WITHOUT SAGE, then each arm (Sage off,
  // its int8 QK, or QK + P*V; at that top-k share) on the same input.
  // The DiT has to have been loaded with spark_attn on, and with
  // sage_attn (+ sage_pv8) for the Sage arms.
  struct SparkArm { int sage; float topk; };
  std::vector<SparkArm> spark_probe;
  int spark_probe_steps = -1;
  if (const char* e = std::getenv("VPIPE_H3_SPARK_PROBE_STEPS")) {
    spark_probe_steps = std::atoi(e);
  }
  if (const char* e = std::getenv("VPIPE_H3_SPARK_PROBE")) {
    const std::string spec(e);
    std::size_t p0 = 0;
    while (p0 < spec.size()) {
      std::size_t p1 = spec.find(';', p0);
      if (p1 == std::string::npos) { p1 = spec.size(); }
      const std::string part = spec.substr(p0, p1 - p0);
      const std::size_t colon = part.find(':');
      if (colon != std::string::npos) {
        const std::string kind = part.substr(0, colon);
        const int sg = kind == "pv8" ? 2 : kind == "qk" ? 1 : 0;
        std::size_t q0 = colon + 1;
        while (q0 < part.size()) {
          std::size_t q1 = part.find(',', q0);
          if (q1 == std::string::npos) { q1 = part.size(); }
          spark_probe.push_back(
              {sg, std::strtof(part.substr(q0, q1 - q0).c_str(), nullptr)});
          q0 = q1 + 1;
        }
      }
      p0 = p1 + 1;
    }
    if (sess != nullptr) {
      sess->info(fmt("h3-denoise: Spark probe -- every step dense without "
                     "Sage, then {} arm(s) on the same input",
                     spark_probe.size()));
    }
  }
  if (!req.sol_tau_steps.empty() && sess != nullptr &&
      req.dit->config().sol.enabled) {
    std::string taus;
    for (std::size_t k = 0; k < req.sol_tau_steps.size(); ++k) {
      taus += fmt("{}{:.2f}", k > 0 ? ", " : "",
                  (double)req.sol_tau_steps[k])();
    }
    sess->info(fmt("h3-denoise: Sol-Attn tau by step {} (the last for any "
                   "step past it), threshold '{}'", taus,
                   sol::threshold_name(req.dit->config().sol.thresh)));
  }
  if (!req.vdn_range_steps.empty() && sess != nullptr &&
      req.dit->has_linear_branch()) {
    std::string rs;
    for (std::size_t k = 0; k < req.vdn_range_steps.size(); ++k) {
      const int r = req.vdn_range_steps[k];
      rs += fmt("{}{}", k > 0 ? ", " : "",
                r < 0 ? req.dit->vdn_checkpoint_radius() : r)();
    }
    sess->info(fmt("h3-denoise: VDN softmax window by step {} chunk(s) "
                   "either side (the last for any step past it), the "
                   "linear half beyond", rs));
  }
  // How the steps are taken and on what grid, whenever either is not
  // the loop's plain default: the line that says a sampler or a grid the
  // graph named actually ran.
  if (sess != nullptr &&
      (renoise || res_ms || given || req.update != StepUpdate::kAuto ||
       (!refine && !req.audio_sigmas.empty()))) {
    const char* how =
        renoise ? "RE-NOISED (x0 at each sigma, then fresh noise to the "
                  "next)"
        : res_ms ? "by res_multistep"
        : er_sde ? "by er_sde"
        : vel_form ? "by Euler in its velocity form"
        : refine ? "by the refine's plain Euler"
                 : "by Euler";
    // kVelocity is the image model's own form (no sampler names it).
    const std::string whose =
        vel_form && (req.step_heads || !req.step_head_of.empty())
            ? std::string("as the checkpoint's per-step heads were "
                          "distilled")
        : vel_form ? std::string("as the release steps")
        : req.update != StepUpdate::kAuto ? std::string("as the sampler asks")
        : sc != nullptr && renoise
            ? fmt("as {}'s sampling contract asks", sc->release)()
        : res_ms ? std::string("VPIPE_H3_RES_MULTISTEP")
                 : std::string("the default");
    std::string on;
    auto list = [](const std::vector<float>& g) {
      std::string r;
      for (float x : g) {
        r += fmt("{}{:.4f}", r.empty() ? "" : ", ", (double)x)();
      }
      return r;
    };
    const bool audio_given =
        !refine && !hold_audio && !req.audio_sigmas.empty();
    if (given) {
      on = audio_given
          ? fmt(", on the video's sigmas as given [{}], the audio's as "
                "given [{}]", list(sv.sigmas()), list(sa.sigmas()))()
          : fmt(", on the video's sigmas as given [{}], the audio's "
                "mapped through shifts {:.4g}/{:.4g} [{}]",
                list(sv.sigmas()), req.video_shift, req.audio_shift,
                list(sa.sigmas()))();
    } else if (sc != nullptr &&
               !(refine && req.refine_contract ==
                               DenoiseRequest::RefineContract::kReplaced)) {
      on = fmt(", on {}'s grid", sc->release)();
    }
    if (audio_given && !given) {
      on += fmt(", the audio's sigmas as given [{}]", list(sa.sigmas()))();
    }
    sess->info(fmt("h3-denoise: {} steps {}, {}{}", steps, how, whose,
                   on));
  }
  // The layout the steps run, and the row of `req.video` each of its video
  // rows is: the request's own until a change lets some go.
  const minimax_h3::PackedLayout* cur = &L;
  std::vector<int> row_src((std::size_t)vrows);
  for (int k = 0; k < vrows; ++k) { row_src[(std::size_t)k] = k; }
  std::size_t next_change = 0;
  for (int i = 0; i < steps; ++i) {
    while (next_change < req.layout_changes.size() &&
           i >= req.layout_changes[next_change].step) {
      const LayoutChange& ch = req.layout_changes[next_change++];
      // Each control's rows go with the video's.
      std::vector<const SharedBuffer*> ctl = req.more_controls;
      if (req.control != nullptr) { ctl.push_back(req.control); }
      for (const SharedBuffer* m : ctl) {
        drop_rows(m->contents(), (std::size_t)cfg.hidden * 2,
                  row_src.size(), ch.drop);
      }
      row_src.resize(drop_rows(row_src.data(), sizeof(int), row_src.size(),
                               ch.drop));
      cur = ch.layout;
      if (sess != nullptr) {
        sess->info(fmt("h3-denoise: from step {} of {} on, {} conditioning "
                       "video rows let go: {} rows a forward", i + 1, steps,
                       vrows - (int)row_src.size(), cur->seq_len));
      }
    }
    const int cvrows = (int)row_src.size();
    const int ccond  = cur->num_condition_video_rows;
    // PINS FOLLOWING THEIR CHUNK: the map with a copy of each held pin's
    // frame, its rows the last of this layout's conditioning video rows.
    if (vm_pin_follow && vm_pin_layout != cur) {
      vm_pin_layout = cur;
      std::vector<int> held;
      for (const PinHold& p : req.pins) {
        if (p.steps == 0 || p.steps > i) {
          held.push_back(minimax_h3::pin_latent_frame(p.frame, vm_frames));
        }
      }
      vm_pins = (int)held.size();
      vm_pin_row = 0;
      if (vm_pins > 0) {
        const int first = ccond - vm_pins * vm_tpf;
        if (first < 0 ||
            (std::size_t)ccond > cur->video_indices.size()) {
          return fail(fmt("denoise: the {} pinned pictures' rows ({} a "
                          "frame) are not in the layout's {} conditioning "
                          "video rows", vm_pins, vm_tpf, ccond)());
        }
        vm_pin_row = cur->video_indices[(std::size_t)first];
        for (int k = first; k < ccond; ++k) {
          if (cur->video_indices[(std::size_t)k] !=
              vm_pin_row + (k - first)) {
            return fail("denoise: the pinned pictures' rows are not one "
                        "run of the sequence; a video attention map cannot "
                        "follow them");
          }
        }
        vm_pinned = minimax_h3::with_pins(video_map, vm_frames, held);
      }
    }
    // Every row's timestep, this step. The conditioning rows keep their
    // own value while the generated video and audio rows walk their two
    // schedules -- that is what one forward over rows at DIFFERENT noise
    // levels means, and it is the whole reason the AdaLN table is
    // indexed per row.
    // t = 1 - sigma, t = 1 meaning CLEAN. The transformer consumes it
    // unscaled and recovers sigma itself; feeding a pure-noise latent
    // t = 0 would tell the model it is already done.
    plan(i, &uniq, &uniq_r, &row_idx);
    // Which ROLE each distinct entry serves, first and last step: the
    // one line that shows the two schedules and the pinned references
    // actually landed on the rows they were meant for, in a layout that
    // interleaves them. Roles, not tags -- a vision block's prompt rows
    // are tagged VIDEO and would otherwise read as generated video.
    if (prof && (i == 0 || i + 1 == steps)) {
      enum { kText, kRefVid, kGenVid, kRefAud, kGenAud, kRoles };
      std::vector<int> role((std::size_t)cur->seq_len, kText);
      for (int k = 0; k < cvrows; ++k) {
        role[(std::size_t)cur->video_indices[(std::size_t)k]] =
            k < ccond ? kRefVid : kGenVid;
      }
      for (int k = 0; k < arows; ++k) {
        role[(std::size_t)cur->audio_indices[(std::size_t)k]] =
            k < ncaud ? kRefAud : kGenAud;
      }
      std::vector<std::array<int, kRoles>> cnt(uniq.size(),
                                               std::array<int, kRoles>{});
      for (std::size_t k = 0; k < row_idx.size(); ++k) {
        ++cnt[(std::size_t)row_idx[k]][(std::size_t)role[k]];
      }
      std::string s;
      for (std::size_t e = 0; e < uniq.size(); ++e) {
        const auto& c = cnt[e];
        s += fmt(" | t {:.6f}", uniq[e])();
        if (two_time) { s += fmt(" r {:.6f}", uniq_r[e])(); }
        s += fmt(": text {} refvid {} genvid {} refaud {} genaud {}",
                 c[kText], c[kRefVid], c[kGenVid], c[kRefAud], c[kGenAud])();
      }
      sess->info(fmt("h3-denoise step {} row plan ({} entries){}", i + 1,
                     uniq.size(), s));
    }

    float* vx = req.video + (std::size_t)ncond * PE;
    float* ax = req.audio + (std::size_t)ncaud * AC;
    const double sigma_v = sv.sigmas()[(std::size_t)i];
    // A per-frame strength: each frame pulled toward the clean latent
    // re-noised to this step's sigma, before anything reads the state.
    if (fs_frames > 0) {
      const float sg = (float)sigma_v;
      for (int f = 0; f < fs_frames; ++f) {
        const float m = std::clamp(req.frame_strength[(std::size_t)f],
                                   0.0f, 1.0f);
        if (m >= 1.0f) {
          continue;
        }
        const std::size_t a0 = (std::size_t)f * fs_tpf * PE;
        const std::size_t a1 = a0 + (std::size_t)fs_tpf * PE;
        for (std::size_t k = a0; k < a1; ++k) {
          const float held = (1.0f - sg) * req.refine_clean[k] +
                             sg * req.refine_noise[k];
          vx[k] = m * vx[k] + (1.0f - m) * held;
        }
      }
    }
    // The dial branches live this step, and whether one runs alone.
    const std::vector<std::size_t> live = live_at(i);
    const bool alone = alone_at(live);
    // Before anything is uploaded: a reused step never touches the GPU.
    // Not while a dial branch is live -- the step is the blend's -- and
    // then not asked either, so the cache counts that step as it counts
    // a warm-up one.
    // DWD's features are the LAST step's forward's: that one always runs.
    const bool dwd_step = req.dwd_features != nullptr && i == steps - 1;
    const bool reuse =
        !dwd_step && live.empty() && mcache.armed() &&
        mcache.decide(sigma_v, vx, naud > 0 ? ax : nullptr);
    bool have_aud = false;
    const auto t_fwd0 = std::chrono::steady_clock::now();
    // The GPU's credited work over the forward, for the profile's rate
    // (credited at retire, and the forward has retired by the time its
    // velocity is read).
    const std::uint64_t gpu_f0 =
        prof && perf_flops::available()
            ? perf_flops::totals(perf_flops::kGpu).flops
            : 0;
    if (reuse) {
      mcache.predict(vx, vel_v.data(), cached_audio ? ax : nullptr,
                     cached_audio ? vel_a.data() : nullptr);
      have_aud = cached_audio;
      ++reused_steps;
      unit_done();
    } else {
      {
        auto* d = static_cast<std::uint16_t*>(vb.contents());
        for (int r = 0; r < cvrows; ++r) {
          const float* s =
              req.video + (std::size_t)row_src[(std::size_t)r] * PE;
          for (int e = 0; e < PE; ++e) { *d++ = f32_to_bf16_(s[e]); }
        }
      }
      if (arows > 0) {
        // Every audio row, reference blocks included -- they are what the
        // generated rows attend to. Uploading only the generated count
        // would leave the tail of the buffer whatever the allocation had
        // in it, which is how a reference request turns into NaN.
        auto* d = static_cast<std::uint16_t*>(ab.contents());
        for (std::size_t k = 0; k < (std::size_t)arows * AC; ++k) {
          d[k] = f32_to_bf16_(req.audio[k]);
        }
      }

      MetalMiniMaxH3Transformer::Step st;
      st.video  = &vb;
      st.audio  = &ab;
      st.text   = req.text;
      st.control       = req.control;
      st.control_scale = req.control_scale;
      st.more_controls       = req.more_controls;
      st.more_control_scales = req.more_control_scales;
      st.layout = cur;
      st.timesteps          = &uniq;
      st.row_timestep_index = &row_idx;
      st.endpoints          = two_time ? &uniq_r : nullptr;
      st.schedule_index     = baked ? i : -1;
      st.out_head           =
          !req.step_head_of.empty()
              ? req.step_head_of[std::min<std::size_t>(
                    (std::size_t)i, req.step_head_of.size() - 1)]
              : req.step_heads ? i : -1;
      st.basis_step = basis ? i : -1;
      // The step's index in the schedule (schedule_step0).
      const int g = step0 + i;
      // VPIPE_H3_SPARK_PROBE_STEPS=<n>: probe the first n steps only; the
      // rest run as configured.
      const bool spark_probing =
          !spark_probe.empty() && (spark_probe_steps < 0 ||
                                   i < spark_probe_steps);
      st.dense_attention    = g < req.sol_dense_steps || !sol_probe.empty() ||
                              spark_probing;
      if (spark_probing) { st.sage_off = true; }
      if (!req.sol_tau_steps.empty()) {
        st.sol_routing = true;
        st.sol_tau = req.sol_tau_steps[std::min<std::size_t>(
            (std::size_t)g, req.sol_tau_steps.size() - 1)];
        st.sol_exact =
            req.dit->config().sol.thresh == sol::Threshold::kExact;
      }
      if (!req.vdn_range_steps.empty()) {
        const std::size_t k = std::min<std::size_t>(
            (std::size_t)g, req.vdn_range_steps.size() - 1);
        st.vdn_radius = std::max(-1, req.vdn_range_steps[k]);
      }
      st.sage_pv8_off       = g < pv8_from;
      st.video_grid_h       = req.video_grid_h;
      st.video_grid_w       = req.video_grid_w;
      st.video_map = video_map.empty()
                         ? nullptr
                         : (vm_pins > 0 ? &vm_pinned : &video_map);
      st.video_map_pins = vm_pins;
      st.video_map_pin_row = vm_pin_row;
      // One dial branch alone at M 1 everywhere is its own forward, in
      // place of the undialled one (lerp's other end, exactly).
      st.text_shift = alone ? req.dial_branches[live[0]].shift : nullptr;
      st.dwd_features = dwd_step;
      std::string ferr;
      MetalMiniMaxH3Transformer::Velocity v = req.dit->forward(st, &ferr);
      if (v.empty()) {
        return fail("denoise: step " + std::to_string(i) + ": " +
                    (ferr.empty() ? std::string("forward failed") : ferr));
      }
      if (dwd_step) { *req.dwd_features = std::move(v.features); }
      ++forwards;
      unit_done();
      // The GENERATED tails only. The head writes every row it was given,
      // conditioning included, and those are never stepped.
      {
        const auto* g =
            static_cast<const std::uint16_t*>(v.video.contents()) +
            (std::size_t)ccond * PE;
        for (std::size_t k = 0; k < vel_v.size(); ++k) {
          vel_v[k] = bf16_to_f32_(g[k]);
        }
      }
      if (naud > 0 && !v.audio.empty()) {
        const auto* g =
            static_cast<const std::uint16_t*>(v.audio.contents()) +
            (std::size_t)ncaud * AC;
        for (std::size_t k = 0; k < vel_a.size(); ++k) {
          vel_a[k] = bf16_to_f32_(g[k]);
        }
        have_aud = true;
      }
      // Read back, so given back: a probe's or a dial branch's forward
      // makes its own, and the two are not held at once.
      v = {};
      // The probe's arms, on the input the dense forward just read (the
      // buffers are uploaded once a step and not written by a forward).
      if (!sol_probe.empty() && sess != nullptr) {
        sess->info(fmt("[sol-probe] step {} sigma {:.4f} dense: {:.0f} ms",
                       i, (double)sigma_v,
                       std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_fwd0)
                           .count()));
      }
      for (const SolArm& arm : sol_probe) {
        MetalMiniMaxH3Transformer::Step sp = st;
        sp.dense_attention = false;
        sp.sol_routing = true;
        sp.sol_tau = arm.tau;
        sp.sol_exact = arm.exact;
        const auto t0 = std::chrono::steady_clock::now();
        MetalMiniMaxH3Transformer::Velocity pv = req.dit->forward(sp, &ferr);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        if (pv.empty()) {
          return fail("denoise: Sol probe at step " + std::to_string(i) +
                      ": " + ferr);
        }
        const auto* g = static_cast<const std::uint16_t*>(
                            pv.video.contents()) +
                        (std::size_t)ccond * PE;
        double dd = 0.0, nn = 0.0;
        for (std::size_t k = 0; k < vel_v.size(); ++k) {
          const double a = (double)bf16_to_f32_(g[k]) - (double)vel_v[k];
          dd += a * a;
          nn += (double)vel_v[k] * (double)vel_v[k];
        }
        if (sess != nullptr) {
          sess->info(fmt("[sol-probe] step {} sigma {:.4f} {} tau {:.2f}: "
                         "video velocity {:.4f} from dense, kept {:.1f}% of "
                         "key blocks, {:.0f} ms",
                         i, (double)sigma_v, arm.exact ? "exact" : "diag",
                         (double)arm.tau,
                         nn > 0.0 ? std::sqrt(dd / nn) : 0.0,
                         100.0 * req.dit->sol_kept_fraction(), ms));
        }
      }
      if (spark_probing && sess != nullptr) {
        sess->info(fmt("[spark-probe] step {} sigma {:.4f} dense: {:.0f} ms",
                       i, (double)sigma_v,
                       std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t_fwd0)
                           .count()));
      }
      for (const SparkArm& arm : spark_probe) {
        if (!spark_probing) { break; }
        MetalMiniMaxH3Transformer::Step sp = st;
        sp.dense_attention = false;
        sp.sage_off = arm.sage == 0;
        sp.sage_pv8_off = arm.sage < 2;
        sp.spark_routing = true;
        sp.spark_topk = arm.topk;
        const auto t0 = std::chrono::steady_clock::now();
        MetalMiniMaxH3Transformer::Velocity pv = req.dit->forward(sp, &ferr);
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        if (pv.empty()) {
          return fail("denoise: Spark probe at step " + std::to_string(i) +
                      ": " + ferr);
        }
        const auto* g = static_cast<const std::uint16_t*>(
                            pv.video.contents()) +
                        (std::size_t)ccond * PE;
        double dd = 0.0, nn = 0.0;
        for (std::size_t k = 0; k < vel_v.size(); ++k) {
          const double a = (double)bf16_to_f32_(g[k]) - (double)vel_v[k];
          dd += a * a;
          nn += (double)vel_v[k] * (double)vel_v[k];
        }
        if (sess != nullptr) {
          sess->info(fmt("[spark-probe] step {} sigma {:.4f} {} top-k "
                         "{:.3f}: video velocity {:.4f} from dense, kept "
                         "{:.1f}% of key blocks, {:.0f} ms",
                         i, (double)sigma_v,
                         arm.sage == 2 ? "sage qk+pv8"
                                       : arm.sage == 1 ? "sage qk" : "f16",
                         (double)arm.topk,
                         nn > 0.0 ? std::sqrt(dd / nn) : 0.0,
                         100.0 * req.dit->spark_kept_fraction(), ms));
        }
      }
      // The dial branches: the same input with each branch's shift on the
      // prompt, blended per latent frame into the undialled velocity --
      // lerp for one, the sum of differences for several.
      if (!alone && !live.empty()) {
        const bool several = live.size() > 1;
        if (several) {
          base_v = vel_v;
          base_a = vel_a;
        }
        for (std::size_t k : live) {
          const DialBranch& b = req.dial_branches[k];
          MetalMiniMaxH3Transformer::Step sd = st;
          sd.text_shift = b.shift;
          MetalMiniMaxH3Transformer::Velocity dv =
              req.dit->forward(sd, &ferr);
          if (dv.empty()) {
            return fail(fmt("denoise: step {}, dial branch '{}': {}", i,
                            b.label,
                            ferr.empty() ? std::string("forward failed")
                                         : ferr)());
          }
          ++dial_forwards;
          blend_dial_velocity(
              vel_v.data(), several ? base_v.data() : nullptr,
              static_cast<const std::uint16_t*>(dv.video.contents()) +
                  (std::size_t)ccond * PE,
              (std::size_t)nvid, (std::size_t)PE, b.video, 1);
          if (have_aud && !dv.audio.empty() && !b.audio.empty()) {
            blend_dial_velocity(
                vel_a.data(), several ? base_a.data() : nullptr,
                static_cast<const std::uint16_t*>(dv.audio.contents()) +
                    (std::size_t)ncaud * AC,
                (std::size_t)naud, (std::size_t)AC, b.audio,
                minimax_h3::kAudioChannels);
          }
          unit_done();
        }
      }
      // With the state the forward ran ON -- the scheduler has not
      // stepped it yet.
      if (mcache.armed()) {
        mcache.update(sigma_v, vx, vel_v.data(), have_aud ? ax : nullptr,
                      have_aud ? vel_a.data() : nullptr);
        cached_audio = have_aud;
      }
    }
    const auto t_fwd1 = std::chrono::steady_clock::now();
    forward_s += std::chrono::duration<double>(t_fwd1 - t_fwd0).count();
    const std::uint64_t gpu_f1 =
        prof && perf_flops::available()
            ? perf_flops::totals(perf_flops::kGpu).flops
            : 0;

    // ...and the velocity as the clean estimate is blended:
    // x0' = m x0 + (1 - m) clean, x0 = x + sigma v.
    if (fs_frames > 0 && sigma_v > 0.0) {
      const float inv = (float)(1.0 / sigma_v);
      for (int f = 0; f < fs_frames; ++f) {
        const float m = std::clamp(req.frame_strength[(std::size_t)f],
                                   0.0f, 1.0f);
        if (m >= 1.0f) {
          continue;
        }
        const std::size_t a0 = (std::size_t)f * fs_tpf * PE;
        const std::size_t a1 = a0 + (std::size_t)fs_tpf * PE;
        for (std::size_t k = a0; k < a1; ++k) {
          vel_v[k] = m * vel_v[k] +
                     (1.0f - m) * (req.refine_clean[k] - vx[k]) * inv;
        }
      }
    }
    // Step ONLY the generated tail. The conditioning rows lead the video
    // block precisely so this is a contiguous slice -- writing them
    // would dissolve the anchors the model is being asked to interpolate
    // between, and it would do it gradually enough to look like a weak
    // conditioning rather than a bug.
    double vrms = 0.0, arms = 0.0, xrms = 0.0, vxcorr = 0.0;
    double xarms = 0.0, axcorr = 0.0;
    {
      std::vector<float>& vel = vel_v;
      for (std::size_t k = 0; k < vel.size(); ++k) {
        vrms += (double)vel[k] * (double)vel[k];
      }
      vrms = vel.empty() ? 0.0 : std::sqrt(vrms / (double)vel.size());
      // Correlation of the predicted velocity with the latent it was
      // predicted FROM, taken BEFORE the scheduler overwrites it. A
      // network that has learned nothing about this input still emits a
      // scaled copy of it, and that reads as a plausible |v| with a
      // corr near -1: x0 = x + sigma*v then collapses to a rescaling of
      // the input noise, which is prompt-independent noise out.
      {
        double sxy = 0.0, sxx = 0.0;
        for (std::size_t k = 0; k < vel.size(); ++k) {
          sxy += (double)vel[k] * (double)vx[k];
          sxx += (double)vx[k] * (double)vx[k];
        }
        const double den =
            std::sqrt(sxx) * std::sqrt((double)vel.size()) * vrms;
        vxcorr = den > 0.0 ? sxy / den : 0.0;
      }
      // The clean estimate, taken before the step overwrites the state it
      // is estimated from.
      if (req.preview && req.preview_due && req.preview_due(i + 1, steps)) {
        preview_x0.resize(vel.size());
        if (!sv.estimate_x0(vel.data(), i, vx, preview_x0.data(),
                            vel.size())) {
          preview_x0.clear();
        }
      }
      const bool vlast = sv.sigmas()[(std::size_t)i + 1] == 0.0f;
      if (renoise && !vlast) { draw(&rn_v, vel.size()); }
      const bool vok =
          renoise ? sv.step_renoise(vel.data(), i, vx,
                                    vlast ? nullptr : rn_v.data(),
                                    vel.size())
          : res_ms ? sv.step_res(vel.data(), i, vx, vel.size(), &vprev)
          : er_sde ? er_step(sv, er_v, vel, i, vx, vlast, &rn_v)
          : vel_form ? sv.step_velocity(vel.data(), i, vx, vel.size())
          : refine ? sv.step_plain(vel.data(), i, vx, vel.size())
                   : sv.step(vel.data(), i, vx, vel.size());
      if (!vok) {
        return fail("denoise: video step " + std::to_string(i) + " failed");
      }
      for (std::size_t k = 0; k < vel.size(); ++k) {
        xrms += (double)vx[k] * (double)vx[k];
      }
      xrms = vel.empty() ? 0.0 : std::sqrt(xrms / (double)vel.size());
    }
    if (have_aud && !hold_audio) {
      // Only the generated tail is stepped, so both the velocity and the
      // state are read from `ncaud` on.
      std::vector<float>& vel = vel_a;
      for (std::size_t k = 0; k < vel.size(); ++k) {
        arms += (double)vel[k] * (double)vel[k];
      }
      arms = vel.empty() ? 0.0 : std::sqrt(arms / (double)vel.size());
      // The SAME correlation the video branch takes, for the same
      // reason. Without it the audio trace is |v| alone, and |v| ~ 1 is
      // exactly what both a working branch and a dead one produce -- a
      // network echoing a scaled copy of its input reads as a healthy
      // magnitude and lands at corr near -1, whereupon x0 = x + sigma*v
      // is just a rescaling of the input noise. Video had this from the
      // start; audio going without is why "video fine, audio noise"
      // could be traced this far without the trace saying anything.
      {
        double sxy = 0.0, sxx = 0.0;
        for (std::size_t k = 0; k < vel.size(); ++k) {
          sxy += (double)vel[k] * (double)ax[k];
          sxx += (double)ax[k] * (double)ax[k];
        }
        const double den =
            std::sqrt(sxx) * std::sqrt((double)vel.size()) * arms;
        axcorr = den > 0.0 ? sxy / den : 0.0;
      }
      const bool alast = sa.sigmas()[(std::size_t)i + 1] == 0.0f;
      if (renoise && !alast) { draw(&rn_a, vel.size()); }
      const bool aok =
          renoise ? sa.step_renoise(vel.data(), i, ax,
                                    alast ? nullptr : rn_a.data(),
                                    vel.size())
          : res_ms ? sa.step_res(vel.data(), i, ax, vel.size(), &aprev)
          : er_sde ? er_step(sa, er_a, vel, i, ax, alast, &rn_a)
          : vel_form ? sa.step_velocity(vel.data(), i, ax, vel.size())
                   : sa.step(vel.data(), i, ax, vel.size());
      if (!aok) {
        return fail("denoise: audio step " + std::to_string(i) + " failed");
      }
      for (std::size_t k = 0; k < vel.size(); ++k) {
        xarms += (double)ax[k] * (double)ax[k];
      }
      xarms = vel.empty() ? 0.0 : std::sqrt(xarms / (double)vel.size());
    }
    ++steps_run;

    // Per-step trace. Timing alone cannot separate "the GPU work never
    // launched" from "it launched and returned garbage" -- a kernel that
    // did not run leaves its output buffer untouched, which reads as a
    // fast step AND a velocity that is zero or frozen. So record both,
    // plus the latent's own RMS, which is what should walk from ~1
    // (noise) down as the trajectory converges.
    if (prof) {
      const auto t_end = std::chrono::steady_clock::now();
      const double fwd_ms =
          std::chrono::duration<double, std::milli>(t_fwd1 - t_fwd0).count();
      const double tot_ms =
          std::chrono::duration<double, std::milli>(t_end - t_fwd0).count();
      // What MotionCache made of the step, when it was asked: the score
      // is the predicted relative change of the output, and the sum is
      // what the threshold compares.
      std::string mc;
      if (mcache.armed()) {
        mc = reuse ? "  REUSED" : "  computed";
        if (mcache.last_score() >= 0.0) {
          mc += fmt(" (score {:.5f}, accumulated {:.5f})",
                    mcache.last_score(), mcache.accumulated())();
        }
      }
      const double tf = (double)(gpu_f1 - gpu_f0) * 1e-12;
      sess->info(fmt(
          "h3-denoise step {:2}/{}  sigma {:.4f} -> {:.4f}  fwd {:7.1f} ms  "
          "total {:7.1f} ms  GPU {:.2f} TFLOP ({:.1f} TFLOP/s)  "
          "|v_vid| {:.5f}  |x_vid| {:.5f} "
          "corr_vid {:+.5f}  |  |v_aud| {:.5f}  |x_aud| {:.5f} "
          "corr_aud {:+.5f}{}",
          i + 1, steps, sv.sigmas()[(std::size_t)i],
          sv.sigmas()[(std::size_t)i + 1], fwd_ms, tot_ms, tf,
          fwd_ms > 0.0 ? tf / (fwd_ms * 1e-3) : 0.0, vrms, xrms,
          vxcorr, arms, xarms, axcorr, mc));
    }

    if (!preview_x0.empty()) {
      req.preview(i + 1, steps, preview_x0.data());
      preview_x0.clear();
    }
    if (req.progress && !req.progress(i + 1, steps)) { break; }
    if (stop_asked) { break; }
  }
  if (req.report != nullptr) {
    req.report->steps    = steps_run;
    req.report->forwards = forwards;
    req.report->reused   = reused_steps;
    req.report->dial_forwards = dial_forwards;
    req.report->motion_cache = mcache.armed();
    req.report->renoise  = renoise;
    req.report->update   = renoise ? StepUpdate::kRenoise
                           : res_ms ? StepUpdate::kResMultistep
                           : er_sde ? StepUpdate::kErSde
                           : vel_form ? StepUpdate::kVelocity
                                      : StepUpdate::kEuler;
    req.report->video_sigmas = sv.sigmas();
    req.report->audio_sigmas = sa.sigmas();
    req.report->forward_seconds = forward_s;
    req.report->seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t_loop0).count();
  }
  // The one line that says whether the setting did anything. The ratio
  // is of FORWARDS, the dominant cost of a step, not of wall time.
  if (mcache.armed() && sess != nullptr) {
    sess->info(fmt("h3-denoise: motion_cache reused {} of {} steps -- {} "
                   "forwards ran, {:.2f}x fewer", reused_steps, steps_run,
                   forwards,
                   forwards > 0 ? (double)steps_run / forwards : 1.0));
  }
  if (nbr > 0 && sess != nullptr) {
    sess->info(fmt("h3-denoise: {} dial curve branch{} ran {} forward{} "
                   "beside the steps' {}", nbr, nbr == 1 ? "" : "es",
                   dial_forwards, dial_forwards == 1 ? "" : "s", forwards));
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
