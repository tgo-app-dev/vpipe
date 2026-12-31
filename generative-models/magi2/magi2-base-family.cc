// MAGI-2 (the base model, sand-ai/MAGI-2) as two registered families,
// tag "magi2-base": generate-video's (the DiT, the release's 16-step Euler
// from its seeded noise -- magi2::base::run) and the codecs' (the turbo
// video decoder, sand-ai/MAGI-2-TurboVAED; EAR's 44.1 kHz soundtrack
// decoder; the Wan2.2 VAE's encoder for image-to-video's first frame).
// The root is the transformer's directory; the other parts are found
// beside it (magi2::resolve_base_layout).
//
// What the preview family does and this one does not: guidance (the base
// model is guidance-free), a figure token in the prompt (the first frame
// is HELD, clean at t 0, as the release does).
//
// REFERENCES (R2V) come on the request's list (generate-video's
// `references` port, from magi2-references): pictures and clips as Wan2.2
// latents, soundtracks as EAR latents, each item's `reference_kind`; the
// DiT places them as the release does (MetalMagi2Dit::Sample's ref_*).
//
// THE REFINE, AN OPTION. The base release has no second stage; the
// preview's refiner (sand-ai/MAGI-2-preview's refiner/, found beside the
// root -- resolve_base_layout) runs after the base's denoise when the
// model config asks (refine_width / refine_height, as the preview's),
// exactly as the preview runs it (magi2::RefineRunner). It was trained to
// take a 12.5 fps clip to 25 fps (2T - 1 latents), so it is refused at
// any other rate; and on the preview's conditioning (the raw prompt
// against the release's negative, CFG 2), which the conditioner encodes
// beside the base's when its oport1 is wired to generate-video's iport1
// (kRefineRows). The refined clip ends on one more copy of its last
// frame, as the base's 25 fps clips do, so its length is the base clip's.

#include "common/beat-keys.h"
#include "common/flex-bag.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/magi2/magi2-accel.h"
#include "generative-models/magi2/magi2-base.h"
#include "generative-models/magi2/magi2-ear.h"
#include "generative-models/magi2/magi2-family.h"
#include "generative-models/magi2/magi2-image-encoder.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/magi2-preview.h"
#include "generative-models/magi2/magi2-refine.h"
#include "generative-models/magi2/magi2-text.h"
#include "generative-models/magi2/metal-magi2-dit.h"
#include "generative-models/magi2/metal-magi2-turbo.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/vae-host-ext.h"
#include "generative-models/video-host-ext.h"
#include "generative-models/video-model-registry.h"
#include "generative-models/weight-set.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "generative-models/shared/accel-settings.h"
#include "stages/model-memory-host.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace magi2 {
namespace {

constexpr int kChannels = 48;
constexpr int kAudioC = 64;

float
bf16_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

double
cfg_real_(const FlexData* mc, const char* key, double def)
{
  if (mc == nullptr || !mc->is_object()) { return def; }
  auto o = mc->as_object();
  if (!o.contains(key)) { return def; }
  return o.at(key).as_real(def);
}

// The clip the release makes of `frames` pixel frames at `fps`: its
// latent_lengths over frames / fps (snapped back to the count), the
// frames it decodes to (the latent's, then `tail` copies of the last).
struct Clip {
  int T = 0, A = 0, tail = 0, frames = 0;
};
bool
clip_of(int frames, double fps, Clip* out)
{
  Clip k;
  if (frames <= 0 ||
      !base::latent_lengths((double)frames / fps, fps, &k.T, &k.A)) {
    return false;
  }
  k.tail = base::tail_frames(fps);
  k.frames = 1 + base::kStride * (k.T - 1) + k.tail;
  *out = k;
  return true;
}

// The refine a model config asks for, and the clip it makes of a base
// clip of `frames` at 12.5 fps (the only rate it takes): 2T - 1 latents
// at 25 fps, the tail frame after them.
constexpr double kRefineFromFps = 12.5;
int
refined_base_frames(int frames)
{
  Clip k;
  if (!clip_of(frames, kRefineFromFps, &k)) { return 0; }
  return 4 * (refine_latent_frames(k.T) - 1) + 1 +
         base::tail_frames(kRefineFps);
}
// The refiner a refine reads: the layout's, when the config asks one.
bool
refine_plan_of_(const std::string& root, const FlexData* model_config,
                const TpShare* tp, RefinerPlan* rp)
{
  BaseLayout l;
  return refine_ask(model_config).on() &&
         resolve_base_layout(root, base_parts_of(model_config), &l) &&
         !l.refiner.empty() &&
         refiner_plan(l.refiner, tp != nullptr ? *tp : TpShare{}, rp);
}

// THE READ-AHEAD RING (MetalMagi2Dit::Config::stream_slots). Streamed by
// head group, two slots leave the drive idle while a layer's attention
// runs (MEASURED on the M5 Ultra at 540p: ~7 s reading a layer at ~3.7
// GB/s, then ~4.5 s idle). A ring of a whole layer's groups reads the
// next layer under it. At most an eighth of the box's RAM (total, so the
// plan and the load agree), never under two; VPIPE_MAGI2_STREAM_SLOTS
// pins it. Held layers make room for it (resident_moe_for takes the ring
// first): a slot hides seconds a step, a held layer's share of a group
// only its own read.
void
set_ring_(DitPlan& p)
{
  MetalMagi2Dit::Config& c = p.cfg;
  int k = 2;
  const int H = std::max(1, c.moe_heads);
  const int g = MetalMagi2Dit::stream_heads(c, p.expert_layer);
  const std::size_t slot = p.slot();
  if (p.moe_layers > 0 && g < H && slot > 0) {
    k = H / g;
    const std::size_t cap = model_memory::phys_ram() / 8;
    if (cap > 0) {
      k = std::min<int>(k, (int)std::max<std::size_t>(2, cap / slot));
    }
  }
  if (const char* e = std::getenv("VPIPE_MAGI2_STREAM_SLOTS")) {
    if (*e != '\0') { k = std::atoi(e); }
  }
  c.stream_slots = std::max(2, k);
}

// The longest the conditioning can be: the prompt's tokens at the
// release's cap and the chat turn's tail after them.
constexpr int kMaxCondRows = kBaseMaxPromptTokens + 8;

std::size_t
base_scratch_(const DitPlan& p, int width, int height, int frames,
              const Accel& a = Accel{}, int ref_video_rows = 0,
              int ref_audio_rows = 0)
{
  // Planned at 12.5 fps's latents, the longer of the two rates' for a
  // count of frames (25 fps drops a frame to its tail).
  const int T = frames <= 1 ? 1 : (frames - 1 + 3) / 4 + 1;
  const int A = (int)std::ceil((1.0 + 4.0 * (T - 1) + 1.0) / 12.5 *
                               44100.0 / 1024.0);
  const int h = height / kGrid, w = width / kGrid;
  if (h <= 0 || w <= 0) { return 0; }
  MetalMagi2Dit::Sample s;
  s.T = T;
  s.H = h;
  s.W = w;
  s.audio_len = A;
  s.text_len = kMaxCondRows;
  // References, as rows (their shapes do not move the figure).
  if (ref_video_rows > 0) {
    s.ref_images.push_back({nullptr, 1, ref_video_rows, 1});
  }
  if (ref_audio_rows > 0) { s.ref_audios.push_back({nullptr, ref_audio_rows}); }
  const MetalMagi2Dit::Layout L = MetalMagi2Dit::layout_base(
      s, p.cfg, MetalMagi2Dit::base_bands(p.cfg));
  const int inputs = p.cfg.video_c * (T * h * w + ref_video_rows) +
                     p.cfg.audio_c * (A + ref_audio_rows) +
                     p.cfg.text_c * kMaxCondRows;
  // The loop's host state: the two latents and their velocities, and a
  // live preview's clean estimate (one video latent) -- three of the four
  // booked; the TAE and its frames are generate-video's claim.
  const std::size_t lat =
      ((std::size_t)p.cfg.video_c * T * h * w + (std::size_t)kAudioC * A) *
      4;
  // ...the int8 tier's context and Sage's prologue in it.
  MetalMagi2Dit::Config c = p.cfg;
  c.i8_tier = a.i8_tier;
  c.autotune = a.autotune;
  c.sage = a.sage;
  c.sol = a.sol;
  c.spark = a.spark;
  return MetalMagi2Dit::scratch_bytes(c, L.n, 1, inputs) + 4 * lat;
}

// ---- the generator ------------------------------------------------------

class Magi2BaseGenerator final : public VideoGenerator,
                                 public VideoHeldBySource,
                                 public VideoTpClip {
 public:
  Magi2BaseGenerator(std::unique_ptr<MetalMagi2Dit> dit,
                     const SessionContextIntf* session,
                     metal_compute::MetalCompute* mc,
                     std::string refiner_dir, const Accel& accel,
                     const TpShare& tp = {})
      : _dit(std::move(dit)), _session(session), _mc(mc),
        _refiner_dir(std::move(refiner_dir)), _accel(accel), _tp(tp)
  {}

  int latent_channels() const override { return kChannels; }
  int spatial_compression() const override { return kGrid; }

  bool
  generate(const VideoGenRequest& req, VideoGenResult* out) override
  {
    auto refuse = [&](const std::string& why) {
      if (_session != nullptr) {
        _session->warn(fmt("magi2-base: {}", why));
      }
      return false;
    };
    if (_dit == nullptr || out == nullptr) { return refuse("not loaded"); }
    const MetalMagi2Dit::Config& c = _dit->config();
    if (req.cond == nullptr || req.cond_rows <= 0) {
      return refuse("no conditioning; wire a diffusion-conditioner on the "
                    "same MAGI-2 root to iport0");
    }
    if (req.cond_dim != c.text_c) {
      return refuse(fmt("the conditioning is {} wide where this DiT reads "
                        "{} -- the conditioner resolved another model",
                        req.cond_dim, c.text_c)());
    }
    if (req.height % kGrid != 0 || req.width % kGrid != 0 ||
        req.height <= 0 || req.width <= 0) {
      return refuse(fmt("{}x{} is not on the {}-pixel grid", req.width,
                        req.height, kGrid)());
    }
    const double fps = req.fps;
    if (fps != 25.0 && fps != 12.5 && !_said_fps) {
      _said_fps = true;
      if (_session != nullptr) {
        _session->info(fmt("magi2-base: {} fps; the release generates at "
                           "25 or 12.5", fps));
      }
    }
    Clip k;
    if (!clip_of(req.frames, fps, &k)) {
      return refuse(fmt("{} frames at {} fps make no clip", req.frames,
                        fps)());
    }
    // THE REFINE (an option): the preview's refiner after the denoise.
    const RefineAsk ra = refine_ask(req.model_config);
    std::vector<float> rcond, rneg;
    if ((ra.width > 0 || ra.height > 0) && !ra.on()) {
      return refuse(fmt("refine_width / refine_height {}x{}: give both, "
                        "each at least {} pixels", ra.width, ra.height,
                        kGrid)());
    }
    if (ra.on()) {
      if (_refiner_dir.empty()) {
        return refuse("a refine was asked for, but no refiner was found "
                      "beside this root (MAGI-2-preview's refiner/: "
                      "fetch sand-ai/MAGI-2-preview-refiner, or place it "
                      "as a sibling refiner/)");
      }
      if (fps != kRefineFromFps) {
        return refuse(fmt("the refiner takes a 12.5 fps clip to 25 fps "
                          "(it was trained on the preview's 12.5); this "
                          "clip is {} fps -- set generate-video's fps to "
                          "12.5 (the refined clip is 25)", fps)());
      }
      // Its conditioning: [prompt | negative] the preview's way on iport1,
      // the prompt's row count on the conditioning's sideband.
      int P = -1;
      if (req.cond_sideband != nullptr && req.cond_sideband->is_object()) {
        FlexData sb = *req.cond_sideband;     // as_object() is a view
        auto o = sb.as_object();
        if (o.contains(kRefineRows)) {
          P = (int)o.at(kRefineRows).as_int(-1);
        }
      }
      if (req.neg == nullptr || P <= 0 || P > req.neg_rows ||
          (ra.guidance != 1.0 && P == req.neg_rows)) {
        return refuse("the refine reads the prompt and its negative "
                      "encoded the preview's way: wire the conditioner's "
                      "oport1 to generate-video's iport1 (negative), from "
                      "the same MAGI-2 root");
      }
      // Rows at the REFINER's text width (its text embedder's): the
      // conditioner encodes both beats with one encoder, so in a real
      // graph it is the base's too.
      RefinerPlan rp;
      if (!refiner_plan(_refiner_dir, &rp)) {
        return refuse("cannot read the refiner's shapes under " +
                      _refiner_dir);
      }
      _refine_text_c = rp.cfg.text_c;
      const auto* p = (const std::uint16_t*)req.neg;
      rcond.resize((std::size_t)P * rp.cfg.text_c);
      for (std::size_t i = 0; i < rcond.size(); ++i) {
        rcond[i] = bf16_f32_(p[i]);
      }
      rneg.resize((std::size_t)(req.neg_rows - P) * rp.cfg.text_c);
      for (std::size_t i = 0; i < rneg.size(); ++i) {
        rneg[i] = bf16_f32_(p[rcond.size() + i]);
      }
    }
    const int h = req.height / kGrid, w = req.width / kGrid;
    int wr = 0, hr = 0;
    if (!_said_size && !is_release_size_(req.width, req.height)) {
      _said_size = true;
      if (_session != nullptr) {
        _session->info(fmt("magi2-base: {}x{} is not one of the release's "
                           "sizes (540p / 720p at 16:9, 9:16, 4:3, 3:4, "
                           "1:1, 21:9)", req.width, req.height));
      }
    }
    (void)wr;
    (void)hr;
    // The first frame, image-to-video: a [48, 1, h, w] latent of the
    // picture at the clip's size (the release crops it to the aspect,
    // then resizes, before the encode).
    if (req.ref != nullptr) {
      const std::vector<int>& s = req.ref_shape;
      const bool four = s.size() == 4 && s[0] == kChannels && s[1] == 1;
      const bool three = s.size() == 3 && s[0] == kChannels;
      const int hi = four ? s[2] : three ? s[1] : 0;
      const int wi = four ? s[3] : three ? s[2] : 0;
      if (hi != h || wi != w) {
        return refuse(fmt("the first frame's latent is {}x{} cells where "
                          "the clip is {}x{}: resize the picture to the "
                          "clip's size (image-resample crop) before the "
                          "vae-encode", wi, hi, w, h)());
      }
    }
    std::vector<float> text((std::size_t)req.cond_rows * c.text_c);
    {
      const auto* p = (const std::uint16_t*)req.cond;
      for (std::size_t i = 0; i < text.size(); ++i) {
        text[i] = bf16_f32_(p[i]);
      }
    }
    base::Run r;
    std::string rerr;
    if (!take_references_(req, &r, &rerr)) { return refuse(rerr); }
    r.T = k.T;
    r.h = h;
    r.w = w;
    r.audio_len = k.A;
    r.steps = request_steps(req.model_config, req.steps,
                            req.borrowed_extra, base::kSteps);
    const int steps = r.steps;
    const int total_steps = steps + (ra.on() ? ra.steps : 0);
    r.video_shift =
        cfg_real_(req.model_config, "shift", base::kVideoShift);
    r.audio_shift =
        cfg_real_(req.model_config, "audio_shift", base::kAudioShift);
    r.fps = fps;
    r.seed = req.seed;
    r.text = text.data();
    r.text_len = req.cond_rows;
    r.first_frame = req.ref;
    if (req.progress) {
      r.progress = [&req, total_steps](int s, int) {
        return req.progress(s, total_steps);
      };
    }
    // The live preview: the host's output seam, asked before each clean
    // estimate is built (the preview family's, which the host renders
    // with the model config's TAE). The base's steps alone: a refine's
    // clip is another size and rate, and its steps leave the last
    // preview shown (the base's last step asked as the whole count's).
    if (req.output_wanted && req.output) {
      r.preview_wanted = [&req, steps, total_steps](int s, int) {
        return req.output_wanted(
            kOutputPreviewX0, preview_step_asked(s, steps, total_steps),
            total_steps);
      };
      const int vc = c.video_c, T = k.T;
      r.preview = [&req, vc, T, h, w, total_steps](
                      int s, int, const std::vector<float>& x0) {
        NamedTensor t;
        t.data = x0.data();
        t.shape = {vc, T, h, w};
        t.set_dtype(named_tensor::kF32);
        req.output(kOutputPreviewX0, s, total_steps, t);
      };
    }
    _dit->set_block_progress(req.block_progress);
    std::vector<float> video, audio;
    std::string err;
    const std::uint64_t f0 = _dit->gpu_flops().flushed();
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = base::run(*_dit, r, &video, &audio, &err);
    _dit->set_block_progress({});
    if (!ok) { return err.empty() ? false : refuse(err); }
    // THE ACHIEVED RATE: the DiT's own count (every GEMM, attention and
    // routed pick it encoded, flushed at each commit) over the denoise.
    if (_session != nullptr) {
      const double sec = std::chrono::duration<double>(
                             std::chrono::steady_clock::now() - t0).count();
      const double tf =
          (double)(_dit->gpu_flops().flushed() - f0) * 1e-12;
      _session->info(fmt("magi2-base: denoise {} forward(s) in {:.1f} s: "
                         "{:.1f} TFLOP counted, {:.1f} TFLOP/s",
                         r.steps, sec, tf, sec > 0.0 ? tf / sec : 0.0));
    }
    int frames_out = k.frames;
    double fps_out = fps;
    if (ra.on()) {
      std::vector<float> refined;
      if (!_refiner) {
        _refiner = std::make_unique<RefineRunner>(
            _session, _mc, _refiner_dir, _accel, _tp, "magi2-base");
      }
      const int tc = _refine_text_c;
      if (!_refiner->run(*_dit, req, ra, video, k.T, h, w, rcond.data(),
                         (int)(rcond.size() / tc),
                         rneg.empty() ? nullptr : rneg.data(),
                         (int)(rneg.size() / tc), steps, total_steps,
                         _tp_ch, _tp_stop, &refined, &err)) {
        return err.empty() ? false : refuse(err);
      }
      const int To = refine_latent_frames(k.T);
      out->video = std::move(refined);
      out->video_shape = {kChannels, To, ra.grid_h(), ra.grid_w()};
      // At 25 fps the decoder ends the clip on one more copy of its last
      // frame, as the base's own 25 fps clips: the base clip's length.
      fps_out = kRefineFps;
      frames_out = 4 * (To - 1) + 1 + base::tail_frames(fps_out);
    } else {
      out->video = std::move(video);
      out->video_shape = {kChannels, k.T, h, w};
    }
    // [A, 64] token-major to the decoder's [1, 64, A].
    out->audio.assign((std::size_t)kAudioC * k.A, 0.0f);
    for (int t = 0; t < k.A; ++t) {
      for (int ch = 0; ch < kAudioC; ++ch) {
        out->audio[(std::size_t)ch * k.A + t] =
            audio[(std::size_t)t * kAudioC + ch];
      }
    }
    out->audio_shape = {1, kAudioC, k.A};
    out->latents_per_second = (double)EarDecoder::kSampleRate / 1024.0;
    // The clip the latent decodes to (its tail frame in).
    out->sideband = FlexData::make_object();
    out->sideband.as_object().insert_or_assign(
        sideband::kFps, FlexData::make_real(fps_out));
    out->sideband.as_object().insert_or_assign(
        sideband::kFrames, FlexData::make_int(frames_out));
    return true;
  }

  // THE REFERENCES (R2V), off the request's list: each item's kind on
  // its `reference_kind`; pictures and clips f32 [48, t, h, w] (a picture
  // may come [48, h, w]), soundtracks f32 [n, 64] frame-major, a clip's
  // own track naming the clip by `reference_parent`. Held in this
  // the stage's beat for the call (borrowed by the run).
  bool
  take_references_(const VideoGenRequest& req, base::Run* r,
                   std::string* err)
  {
    r->ref_images.clear();
    r->ref_videos.clear();
    r->ref_audios.clear();
    if (req.references.empty()) { return true; }
    int videos = 0;
    for (std::size_t i = 0; i < req.references.size(); ++i) {
      const NamedTensor& t = req.references[i];
      FlexData ex = t.extra;                  // as_object() is a view
      std::string kind;
      int parent = -1;
      if (ex.is_object()) {
        auto o = ex.as_object();
        if (o.contains(reference::kKind)) {
          kind = std::string(o.at(reference::kKind).as_string(""));
        }
        if (o.contains(reference::kParent)) {
          parent = (int)o.at(reference::kParent).as_int(-1);
        }
      }
      if (t.data == nullptr || !t.is(named_tensor::kF32) || t.elems() == 0) {
        *err = fmt("reference {} is not a contiguous f32 latent", i + 1)();
        return false;
      }
      // Borrowed: the beat outlives the call.
      const float* q = static_cast<const float*>(t.data);
      const std::vector<int>& s = t.shape;
      if (kind == reference::kAudio) {
        if (s.size() != 2 || s[1] != kAudioC || s[0] <= 0) {
          *err = fmt("reference {} (audio) is not [n, {}]", i + 1,
                     kAudioC)();
          return false;
        }
        if (parent >= videos) {
          *err = fmt("reference {}'s soundtrack names clip {} before it "
                     "came", i + 1, parent)();
          return false;
        }
        r->ref_audios.push_back({q, s[0], parent < 0 ? -1 : parent});
      } else if (kind == reference::kImage || kind == reference::kVideo) {
        const bool four = s.size() == 4 && s[0] == kChannels;
        const bool three = s.size() == 3 && s[0] == kChannels &&
                           kind == reference::kImage;
        if (!four && !three) {
          *err = fmt("reference {} ({}) is not a [{}, t, h, w] latent",
                     i + 1, kind, kChannels)();
          return false;
        }
        MetalMagi2Dit::Sample::RefLatent L;
        L.latent = q;
        L.t = four ? s[1] : 1;
        L.h = four ? s[2] : s[1];
        L.w = four ? s[3] : s[2];
        if (kind == reference::kImage) {
          if (L.t != 1) {
            *err = fmt("reference {} is a picture of {} frames", i + 1,
                       L.t)();
            return false;
          }
          r->ref_images.push_back(L);
        } else {
          r->ref_videos.push_back(L);
          ++videos;
        }
      } else {
        *err = fmt("reference {} says no reference_kind (image, video or "
                   "audio)", i + 1)();
        return false;
      }
    }
    return true;
  }

  void release_idle() override
  {
    if (_dit) { _dit->release_scratch(); }
    if (_refiner) { _refiner->release_scratch(); }
  }

  std::uint64_t resident_bytes() const override
  {
    return (_dit ? _dit->resident_bytes() : 0) +
           (_refiner ? _refiner->resident_bytes() : 0);
  }

  // ---- VideoHeldBySource: the DiT and the refiner apart ---------------
  std::size_t held_bytes(const std::string& source) const override
  {
    if (!_refiner_dir.empty() && source == _refiner_dir) {
      return _refiner ? _refiner->resident_bytes() : 0;
    }
    return _dit ? _dit->resident_bytes() : 0;
  }

  void* query_extension(std::string_view id) noexcept override
  {
    if (id == kVideoHeldBySourceExt) {
      return static_cast<VideoHeldBySource*>(this);
    }
    if (id == kVideoTpClipExt && _tp.active()) {
      return static_cast<VideoTpClip*>(this);
    }
    return nullptr;
  }

  // ---- VideoTpClip: a rank's channel for one clip ----------------------
  bool begin_tp_generation(std::shared_ptr<TpChannel> ch,
                           std::function<bool()> stop,
                           std::string* err) override
  {
    if (_dit == nullptr) {
      if (err != nullptr) { *err = "tensor parallel: not loaded"; }
      return false;
    }
    // Kept for a refine, which takes the channel over (RefineRunner).
    _tp_ch = ch;
    _tp_stop = stop;
    return _dit->begin_tp_generation(std::move(ch), std::move(stop), err);
  }
  void end_tp_generation() override
  {
    if (_dit != nullptr) { _dit->end_tp_generation(); }
    if (_refiner != nullptr) { _refiner->end_tp_generation(); }
    _tp_ch.reset();
    _tp_stop = {};
  }

 private:
  static bool is_release_size_(int w, int h)
  {
    for (const char* res : {"540p", "720p"}) {
      for (const char* a : {"16:9", "9:16", "4:3", "3:4", "1:1", "21:9"}) {
        int sw = 0, sh = 0;
        if (base::size_of(res, a, &sw, &sh) && sw == w && sh == h) {
          return true;
        }
      }
    }
    return false;
  }

  std::unique_ptr<MetalMagi2Dit> _dit;
  const SessionContextIntf* _session = nullptr;
  metal_compute::MetalCompute* _mc = nullptr;
  std::string _refiner_dir;
  Accel _accel;
  TpShare _tp;
  std::shared_ptr<TpChannel> _tp_ch;
  std::function<bool()> _tp_stop;
  std::unique_ptr<RefineRunner> _refiner;
  int _refine_text_c = 0;
  bool _said_fps = false, _said_size = false;
};

// ---- the video family ---------------------------------------------------

class Magi2BaseVideoFamily final : public VideoModelFamily,
                                   public VideoConfigPlan,
                                   public VideoTensorParallel {
 public:
  void* query_extension(std::string_view id) noexcept override
  {
    if (id == kVideoConfigPlanExt) {
      return static_cast<VideoConfigPlan*>(this);
    }
    if (id == kVideoTensorParallelExt) {
      return static_cast<VideoTensorParallel*>(this);
    }
    return nullptr;
  }

  // ---- VideoTensorParallel: the DiT split across hosts -----------------
  // A share's heads are the attention's (whole kv groups) and its
  // feed-forward counts MoE HEADS, each held with every one of its experts,
  // the dense MLPs at the same fraction (MetalMagi2Dit::Config::tp). A
  // rank streams its own heads' experts by head group.
  bool tp_widths(const std::string& root, const FlexData* model_config,
                 int* n_heads, int* n_ffn, std::string* err) const override
  {
    DitPlan p;
    std::string dit, why;
    if (!is_base_root(root) ||
        !base_dit_checked(root, model_config, &dit, &why)) {
      if (err != nullptr) {
        *err = why.empty() ? "'" + root + "' is not MAGI-2's root" : why;
      }
      return false;
    }
    if (!dit_plan(dit, &p)) {
      if (err != nullptr) {
        *err = "cannot read MAGI-2's DiT shapes in " + dit;
      }
      return false;
    }
    *n_heads = p.cfg.n_q;
    *n_ffn = p.cfg.moe_heads;
    return true;
  }
  std::unique_ptr<VideoGenerator>
  load_rank(const VideoModelCreateArgs& args, const TpShare& share) override
  {
    return load_(args, share);
  }

  // ---- VideoConfigPlan: the int8 tier, a rank's share, the decode ----
  // The trunk at what the tier holds (a holding tier's layout in place of
  // the bf16); a share's experts its run of them.
  // ...and the refiner, when the model config asks for a refine.
  std::vector<ResourceClaim>
  config_resources(const std::string& root,
                   const VideoPlanContext& ctx) const override
  {
    const Accel a = accel_of(ctx.accel, ctx.matrix_cores);
    std::vector<ResourceClaim> out =
        claims_(root, ctx.model_config, ctx.tp, a.i8_tier);
    RefinerPlan rp;
    BaseLayout l;
    if (refine_plan_of_(root, ctx.model_config, ctx.tp, &rp) &&
        resolve_base_layout(root, base_parts_of(ctx.model_config), &l)) {
      for (auto& c : model_memory::weight_claims({l.refiner})) {
        bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                         (std::int64_t)rp.weights(a.i8_tier));
        out.push_back(std::move(c));
      }
    }
    return out;
  }
  std::vector<StageHolding>
  config_holdings(const std::string& root,
                  const VideoPlanContext& ctx) const override
  {
    const Accel a = accel_of(ctx.accel, ctx.matrix_cores);
    std::vector<StageHolding> out =
        holdings_(root, ctx.model_config, ctx.tp, a.i8_tier);
    RefinerPlan rp;
    BaseLayout l;
    if (refine_plan_of_(root, ctx.model_config, ctx.tp, &rp) &&
        resolve_base_layout(root, base_parts_of(ctx.model_config), &l)) {
      StageHolding h;
      h.source = l.refiner;
      h.preload = rp.weights(a.i8_tier);
      h.floor = rp.weights(a.i8_tier);
      out.push_back(h);
    }
    return out;
  }
  std::size_t
  config_denoise_scratch_bytes(const std::string& root, int width,
                               int height, int frames,
                               const VideoPlanContext& ctx) const override
  {
    DitPlan p;
    if (!plan_of_(root, ctx.model_config, ctx.tp, &p)) { return 0; }
    const Accel a = accel_of(ctx.accel, ctx.matrix_cores);
    return own_scratch_(root, p, width, height, frames, ctx.model_config,
                        a, ctx.tp, ctx.ref_video_rows, ctx.ref_audio_rows);
  }
  // The clip is the request's, give or take the tail frame at 25 fps
  // (which decode_working_bytes counts) -- unless it is refined.
  bool output_clip(const std::string&, const FlexData* model_config,
                   int, int, int frames, int* ow, int* oh, int* of,
                   double* ofps) const override
  {
    const RefineAsk ra = refine_ask(model_config);
    if (!ra.on()) { return false; }
    *ow = ra.grid_w() * kGrid;
    *oh = ra.grid_h() * kGrid;
    *of = refined_base_frames(frames);
    *ofps = kRefineFps;
    return true;
  }
  // The turbo decoder's working set at the clip's latents (12.5 fps's
  // count: the longer), and the copy that appends the tail frame. The
  // decoder the model config names apart (turbo_vae_dir), where it does:
  // sized beside the root only, a decoder on another drive booked 0.
  std::size_t decode_working_bytes(const std::string& root,
                                   const FlexData* model_config, int width,
                                   int height, int frames) const override
  {
    BaseLayout l;
    const int T = frames <= 1 ? 1 : (frames - 1 + 3) / 4 + 1;
    const int h = height / kGrid, w = width / kGrid;
    std::size_t scratch = 0;
    if (h <= 0 || w <= 0 ||
        !resolve_base_layout(root, base_parts_of(model_config), &l) ||
        l.turbo.empty() ||
        !MetalMagi2Turbo::plan(l.turbo, T, h, w, nullptr, &scratch)) {
      return 0;
    }
    return scratch + (std::size_t)3 * (MetalMagi2Turbo::frames_of(T) + 1) *
                         (std::size_t)(16 * h) * (16 * w) * 4;
  }

  std::string_view tag() const noexcept override { return "magi2-base"; }

  bool claims(const std::string& root,
              const std::string& /*model_type*/) const override
  {
    return is_base_root(root);
  }

  // Any count: the generator takes the release's latents for it at the
  // clip's rate and says the frames it makes (sideband kFrames).
  int align_frames(const std::string&, int frames) const override
  {
    return std::max(1, frames);
  }

  void size_grid(const std::string&, int* gh, int* gw) const override
  {
    if (gh != nullptr) { *gh = kGrid; }
    if (gw != nullptr) { *gw = kGrid; }
  }

  std::vector<ResourceClaim>
  declare_resources(const std::string& root) const override
  {
    return claims_(root, nullptr, nullptr);
  }

  std::vector<StageHolding>
  declare_holdings(const std::string& root) const override
  {
    return holdings_(root, nullptr, nullptr);
  }

  std::size_t latent_bytes(const std::string&, int width, int height,
                           int frames) const override
  {
    const int T = frames <= 1 ? 1 : (frames - 1 + 3) / 4 + 1;
    return (std::size_t)kChannels * T * (height / kGrid) *
           (width / kGrid) * sizeof(float);
  }

  std::size_t
  denoise_scratch_bytes(const std::string& root, int width, int height,
                        int frames, const FlexData*) const override
  {
    DitPlan p;
    if (!plan_of_(root, nullptr, nullptr, &p)) { return 0; }
    return base_scratch_(p, width, height, frames);
  }

  bool audio_cost(const std::string& /*root*/, int frames, double fps,
                  std::size_t* latent, std::size_t* pcm,
                  std::size_t* arena) const override
  {
    Clip k;
    if (!clip_of(frames, fps > 0 ? fps : 25.0, &k)) { return false; }
    const std::size_t n = (std::size_t)k.A * 1024;
    if (latent != nullptr) {
      *latent = (std::size_t)kAudioC * k.A * sizeof(float);
    }
    if (pcm != nullptr) { *pcm = 2 * n * sizeof(float); }
    if (arena != nullptr) {
      std::size_t raw = 0, dec = 0;
      MetalOobleckDecoder::decode_cost(EarDecoder::oobleck_config(), k.A,
                                       k.A, &raw, &dec);
      // The decoder whole, its raw PCM, and the transformer's rows on
      // the host (a few, f32).
      *arena = dec + raw + (std::size_t)k.A * kAudioC * 4 * 16;
    }
    return true;
  }

  std::unique_ptr<VideoGenerator>
  load(const VideoModelCreateArgs& args) override
  {
    return load_(args, TpShare{});
  }

 private:
  // This request's forward: the base's, or a refine's after it (the
  // base's scratch let go first, its latent carried across), the larger.
  static std::size_t own_scratch_(const std::string& root, const DitPlan& p,
                                  int width, int height, int frames,
                                  const FlexData* model_config,
                                  const Accel& a, const TpShare* tp,
                                  int ref_video_rows = 0,
                                  int ref_audio_rows = 0)
  {
    std::size_t s = base_scratch_(p, width, height, frames, a,
                                  ref_video_rows, ref_audio_rows);
    RefinerPlan rp;
    if (refine_plan_of_(root, model_config, tp, &rp)) {
      const int T = frames <= 1 ? 1 : (frames - 1 + 3) / 4 + 1;
      const std::size_t lat = (std::size_t)kChannels * T *
                              (height / kGrid) * (width / kGrid) * 4;
      s = std::max(s, refine_scratch_bytes(rp, refine_ask(model_config),
                                           frames, a) + lat);
    }
    return s;
  }
  // The plan of the whole DiT, or of a RANK's share -- the DiT the root
  // holds, or the one the model config's `dit_dir` gives (`dit` out).
  static bool plan_of_(const std::string& root, const FlexData* model_config,
                       const TpShare* tp, DitPlan* p,
                       std::string* dit_out = nullptr)
  {
    std::string dit;
    if (!is_base_root(root) ||
        !base_dit_checked(root, model_config, &dit, nullptr) ||
        !dit_plan(dit, tp != nullptr ? *tp : TpShare{}, p)) {
      return false;
    }
    set_ring_(*p);
    if (dit_out != nullptr) { *dit_out = dit; }
    return true;
  }
  static std::vector<ResourceClaim>
  claims_(const std::string& root, const FlexData* model_config,
          const TpShare* tp, int tier = -1)
  {
    DitPlan p;
    std::string dit;
    if (!plan_of_(root, model_config, tp, &p, &dit)) { return {}; }
    // Streamable to the trunk and the ring; held at most its whole (a
    // rank's: its share), the trunk at the tier's layout. Claimed under
    // the DiT's own path (a DiT given apart is its file).
    ResourceClaim c = model_memory::weight_claim_streamable(
        dit, dit_floor_bytes(p, tier));
    bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                     (std::int64_t)dit_preload_bytes(p, tier));
    return {c};
  }
  static std::vector<StageHolding>
  holdings_(const std::string& root, const FlexData* model_config,
            const TpShare* tp, int tier = -1)
  {
    DitPlan p;
    std::string dit;
    if (!plan_of_(root, model_config, tp, &p, &dit)) { return {}; }
    StageHolding h;
    h.source = dit;
    h.preload = dit_preload_bytes(p, tier);
    h.floor = dit_floor_bytes(p, tier);
    return {h};
  }

  // The whole model, or a RANK's share (`share` active).
  std::unique_ptr<VideoGenerator>
  load_(const VideoModelCreateArgs& args, const TpShare& share)
  {
    auto fail = [&](const std::string& why)
        -> std::unique_ptr<VideoGenerator> {
      if (args.session != nullptr) {
        args.session->error(fmt("magi2-base: {}", why));
      }
      return nullptr;
    };
    if (args.metal == nullptr) { return fail("no metal-compute backend"); }
    if (!is_base_root(args.root)) {
      return fail(fmt("'{}' is not MAGI-2's transformer (an index naming "
                      "its mHC projections, audio_latent_stats beside it)",
                      args.root)());
    }
    // The DiT: the root's own, or the one `dit_dir` gives (a frame with
    // none given refused by name).
    std::string dit_path, dwhy;
    if (!base_dit_checked(args.root, args.model_config, &dit_path, &dwhy)) {
      return fail(dwhy);
    }
    DitPlan p;
    std::string perr;
    if (!dit_plan(dit_path, share, &p, &perr)) {
      return fail(perr.empty()
                      ? "cannot read the DiT's shapes in " + dit_path
                      : perr);
    }
    set_ring_(p);
    MetalMagi2Dit::Config cfg = p.cfg;
    // THE ACCELERATION: the int8 tier on the block projections and
    // SageAttention on the matrix-core attention, as the box runs them.
    const Accel acc =
        accel_of(args.accel, args.metal->supports_matrix_cores());
    cfg.i8_tier = acc.i8_tier;
    cfg.i8_all_rows = acc.i8_all_rows;
    cfg.autotune = acc.autotune;
    cfg.sage = acc.sage;
    cfg.sol = acc.sol;
    cfg.sol_tau_steps = acc.sol_tau_steps;
    cfg.sol_dense_steps = acc.sol_dense_steps;
    cfg.spark = acc.spark;
    // Experts streamed by head group past what the box holds beside the
    // trunk and the run (the preview's rule: RAM less the headroom, the
    // plan's widest phase and this request's own forward).
    const std::size_t ram = model_memory::phys_ram();
    const int W = args.width > 0 ? args.width : 896;
    const int H = args.height > 0 ? args.height : 512;
    const int Fr = args.frames > 0 ? args.frames : 121;
    if (ram > 0) {
      std::vector<std::pair<std::string, std::size_t>> by;
      if (args.session != nullptr && args.session->services() != nullptr) {
        if (auto* mgr =
                args.session->services()->generative_model_manager()) {
          mgr->phase_peak(&by);
        }
      }
      // A refine's forward and its refiner sit beside the held experts.
      std::size_t own = own_scratch_(args.root, p, W, H, Fr,
                                     args.model_config, acc,
                                     share.active() ? &share : nullptr);
      RefinerPlan rp;
      if (refine_plan_of_(args.root, args.model_config,
                          share.active() ? &share : nullptr, &rp)) {
        own += rp.weights(acc.i8_tier);
      }
      const std::size_t room =
          retention_room(p, acc.i8_tier, ram, by, own);
      cfg.resident_moe = resident_moe_for(p, room, acc.i8_tier);
    }
    if (const char* e = std::getenv("VPIPE_MAGI2_RESIDENT_MOE")) {
      if (*e != '\0') { cfg.resident_moe = std::atoi(e); }
    }
    auto ws = open_weight_set(dit_path, args.session);
    if (ws == nullptr) { return fail("cannot open " + dit_path); }
    std::string err;
    auto dit = MetalMagi2Dit::load(ws, args.metal, cfg, &err);
    if (dit == nullptr) { return fail(err.empty() ? "load failed" : err); }
    if (args.session != nullptr) {
      args.session->log_normal(fmt(
          "magi2-base: DiT, {} layers at {} wide; {} of {} MoE layers' "
          "experts held, {} streamed by head group ({} MB a layer) "
          "through a ring of {} x {} MB; {} MB held; {}, {}, {}",
          cfg.layers.size(), cfg.hidden, dit->moe_held(), p.moe_layers,
          dit->moe_streamed(), p.expert_layer >> 20, p.slots(),
          p.slot() >> 20,
          dit->resident_bytes() >> 20,
          dit->uses_mma() ? "matmul2d GEMMs" : "steel GEMMs",
          dit->uses_nax_attention() ? "matrix-core attention"
                                    : "steel attention",
          dit->uses_i8_experts()    ? "int8 experts on the matrix cores"
          : dit->uses_nax_experts() ? "matrix-core experts"
                                    : "simdgroup experts"));
      if (accel::flag(args.accel, accel::kI8Gemm, false)) {
        args.session->log_normal(fmt(
            "magi2-base: i8_gemm {} on the block projections",
            dit->i8_tier() >= 0
                ? std::string(tier_name(dit->i8_tier()))
                : std::string("declined (no matrix cores)")));
      }
      if (accel::flag(args.accel, accel::kSageAttn, false)) {
        args.session->log_normal(fmt(
            "magi2-base: sage_attn {}",
            dit->sage_on() ? (cfg.sage.pv8 ? "on, with the int8 P*V"
                                           : "on, the int8 QK")
                           : "declined (no matrix cores)"));
      }
      if (accel::flag(args.accel, accel::kSolAttn, false)) {
        args.session->log_normal(fmt(
            "magi2-base: sol_attn on the attention (tau {:.2f}, {}; the "
            "audio and text rows its exact sink; its first {} layers and "
            "{} steps dense)",
            acc.sol.tau, sol::threshold_name(acc.sol.thresh),
            acc.sol.dense_layers, acc.sol_dense_steps));
      }
      if (accel::flag(args.accel, accel::kSparkAttn, false)) {
        args.session->log_normal(fmt(
            "magi2-base: spark_attn on the attention (top-k {:.2f} of key "
            "blocks; the video rows its segment, the audio and text rows "
            "exact; its first {} layers and {} steps dense)",
            acc.spark.topk_ratio, acc.spark.dense_layers,
            acc.sol_dense_steps));
      }
      for (std::string_view t : accel::tiers_on(args.accel)) {
        if (t == accel::kI8Gemm || t == accel::kSageAttn ||
            t == accel::kSolAttn || t == accel::kSparkAttn) {
          continue;
        }
        args.session->log_normal(
            fmt("magi2-base: {} is not implemented here yet", t));
      }
      if (share.active()) {
        MetalMagi2Dit::Share sh;
        MetalMagi2Dit::share_of(cfg, &sh, nullptr);
        args.session->log_normal(fmt(
            "magi2-base: rank {} of {}: query heads [{}, {}) of {}, MoE "
            "heads [{}, {}) of {} (every expert of each), the dense MLPs "
            "at the same share; two partial sums a layer exchanged with "
            "the other ranks", share.rank, share.ranks, sh.h0, sh.h1,
            cfg.n_q, sh.mh0, sh.mh1, cfg.moe_heads_total()));
      }
    }
    BaseLayout bl;
    const BaseParts given = base_parts_of(args.model_config);
    resolve_base_layout(args.root, given, &bl);
    // A part the model config names where none is: said, and never
    // answered from a copy beside the root. The refiner is this family's;
    // the others ride the beat for the host's sake (their stages read
    // their own keys and refuse a bad path there by name).
    if (args.session != nullptr) {
      if (const std::string bad = base_parts_problem(given); !bad.empty()) {
        args.session->warn(fmt("{}", bad));
      }
    }
    if (args.session != nullptr && refine_ask(args.model_config).on()) {
      if (bl.refiner.empty()) {
        args.session->warn(fmt(
            "{}",
            !given.refiner.empty()
                ? fmt("magi2-base: a refine is asked for, but refiner_dir "
                      "'{}' holds no refiner", given.refiner)()
                : fmt("magi2-base: a refine is asked for, but no "
                      "refiner was found beside the root (fetch "
                      "sand-ai/MAGI-2-preview-refiner, or name it in "
                      "refiner_dir)")()));
      } else {
        args.session->log_normal(fmt("magi2-base: refines with "
                                     "MAGI-2-preview's refiner ({})",
                                     bl.refiner));
      }
    }
    return std::make_unique<Magi2BaseGenerator>(
        std::move(dit), args.session, args.metal, bl.refiner, acc, share);
  }
};

// ---- the codecs ---------------------------------------------------------

class BaseVideoDecoder final : public VaeDecoder, public VaeWorkingBytes {
 public:
  explicit BaseVideoDecoder(std::unique_ptr<MetalMagi2Turbo> d)
      : _d(std::move(d)) {}

  int latent_channels() const override { return kChannels; }
  int spatial_compression() const override { return kGrid; }
  int temporal_compression() const override { return 4; }

  bool decode(const VaeDecodeRequest& req, const VaeFrameSink& sink,
              std::string* err) override
  {
    const std::vector<int>& s = req.shape;
    if (req.latent == nullptr || s.size() != 4 || s[0] != kChannels) {
      if (err != nullptr) {
        *err = "the MAGI-2 turbo decoder wants a [48, T, h, w] latent";
      }
      return false;
    }
    const int T = s[1], h = s[2], w = s[3];
    std::vector<float> rgb;
    _d->set_progress(req.progress);
    const bool ok = _d->decode(req.latent, T, h, w, &rgb, err);
    _d->set_progress({});
    _d->release_scratch();
    if (!ok) {
      if (_d->stopped() && err != nullptr) { err->clear(); }
      return false;
    }
    // The release ends a 25 fps clip on one more copy of its last frame.
    const int n = MetalMagi2Turbo::frames_of(T);
    const int tail = base::tail_frames(req.fps);
    const std::size_t plane = (std::size_t)(16 * h) * (16 * w);
    if (tail > 0) {
      // Planar [3, n, H, W]: each channel's last frame repeated.
      std::vector<float> ext((std::size_t)3 * (n + tail) * plane);
      for (int ch = 0; ch < 3; ++ch) {
        const float* src = rgb.data() + (std::size_t)ch * n * plane;
        float* dst = ext.data() + (std::size_t)ch * (n + tail) * plane;
        std::copy(src, src + (std::size_t)n * plane, dst);
        for (int t = 0; t < tail; ++t) {
          std::copy(src + (std::size_t)(n - 1) * plane,
                    src + (std::size_t)n * plane,
                    dst + (std::size_t)(n + t) * plane);
        }
      }
      rgb.swap(ext);
    }
    VaeFrameChunk c;
    c.rgb = rgb.data();
    c.channels = 3;
    c.frame0 = 0;
    c.n = n + tail;
    c.height = 16 * h;
    c.width = 16 * w;
    c.frames_total = c.n;
    return sink(c);
  }

  std::uint64_t resident_bytes() const override { return _d->weight_bytes(); }

  std::size_t working_bytes(const std::vector<int>& shape) const override
  {
    if (shape.size() != 4) { return 0; }
    // The decode's own, and a tail frame's copy of the clip.
    return _d->scratch_bytes(shape[1], shape[2], shape[3]) +
           (std::size_t)3 * (MetalMagi2Turbo::frames_of(shape[1]) + 1) *
               (16 * shape[2]) * (16 * shape[3]) * 4;
  }

  void* query_extension(std::string_view id) noexcept override
  {
    if (id == kVaeWorkingBytesExt) {
      return static_cast<VaeWorkingBytes*>(this);
    }
    return nullptr;
  }

 private:
  std::unique_ptr<MetalMagi2Turbo> _d;
};

class BasePictureEncoder final : public VaeEncoder {
 public:
  explicit BasePictureEncoder(std::unique_ptr<Magi2ImageEncoder> e)
      : _e(std::move(e)) {}

  int latent_channels() const override { return kChannels; }
  int spatial_compression() const override { return kGrid; }
  int temporal_compression() const override { return 4; }

  bool encode(const VaeEncodeRequest& req, std::vector<float>* out,
              std::vector<int>* shape, std::string* err) override
  {
    if (req.pixels == nullptr || req.frames != 1) {
      if (err != nullptr) {
        *err = "MAGI-2 encodes one picture (image-to-video's first frame)";
      }
      return false;
    }
    int h = 0, w = 0;
    if (!_e->encode(req.pixels, req.height, req.width, out, &h, &w, err)) {
      return false;
    }
    *shape = {kChannels, 1, h, w};
    return true;
  }

  std::uint64_t resident_bytes() const override { return _e->weight_bytes(); }

 private:
  std::unique_ptr<Magi2ImageEncoder> _e;
};

class BaseAudioDecoder final : public AudioVaeDecoder {
 public:
  explicit BaseAudioDecoder(std::unique_ptr<EarDecoder> d)
      : _d(std::move(d)) {}

  int sample_rate() const override { return EarDecoder::kSampleRate; }

  bool decode(const AudioVaeDecodeRequest& req, std::vector<float>* pcm,
              std::vector<int>* shape, std::string* err) override
  {
    const std::vector<int>& s = req.shape;
    int A = 0;
    if (s.size() == 3 && s[0] == 1 && s[1] == kAudioC) {
      A = s[2];
    } else if (s.size() == 2 && s[0] == kAudioC) {
      A = s[1];
    }
    if (req.latent == nullptr || A <= 0) {
      if (err != nullptr) {
        *err = "MAGI-2's soundtrack wants a [1, 64, A] latent";
      }
      return false;
    }
    // Channel-major back to the decoder's [A, 64].
    std::vector<float> lat((std::size_t)A * kAudioC);
    for (int t = 0; t < A; ++t) {
      for (int ch = 0; ch < kAudioC; ++ch) {
        lat[(std::size_t)t * kAudioC + ch] =
            req.latent[(std::size_t)ch * A + t];
      }
    }
    if (!_d->decode(lat.data(), A, pcm, req.progress, err)) {
      return false;
    }
    // The release writes it as 16-bit PCM, which clips.
    for (float& v : *pcm) { v = std::clamp(v, -1.0f, 1.0f); }
    *shape = {2, A * 1024};
    return true;
  }

  std::uint64_t resident_bytes() const override
  {
    return _d->resident_bytes();
  }

 private:
  std::unique_ptr<EarDecoder> _d;
};

class Magi2BaseVaeFamily final : public VaeModelFamily,
                                 public VaeEncodeWorkingBytes,
                                 public VaeFamilyParts {
 public:
  Magi2BaseVaeFamily() = default;
  // Reading the parts `parts` names (magi2-parts/1); the registered
  // instance names none.
  explicit Magi2BaseVaeFamily(BaseParts parts) : _parts(std::move(parts)) {}

  std::string_view tag() const noexcept override { return "magi2-base"; }

  void* query_extension(std::string_view id) noexcept override
  {
    if (id == kVaeEncodeWorkingBytesExt) {
      return static_cast<VaeEncodeWorkingBytes*>(this);
    }
    if (id == kVaeFamilyPartsExt) {
      return static_cast<VaeFamilyParts*>(this);
    }
    return nullptr;
  }

  // The stage's video_vae_dir names the turbo decoder on vae-decode and
  // the Wan2.2 VAE (the first frame's encoder) on vae-encode; its
  // audio_vae_dir the EAR VAE; its text_encoder_dir Qwen3.5-27B (an idle
  // rule's peer).
  std::shared_ptr<VaeModelFamily>
  with_parts(const std::string& root, std::string_view role,
             const FlexData& parts) const override
  {
    if (!parts.is_object() || !is_base_root(root)) { return {}; }
    auto o = parts.as_object();
    auto str = [&](const char* k) -> std::string {
      if (!o.contains(k) || !o.at(k).is_string()) { return {}; }
      return std::string(o.at(k).as_string());
    };
    BaseParts p = _parts;
    const std::string video = str("video_vae_dir");
    if (!video.empty() && role == kRoleVideo) { p.turbo = video; }
    if (!video.empty() && role == kRoleVideoEncode) { p.wan_vae = video; }
    if (const std::string a = str("audio_vae_dir");
        !a.empty() && role == kRoleAudio) {
      p.ear = a;
    }
    if (const std::string t = str("text_encoder_dir"); !t.empty()) {
      p.text_encoder = t;
    }
    if (!p.any()) { return {}; }
    return std::make_shared<Magi2BaseVaeFamily>(std::move(p));
  }

  std::size_t encode_working_bytes(const std::string&, int frames,
                                   int height, int width) const override
  {
    return frames == 1 ? Magi2ImageEncoder::working_bytes(height, width)
                       : 0;
  }

  bool claims(const std::string& root, const std::string& /*vae_dir*/,
              const std::string& /*model_type*/) const override
  {
    return is_base_root(root);
  }

  std::string vae_path(const std::string& root,
                       std::string_view role) const override
  {
    BaseLayout l;
    if (!resolve_base_layout(root, _parts, &l)) { return {}; }
    if (role == kRoleVideo) {
      return l.turbo.empty() ? std::string()
                             : MetalMagi2Turbo::weights_file(l.turbo);
    }
    if (role == kRoleAudio) { return l.ear; }
    if (role == kRoleVideoEncode) { return l.wan_vae; }
    return {};
  }

  std::vector<ResourceClaim>
  declare_resources(const std::string& root,
                    const std::string& /*vae_dir*/) const override
  {
    BaseLayout l;
    std::size_t weights = 0;
    if (!resolve_base_layout(root, _parts, &l) || l.turbo.empty() ||
        !MetalMagi2Turbo::plan(l.turbo, 1, 1, 1, &weights, nullptr)) {
      return {};
    }
    std::vector<ResourceClaim> out = model_memory::weight_claims(
        {MetalMagi2Turbo::weights_file(l.turbo)});
    for (ResourceClaim& c : out) {
      bag::set_integer(c.extra, model_memory::kClaimHeldBytes,
                       (std::int64_t)weights);
    }
    return out;
  }

  std::vector<StageHolding>
  declare_holdings(const std::string& root,
                   std::string_view role) const override
  {
    BaseLayout l;
    if (!resolve_base_layout(root, _parts, &l)) { return {}; }
    StageHolding h;
    if (role == kRoleVideo && !l.turbo.empty()) {
      if (!MetalMagi2Turbo::plan(l.turbo, 1, 1, 1, &h.preload, nullptr)) {
        return {};
      }
      h.source = MetalMagi2Turbo::weights_file(l.turbo);
    } else if (role == kRoleAudio && !l.ear.empty()) {
      const auto w = MetalLlamaWeights::open_model(l.ear);
      if (!w.has_value()) { return {}; }
      h.source = l.ear;
      h.preload = EarDecoder::held_bytes(*w);
    } else if (role == kRoleVideoEncode && !l.wan_vae.empty()) {
      const auto w = MetalLlamaWeights::open_model(l.wan_vae);
      if (!w.has_value()) { return {}; }
      h.source = l.wan_vae;
      h.preload = Magi2ImageEncoder::held_bytes(*w);
    } else {
      return {};
    }
    if (h.preload == 0) { return {}; }
    return {h};
  }

  std::vector<std::string> idle_peers(const std::string& root) const override
  {
    BaseLayout l;
    if (!resolve_base_layout(root, _parts, &l)) { return {root}; }
    std::vector<std::string> v{l.root};
    if (!l.text_encoder.empty()) { v.push_back(l.text_encoder); }
    return v;
  }

  std::unique_ptr<VaeDecoder>
  load_decoder(const VaeModelCreateArgs& args) override
  {
    BaseLayout l;
    if (!resolve_base_layout(args.root, _parts, &l) || l.turbo.empty()) {
      warn_(args, !_parts.turbo.empty()
                      ? fmt("video_vae_dir '{}' holds no turbo video "
                            "decoder (a folder with model.safetensors: "
                            "sand-ai/MAGI-2-TurboVAED)", _parts.turbo)()
                      : fmt("no turbo video decoder beside '{}' "
                            "(turbo_vae/ or sand-ai/MAGI-2-TurboVAED)",
                            args.root)());
      return nullptr;
    }
    std::string err;
    auto d = MetalMagi2Turbo::load(
        open_weight_set(MetalMagi2Turbo::weights_file(l.turbo),
                        args.session),
        l.turbo, args.metal, &err);
    if (!d) {
      warn_(args, fmt("turbo decoder: {}", err)());
      return nullptr;
    }
    return std::make_unique<BaseVideoDecoder>(std::move(d));
  }

  std::unique_ptr<VaeEncoder>
  load_encoder(const VaeModelCreateArgs& args) override
  {
    BaseLayout l;
    if (!resolve_base_layout(args.root, _parts, &l) || l.wan_vae.empty()) {
      warn_(args, !_parts.wan_vae.empty()
                      ? fmt("video_vae_dir '{}' holds no Wan2.2 VAE "
                            "(Wan2.2_VAE.pth) -- image-to-video's first "
                            "frame has no encoder", _parts.wan_vae)()
                      : fmt("no Wan2.2_VAE.pth beside '{}' (vae/ or "
                            "Wan-AI/Wan2.2-TI2V-5B) -- image-to-video's "
                            "first frame has no encoder", args.root)());
      return nullptr;
    }
    std::string err;
    auto e = Magi2ImageEncoder::load(open_weight_set(l.wan_vae, args.session),
                                     args.metal, &err);
    if (!e) {
      warn_(args, fmt("picture encoder: {}", err)());
      return nullptr;
    }
    return std::make_unique<BasePictureEncoder>(std::move(e));
  }

  std::unique_ptr<AudioVaeDecoder>
  load_audio_decoder(const VaeModelCreateArgs& args) override
  {
    BaseLayout l;
    if (!resolve_base_layout(args.root, _parts, &l) || l.ear.empty()) {
      warn_(args, !_parts.ear.empty()
                      ? fmt("audio_vae_dir '{}' holds no EAR VAE "
                            "(ear_vae_44k.pyt, or earlab/EAR_VAE)",
                            _parts.ear)()
                      : fmt("no EAR VAE beside '{}' (ear_vae/ or "
                            "earlab/EAR_VAE)", args.root)());
      return nullptr;
    }
    std::string err;
    auto d = EarDecoder::load(open_weight_set(l.ear, args.session), l.stats,
                              args.metal, &err);
    if (!d) {
      warn_(args, fmt("EAR decoder: {}", err)());
      return nullptr;
    }
    return std::make_unique<BaseAudioDecoder>(std::move(d));
  }

 private:
  BaseParts _parts;

  static void warn_(const VaeModelCreateArgs& args, const std::string& m)
  {
    if (args.session != nullptr) {
      args.session->warn(fmt("magi2-base: {}", m));
    }
  }
};

const int _magi2_base_reg = [] {
  VideoModelRegistry::get().add(std::make_unique<Magi2BaseVideoFamily>());
  VaeModelRegistry::get().add(std::make_unique<Magi2BaseVaeFamily>());
  return 0;
}();

}  // namespace
}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
