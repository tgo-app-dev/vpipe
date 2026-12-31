#include "stages/vision/face-stitch-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"
#include "stages/vision/face-track-stage.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <utility>

namespace vpipe {

namespace {

constexpr int kPlanW = 1920, kPlanH = 1080, kPlanCanvas = 1344;
constexpr std::int64_t kPlanFrames = 241;

constexpr SpecExtra kRegion[] = {
  {spec_key::kChoices, "face_only,face_ellipse,full_crop"},
};
constexpr SpecExtra kUndetected[] = {
  {spec_key::kChoices, "fade_out,skip,composite_anyway"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "paste_region", .type = ConfigType::String, .required = false,
   .doc = "what goes back: 'face_only' (default: the face's box -- the "
          "wider crop was context for the refine, not for pasting), "
          "'face_ellipse', or 'full_crop' (hair, shoulders and "
          "background too: a rectangle shows wherever the refine changed "
          "them)",
   .def_str = "face_only", .extra = kRegion},
  {.key = "mask_dilation", .type = ConfigType::Int, .required = false,
   .doc = "the face box grown before the blur, canvas pixels. Default 16",
   .def_int = 16},
  {.key = "feather", .type = ConfigType::Int, .required = false,
   .doc = "the paste mask's blur, in SOURCE pixels (the same width in the "
          "frame however far the face is). Default 6",
   .def_int = 6},
  {.key = "feather_on_canvas", .type = ConfigType::Bool, .required = false,
   .doc = "read feather as canvas pixels (the reference's old behaviour: "
          "the blend narrows as the face shrinks). Default false",
   .def_bool = false},
  {.key = "colour_match", .type = ConfigType::Real, .required = false,
   .doc = "the refined face's per-channel mean and deviation matched to "
          "what it replaces, 0..1. Default 1",
   .def_real = 1.0},
  {.key = "blend", .type = ConfigType::Real, .required = false,
   .doc = "the refined face's opacity, 0..1. Default 1",
   .def_real = 1.0},
  {.key = "mask_smooth", .type = ConfigType::Int, .required = false,
   .doc = "with `masks` wired: frames each mask is averaged over (odd; 1 "
          "none) -- a per-frame segmentation wobbles by a few pixels, and "
          "an unsmoothed edge shimmers. Default 5",
   .def_int = 5},
  {.key = "undetected_frames", .type = ConfigType::String,
   .required = false,
   .doc = "frames where the face was not seen: 'fade_out' (default: "
          "face-track's smoothed weights), 'skip' (the originals there), "
          "'composite_anyway'",
   .def_str = "fade_out", .extra = kUndetected},
};

const PortSpec kIports[] = {
  {.name = "frames", .doc = "the clip's frames, planar u8 RGB [3, H, W]",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames"},
  {.name = "refined",
   .doc = "a refined crop a kept frame, u8 [3, canvas_h, canvas_w], in "
          "the transform's order (the refine's decode)",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames"},
  {.name = "transform", .doc = "face-track's vpipe.face-crop/1 record",
   .type = &typeid(FlexDataPayload)},
  {.name = "masks",
   .doc = "OPTIONAL a paste mask a crop, in canvas pixels, in the "
          "transform's order: segment's `mask` (SAM 3 on face-track's "
          "INPUT crops, prompted by their sideband `objects`), u8 0 / 255 "
          "or f32 [1, h, w] (another size is resized). Binarized at 0.5, "
          "an empty one the face rect, averaged over mask_smooth frames, "
          "then grown by mask_dilation and feathered -- in place of "
          "paste_region. A SAM mask follows the jaw and hairline; give it "
          "a SMALL feather and dilation",
   .type = &typeid(TensorBeatPayload), .tags = "mask-frames,rgb-frames"},
};
const PortSpec kOports[] = {
  {.name = "frames",
   .doc = "every frame, u8 [3, H, W], the refined face composited where "
          "it was cropped; the frame's sideband carried",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames"},
};
const StageSpec kSpec = {
  .type_name = FaceStitchStage::kTypeName,
  .doc = "Puts face-track's crops, refined, back into their clip: the "
         "face's region warped back through the crop's transform, colour "
         "matched, feathered, faded where no face was seen.",
  .display_name = "Face Stitch",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

std::uint64_t
heap_pages_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

// A u8 [3, h, w] beat read where it lies into packed bytes.
bool
pack_(const TensorBeatPayload* tb, int* w, int* h,
      std::vector<std::uint8_t>* out)
{
  if (tb == nullptr || tb->dtype != TensorBeat::DType::U8 ||
      tb->shape.size() != 3 || tb->shape[0] < 3) {
    return false;
  }
  *h = (int)tb->shape[1];
  *w = (int)tb->shape[2];
  std::int64_t sc = (std::int64_t)*h * *w, sy = *w, sx = 1;
  if (!tb->strides.empty()) {
    sc = tb->strides[0];
    sy = tb->strides[1];
    sx = tb->strides[2];
  }
  out->resize((std::size_t)3 * *h * *w);
  const std::uint8_t* src = tb->as_u8();
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < *h; ++y) {
      const std::uint8_t* row = src + c * sc + (std::int64_t)y * sy;
      std::uint8_t* o = out->data() + ((std::size_t)c * *h + y) * *w;
      if (sx == 1) {
        std::memcpy(o, row, (std::size_t)*w);
      } else {
        for (int x = 0; x < *w; ++x) {
          o[x] = row[(std::int64_t)x * sx];
        }
      }
    }
  }
  return true;
}

}  // namespace

FaceStitchStage::FaceStitchStage(const SessionContextIntf* s,
                                 std::string id, std::vector<InEdge> ip,
                                 FlexData cfg)
  : TypedStage<FaceStitchStage>(s, std::move(id), std::move(ip),
                                std::move(cfg))
{
  allocate_oports(spec().oports.size());
  const std::string region = attr_str("paste_region");
  _p.region = region == "face_ellipse" ? face::Region::kFaceEllipse
              : region == "full_crop"  ? face::Region::kFullCrop
                                       : face::Region::kFaceRect;
  _p.dilation = (int)attr_int("mask_dilation");
  _p.feather = (int)attr_int("feather");
  _p.feather_on_canvas = attr_bool("feather_on_canvas");
  _p.colour_match = attr_real("colour_match");
  _p.blend = attr_real("blend");
  _mask_smooth = (int)attr_int("mask_smooth");
  const std::string und = attr_str("undetected_frames");
  _p.undetected = und == "skip" ? face::Undetected::kSkip
                  : und == "composite_anyway"
                      ? face::Undetected::kCompositeAnyway
                      : face::Undetected::kFadeOut;
  if (region != "face_only" && region != "face_ellipse" &&
      region != "full_crop") {
    fail_config(fmt("FaceStitchStage('{}'): paste_region '{}' is not "
                    "face_only, face_ellipse or full_crop", this->id(),
                    region));
  }
  if (und != "fade_out" && und != "skip" && und != "composite_anyway") {
    fail_config(fmt("FaceStitchStage('{}'): undetected_frames '{}' is "
                    "not fade_out, skip or composite_anyway", this->id(),
                    und));
  }
  if (_mask_smooth < 1 || _mask_smooth > 63) {
    fail_config(fmt("FaceStitchStage('{}'): mask_smooth must be 1..63",
                    this->id()));
  }
  if (_p.dilation < 0 || _p.dilation > 256 || _p.feather < 0 ||
      _p.feather > 256) {
    fail_config(fmt("FaceStitchStage('{}'): mask_dilation and feather "
                    "are 0..256", this->id()));
  }
  if (_p.colour_match < 0 || _p.colour_match > 1 || _p.blend < 0 ||
      _p.blend > 1) {
    fail_config(fmt("FaceStitchStage('{}'): colour_match and blend are "
                    "0..1", this->id()));
  }
}

const StageSpec&
FaceStitchStage::spec() const noexcept
{
  return kSpec;
}

std::string
FaceStitchStage::scratch_label_() const
{
  return fmt("face-stitch:{}", this->id())();
}

std::uint64_t
FaceStitchStage::run_bytes(int w, int h, std::int64_t frames, int cw,
                           int ch, int mask_window)
{
  const std::uint64_t n = (std::uint64_t)std::max<std::int64_t>(frames, 1);
  const std::uint64_t px = (std::uint64_t)w * (std::uint64_t)h;
  const std::uint64_t cpx = (std::uint64_t)cw * (std::uint64_t)ch;
  // Every frame held; one in floats, the crop read and in floats, the
  // canvas mask, the warped region (at most the frame: mask + 3 planes);
  // the frame out.
  return n * heap_pages_(3 * px) + heap_pages_(12 * px) +
         heap_pages_(3 * cpx) + heap_pages_(12 * cpx) +
         heap_pages_(4 * cpx) + heap_pages_(16 * px) +
         heap_pages_(3 * px) + heap_pages_(n * 512) +
         // masks given: the window of prepared masks (a byte a pixel),
         // the crops waiting for it, one read in floats, its average,
         // the grown mask's two passes.
         (mask_window > 0
              ? (std::uint64_t)(mask_window + 1) * heap_pages_(cpx) +
                    (std::uint64_t)(mask_window / 2 + 1) *
                        heap_pages_(3 * cpx) +
                    4 * heap_pages_(4 * cpx)
              : 0);
}

// The mask window the plan books: masks wired (iport 3 has a producer),
// at mask_smooth over a clip long enough to take all of it.
int
FaceStitchStage::plan_mask_window_() const
{
  const auto& e = iport_edges();
  const bool wired = e.size() > 3 && e[3].v != nullptr;
  return wired ? std::max(face::mask_smooth_window(1 << 20, _mask_smooth), 1)
               : 0;
}

std::vector<ResourceClaim>
FaceStitchStage::declare_resources() const
{
  return model_memory::scratch_claims(
      scratch_label_(),
      run_bytes(kPlanW, kPlanH, kPlanFrames, kPlanCanvas, kPlanCanvas,
                plan_mask_window_()),
      std::string_view());
}

StageMemory
FaceStitchStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _scratch_stated > 0
                  ? _scratch_stated
                  : run_bytes(kPlanW, kPlanH, kPlanFrames, kPlanCanvas,
                              kPlanCanvas, plan_mask_window_());
  return m;
}

void
FaceStitchStage::revise_scratch_(std::uint64_t bytes)
{
  if (bytes == _scratch_stated) {
    return;
  }
  _scratch_stated = bytes;
  if (session() != nullptr && session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(scratch_label_(), bytes);
    }
  }
  revise_memory(bytes > 0 ? declare_memory() : StageMemory{});
}

void
FaceStitchStage::drop_()
{
  _frames = {};
  _sidebands = {};
  revise_scratch_(0);
}

void
FaceStitchStage::reset_run_state()
{
  _w = _h = 0;
  _frames.clear();
  _sidebands.clear();
  _scratch_stated = 0;
  _stated_frames = 0;
  _warned_shape = false;
}

Job
FaceStitchStage::process(RuntimeContext& ctx)
{
  auto beat = ctx.stop_requested() ? nullptr : co_await ctx.read(0);
  if (!beat) {
    if (!ctx.stop_requested() && !_frames.empty()) {
      co_await finish_(ctx);
    }
    drop_();
    ctx.signal_done();
    co_return;
  }
  const auto* tb = dynamic_cast<const TensorBeatPayload*>(beat.get());
  int w = 0, h = 0;
  std::vector<std::uint8_t> f;
  if (!pack_(tb, &w, &h, &f)) {
    if (!_warned_shape) {
      _warned_shape = true;
      session()->warn(fmt("FaceStitchStage('{}'): a frame that is not "
                          "planar u8 RGB [3, H, W] -- passed over",
                          this->id()));
    }
    co_return;
  }
  if (_frames.empty()) {
    _w = w;
    _h = h;
  } else if (w != _w || h != _h) {
    const std::string why =
        fmt("FaceStitchStage('{}'): frame {} is {}x{}, the clip's are "
            "{}x{}", this->id(), _frames.size(), w, h, _w, _h)();
    drop_();
    session()->error(fmt("{}", why));
  }
  _frames.push_back(std::move(f));
  _sidebands.push_back(tb->sideband);
  const auto n = (std::int64_t)_frames.size();
  if (n > _stated_frames) {
    _stated_frames = std::max<std::int64_t>(2 * _stated_frames,
                                            std::max(n, kPlanFrames));
    revise_scratch_(run_bytes(_w, _h, _stated_frames, kPlanCanvas,
                              kPlanCanvas, plan_mask_window_()));
  }
}

Job
FaceStitchStage::finish_(RuntimeContext& ctx)
{
  face::Plan pl;
  bool have = false;
  std::string why = "no transform arrived";
  if (auto t = co_await ctx.read(2)) {
    if (const auto* fd = dynamic_cast<const FlexDataPayload*>(t.get())) {
      have = FaceTrackStage::plan_of(fd->data, &pl, &why);
    }
  }
  if (have && (pl.src_w != _w || pl.src_h != _h)) {
    have = false;
    why = fmt("it is for {}x{} frames, these are {}x{}", pl.src_w,
              pl.src_h, _w, _h)();
  }
  if (!have) {
    session()->warn(fmt("FaceStitchStage('{}'): {} -- the frames go out "
                        "as they came", this->id(), why));
  }
  // Masks given (iport3, segment's SAM 3 masks): read beside each crop.
  const bool masks_wired = have && ctx.num_iports() > 3 &&
                           ctx.iport_connected(3);
  const int B = have ? (int)pl.source.size() : 0;
  const int mw = masks_wired ? face::mask_smooth_window(B, _mask_smooth) : 0;
  const int half = mw / 2;
  if (have) {
    revise_scratch_(run_bytes(_w, _h, (std::int64_t)_frames.size(),
                              pl.canvas_w, pl.canvas_h,
                              masks_wired ? std::max(mw, 1) : 0));
  }
  const std::size_t cn = have ? (std::size_t)pl.canvas_w * pl.canvas_h : 0;
  // Prepared masks (0 / 1 a byte) by crop, kept while a window needs them.
  std::vector<std::vector<std::uint8_t>> masks((std::size_t)B);
  std::vector<std::vector<std::uint8_t>> pending((std::size_t)B);
  std::size_t own = 0, mread = 0, mbad = 0;
  bool mask_end = !masks_wired;
  // The crops, in order, composited into their frames in place.
  std::size_t k = 0, wrong = 0;
  const std::size_t plane = (std::size_t)_w * _h;
  std::vector<float> base, patch, mf, sm;
  auto read_mask = [&](const TensorBeatPayload* mb, int q) {
    mf.assign(cn, 0.0f);
    if (mb == nullptr || mb->shape.size() < 2 ||
        (mb->dtype != TensorBeat::DType::U8 &&
         mb->dtype != TensorBeat::DType::F32)) {
      ++mbad;
    } else {
      const std::size_t r = mb->shape.size();
      const int mh = (int)mb->shape[r - 2], mwid = (int)mb->shape[r - 1];
      const std::int64_t planes =
          r == 3 ? std::max<std::int64_t>(mb->shape[0], 1) : 1;
      std::int64_t sp = (std::int64_t)mh * mwid, sy = mwid, sx = 1;
      if (mb->strides.size() == r) {
        sy = mb->strides[r - 2];
        sx = mb->strides[r - 1];
        sp = r == 3 ? mb->strides[0] : sp;
      }
      const bool u8 = mb->dtype == TensorBeat::DType::U8;
      std::vector<float> src((std::size_t)mh * mwid, 0.0f);
      for (std::int64_t c = 0; c < planes; ++c) {  // the union
        for (int y = 0; y < mh; ++y) {
          for (int x = 0; x < mwid; ++x) {
            const std::int64_t o = c * sp + y * sy + x * sx;
            const float v = u8 ? mb->as_u8()[o] / 255.0f : mb->as_f32()[o];
            float& d = src[(std::size_t)y * mwid + x];
            d = std::max(d, v);
          }
        }
      }
      if (mh == pl.canvas_h && mwid == pl.canvas_w) {
        mf = std::move(src);
      } else {
        // F.interpolate bilinear, align_corners false.
        const float fy = (float)mh / pl.canvas_h;
        const float fx = (float)mwid / pl.canvas_w;
        for (int y = 0; y < pl.canvas_h; ++y) {
          const float sy0 = std::max(0.0f, (y + 0.5f) * fy - 0.5f);
          const int y0 = std::min((int)sy0, mh - 1);
          const int y1 = std::min(y0 + 1, mh - 1);
          const float ly = sy0 - y0;
          for (int x = 0; x < pl.canvas_w; ++x) {
            const float sx0 = std::max(0.0f, (x + 0.5f) * fx - 0.5f);
            const int x0 = std::min((int)sx0, mwid - 1);
            const int x1 = std::min(x0 + 1, mwid - 1);
            const float lx = sx0 - x0;
            auto at = [&](int yy, int xx) {
              return src[(std::size_t)yy * mwid + xx];
            };
            mf[(std::size_t)y * pl.canvas_w + x] =
                (1 - ly) * ((1 - lx) * at(y0, x0) + lx * at(y0, x1)) +
                ly * ((1 - lx) * at(y1, x0) + lx * at(y1, x1));
          }
        }
      }
    }
    own += face::prepare_mask(pl, q, mf.data()) ? 1 : 0;
    masks[(std::size_t)q].resize(cn);
    for (std::size_t i = 0; i < cn; ++i) {
      masks[(std::size_t)q][i] = mf[i] > 0.0f ? 1 : 0;
    }
  };
  // Composite crop j (its crop in pending[j]) with the masks around it.
  auto paste = [&](int j) {
    auto& crop = pending[(std::size_t)j];
    if (crop.empty()) {
      return;
    }
    const int i = pl.source[(std::size_t)j];
    auto& fr = _frames[(std::size_t)i];
    base.resize(3 * plane);
    for (std::size_t q = 0; q < 3 * plane; ++q) {
      base[q] = fr[q] / 255.0f;
    }
    patch.resize(crop.size());
    for (std::size_t q = 0; q < crop.size(); ++q) {
      patch[q] = crop[q] / 255.0f;
    }
    const float* given = nullptr;
    if (masks_wired) {
      sm.assign(cn, 0.0f);
      const int lo = mw > 0 ? -half : 0, hi = mw > 0 ? half : 0;
      const float inv = mw > 0 ? 1.0f / (float)mw : 1.0f;
      int got = 0;
      for (int d = lo; d <= hi; ++d) {
        int q = std::clamp(j + d, 0, B - 1);
        // A mask that never came (the stream ended short): the nearest
        // one that did.
        while (q > 0 && masks[(std::size_t)q].empty()) { --q; }
        const auto& m = masks[(std::size_t)q];
        if (m.empty()) {
          continue;
        }
        ++got;
        for (std::size_t p = 0; p < cn; ++p) {
          sm[p] += (float)m[p] * inv;
        }
      }
      given = got > 0 ? sm.data() : nullptr;  // none came: the region
    }
    face::composite(pl, j, _p, patch.data(), base.data(), given);
    for (std::size_t q = 0; q < 3 * plane; ++q) {
      fr[q] = (std::uint8_t)std::clamp(std::lround(base[q] * 255.0f), 0L,
                                       255L);
    }
    crop = {};
    // A mask no later crop's window reaches is given back.
    const int drop = j - half;
    if (drop >= 0 && drop < B) {
      masks[(std::size_t)drop] = {};
    }
  };
  int next = 0;  // the next crop to composite
  while (have) {
    auto r = co_await ctx.read(1);
    if (!r) {
      break;
    }
    if (k >= pl.source.size()) {
      ++k;
      continue;
    }
    int cw = 0, ch = 0;
    std::vector<std::uint8_t> crop;
    const auto* rb = dynamic_cast<const TensorBeatPayload*>(r.get());
    const bool good = pack_(rb, &cw, &ch, &crop) && cw == pl.canvas_w &&
                      ch == pl.canvas_h;
    if (!good) {
      ++wrong;
    }
    const int i = pl.source[k];
    if (good && i >= 0 && i < (int)_frames.size()) {
      pending[k] = std::move(crop);
    }
    if (!mask_end) {
      auto mbeat = co_await ctx.read(3);
      if (!mbeat) {
        mask_end = true;
      } else {
        ++mread;
        read_mask(dynamic_cast<const TensorBeatPayload*>(mbeat.get()),
                  (int)k);
      }
    }
    ++k;
    // Composite what the masks now cover: crop j needs masks to j + half.
    while (next < (int)k &&
           (mask_end || (int)k - 1 >= std::min(next + half, B - 1))) {
      paste(next++);
    }
  }
  while (have && next < B && next < (int)k) {
    paste(next++);
  }
  base = {};
  patch = {};
  mf = {};
  sm = {};
  masks = {};
  pending = {};
  if (masks_wired && (mread != std::min<std::size_t>(k, (std::size_t)B) ||
                      mbad > 0)) {
    session()->warn(fmt("FaceStitchStage('{}'): {} mask(s) for {} crop(s)"
                        "{} -- a crop with none takes its neighbour's or "
                        "the face rect", this->id(), mread, k,
                        mbad > 0 ? fmt(", {} not a mask", mbad)()
                                 : std::string()));
  }
  if (masks_wired) {
    session()->info(fmt("FaceStitchStage('{}'): pasted through the masks "
                        "given -- {} of {} the model's, the rest the face "
                        "rect; averaged over {} frame(s)", this->id(), own,
                        mread, std::max(mw, 1)));
  }
  if (have && (k != pl.source.size() || wrong > 0)) {
    session()->warn(fmt("FaceStitchStage('{}'): {} refined crop(s) for {} "
                        "kept frame(s){}", this->id(), k,
                        pl.source.size(),
                        wrong > 0 ? fmt(", {} not {}x{} -- left out",
                                        wrong, pl.canvas_w, pl.canvas_h)()
                                  : std::string()));
  }
  if (have) {
    session()->log_normal(fmt(
        "FaceStitchStage('{}'): {} of {} frame(s) composited", this->id(),
        std::min(k, pl.source.size()) - std::min(wrong, k),
        _frames.size()));
  }
  for (std::size_t i = 0; i < _frames.size(); ++i) {
    if (ctx.stop_requested()) {
      co_return;
    }
    auto out = std::make_unique<TensorBeatPayload>();
    out->dtype = TensorBeat::DType::U8;
    out->shape = {3, _h, _w};
    out->resize_contiguous(_frames[i].size());
    std::memcpy(out->data.data(), _frames[i].data(), _frames[i].size());
    _frames[i] = {};  // given back as it goes out
    out->sideband = std::move(_sidebands[i]);
    co_await ctx.write(0, std::move(out));
  }
}

VPIPE_REGISTER_STAGE(FaceStitchStage)
VPIPE_REGISTER_SPEC(FaceStitchStage, kSpec)

}  // namespace vpipe
