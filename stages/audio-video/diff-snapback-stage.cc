#include "stages/audio-video/diff-snapback-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-keys.h"
#include "common/beat-payload-intf.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/stage-spec.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace std;

namespace vpipe {

namespace {

constexpr SpecExtra kSizeRuleChoices[] = {
  {spec_key::kChoices, "same_size,fit"},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "threshold", .type = ConfigType::Real, .required = false,
   .doc = "the blurred mean difference over channels, in 8-bit levels, "
          "from which a pixel counts as changed by the edit (the "
          "reference's CHANGE_THRESHOLD)",
   .def_real = 15.0},
  {.key = "blur", .type = ConfigType::Real, .required = false,
   .doc = "the Gaussian sigma the difference is blurred by before the "
          "threshold, in pixels; 0 = none (the reference's BLUR)",
   .def_real = 8.0},
  {.key = "feather", .type = ConfigType::Real, .required = false,
   .doc = "the width of the edge between the model's pixels and the "
          "restored ones, in pixels; 0 = a hard edge (the reference's "
          "FEATHER)",
   .def_real = 60.0},
  {.key = "shade_match", .type = ConfigType::Bool, .required = false,
   .doc = "shift the model's pixels in LAB by the reference's mean less "
          "theirs over a ring around the changed region, so the two meet "
          "without a step in tone",
   .def_bool = true},
  {.key = "size_rule", .type = ConfigType::String, .required = false,
   .doc = "same_size | fit. same_size (the reference pipeline's rule): "
          "only a picture the size of its reference is restored, any "
          "other goes out unchanged. fit: a reference of another size is "
          "resized to the picture first (Pillow's LANCZOS, as "
          "diff_snapback itself does)",
   .def_str = "same_size", .extra = kSizeRuleChoices},
};

const PortSpec kIports[] = {
  {.name = "image",
   .doc = "the edited picture: planar RGB [3,H,W] (an alpha channel is "
          "not read), U8 or F16 / F32 0..1. One picture out for each in",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
  {.name = "reference",
   .doc = "the picture the edit started from (the first reference), at "
          "any size and in the same formats. One beat serves every "
          "picture; several, one per generation",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 1},
  {.name = "mask",
   .doc = "OPTIONAL: pixels the edit was asked to change, kept from the "
          "model whatever the difference says -- create-mask's [1,H,W] / "
          "[H,W] (U8, or F32 coverage), or an RGB picture read as its "
          "luma; over 127 counts. Resized to the picture by NEAREST",
   .type = &typeid(TensorBeatPayload),
   .tags = "mask-frames", .clock_group = 2},
  {.name = "change_reference",
   .doc = "OPTIONAL: what the difference is measured against in place of "
          "`reference` (e.g. the reference through the codec); the "
          "restored pixels are still `reference`'s",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 3},
};

const PortSpec kOports[] = {
  {.name = "image",
   .doc = "the picture with its unchanged pixels restored: planar U8 "
          "[3,H,W], the input's sideband. A picture passed on unchanged "
          "(no reference, another size, a stopped or refused one) keeps "
          "its shape, a float one rounded to U8 RGB",
   .type = &typeid(TensorBeatPayload),
   .tags = "rgb-frames", .clock_group = 0},
};

const StageSpec kSpec = {
  .type_name = "diff-snapback",
  .doc       = "Restores the pixels an image edit did not change from the "
               "picture it edited, keeping the model's where it changed "
               "them: a blurred difference thresholded, feathered by "
               "distance, the model's pixels shade-matched in LAB around "
               "the change (Ideogram 4.6's diff_snapback, in its own "
               "OpenCV and numpy arithmetic).",
  .display_name = "Diff Snapback",
  .category  = StageCategory::Visual,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

// A sideband member, null when absent.
FlexData
side_(const TensorBeat& tb, string_view key)
{
  if (!tb.sideband.is_object()) { return FlexData(); }
  FlexData sb = tb.sideband;            // as_object() is a view: keep it
  const auto o = sb.as_object();
  return o.contains(key) ? o.at(key) : FlexData();
}

// A beat read_plane takes as a picture: [3 | 4, H, W], U8 / F16 / F32.
bool
picture_(const TensorBeat& tb)
{
  using DT = TensorBeat::DType;
  return tb.shape.size() == 3 && (tb.shape[0] == 3 || tb.shape[0] == 4) &&
         tb.shape[1] > 0 && tb.shape[2] > 0 &&
         (tb.dtype == DT::U8 || tb.dtype == DT::F16 || tb.dtype == DT::F32);
}

// 0..1 to a level, as a picture's float is rounded to 8 bits elsewhere.
inline uint8_t
level_(float v)
{
  if (!(v > 0.0f)) { return 0; }
  if (v >= 1.0f) { return 255; }
  return (uint8_t)lrintf(v * 255.0f);
}

}  // namespace

DiffSnapbackStage::DiffSnapbackStage(const SessionContextIntf* session,
                                     string                    id,
                                     vector<InEdge>            iports,
                                     FlexData                  config)
  : TypedStage<DiffSnapbackStage>(session, std::move(id),
                                  std::move(iports), std::move(config))
{
  _p.threshold = (float)attr_real("threshold");
  _p.blur = (float)attr_real("blur");
  _p.feather = (float)attr_real("feather");
  _p.shade_match = attr_bool("shade_match");
  if (!(std::isfinite(_p.threshold) && _p.threshold >= 0.0f)) {
    fail_config(fmt("DiffSnapbackStage('{}'): threshold must be 0 or "
                    "more (got {})", this->id(), _p.threshold));
  }
  if (!(std::isfinite(_p.blur) && _p.blur >= 0.0f && _p.blur <= 256.0f)) {
    fail_config(fmt("DiffSnapbackStage('{}'): blur must be in [0, 256] "
                    "(got {})", this->id(), _p.blur));
  }
  if (!(std::isfinite(_p.feather) && _p.feather >= 0.0f &&
        _p.feather <= 4096.0f)) {
    fail_config(fmt("DiffSnapbackStage('{}'): feather must be in [0, "
                    "4096] (got {})", this->id(), _p.feather));
  }
  const string rule = attr_str("size_rule");
  if (!rule.empty() && rule != "same_size" && rule != "fit") {
    fail_config(fmt("DiffSnapbackStage('{}'): size_rule must be "
                    "\"same_size\" or \"fit\" (got \"{}\")", this->id(),
                    rule));
  }
  _same_size = rule != "fit";
  allocate_oports(spec().oports.size());
}

const StageSpec&
DiffSnapbackStage::spec() const noexcept
{
  return kSpec;
}

void
DiffSnapbackStage::reset_run_state()
{
  for (int p = 0; p < 4; ++p) {
    _in[p].reset();
    _side[p] = Plane{};
    _ended[p] = false;
    _warned[p] = false;
  }
}

bool
DiffSnapbackStage::read_plane(unique_ptr<BeatPayloadIntf> beat, bool mask,
                              Plane* out)
{
  *out = Plane{};
  auto* tb = dynamic_cast<TensorBeatPayload*>(beat.get());
  if (tb == nullptr) { return false; }
  int c = 0, h = 0, w = 0;
  if (tb->shape.size() == 3) {
    c = (int)tb->shape[0];
    h = (int)tb->shape[1];
    w = (int)tb->shape[2];
  } else if (mask && tb->shape.size() == 2) {
    c = 1;
    h = (int)tb->shape[0];
    w = (int)tb->shape[1];
  }
  const bool cs = mask ? (c >= 1 && c <= 4) : (c == 3 || c == 4);
  if (!cs || h <= 0 || w <= 0) { return false; }
  // The channels read: a picture's first three; a mask's one, or for an
  // RGB / RGBA mask the three its luma is made of. A two-channel mask is
  // "LA", whose "L" is its first.
  const int keep = mask ? (c >= 3 ? 3 : 1) : 3;
  const size_t hw = (size_t)h * w;
  const size_t n = (size_t)keep * hw;
  using DT = TensorBeat::DType;
  if (tb->dtype == DT::U8 && tb->is_contiguous()) {
    out->px = tb->as_u8();
    out->beat = std::move(beat);
  } else if (tb->dtype == DT::U8 || tb->dtype == DT::F16 ||
             tb->dtype == DT::F32) {
    out->owned.resize(n);
    uint8_t* d = out->owned.data();
    if (tb->dtype == DT::U8) {
      const auto all = tb->materialize_contiguous();
      std::memcpy(d, all.data(), n);
    } else if (tb->dtype == DT::F32 && tb->is_contiguous()) {
      const float* s = tb->as_f32();
      for (size_t i = 0; i < n; ++i) { d[i] = level_(s[i]); }
    } else if (tb->dtype == DT::F16 && tb->is_contiguous()) {
      const uint16_t* s = tb->as_f16();
      for (size_t i = 0; i < n; ++i) {
        _Float16 v;
        std::memcpy(&v, &s[i], 2);
        d[i] = level_((float)v);
      }
    } else {
      const auto all = tb->materialize_contiguous();
      for (size_t i = 0; i < n; ++i) {
        float v;
        if (tb->dtype == DT::F32) {
          std::memcpy(&v, all.data() + i * 4, 4);
        } else {
          _Float16 hv;
          std::memcpy(&hv, all.data() + i * 2, 2);
          v = (float)hv;
        }
        d[i] = level_(v);
      }
    }
    out->px = d;
  } else {
    return false;
  }
  out->c = keep;
  out->h = h;
  out->w = w;
  return true;
}

snapback::Summary
DiffSnapbackStage::snap(const Plane& image, const Plane& ref,
                        const Plane* mask, const Plane* cref,
                        const snapback::Params& p, uint8_t* res)
{
  const int h = image.h, w = image.w;
  const size_t hw = (size_t)h * w;
  vector<uint8_t> rfit, mfit, cfit;
  const uint8_t* r = ref.px;
  if (ref.h != h || ref.w != w) {
    rfit.resize(3 * hw);
    snapback::fit_reference(ref.px, ref.h, ref.w, h, w, rfit.data());
    r = rfit.data();
  }
  const uint8_t* m = nullptr;
  if (mask != nullptr && mask->ok()) {
    m = mask->px;
    if (mask->c != 1 || mask->h != h || mask->w != w) {
      mfit.resize(hw);
      snapback::fit_mask(mask->px, mask->c, mask->h, mask->w, h, w,
                         mfit.data());
      m = mfit.data();
    }
  }
  const uint8_t* cr = nullptr;
  if (cref != nullptr && cref->ok()) {
    cr = cref->px;
    if (cref->h != h || cref->w != w) {
      cfit.resize(3 * hw);
      snapback::fit_reference(cref->px, cref->h, cref->w, h, w,
                              cfit.data());
      cr = cfit.data();
    }
  }
  return snapback::apply(image.px, r, m, w, h, p, res, nullptr, 0, cr);
}

size_t
DiffSnapbackStage::picture_bytes(int w, int h, bool image_owned,
                                 const Dims& ref, const Dims& mask,
                                 const Dims& cref,
                                 const snapback::Params& p)
{
  const size_t hw = (size_t)std::max(0, w) * std::max(0, h);
  auto plane = [](const Dims& d) {
    return (size_t)std::max(0, d.c) * std::max(0, d.h) * std::max(0, d.w);
  };
  // Held while the rule runs: the copies read_plane made, the planes
  // fitted to the picture, and the composite.
  size_t held = (image_owned ? 3 * hw : 0) + 3 * hw;
  size_t transient = 0;
  for (const Dims* d : {&ref, &mask, &cref}) {
    if (d->c <= 0) { continue; }
    if (d->owned) { held += plane(*d); }
    const bool is_mask = d == &mask;
    const bool sized = d->h == h && d->w == w;
    if (is_mask) {
      if (d->c != 1 || !sized) { held += hw; }
      // fit_mask's luma, then (sized) its copy or (not) the resize.
      if (d->c >= 3) {
        transient = std::max(transient, (size_t)d->h * d->w);
      }
    } else if (!sized) {
      held += 3 * hw;
      // Pillow's horizontal pass into an intermediate of the picture's
      // width, the source's height (none at the same width).
      if (d->w != w) {
        transient = std::max(transient, (size_t)3 * d->h * w);
      }
    }
  }
  return held + std::max(transient, snapback::work_bytes(w, h, p));
}

string
DiffSnapbackStage::scratch_label_() const
{
  return fmt("diff-snapback:{}", this->id())();
}

vector<ResourceClaim>
DiffSnapbackStage::declare_resources() const
{
  // At launch the pictures are unknown: a 1024^2 picture and reference
  // in F16 (the larger of a decoder's two outputs). Revised per picture.
  const Dims ref{3, 1024, 1024, true};
  return model_memory::scratch_claims(
      scratch_label_(),
      picture_bytes(1024, 1024, true, ref, Dims{}, Dims{}, _p),
      string_view());
}

StageMemory
DiffSnapbackStage::declare_memory() const
{
  StageMemory m;
  const Dims ref{3, 1024, 1024, true};
  m.scratch = _scratch_stated > 0
                  ? _scratch_stated
                  : picture_bytes(1024, 1024, true, ref, Dims{}, Dims{}, _p);
  return m;
}

void
DiffSnapbackStage::revise_scratch_(size_t bytes)
{
  if (bytes == 0 || bytes == _scratch_stated || session() == nullptr ||
      session()->services() == nullptr) {
    return;
  }
  _scratch_stated = bytes;
  if (auto* mgr = session()->services()->generative_model_manager()) {
    mgr->revise_scratch(scratch_label_(), bytes);
  }
  StageMemory m = declare_memory();
  m.scratch = bytes;
  revise_memory(m);
}

Job
DiffSnapbackStage::process(RuntimeContext& ctx)
{
  auto ib = co_await ctx.read(0);
  if (!ib) { ctx.signal_done(); co_return; }
  const auto* itb = dynamic_cast<const TensorBeatPayload*>(ib.get());
  if (itb == nullptr) {
    session()->warn(fmt("DiffSnapbackStage('{}'): expected a picture "
                        "(TensorBeat), got {}; passed on unchanged",
                        this->id(), ib->describe()));
    co_await ctx.write(0, std::move(ib));
    co_return;
  }
  const TensorBeat& tb = *itb;

  // A batch's later pictures belong to the generation of its first: the
  // side inputs are read once a generation.
  const bool later = side_(tb, sideband::kBatchIndex).as_int(0) > 0;
  if (!later) {
    for (unsigned p = 1; p < 4; ++p) {
      if (p >= ctx.num_iports() || !ctx.iport_connected(p) ||
          !_in[p].wants()) {
        continue;
      }
      auto b = co_await ctx.read(p);
      const auto took = _in[p].took(b != nullptr);
      using T = GenerationInput::Took;
      if (took == T::kFresh) {
        Plane pl;
        if (!read_plane(std::move(b), p == 2, &pl)) {
          session()->warn(fmt(
              "DiffSnapbackStage('{}'): the {} port's beat is not a "
              "picture this stage reads ({}); this generation goes "
              "without it", this->id(), kIports[p].name,
              p == 2 ? "[H,W] or [1..4,H,W]" : "[3|4,H,W]"));
        }
        _side[p] = std::move(pl);
      } else if (took == T::kEnded || took == T::kNone) {
        _side[p] = Plane{};
        _ended[p] = true;
      }
    }
  }

  // Passed on as it came, converted to the 8 bits the output carries.
  auto pass = [&](const char* why) -> unique_ptr<BeatPayloadIntf> {
    if (why != nullptr) {
      session()->log_debug(fmt("DiffSnapbackStage('{}'): {}: passed on "
                               "unchanged", this->id(), why));
    }
    // U8 as it is; a beat that is no picture has nothing to convert to.
    if (tb.dtype == TensorBeat::DType::U8 || !picture_(tb)) {
      return std::move(ib);
    }
    TensorBeat out;
    out.dtype = TensorBeat::DType::U8;
    out.sideband = tb.sideband;
    Plane im;
    read_plane(std::move(ib), false, &im);   // picture_: it reads
    out.shape = {3, im.h, im.w};
    out.resize_contiguous((size_t)3 * im.h * im.w);
    std::memcpy(out.as_u8(), im.px, (size_t)3 * im.h * im.w);
    return make_payload<TensorBeatPayload>(std::move(out));
  };

  if (side_(tb, sideband::kBatchStopped).as_bool(false) ||
      side_(tb, sideband::kContentBlocked).as_bool(false)) {
    co_await ctx.write(0, pass("a stopped or refused picture"));
    co_return;
  }
  if (!_side[1].ok()) {
    if (!_warned[1]) {
      _warned[1] = true;
      session()->warn(fmt(
          "DiffSnapbackStage('{}'): {}; pictures go out unchanged",
          this->id(),
          !ctx.iport_connected(1) ? "no reference is wired"
          : _ended[1]             ? "the reference stream has ended"
                                  : "the reference is not a picture"));
    }
    co_await ctx.write(0, pass(nullptr));
    co_return;
  }
  if (!picture_(tb)) {
    co_await ctx.write(0, pass("not a planar RGB picture"));
    co_return;
  }
  const int h = (int)tb.shape[1], w = (int)tb.shape[2];
  const Plane& ref = _side[1];
  if (_same_size && (ref.h != h || ref.w != w)) {
    session()->info(fmt(
        "DiffSnapbackStage('{}'): the picture is {}x{} and its reference "
        "{}x{}: not restored (size_rule same_size)", this->id(), w, h,
        ref.w, ref.h));
    co_await ctx.write(0, pass(nullptr));
    co_return;
  }

  const bool image_owned = !(tb.dtype == TensorBeat::DType::U8 &&
                             tb.is_contiguous());
  auto dims = [](const Plane& p) {
    return p.ok() ? Dims{p.c, p.h, p.w, !p.owned.empty()} : Dims{};
  };
  revise_scratch_(picture_bytes(w, h, image_owned, dims(ref),
                                dims(_side[2]), dims(_side[3]), _p));

  TensorBeat out;
  out.dtype = TensorBeat::DType::U8;
  out.shape = {3, h, w};
  out.sideband = tb.sideband;
  Plane im;
  read_plane(std::move(ib), false, &im);   // picture_: it reads
  out.resize_contiguous((size_t)3 * h * w);
  const snapback::Summary s =
      snap(im, ref, _side[2].ok() ? &_side[2] : nullptr,
           _side[3].ok() ? &_side[3] : nullptr, _p, out.as_u8());
  im = Plane{};
  const double hw = (double)h * w;
  session()->info(fmt(
      "DiffSnapbackStage('{}'): {}x{}: {:.1f}% changed, the rest restored "
      "from the reference; {}", this->id(), w, h,
      100.0 * (double)s.core_pixels / hw,
      s.shaded ? fmt("shade matched over {} ring pixels (L {:+.2f} a "
                     "{:+.2f} b {:+.2f})", s.ring_pixels, s.shift[0],
                     s.shift[1], s.shift[2])()
               : string("no shade match")));
  co_await ctx.write(0, make_payload<TensorBeatPayload>(std::move(out)));
}

VPIPE_REGISTER_STAGE(DiffSnapbackStage)
VPIPE_REGISTER_SPEC(DiffSnapbackStage, kSpec)

}  // namespace vpipe
