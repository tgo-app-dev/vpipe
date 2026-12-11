#include "stages/vision/skeleton-to-video-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/beat-payload-intf.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "stages/vision/pose-record.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace vpipe {

namespace {

constexpr int kImagePort = 1;
constexpr int kMaxSide = 16384;

constexpr SpecExtra kStyles[] = {
  {spec_key::kChoices, "openpose,skeleton"},
};
constexpr ConfigKey kAttrs[] = {
  {.key = "style", .type = ConfigType::String, .required = false,
   .doc = "'openpose' (default): DWPose's drawing, ControlNet's pose "
          "conditioning -- the record converted by keypoint name to "
          "DWPose's 134-keypoint layout, the body's limbs as ellipses, "
          "hands, face. 'skeleton': the model's own skeleton in its own "
          "colours",
   .def_str = "openpose", .extra = kStyles},
  {.key = "width", .type = ConfigType::Int, .required = false,
   .doc = "the frames' width; 0 (default): the record's frame_width (or "
          "the wired picture's). The poses are scaled to it",
   .def_int = 0},
  {.key = "height", .type = ConfigType::Int, .required = false,
   .doc = "the frames' height; 0 (default): the record's frame_height",
   .def_int = 0},
  {.key = "background", .type = ConfigType::String, .required = false,
   .doc = "the background colour as #rrggbb, default black (#000000) -- "
          "unused where a picture is wired to iport1",
   .def_str = "#000000"},
  {.key = "min_keypoint_score", .type = ConfigType::Real, .required = false,
   .doc = "a keypoint is drawn at this score or more (DWPose's 0.3)",
   .def_real = 0.3},
  {.key = "body", .type = ConfigType::Bool, .required = false,
   .doc = "openpose: draw the body (18 keypoints, 17 limbs). Default true",
   .def_bool = true},
  {.key = "hands", .type = ConfigType::Bool, .required = false,
   .doc = "openpose: draw both hands (21 keypoints each). Default true",
   .def_bool = true},
  {.key = "face", .type = ConfigType::Bool, .required = false,
   .doc = "openpose: draw the face's 68 keypoints. Default true",
   .def_bool = true},
  {.key = "feet", .type = ConfigType::Bool, .required = false,
   .doc = "openpose: draw the feet (6 keypoints) too -- DWPose does not. "
          "Default false",
   .def_bool = false},
  {.key = "line_scale", .type = ConfigType::Real, .required = false,
   .doc = "openpose: every width and radius scaled by this (DWPose's 1, "
          "the default; a larger picture than the model's may want more)",
   .def_real = 1.0},
  {.key = "thickness", .type = ConfigType::Int, .required = false,
   .doc = "skeleton: the links' width in pixels; 0 (default): by the "
          "frame's size",
   .def_int = 0},
  {.key = "radius", .type = ConfigType::Int, .required = false,
   .doc = "skeleton: the keypoints' radius in pixels; 0 (default): by the "
          "frame's size",
   .def_int = 0},
  {.key = "draw_boxes", .type = ConfigType::Bool, .required = false,
   .doc = "skeleton: draw each person's box too. Default false",
   .def_bool = false},
};

const PortSpec kIports[] = {
  {.name = "poses",
   .doc = "a pose record a beat (pose-estimate's poses, format "
          "vpipe.pose/1)",
   .type = &typeid(FlexDataPayload), .tags = "poses", .clock_group = 0},
  {.name = "image",
   .doc = "OPTIONAL: a picture a beat to draw on (planar [3, H, W] or "
          "[4, H, W], u8, f16 or f32 in [0, 1]), paired with the records "
          "in order. Unwired: the background colour",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "frames",
   .doc = "u8 [3, H, W]: the skeletons drawn, the record's sideband (fps "
          "included) carried",
   .type = &typeid(TensorBeatPayload), .tags = "rgb-frames",
   .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "skeleton-to-video",
  .doc = "Draws pose records as pictures, one a record: OpenPose / DWPose "
         "skeletons for pose-conditioned generation, or the model's own "
         "skeleton, on a plain background or a picture.",
  .display_name = "Skeleton to Video",
  .category = StageCategory::Vision,
  .iports = kIports,
  .oports = kOports,
  .attrs = kAttrs,
};

bool
parse_colour_(const std::string& s, std::uint8_t out[3])
{
  if (s.size() != 7 || s[0] != '#') { return false; }
  for (int k = 0; k < 3; ++k) {
    int v = 0;
    for (int j = 0; j < 2; ++j) {
      const char c = s[(std::size_t)(1 + 2 * k + j)];
      int d;
      if (c >= '0' && c <= '9') {
        d = c - '0';
      } else if (c >= 'a' && c <= 'f') {
        d = c - 'a' + 10;
      } else if (c >= 'A' && c <= 'F') {
        d = c - 'A' + 10;
      } else {
        return false;
      }
      v = v * 16 + d;
    }
    out[k] = (std::uint8_t)v;
  }
  return true;
}

template <typename T>
void
to_u8_(const T* src, std::size_t n, std::uint8_t* dst)
{
  for (std::size_t i = 0; i < n; ++i) {
    const float v = (float)src[i] * 255.0f;
    dst[i] = (std::uint8_t)std::lrintf(std::min(std::max(v, 0.0f), 255.0f));
  }
}

}  // namespace

SkeletonToVideoStage::SkeletonToVideoStage(const SessionContextIntf* s,
                                           std::string id,
                                           std::vector<InEdge> ip,
                                           FlexData cfg)
  : TypedStage<SkeletonToVideoStage>(s, std::move(id), std::move(ip),
                                     std::move(cfg))
{
  allocate_oports(spec().oports.size());
  if (!pose::parse_style(attr_str("style"), &_opt.style)) {
    fail_config(fmt("SkeletonToVideoStage('{}'): style '{}' is neither "
                    "'openpose' nor 'skeleton'", this->id(),
                    attr_str("style")));
  }
  _width = (int)attr_int("width");
  _height = (int)attr_int("height");
  if (_width < 0 || _height < 0 || _width > kMaxSide ||
      _height > kMaxSide || ((_width == 0) != (_height == 0))) {
    fail_config(fmt("SkeletonToVideoStage('{}'): width and height are "
                    "both 0 (the record's size) or both in 1..{}",
                    this->id(), kMaxSide));
  }
  if (!parse_colour_(attr_str("background"), _bg)) {
    fail_config(fmt("SkeletonToVideoStage('{}'): background '{}' is not "
                    "#rrggbb", this->id(), attr_str("background")));
  }
  _opt.min_score = (float)attr_real("min_keypoint_score");
  _opt.body = attr_bool("body");
  _opt.hands = attr_bool("hands");
  _opt.face = attr_bool("face");
  _opt.feet = attr_bool("feet");
  _opt.line_scale = (float)attr_real("line_scale");
  _opt.thickness = (int)attr_int("thickness");
  _opt.radius = (int)attr_int("radius");
  _opt.boxes = attr_bool("draw_boxes");
  if (!(_opt.line_scale > 0.0f && _opt.line_scale <= 64.0f) ||
      _opt.thickness < 0 || _opt.thickness > 64 || _opt.radius < 0 ||
      _opt.radius > 64) {
    fail_config(fmt("SkeletonToVideoStage('{}'): line_scale is in (0, "
                    "64], thickness and radius in 0..64", this->id()));
  }
}

const StageSpec&
SkeletonToVideoStage::spec() const noexcept
{
  return kSpec;
}

Job
SkeletonToVideoStage::process(RuntimeContext& ctx)
{
  auto p = co_await ctx.read(0);
  if (!p) {
    ctx.signal_done();
    co_return;
  }
  decltype(p) picture;
  if (ctx.iport_connected(kImagePort)) {
    picture = co_await ctx.read(kImagePort);
    if (!picture) {
      ctx.signal_done();
      co_return;
    }
  }
  const auto* fd = dynamic_cast<const FlexDataPayload*>(p.get());
  pose::Record rec;
  std::string err;
  if (fd == nullptr || !pose::from_flex(fd->data, &rec, &err)) {
    if (!_warned_record) {
      _warned_record = true;
      session()->warn(fmt("SkeletonToVideoStage('{}'): {}; the beat is "
                          "skipped", this->id(),
                          fd == nullptr ? "not a pose record" : err));
    }
    co_return;
  }
  // The frame's size: the picture's, else asked, else the record's.
  const TensorBeatPayload* tb = nullptr;
  if (picture) {
    tb = dynamic_cast<const TensorBeatPayload*>(picture.get());
    if (tb == nullptr || tb->shape.size() != 3 ||
        (tb->shape[0] != 3 && tb->shape[0] != 4) || tb->shape[1] <= 0 ||
        tb->shape[2] <= 0 ||
        (tb->dtype != TensorBeat::DType::U8 &&
         tb->dtype != TensorBeat::DType::F32 &&
         tb->dtype != TensorBeat::DType::F16)) {
      if (!_warned_image) {
        _warned_image = true;
        session()->warn(fmt("SkeletonToVideoStage('{}'): iport1 expects a "
                            "planar RGB picture [3, H, W], u8, f16 or "
                            "f32; got {}; drawing on the background",
                            this->id(), picture->describe()));
      }
      tb = nullptr;
    }
  }
  int w = _width, h = _height;
  if (tb != nullptr) {
    h = (int)tb->shape[1];
    w = (int)tb->shape[2];
  } else if (w == 0) {
    w = rec.frame_width;
    h = rec.frame_height;
  }
  if (w <= 0 || h <= 0 || w > kMaxSide || h > kMaxSide) {
    if (!_warned_size) {
      _warned_size = true;
      session()->warn(fmt("SkeletonToVideoStage('{}'): a record of frame "
                          "size {}x{} and no width / height set; the beat "
                          "is skipped", this->id(), rec.frame_width,
                          rec.frame_height));
    }
    co_return;
  }
  const std::size_t hw = (std::size_t)w * (std::size_t)h;
  auto out = std::make_unique<TensorBeatPayload>();
  out->dtype = TensorBeat::DType::U8;
  out->shape = {3, h, w};
  out->resize_contiguous(3 * hw);
  out->sideband = rec.sideband;
  std::uint8_t* o = out->as_u8();
  if (tb != nullptr) {
    AlignedVector<std::uint8_t> packed;
    if (!tb->is_contiguous()) { packed = tb->materialize_contiguous(); }
    const void* raw = packed.empty() ? (const void*)tb->as_u8()
                                     : (const void*)packed.data();
    if (tb->dtype == TensorBeat::DType::U8) {
      std::memcpy(o, raw, 3 * hw);
    } else if (tb->dtype == TensorBeat::DType::F32) {
      to_u8_((const float*)raw, 3 * hw, o);
    } else {
      to_u8_((const _Float16*)raw, 3 * hw, o);
    }
  } else {
    for (int k = 0; k < 3; ++k) {
      std::memset(o + (std::size_t)k * hw, _bg[k], hw);
    }
  }
  pose::draw::Image img{o, w, h};
  pose::render(rec, _opt, img);
  co_await ctx.write(0, std::move(out));
}

VPIPE_REGISTER_STAGE(SkeletonToVideoStage)
VPIPE_REGISTER_SPEC(SkeletonToVideoStage, kSpec)

}  // namespace vpipe
