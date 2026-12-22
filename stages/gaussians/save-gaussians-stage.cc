#include "stages/gaussians/save-gaussians-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/job.h"
#include "common/vpipe-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/runtime-context.h"
#include "stages/gaussians/gaussians-format.h"
#include "stages/mesh/save-mesh-stage.h"
#include "stages/model-memory.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>

namespace vpipe {

namespace {

const PortSpec kIports[] = {
  {.name = "gaussians",
   .doc  = "a cloud of 3-D Gaussians (vpipe.gaussians/1: a tensor list -- "
           "positions, scales, rotations, opacities, sh), as "
           "generate-gaussians emits",
   .type = &typeid(TensorListPayload), .tags = "gaussians",
   .clock_group = 0},
};

constexpr SpecExtra kFormats[] = {{spec_key::kChoices, "auto,ply,splat"}};
constexpr SpecExtra kFrames[] = {{spec_key::kChoices, "opencv,gltf"}};

constexpr ConfigKey kAttrs[] = {
  {.key = "path", .type = ConfigType::String, .required = true,
   .doc = "the file to write (.ply or .splat). With `numbered` it is a "
          "template: the beat's number goes before the extension",
   .is_path = true, .path_write = true},
  {.key = "format", .type = ConfigType::String, .required = false,
   .doc = "'ply' (the 3DGS PLY: SH of any degree, log scales, logit "
          "opacities), 'splat' (antimatter15's web viewer's 32 bytes a "
          "Gaussian, the DC colour only) or 'auto' (default: by the path's "
          "extension)",
   .def_str = "auto", .extra = kFormats},
  {.key = "frame", .type = ConfigType::String, .required = false,
   .doc = "the file's axes: 'opencv' (default; +Y down, +Z away from the "
          "viewer -- what 3DGS viewers and trainers take) or 'gltf' (+Y "
          "up, +Z toward the viewer, the record's own)",
   .def_str = "opencv", .extra = kFrames},
  {.key = "numbered", .type = ConfigType::Bool, .required = false,
   .doc = "ONE FILE PER CLOUD, numbered from 1 -- `x.ply` becomes "
          "`x-000001.ply`. Off (the default) writes every cloud to `path`, "
          "so the last one wins",
   .def_bool = false},
  {.key = "time", .type = ConfigType::Real, .required = false,
   .doc = "A MOVING CLOUD (4-D Gaussians, NoPo4D's) is written as it "
          "stands at this time, 0 .. 1 (each centre moved, each rotation "
          "turned, each opacity faded): neither file format holds the "
          "motion. Unset = 0, the first frame. A still cloud ignores it",
   .def_real = 0.0},
  {.key = "frames", .type = ConfigType::Int, .required = false,
   .doc = "a moving cloud written at this many evenly spaced times 0 .. 1 "
          "(1 .. 1000), one file each -- `x.ply` becomes `x-t000.ply`, "
          "`x-t001.ply`, ...; `time` is then unused. Unset = 1",
   .def_int = 1},
  {.key = "min_opacity", .type = ConfigType::Real, .required = false,
   .doc = "a moving cloud's Gaussians fainter than this at the time "
          "written are dropped (a renderer skips what is under one 8-bit "
          "level). 0 .. 1; unset = 0.004 (1 / 255)",
   .def_real = 0.004},
};

const StageSpec kSpec = {
  .type_name = "save-gaussians",
  .doc = "Sink: writes clouds of 3-D Gaussians (vpipe.gaussians/1) as the "
         "3DGS PLY or a .splat file. The end of a generate-gaussians "
         "graph.",
  .display_name = "Save Gaussians",
  .category = StageCategory::Visual,
  .iports = kIports,
  .oports = {},
  .attrs = kAttrs,
};

bool
ends_with_(const std::string& s, const char* e)
{
  const std::string x(e);
  if (s.size() < x.size()) { return false; }
  std::string t = s.substr(s.size() - x.size());
  std::transform(t.begin(), t.end(), t.begin(), ::tolower);
  return t == x;
}

}  // namespace

SaveGaussiansStage::SaveGaussiansStage(const SessionContextIntf* s,
                                       std::string id,
                                       std::vector<InEdge> iports,
                                       FlexData config)
  : TypedStage<SaveGaussiansStage>(s, std::move(id), std::move(iports),
                                   std::move(config))
{
  _path = attr_path("path", /*for_write=*/true);
  _format = attr_str("format");
  _numbered = attr_bool("numbered");
  _time = attr_real("time");
  _frames = (int)attr_int("frames");
  _min_opacity = attr_real("min_opacity");
  const std::string fr = attr_str("frame");
  if (!(_time >= 0.0 && _time <= 1.0) || _frames < 1 || _frames > 1000 ||
      !(_min_opacity >= 0.0 && _min_opacity <= 1.0)) {
    fail_config(fmt("SaveGaussiansStage('{}'): time and min_opacity are "
                    "0 .. 1, frames 1 .. 1000", this->id()));
    return;
  }
  if (_path.empty()) {
    fail_config(fmt("SaveGaussiansStage('{}'): config.path is required",
                    this->id()));
    return;
  }
  if (_format.empty() || _format == "auto") {
    _format = ends_with_(_path, ".splat") ? "splat" : "ply";
  }
  if (_format != "ply" && _format != "splat") {
    fail_config(fmt("SaveGaussiansStage('{}'): format '{}' is not auto, "
                    "ply or splat", this->id(), _format));
  }
  if (fr != "opencv" && fr != "gltf") {
    fail_config(fmt("SaveGaussiansStage('{}'): frame '{}' is neither "
                    "opencv nor gltf", this->id(), fr));
  }
  _opencv = fr != "gltf";
}

const StageSpec&
SaveGaussiansStage::spec() const noexcept
{
  return kSpec;
}

std::string
SaveGaussiansStage::label_() const
{
  return "save-gaussians:" + id();
}

std::uint64_t
SaveGaussiansStage::write_bytes(std::int64_t n, int degree, bool ply,
                                bool temporal)
{
  const std::uint64_t K = (std::uint64_t)(degree + 1) * (degree + 1);
  const std::uint64_t f = 3 + 3 + 4 + 1 + K * 3;   // floats a Gaussian
  if (temporal) {
    // The moving cloud copied out (its motion and opacity SH beside) and
    // the bake's opacities a Gaussian, then a frame's baked still cloud
    // -- whose frame-converted copy and file are the still cloud's below.
    return (std::uint64_t)n * (f + 1 + 1 + 12 + K + 1) * 4 +
           write_bytes(n, degree, ply, false);
  }
  const std::uint64_t file =
      ply ? (std::uint64_t)n * (6 + 3 * K + 1 + 3 + 4) * 4 + 4096
          : (std::uint64_t)n * (32 + 4 + 4 + 4);     // records, keys,
                                                     // order, stable_sort's
                                                     // buffer
  // + the PLY's header text and its one row buffer.
  return (std::uint64_t)n * f * 4 * 2 + file + 65536;
}

std::vector<ResourceClaim>
SaveGaussiansStage::declare_resources() const
{
  return model_memory::scratch_claims(label_(), kPlanBytes, {});
}

StageMemory
SaveGaussiansStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _revised ? _scratch_stated : kPlanBytes;
  return m;
}

void
SaveGaussiansStage::reset_run_state()
{
  _scratch_stated = 0;
  _revised = false;
}

void
SaveGaussiansStage::revise_(std::uint64_t bytes)
{
  if (_revised && bytes == _scratch_stated) { return; }
  _revised = true;
  _scratch_stated = bytes;
  if (session() != nullptr && session()->services() != nullptr) {
    if (auto* mgr = session()->services()->generative_model_manager()) {
      mgr->revise_scratch(label_(), bytes);
    }
  }
  revise_memory(declare_memory());
}

Job
SaveGaussiansStage::process(RuntimeContext& ctx)
{
  auto in = co_await ctx.read(0);
  if (!in) {
    revise_(0);
    ctx.signal_done();
    co_return;
  }
  const auto* m = dynamic_cast<const TensorListPayload*>(in.get());
  std::string err;
  if (m == nullptr || !gaussians::validate(*m, &err)) {
    session()->warn(fmt("SaveGaussiansStage('{}'): not written: {}",
                        this->id(),
                        m == nullptr ? "not a tensor list" : err));
    co_return;
  }
  const bool ply = _format == "ply";
  bool moving = false;
  if (m->sideband.is_object()) {
    auto obj = m->sideband.as_object();
    auto it = obj.find(gaussians::kKeyTemporal);
    moving = it != obj.end() && (*it).second.as_bool(false);
  }
  revise_(write_bytes(gaussians::count(*m), gaussians::sh_degree(*m), ply,
                      moving));
  const std::string what = gaussians::describe(*m);
  gaussians::Cloud c;
  if (!gaussians::read_record(*m, &c, &err)) {
    session()->warn(fmt("SaveGaussiansStage('{}'): not written: {}",
                        this->id(), err));
    co_return;
  }
  in.reset();
  if (!ply && c.sh_degree > 0) {
    session()->info(fmt("SaveGaussiansStage('{}'): a .splat keeps the DC "
                        "colour only; SH degree {} is dropped", this->id(),
                        c.sh_degree));
  }
  const std::string base =
      _numbered ? SaveMeshStage::numbered_path(_path, _written + 1) : _path;
  const auto fr =
      _opencv ? gaussians::Frame::kOpenCv : gaussians::Frame::kGltf;
  const int nf = c.temporal() ? _frames : 1;
  for (int f = 0; f < nf; ++f) {
    std::string path = base;
    gaussians::Cloud baked;
    const gaussians::Cloud* out = &c;
    float t = (float)_time;
    if (c.temporal()) {
      if (nf > 1) {
        t = (float)f / (float)(nf - 1);
        path = frame_path(base, f);
      }
      gaussians::bake_at_time(c, t, (float)_min_opacity, &baked);
      out = &baked;
    }
    const bool ok = ply ? gaussians::write_ply(*out, path, fr, &err)
                        : gaussians::write_splat(*out, path, fr, &err);
    if (!ok) {
      session()->error(fmt("SaveGaussiansStage('{}'): {}", this->id(), err));
      co_return;
    }
    _last = path;
    session()->info(fmt("SaveGaussiansStage('{}'): wrote '{}' ({}): {}{}",
                        this->id(), path, ply ? "PLY" : "splat", what,
                        c.temporal()
                            ? fmt(", at time {:.3f}: {} kept", t,
                                  out->count())()
                            : std::string()));
  }
  ++_written;
}

std::string
SaveGaussiansStage::frame_path(const std::string& path, int frame)
{
  const std::size_t slash = path.find_last_of('/');
  std::size_t dot = path.find_last_of('.');
  if (dot == std::string::npos ||
      (slash != std::string::npos && dot < slash)) {
    dot = path.size();
  }
  char tag[16];
  std::snprintf(tag, sizeof(tag), "-t%03d", frame);
  return path.substr(0, dot) + tag + path.substr(dot);
}

VPIPE_REGISTER_STAGE(SaveGaussiansStage)
VPIPE_REGISTER_SPEC(SaveGaussiansStage, kSpec)

}  // namespace vpipe
