#include "stages/mesh/save-mesh-stage.h"

#include "apple-silicon/tensor-beat.h"
#include "common/job.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "pipeline/runtime-context.h"
#include "stages/mesh/gltf-io.h"
#include "stages/mesh/mesh-format.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "stages/model-memory.h"

#include <cstdio>
#include <string>
#include <utility>

using namespace std;

namespace vpipe {

namespace {

const PortSpec kIports[] = {
  {.name = "mesh",
   .doc  = "a mesh (vpipe.mesh/1: a tensor list, positions F32 [V, 3] and "
           "indices U32 [F, 3], with optional normals, uv, colors and "
           "textures), as generate-mesh and load-mesh emit",
   .type = &typeid(TensorListPayload), .tags = "mesh", .clock_group = 0},
};

constexpr SpecExtra kTextureFormats[] = {
  {spec_key::kChoices, "png,jpeg"},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "path", .type = ConfigType::String, .required = true,
   .doc = "the .glb file to write. With `numbered` it is a template: the "
          "beat's number goes before the extension",
   .is_path = true, .path_write = true},
  {.key = "numbered", .type = ConfigType::Bool, .required = false,
   .doc = "ONE FILE PER MESH, numbered from 1 -- `x.glb` becomes "
          "`x-000001.glb`. Off (the default) writes every mesh to `path`, "
          "so the last one wins",
   .def_bool = false},
  {.key = "texture_format", .type = ConfigType::String, .required = false,
   .doc = "how a DECODED texture is stored in the file: png (lossless, "
          "the default) or jpeg (smaller; a texture with alpha stays png). "
          "A texture that arrives ENCODED (load-mesh's default) is written "
          "as it came either way",
   .def_str = "png", .extra = kTextureFormats},
  {.key = "jpeg_quality", .type = ConfigType::Real, .required = false,
   .doc = "JPEG quality, 0..1", .def_real = 0.9},
  {.key = "compute_normals", .type = ConfigType::Bool, .required = false,
   .doc = "write per-vertex normals from the faces when the mesh carries "
          "none; viewers flat-shade a mesh without them, which on a "
          "voxel-extracted mesh shows every facet",
   .def_bool = true},
};

const StageSpec kSpec = {
  .type_name = "save-mesh",
  .doc       = "Sink: writes meshes (vpipe.mesh/1) as GLB files -- glTF "
               "2.0 binary, textures embedded. The companion of load-mesh "
               "and the end of a generate-mesh graph.",
  .display_name = "Save Mesh",
  .category  = StageCategory::Visual,
  .iports    = kIports,
  .oports    = {},
  .attrs     = kAttrs,
};

}  // namespace

string
SaveMeshStage::numbered_path(const string& path, int n)
{
  const auto slash = path.find_last_of('/');
  const auto dot   = path.find_last_of('.');
  char suffix[16];
  std::snprintf(suffix, sizeof suffix, "-%06d", n);
  if (dot == string::npos || (slash != string::npos && dot < slash)) {
    return path + suffix;
  }
  return path.substr(0, dot) + suffix + path.substr(dot);
}

SaveMeshStage::SaveMeshStage(const SessionContextIntf* session,
                             string                    id,
                             vector<InEdge>            iports,
                             FlexData                  config)
  : TypedStage<SaveMeshStage>(session, std::move(id), std::move(iports),
                              std::move(config))
{
  _path            = attr_path("path", /*for_write=*/true);
  _numbered        = attr_bool("numbered");
  _texture_format  = attr_str("texture_format");
  _jpeg_quality    = attr_real("jpeg_quality");
  _compute_normals = attr_bool("compute_normals");
  if (_path.empty()) {
    fail_config(fmt("SaveMeshStage('{}'): config.path is required",
                    this->id()));
  }
  if (_texture_format == "jpg") { _texture_format = "jpeg"; }
  if (_texture_format != "png" && _texture_format != "jpeg") {
    fail_config(fmt("SaveMeshStage('{}'): texture_format '{}' is neither "
                    "png nor jpeg", this->id(), _texture_format));
  }
  if (_jpeg_quality < 0.0 || _jpeg_quality > 1.0) {
    fail_config(fmt("SaveMeshStage('{}'): jpeg_quality {} is outside 0..1",
                    this->id(), _jpeg_quality));
  }
}

const StageSpec&
SaveMeshStage::spec() const noexcept
{
  return kSpec;
}

std::string
SaveMeshStage::label_() const
{
  return "save-mesh:" + id();
}

std::vector<ResourceClaim>
SaveMeshStage::declare_resources() const
{
  // Writing streams the GLB: its binary chunk and the largest transient
  // (glb_write_bytes), beside the mesh itself. Booked at a typical mesh,
  // revised at each before it is written.
  return model_memory::scratch_claims(label_(), kPlanBytes, {});
}

StageMemory
SaveMeshStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _revised ? _scratch_stated : kPlanBytes;
  return m;
}

void
SaveMeshStage::reset_run_state()
{
  _scratch_stated = 0;
  _revised = false;
}

void
SaveMeshStage::revise_(std::uint64_t bytes)
{
  // Stated once at least: 0 before any revision means the launch's
  // booking, which a withdrawal (0) must still reach.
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
SaveMeshStage::process(RuntimeContext& ctx)
{
  auto in = co_await ctx.read(0);
  if (!in) {
    revise_(0);
    ctx.signal_done();
    co_return;
  }
  const auto* m = dynamic_cast<const TensorListPayload*>(in.get());
  if (m == nullptr) {
    session()->warn(fmt("SaveMeshStage('{}'): not a mesh (a tensor list); "
                        "dropped", this->id()));
    co_return;
  }

  mesh::GlbWriteOptions opt;
  opt.texture_format  = _texture_format;
  opt.jpeg_quality    = _jpeg_quality;
  opt.compute_normals = _compute_normals;
  string err;
  if (!mesh::validate(*m, &err)) {
    session()->warn(fmt("SaveMeshStage('{}'): not written: {}", this->id(),
                        err));
    co_return;
  }
  // The mesh (held until written) and the write's own working set.
  revise_(mesh::host_bytes(*m) + mesh::glb_write_bytes(*m, opt));
  const string what = mesh::describe(*m);
  const string path =
      _numbered ? numbered_path(_path, _written + 1) : _path;
  std::size_t written = 0;
  if (!mesh::write_glb_file(*m, opt, path, &written, &err)) {
    // A texture that does not encode, a file past 4 GiB, a path that
    // does not open: an error, raised after the beat is let go.
    in.reset();
    session()->error(fmt("SaveMeshStage('{}'): {}", this->id(), err));
    co_return;
  }
  in.reset();
  ++_written;
  _last = path;
  session()->info(fmt("SaveMeshStage('{}'): wrote '{}' ({} bytes): {}",
                      this->id(), path, written, what));
}

VPIPE_REGISTER_STAGE(SaveMeshStage)
VPIPE_REGISTER_SPEC(SaveMeshStage, kSpec)

}  // namespace vpipe
