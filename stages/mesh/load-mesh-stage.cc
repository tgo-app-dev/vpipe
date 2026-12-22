#include "stages/mesh/load-mesh-stage.h"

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

#include <algorithm>
#include <memory>
#include <string>
#include <utility>

using namespace std;

namespace vpipe {

namespace {

const PortSpec kIports[] = {
  {.name = "trigger", .doc = "optional pacing beat; each one reads the "
                             "next file. Unwired, every file is read, "
                             "then the stage ends",
   .type = nullptr, .clock_group = 0},
};

const PortSpec kOports[] = {
  {.name = "mesh",
   .doc  = "one mesh (vpipe.mesh/1) per triangle primitive of the file, "
           "in the scene's frame (node transforms applied), its material's "
           "factors in the header and its textures as items",
   .type = &typeid(TensorListPayload), .tags = "mesh", .clock_group = 0},
};

constexpr ConfigKey kAttrs[] = {
  {.key = "path", .type = ConfigType::Any, .required = true,
   .doc = "a .glb or .gltf file, or an array of them, read in order",
   .is_path = true},
  {.key = "decode_textures", .type = ConfigType::Bool, .required = false,
   .doc = "decode embedded textures into planar U8 pictures. Off (the "
          "default) keeps each as its encoded bytes, so a load -> save "
          "round trip is lossless",
   .def_bool = false},
  {.key = "merge", .type = ConfigType::Bool, .required = false,
   .doc = "merge every triangle primitive of a file into ONE mesh. A mesh "
          "keeps one material, so a file whose primitives carry different "
          "materials is refused; off (the default) emits one mesh per "
          "primitive",
   .def_bool = false},
};

const StageSpec kSpec = {
  .type_name = "load-mesh",
  .doc       = "Source: reads glTF 2.0 files (.glb / .gltf) and emits each "
               "triangle primitive as a mesh (vpipe.mesh/1), node "
               "transforms applied. Textures stay encoded unless asked. "
               "The companion of save-mesh.",
  .display_name = "Load Mesh",
  .category  = StageCategory::Visual,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

LoadMeshStage::LoadMeshStage(const SessionContextIntf* session,
                             string                    id,
                             vector<InEdge>            iports,
                             FlexData                  config)
  : TypedStage<LoadMeshStage>(session, std::move(id), std::move(iports),
                              std::move(config))
{
  const FlexData p = attr("path");
  if (p.is_string()) {
    _paths.push_back(attr_path("path", /*for_write=*/false));
  } else if (p.is_array()) {
    for (std::size_t i = 0; i < p.as_array().size(); ++i) {
      _paths.emplace_back(p.as_array()[i].as_string());
    }
  }
  _decode = attr_bool("decode_textures");
  _merge  = attr_bool("merge");
  if (_paths.empty()) {
    fail_config(fmt("LoadMeshStage('{}'): config.path names no file",
                    this->id()));
  }
  allocate_oports(1);
}

const StageSpec&
LoadMeshStage::spec() const noexcept
{
  return kSpec;
}

std::string
LoadMeshStage::label_() const
{
  return "load-mesh:" + id();
}

std::uint64_t
LoadMeshStage::read_bytes() const
{
  mesh::GltfReadOptions opt;
  opt.decode_textures = _decode;
  opt.merge = _merge;
  std::uint64_t most = 0;
  for (const auto& p : _paths) {
    most = std::max<std::uint64_t>(most, mesh::gltf_read_bytes(p, opt));
  }
  return most;
}

std::vector<ResourceClaim>
LoadMeshStage::declare_resources() const
{
  // The files are named: the read is booked from their JSON at the
  // launch (the file, its arrays, the beats; textures as asked).
  return model_memory::scratch_claims(label_(), read_bytes(), {});
}

StageMemory
LoadMeshStage::declare_memory() const
{
  StageMemory m;
  m.scratch = _revised ? _scratch_stated : read_bytes();
  return m;
}

void
LoadMeshStage::reset_run_state()
{
  _scratch_stated = 0;
  _revised = false;
}

void
LoadMeshStage::revise_(std::uint64_t bytes)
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
LoadMeshStage::process(RuntimeContext& ctx)
{
  // WIRED, not merely declared: see load-image-stage.cc.
  const bool has_trigger = ctx.num_iports() >= 1 && ctx.iport_connected(0);
  if (has_trigger) {
    auto t = co_await ctx.read(0);
    if (!t) {
      revise_(0);
      ctx.signal_done();
      co_return;
    }
  }
  if (_next >= _paths.size()) {
    revise_(0);
    ctx.signal_done();
    co_return;
  }
  const string path = _paths[_next++];

  mesh::GltfReadOptions opt;
  opt.decode_textures = _decode;
  opt.merge = _merge;
  vector<unique_ptr<TensorListPayload>> meshes;
  vector<string> warnings;
  string err;
  const bool ok = mesh::read_gltf_file(path, opt, &meshes, &warnings, &err);
  for (const auto& w : warnings) {
    session()->warn(fmt("LoadMeshStage('{}'): '{}': {}", this->id(), path,
                        w));
  }
  if (!ok) {
    revise_(0);
    session()->error(fmt("LoadMeshStage('{}'): '{}': {}", this->id(), path,
                         err));
    ctx.signal_done();
    co_return;
  }
  for (auto& m : meshes) {
    session()->info(fmt("LoadMeshStage('{}'): '{}': {}", this->id(), path,
                        mesh::describe(*m)));
    co_await ctx.write(0, std::move(m));
  }
  if (_next >= _paths.size()) {
    // The beats are downstream's now; nothing of the read is held.
    revise_(0);
    ctx.signal_done();
  }
}

VPIPE_REGISTER_STAGE(LoadMeshStage)
VPIPE_REGISTER_SPEC(LoadMeshStage, kSpec)

}  // namespace vpipe
