// vpipe.mesh/1 and its glTF I/O: the format's checks, a GLB round trip
// value for value (arrays, a decoded and an encoded texture, a custom
// attribute), a hand-written .gltf with node transforms, and the two
// stages through a pipeline.
//
// VPIPE_MESH_GLB_DIR (optional): a directory of .glb files written by
// other tools (trimesh, Blender, ...); each must load and survive a
// save -> load round trip with the same arrays. With VPIPE_MESH_DUMP_DIR
// too, each is written there again (textures decoded, so this writer
// encodes them) for an outside reader to check (tools/check_mesh_glbs.py).

#include "minitest.h"

#include "apple-silicon/tensor-beat.h"
#include "common/flex-data.h"
#include "common/job.h"
#include "common/session.h"
#include "generative-models/generative-model-manager.h"
#include "interfaces/session-services-intf.h"
#include "common/vpipe-format.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"
#include "stages/mesh/gltf-io.h"
#include "stages/mesh/load-mesh-stage.h"
#include "stages/mesh/mesh-format.h"
#include "stages/mesh/save-mesh-stage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <thread>
#include <chrono>

using namespace vpipe;

namespace {

std::string
tmp_(const std::string& name)
{
  return (std::filesystem::temp_directory_path() / name).string();
}

// A unit cube, 24 vertices (a face's own corners, as a textured cube
// needs), uv, colors, normals, a per-vertex "metallic" attribute and a
// 4x3 RGBA base colour texture.
std::unique_ptr<TensorListPayload>
cube_(bool texture = true)
{
  auto m = std::make_unique<TensorListPayload>();
  FlexData extra = FlexData::make_object();
  extra.as_object().insert_or_assign("name", FlexData::make_string("cube"));
  m->sideband = mesh::make_header("test", extra);
  const float n[6][3] = {{1, 0, 0}, {-1, 0, 0}, {0, 1, 0},
                         {0, -1, 0}, {0, 0, 1}, {0, 0, -1}};
  std::vector<float> pos, nrm, uv;
  std::vector<std::uint32_t> idx;
  for (int f = 0; f < 6; ++f) {
    // Two tangent axes of the face.
    int a = 0, b = 1, c = 2;
    for (int k = 0; k < 3; ++k) { if (n[f][k] != 0) { c = k; } }
    a = (c + 1) % 3;
    b = (c + 2) % 3;
    const auto base = (std::uint32_t)(pos.size() / 3);
    const float corner[4][2] = {{-1, -1}, {1, -1}, {1, 1}, {-1, 1}};
    for (const auto& q : corner) {
      float p[3];
      p[c] = 0.5f * n[f][c];
      p[a] = 0.5f * q[0];
      p[b] = 0.5f * q[1];
      pos.insert(pos.end(), p, p + 3);
      nrm.insert(nrm.end(), n[f], n[f] + 3);
      uv.push_back((q[0] + 1) / 2);
      uv.push_back((q[1] + 1) / 2);
    }
    const bool flip = n[f][c] < 0;
    if (!flip) {
      idx.insert(idx.end(), {base, base + 1, base + 2, base, base + 2,
                             base + 3});
    } else {
      idx.insert(idx.end(), {base, base + 2, base + 1, base, base + 3,
                             base + 2});
    }
  }
  const std::int64_t V = (std::int64_t)pos.size() / 3;
  const std::int64_t F = (std::int64_t)idx.size() / 3;
  auto put = [&](const char* name, const std::vector<float>& v,
                 std::int64_t k) {
    TensorBeat t = mesh::make_item(name, TensorBeat::DType::F32, {V, k});
    std::memcpy(t.bytes_(), v.data(), v.size() * 4);
    m->items.push_back(std::move(t));
  };
  put(mesh::kPositions, pos, 3);
  {
    TensorBeat t = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                   {F, 3});
    std::memcpy(t.bytes_(), idx.data(), idx.size() * 4);
    m->items.push_back(std::move(t));
  }
  put(mesh::kNormals, nrm, 3);
  put(mesh::kUv, uv, 2);
  {
    TensorBeat t = mesh::make_item(mesh::kColors, TensorBeat::DType::U8,
                                   {V, 4});
    for (std::int64_t i = 0; i < V * 4; ++i) {
      t.bytes_()[i] = (std::uint8_t)(i * 7);
    }
    m->items.push_back(std::move(t));
  }
  {
    TensorBeat t = mesh::make_item("metallic", TensorBeat::DType::F32, {V});
    for (std::int64_t i = 0; i < V; ++i) {
      reinterpret_cast<float*>(t.bytes_())[i] = (float)i / (float)V;
    }
    t.sideband.as_object().insert_or_assign(mesh::kItemAttribute,
                                            FlexData::make_bool(true));
    m->items.push_back(std::move(t));
  }
  if (texture) {
    TensorBeat t = mesh::make_item(mesh::kBaseColorTexture,
                                   TensorBeat::DType::U8, {4, 3, 4});
    for (int i = 0; i < 4 * 3 * 4; ++i) {
      t.bytes_()[i] = (std::uint8_t)(i * 5 + 3);
    }
    m->items.push_back(std::move(t));
    FlexData mat = FlexData::make_object();
    mat.as_object().insert_or_assign(mesh::kMatRoughness,
                                     FlexData::make_real(0.25));
    mat.as_object().insert_or_assign(mesh::kMatDoubleSided,
                                     FlexData::make_bool(true));
    m->sideband.as_object().insert_or_assign(mesh::kKeyMaterial, mat);
  }
  return m;
}

// Every byte of item `name` in a and b.
bool
same_item_(const TensorListPayload& a, const TensorListPayload& b,
           const char* name)
{
  const TensorBeat* x = mesh::find_item(a, name);
  const TensorBeat* y = mesh::find_item(b, name);
  if (x == nullptr || y == nullptr) { return false; }
  if (x->dtype != y->dtype || x->shape != y->shape) { return false; }
  const auto bx = x->materialize_contiguous();
  const auto by = y->materialize_contiguous();
  return bx.size() == by.size()
      && std::memcmp(bx.data(), by.data(), bx.size()) == 0;
}

}  // namespace

TEST(mesh_format, a_mesh_validates_and_a_broken_one_says_why)
{
  auto m = cube_();
  std::string err;
  EXPECT_TRUE(mesh::validate(*m, &err));
  EXPECT_TRUE(mesh::vertex_count(*m) == 24 && mesh::face_count(*m) == 12);

  // An index past the vertices.
  {
    auto b = cube_();
    auto* ix = mesh::find_item(*b, mesh::kIndices);
    reinterpret_cast<std::uint32_t*>(ix->bytes_())[5] = 24;
    EXPECT_FALSE(mesh::validate(*b, &err));
    EXPECT_TRUE(err.find("index") != std::string::npos);
  }
  // Positions of the wrong type.
  {
    auto b = cube_();
    auto* p = mesh::find_item(*b, mesh::kPositions);
    p->dtype = TensorBeat::DType::F16;
    EXPECT_FALSE(mesh::validate(*b, &err));
  }
  // A uv with the wrong count.
  {
    auto b = cube_();
    auto* uv = mesh::find_item(*b, mesh::kUv);
    uv->shape[0] = 23;
    EXPECT_FALSE(mesh::validate(*b, &err));
    EXPECT_TRUE(err.find("uv") != std::string::npos);
  }
  // No header.
  {
    auto b = cube_();
    b->sideband = FlexData();
    EXPECT_FALSE(mesh::validate(*b, &err));
  }
  // Only positions + indices: a valid mesh (UVs, textures optional).
  {
    auto b = std::make_unique<TensorListPayload>();
    b->sideband = mesh::make_header("test");
    b->items.push_back(*mesh::find_item(*m, mesh::kPositions));
    b->items.push_back(*mesh::find_item(*m, mesh::kIndices));
    EXPECT_TRUE(mesh::validate(*b, &err));
  }
  // Bounds.
  const FlexData bb = mesh::compute_bounds(*m);
  EXPECT_TRUE(std::fabs(bb.as_array()[0].as_array()[0].as_real() + 0.5)
              < 1e-6);
  EXPECT_TRUE(std::fabs(bb.as_array()[1].as_array()[2].as_real() - 0.5)
              < 1e-6);
}

TEST(mesh_gltf, a_glb_round_trip_keeps_every_array)
{
  auto m = cube_();
  std::vector<std::uint8_t> glb;
  std::string err;
  mesh::GlbWriteOptions wo;
  EXPECT_TRUE(mesh::write_glb(*m, wo, &glb, &err));
  if (!err.empty()) { std::printf("[mesh] write: %s\n", err.c_str()); }
  EXPECT_TRUE(glb.size() > 100 && std::memcmp(glb.data(), "glTF", 4) == 0);
  std::printf("[mesh] cube GLB %zu bytes\n", glb.size());

  // Decoded: the texture comes back as the pixels (PNG is lossless).
  {
    mesh::GltfReadOptions ro;
    ro.decode_textures = true;
    std::vector<std::unique_ptr<TensorListPayload>> got;
    std::vector<std::string> warn;
    EXPECT_TRUE(mesh::read_gltf_bytes(glb.data(), glb.size(), "", ro, &got,
                                      &warn, &err));
    ASSERT_TRUE(got.size() == 1);
    if (got.size() != 1) { return; }
    const auto& g = *got[0];
    for (const char* n : {mesh::kPositions, mesh::kIndices, mesh::kNormals,
                          mesh::kUv, mesh::kColors,
                          mesh::kBaseColorTexture}) {
      EXPECT_TRUE(same_item_(*m, g, n));
      if (!same_item_(*m, g, n)) { std::printf("[mesh] differs: %s\n", n); }
    }
    // The custom attribute comes back as "_METALLIC", read as a float.
    EXPECT_TRUE(warn.empty());
    const FlexData mat = g.sideband.as_object().at(mesh::kKeyMaterial);
    EXPECT_TRUE(std::fabs(mat.as_object().at(mesh::kMatRoughness).as_real()
                          - 0.25) < 1e-9);
    EXPECT_TRUE(mat.as_object().at(mesh::kMatDoubleSided).as_bool());
    EXPECT_TRUE(g.sideband.as_object().at(mesh::kKeyName).as_string()
                == "cube");
  }

  // Encoded: the texture's bytes pass through a second write untouched.
  {
    std::vector<std::unique_ptr<TensorListPayload>> got;
    std::vector<std::string> warn;
    EXPECT_TRUE(mesh::read_gltf_bytes(glb.data(), glb.size(), "", {}, &got,
                                      &warn, &err));
    ASSERT_TRUE(got.size() == 1);
    if (got.size() != 1) { return; }
    std::string mime;
    const TensorBeat* t = mesh::find_item(*got[0], mesh::kBaseColorTexture);
    EXPECT_TRUE(t != nullptr && mesh::texture_is_encoded(*t, &mime));
    EXPECT_TRUE(mime == "image/png");
    std::vector<std::uint8_t> glb2;
    EXPECT_TRUE(mesh::write_glb(*got[0], wo, &glb2, &err));
    std::vector<std::unique_ptr<TensorListPayload>> got2;
    EXPECT_TRUE(mesh::read_gltf_bytes(glb2.data(), glb2.size(), "", {},
                                      &got2, &warn, &err));
    ASSERT_TRUE(got2.size() == 1);
    if (got2.size() == 1) {
      EXPECT_TRUE(same_item_(*got[0], *got2[0], mesh::kBaseColorTexture));
      EXPECT_TRUE(same_item_(*m, *got2[0], mesh::kPositions));
    }
  }

  // A mesh past 65535 vertices keeps 32-bit indices; under it, 16.
  {
    auto big = std::make_unique<TensorListPayload>();
    big->sideband = mesh::make_header("test");
    const std::int64_t V = 70000;
    TensorBeat p = mesh::make_item(mesh::kPositions, TensorBeat::DType::F32,
                                   {V, 3});
    for (std::int64_t i = 0; i < V * 3; ++i) {
      reinterpret_cast<float*>(p.bytes_())[i] = (float)(i % 1000) * 1e-3f;
    }
    TensorBeat ix = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                    {2, 3});
    const std::uint32_t v[6] = {0, 1, 69999, 69998, 2, 3};
    std::memcpy(ix.bytes_(), v, sizeof v);
    big->items.push_back(std::move(p));
    big->items.push_back(std::move(ix));
    std::vector<std::uint8_t> g;
    EXPECT_TRUE(mesh::write_glb(*big, wo, &g, &err));
    std::vector<std::unique_ptr<TensorListPayload>> got;
    std::vector<std::string> warn;
    EXPECT_TRUE(mesh::read_gltf_bytes(g.data(), g.size(), "", {}, &got,
                                      &warn, &err));
    ASSERT_TRUE(got.size() == 1);
    if (got.size() == 1) {
      EXPECT_TRUE(same_item_(*big, *got[0], mesh::kIndices));
      // Normals were computed (the mesh had none).
      EXPECT_TRUE(mesh::find_item(*got[0], mesh::kNormals) != nullptr);
    }
  }
}

TEST(mesh_gltf, a_gltf_file_reads_its_node_transforms)
{
  // One triangle, a data-URI buffer, under a node that mirrors x and
  // moves it +2 in y: positions moved, the winding flipped back, the
  // normal transformed by the inverse transpose.
  const float pos[9] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
  const float nrm[9] = {0, 0, 1, 0, 0, 1, 0, 0, 1};
  const std::uint16_t idx[3] = {0, 1, 2};
  std::vector<std::uint8_t> buf(36 + 36 + 6);
  std::memcpy(buf.data(), pos, 36);
  std::memcpy(buf.data() + 36, nrm, 36);
  std::memcpy(buf.data() + 72, idx, 6);
  const char* tab =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string b64;
  for (std::size_t i = 0; i < buf.size(); i += 3) {
    std::uint32_t v = buf[i] << 16;
    if (i + 1 < buf.size()) { v |= buf[i + 1] << 8; }
    if (i + 2 < buf.size()) { v |= buf[i + 2]; }
    b64 += tab[(v >> 18) & 63];
    b64 += tab[(v >> 12) & 63];
    b64 += i + 1 < buf.size() ? tab[(v >> 6) & 63] : '=';
    b64 += i + 2 < buf.size() ? tab[v & 63] : '=';
  }
  const std::string js = std::string(R"({
    "asset": {"version": "2.0"},
    "scene": 0, "scenes": [{"nodes": [0]}],
    "nodes": [{"children": [1], "translation": [0, 2, 0]},
              {"mesh": 0, "scale": [-1, 1, 1]}],
    "meshes": [{"name": "tri", "primitives": [{"attributes":
        {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
    "buffers": [{"byteLength": 78,
                 "uri": "data:application/octet-stream;base64,)") + b64
      + R"("}],
    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 36, "byteLength": 36},
                    {"buffer": 0, "byteOffset": 72, "byteLength": 6}],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"},
      {"bufferView": 2, "componentType": 5123, "count": 3,
       "type": "SCALAR"}]
  })";
  std::vector<std::unique_ptr<TensorListPayload>> got;
  std::vector<std::string> warn;
  std::string err;
  EXPECT_TRUE(mesh::read_gltf_bytes(
      reinterpret_cast<const std::uint8_t*>(js.data()), js.size(), "", {},
      &got, &warn, &err));
  if (!err.empty()) { std::printf("[mesh] %s\n", err.c_str()); }
  ASSERT_TRUE(got.size() == 1);
  if (got.size() != 1) { return; }
  const auto* p = reinterpret_cast<const float*>(
      mesh::find_item(*got[0], mesh::kPositions)->bytes_());
  EXPECT_TRUE(p[3] == -1.0f && p[4] == 2.0f && p[7] == 3.0f);
  const auto* ix = reinterpret_cast<const std::uint32_t*>(
      mesh::find_item(*got[0], mesh::kIndices)->bytes_());
  EXPECT_TRUE(ix[0] == 0 && ix[1] == 2 && ix[2] == 1);
  // The mirrored triangle's front still faces +z: a normal z of +1,
  // and the flipped winding's geometric normal agrees.
  const auto* n = reinterpret_cast<const float*>(
      mesh::find_item(*got[0], mesh::kNormals)->bytes_());
  EXPECT_TRUE(n[2] == 1.0f);
  const float e1x = p[ix[1] * 3] - p[ix[0] * 3];
  const float e1y = p[ix[1] * 3 + 1] - p[ix[0] * 3 + 1];
  const float e2x = p[ix[2] * 3] - p[ix[0] * 3];
  const float e2y = p[ix[2] * 3 + 1] - p[ix[0] * 3 + 1];
  EXPECT_TRUE(e1x * e2y - e1y * e2x > 0.0f);

  // A required extension the reader does not know: refused by name.
  std::string bad = js;
  bad.insert(1, R"("extensionsRequired": ["KHR_draco_mesh_compression"],)");
  got.clear();
  EXPECT_FALSE(mesh::read_gltf_bytes(
      reinterpret_cast<const std::uint8_t*>(bad.data()), bad.size(), "", {},
      &got, &warn, &err));
  EXPECT_TRUE(err.find("KHR_draco_mesh_compression") != std::string::npos);
}

namespace {

class MeshSource : public TypedStage<MeshSource> {
public:
  static constexpr const char* kTypeName = "ut-mesh-src";
  using TypedStage::TypedStage;
  int beats = 2, next = 0;
  void reset_run_state() override { next = 0; }
  Job
  process(RuntimeContext& ctx) override
  {
    if (next >= beats) { ctx.signal_done(); co_return; }
    ++next;
    co_await ctx.write(0, cube_());
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "mesh", .doc = "", .type = &typeid(TensorListPayload)}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .oports = op};
    return s;
  }
};

class MeshSink : public TypedStage<MeshSink> {
public:
  static constexpr const char* kTypeName = "ut-mesh-sink";
  using TypedStage::TypedStage;
  std::vector<std::unique_ptr<TensorListPayload>> got;
  Job
  process(RuntimeContext& ctx) override
  {
    auto in = co_await ctx.read(0);
    if (!in) { ctx.signal_done(); co_return; }
    if (auto* m = dynamic_cast<TensorListPayload*>(in.get())) {
      got.push_back(std::make_unique<TensorListPayload>(*m));
    }
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec ip[] = {{.name = "in", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = kTypeName, .doc = "",
                                .display_name = "", .iports = ip};
    return s;
  }
};

FlexData
obj_(std::initializer_list<std::pair<const char*, FlexData>> kv)
{
  FlexData c = FlexData::make_object();
  for (const auto& [k, v] : kv) { c.as_object().insert_or_assign(k, v); }
  return c;
}

}  // namespace

TEST(mesh_stages, save_mesh_then_load_mesh_carry_the_mesh)
{
  const std::string path = tmp_("vpipe-ut-mesh.glb");
  Session sess;
  int written = 0;
  std::string last;
  {
    auto pl = std::make_unique<Pipeline>("p", &sess);
    auto src_u = std::make_unique<MeshSource>(&sess, "src",
                                              std::vector<InEdge>{},
                                              FlexData::make_object());
    src_u->allocate_oports(1);
    auto* src = pl->insert_stage(std::move(src_u));
    auto* sv = static_cast<SaveMeshStage*>(pl->insert_stage(
        std::make_unique<SaveMeshStage>(
            &sess, "save", std::vector<InEdge>{{src, 0}},
            obj_({{"path", FlexData::make_string(path)},
                  {"numbered", FlexData::make_bool(true)}}))));
    EXPECT_TRUE(sv->config_error().empty());
    PipelineRuntime rt(pl.get(), &sess);
    EXPECT_TRUE(rt.launch());
    rt.wait_idle();
    // The booking given back at the end of the stream.
    EXPECT_TRUE(sv->declare_memory().scratch == 0);
    EXPECT_TRUE(sess.services()->generative_model_manager()
                    ->declared_scratch("save-mesh:save") == 0);
    rt.stop();
    written = sv->written();
    last = sv->last_path();
  }
  EXPECT_TRUE(written == 2);
  EXPECT_TRUE(last == SaveMeshStage::numbered_path(path, 2));

  auto pl = std::make_unique<Pipeline>("q", &sess);
  FlexData paths = FlexData::make_array();
  paths.as_array().push_back(SaveMeshStage::numbered_path(path, 1));
  paths.as_array().push_back(SaveMeshStage::numbered_path(path, 2));
  auto* ld = pl->insert_stage(std::make_unique<LoadMeshStage>(
      &sess, "load", std::vector<InEdge>{},
      obj_({{"path", paths},
            {"decode_textures", FlexData::make_bool(true)}})));
  auto* sink = static_cast<MeshSink*>(pl->insert_stage(
      std::make_unique<MeshSink>(&sess, "sink",
                                 std::vector<InEdge>{{ld, 0}},
                                 FlexData::make_object())));
  // Booked at the launch from the files' JSON: the larger read.
  {
    mesh::GltfReadOptions ro;
    ro.decode_textures = true;
    const std::uint64_t want = std::max(
        mesh::gltf_read_bytes(SaveMeshStage::numbered_path(path, 1), ro),
        mesh::gltf_read_bytes(SaveMeshStage::numbered_path(path, 2), ro));
    EXPECT_TRUE(static_cast<LoadMeshStage*>(ld)->read_bytes() == want);
    EXPECT_TRUE(want > 0);
  }
  {
    PipelineRuntime rt(pl.get(), &sess);
    EXPECT_TRUE(rt.launch());
    rt.wait_idle();
    EXPECT_TRUE(sess.services()->generative_model_manager()
                    ->declared_scratch("load-mesh:load") == 0);
    rt.stop();
  }
  ASSERT_TRUE(sink->got.size() == 2);
  auto ref = cube_();
  for (const auto& g : sink->got) {
    EXPECT_TRUE(same_item_(*ref, *g, mesh::kPositions));
    EXPECT_TRUE(same_item_(*ref, *g, mesh::kIndices));
    EXPECT_TRUE(same_item_(*ref, *g, mesh::kBaseColorTexture));
  }
  for (int i = 1; i <= 2; ++i) {
    std::filesystem::remove(SaveMeshStage::numbered_path(path, i));
  }
}

TEST(mesh_gltf, other_tools_glbs_round_trip)
{
  const char* dir = std::getenv("VPIPE_MESH_GLB_DIR");
  const char* dump = std::getenv("VPIPE_MESH_DUMP_DIR");
  if (dir == nullptr) {
    std::printf("[mesh] VPIPE_MESH_GLB_DIR unset\n");
    return;
  }
  int files = 0;
  for (const auto& e : std::filesystem::directory_iterator(dir)) {
    if (e.path().extension() != ".glb") { continue; }
    std::vector<std::unique_ptr<TensorListPayload>> got;
    std::vector<std::string> warn;
    std::string err;
    const bool ok = mesh::read_gltf_file(e.path().string(), {}, &got, &warn,
                                         &err);
    EXPECT_TRUE(ok);
    std::printf("[mesh] %s: %s, %zu mesh(es), %zu warning(s)\n",
                e.path().filename().c_str(), ok ? "read" : err.c_str(),
                got.size(), warn.size());
    for (const auto& g : got) {
      std::printf("[mesh]   %s\n", mesh::describe(*g).c_str());
      if (dump != nullptr) {
        mesh::GltfReadOptions ro;
        ro.decode_textures = true;
        std::vector<std::unique_ptr<TensorListPayload>> dec;
        std::vector<std::string> w2;
        EXPECT_TRUE(mesh::read_gltf_file(e.path().string(), ro, &dec, &w2,
                                         &err));
        const std::size_t k = (std::size_t)(&g - &got[0]);
        if (k < dec.size()) {
          std::vector<std::uint8_t> out;
          EXPECT_TRUE(mesh::write_glb(*dec[k], {}, &out, &err));
          const std::string op = (std::filesystem::path(dump)
              / (e.path().stem().string() + "-" + std::to_string(k)
                 + ".glb")).string();
          std::FILE* f = std::fopen(op.c_str(), "wb");
          if (f != nullptr) {
            std::fwrite(out.data(), 1, out.size(), f);
            std::fclose(f);
          }
        }
      }
      std::vector<std::uint8_t> glb;
      EXPECT_TRUE(mesh::write_glb(*g, {}, &glb, &err));
      std::vector<std::unique_ptr<TensorListPayload>> back;
      EXPECT_TRUE(mesh::read_gltf_bytes(glb.data(), glb.size(), "", {},
                                        &back, &warn, &err));
      ASSERT_TRUE(back.size() == 1);
      if (back.size() != 1) { continue; }
      for (const char* n : {mesh::kPositions, mesh::kIndices, mesh::kUv,
                            mesh::kBaseColorTexture}) {
        if (mesh::find_item(*g, n) != nullptr) {
          EXPECT_TRUE(same_item_(*g, *back[0], n));
        }
      }
    }
    ++files;
  }
  std::printf("[mesh] %d file(s)\n", files);
}

#include "heap-peak.h"

namespace {

// A grid of n x n vertices (normals, uv, U8 colours) with two decoded
// 2048^2 textures: big enough that the heap sampler's error is small
// against it.
std::unique_ptr<TensorListPayload>
big_mesh_(int n)
{
  auto m = std::make_unique<TensorListPayload>();
  m->sideband = mesh::make_header("test");
  const std::int64_t V = (std::int64_t)n * n;
  const std::int64_t F = 2LL * (n - 1) * (n - 1);
  TensorBeat pos = mesh::make_item(mesh::kPositions, TensorBeat::DType::F32,
                                   {V, 3});
  TensorBeat nrm = mesh::make_item(mesh::kNormals, TensorBeat::DType::F32,
                                   {V, 3});
  TensorBeat uv = mesh::make_item(mesh::kUv, TensorBeat::DType::F32, {V, 2});
  TensorBeat col = mesh::make_item(mesh::kColors, TensorBeat::DType::U8,
                                   {V, 4});
  auto* pp = (float*)pos.bytes_();
  auto* np = (float*)nrm.bytes_();
  auto* up = (float*)uv.bytes_();
  for (std::int64_t i = 0; i < V; ++i) {
    const float x = (float)(i % n) / n, y = (float)(i / n) / n;
    pp[i * 3] = x; pp[i * 3 + 1] = y; pp[i * 3 + 2] = 0.1f * x * y;
    np[i * 3] = 0; np[i * 3 + 1] = 0; np[i * 3 + 2] = 1;
    up[i * 2] = x; up[i * 2 + 1] = y;
    for (int c = 0; c < 4; ++c) {
      col.bytes_()[i * 4 + c] = (std::uint8_t)(i * (c + 3));
    }
  }
  TensorBeat idx = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                   {F, 3});
  auto* ip = (std::uint32_t*)idx.bytes_();
  std::int64_t k = 0;
  for (int y = 0; y + 1 < n; ++y) {
    for (int x = 0; x + 1 < n; ++x) {
      const std::uint32_t a = (std::uint32_t)(y * n + x);
      const std::uint32_t b = a + 1, c = a + (std::uint32_t)n, d = c + 1;
      ip[k++] = a; ip[k++] = b; ip[k++] = d;
      ip[k++] = a; ip[k++] = d; ip[k++] = c;
    }
  }
  mesh::put_item(*m, std::move(pos));
  mesh::put_item(*m, std::move(idx));
  mesh::put_item(*m, std::move(nrm));
  mesh::put_item(*m, std::move(uv));
  mesh::put_item(*m, std::move(col));
  for (const auto& [name, C] :
       {std::pair<const char*, int>{mesh::kBaseColorTexture, 3},
        std::pair<const char*, int>{mesh::kMetallicRoughnessTexture, 4}}) {
    TensorBeat t = mesh::make_item(name, TensorBeat::DType::U8,
                                   {C, 2048, 2048});
    for (std::size_t i = 0; i < t.data.size(); ++i) {
      t.data[i] = (std::uint8_t)((i * 2654435761u) >> 24);   // noisy
    }
    mesh::put_item(*m, std::move(t));
  }
  return m;
}

}  // namespace

// Writing streams the GLB (never assembled in memory) and reading reads
// the file's binary chunk where it lies: each held to what the stages
// book for it (glb_write_bytes, gltf_read_bytes), and the booking near
// what it allocates.
TEST(mesh_gltf, writing_and_reading_hold_what_they_book)
{
  auto m = big_mesh_(1200);
  const std::string path = tmp_("vpipe-ut-mesh-big.glb");
  std::string err;
  mesh::GlbWriteOptions wo;
  std::size_t wr = 0;
  const std::size_t bw = mesh::glb_write_bytes(*m, wo);
  std::size_t gwn = 0;
  {
    // The blocks the write asks for: the chunk, a texture's rows, zlib's
    // bound and the PNG.
    test::CachedBlockDrain d{mesh::glb_bytes_bound(*m, wo),
                             (std::size_t)2049 * 2048 * 4,
                             (std::size_t)2049 * 2048 * 3};
    gwn = test::heap_peak_growth([&] {
      EXPECT_TRUE(mesh::write_glb_file(*m, wo, path, &wr, &err));
    });
  }
  std::printf("[mesh] write: grew %.1f MB, booked %.1f MB, file %.1f MB\n",
              gwn / 1048576.0, bw / 1048576.0, wr / 1048576.0);
  EXPECT_TRUE(gwn <= bw);
  EXPECT_TRUE(bw <= gwn + gwn / 2 + (8u << 20));
  // The same bytes as the assembled GLB.
  std::vector<std::uint8_t> bytes;
  EXPECT_TRUE(mesh::write_glb(*m, wo, &bytes, &err));
  EXPECT_TRUE(bytes.size() == wr &&
              bytes.size() == std::filesystem::file_size(path));
  bytes = {};
  m.reset();

  const std::size_t V = 1200 * 1200, F = 2 * 1199 * 1199;
  const std::size_t fsz = std::filesystem::file_size(path);
  for (int arm = 0; arm < 3; ++arm) {
    mesh::GltfReadOptions ro;
    ro.decode_textures = arm >= 1;
    ro.merge = arm == 2;
    std::vector<std::unique_ptr<TensorListPayload>> got;
    std::vector<std::string> warn;
    std::size_t gn = 0;
    {
      // Every array the read makes: the file, the attribute vectors and
      // their beats, the decoded pictures.
      test::CachedBlockDrain d{fsz, V * 12, V * 12, V * 8, V * 16, V * 4,
                               F * 12, V * 12, V * 12, V * 8, F * 12,
                               (std::size_t)2048 * 2048 * 4,
                               (std::size_t)2048 * 2048 * 3};
      gn = test::heap_peak_growth([&] {
        EXPECT_TRUE(mesh::read_gltf_file(path, ro, &got, &warn, &err));
      });
    }
    const std::size_t b = mesh::gltf_read_bytes(path, ro);
    std::printf("[mesh] read (decode %d, merge %d): grew %.1f MB, booked "
                "%.1f MB\n", (int)ro.decode_textures, (int)ro.merge,
                gn / 1048576.0, b / 1048576.0);
    EXPECT_TRUE(got.size() == 1);
    EXPECT_TRUE(gn <= b);
    EXPECT_TRUE(b <= 2 * gn + (16u << 20));
  }
  std::filesystem::remove(path);
}
