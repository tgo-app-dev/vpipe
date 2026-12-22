// Mesh tools (stages/mesh/mesh-tools.h): simplification, the UV unwrap and
// the texture bake, on a sphere -- and the trilinear voxel sampler the
// TRELLIS.2 bake reads, against its formula. No model needed.

#include "minitest.h"

#include "generative-models/trellis2/trellis2-voxels.h"
#include "stages/mesh/mesh-tools.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

using namespace vpipe;

namespace {

// An icosphere of radius 0.4, `levels` subdivisions.
mesh::Tris
sphere_(int levels)
{
  const float t = (1.0f + std::sqrt(5.0f)) / 2.0f;
  mesh::Tris m;
  m.positions = {-1, t, 0, 1, t, 0, -1, -t, 0, 1, -t, 0,
                 0, -1, t, 0, 1, t, 0, -1, -t, 0, 1, -t,
                 t, 0, -1, t, 0, 1, -t, 0, -1, -t, 0, 1};
  m.indices = {0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11,
               1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
               3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9,
               4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1};
  for (int l = 0; l < levels; ++l) {
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> mid;
    auto mid_ = [&](std::uint32_t a, std::uint32_t b) {
      const auto k = std::minmax(a, b);
      auto it = mid.find(k);
      if (it != mid.end()) { return it->second; }
      const std::uint32_t i = (std::uint32_t)(m.positions.size() / 3);
      for (int d = 0; d < 3; ++d) {
        m.positions.push_back(
            (m.positions[a * 3 + d] + m.positions[b * 3 + d]) / 2);
      }
      mid[k] = i;
      return i;
    };
    std::vector<std::uint32_t> ni;
    for (std::size_t f = 0; f < m.indices.size(); f += 3) {
      const std::uint32_t a = m.indices[f], b = m.indices[f + 1],
                          c = m.indices[f + 2];
      const std::uint32_t ab = mid_(a, b), bc = mid_(b, c), ca = mid_(c, a);
      ni.insert(ni.end(), {a, ab, ca, b, bc, ab, c, ca, bc, ab, bc, ca});
    }
    m.indices.swap(ni);
  }
  for (std::size_t i = 0; i < m.positions.size(); i += 3) {
    float* p = m.positions.data() + i;
    const float l = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
    for (int d = 0; d < 3; ++d) { p[d] *= 0.4f / l; }
  }
  return m;
}

// The colour field the bake samples: smooth, so a texel's value is close
// to the field at any point of its footprint.
void
field_(const float* p, float* o)
{
  o[0] = 0.5f + p[0];
  o[1] = 0.5f + p[1];
  o[2] = 0.5f + 0.5f * std::sin(6.0f * p[2]);
}

}  // namespace

TEST(mesh_tools, simplify_unwrap_and_bake_a_sphere)
{
  mesh::Tris m = sphere_(6);   // 81,920 faces
  ASSERT_TRUE(m.faces() == 81920);
  const std::size_t v0 = m.vertices();
  std::vector<std::uint32_t> kept;
  const float e = mesh::simplify(&m, 6000, &kept);
  std::printf("  simplified to %zu faces, %zu vertices (error %.2e)\n",
              m.faces(), m.vertices(), e);
  ASSERT_TRUE(m.faces() <= 6000 && m.faces() > 3000);
  ASSERT_TRUE(kept.size() == m.vertices());
  for (std::uint32_t k : kept) { ASSERT_TRUE(k < v0); }
  for (std::uint32_t i : m.indices) { ASSERT_TRUE(i < m.vertices()); }

  std::vector<float> nrm;
  mesh::vertex_normals(m, &nrm);
  float worst = 1.0f;   // a sphere's normal is its position, outward
  for (std::size_t i = 0; i < m.vertices(); ++i) {
    const float* p = m.positions.data() + i * 3;
    const float d = (p[0] * nrm[i * 3] + p[1] * nrm[i * 3 + 1] +
                     p[2] * nrm[i * 3 + 2]) / 0.4f;
    worst = std::min(worst, d);
  }
  std::printf("  normals: worst cos to the radius %.4f\n", worst);
  EXPECT_TRUE(worst > 0.98f);

  const int S = 512;
  mesh::Unwrapped u;
  std::string err;
  ASSERT_TRUE(mesh::unwrap(m, S, 4, &u, &err));
  std::printf("  unwrapped: %zu vertices, %zu charts, %.0f%% used\n",
              u.xref.size(), u.charts, 100.0f * u.utilization);
  // The density search packs its candidates on several threads; the
  // atlas is the same every time.
  {
    mesh::Unwrapped u2;
    ASSERT_TRUE(mesh::unwrap(m, S, 4, &u2, &err));
    EXPECT_TRUE(u2.uv == u.uv && u2.indices == u.indices &&
                u2.xref == u.xref);
  }
  ASSERT_TRUE(u.indices.size() == m.indices.size());
  ASSERT_TRUE(u.xref.size() >= m.vertices());
  for (std::size_t i = 0; i < u.xref.size(); ++i) {
    ASSERT_TRUE(u.xref[i] < m.vertices());
    ASSERT_TRUE(u.uv[i * 2] >= 0 && u.uv[i * 2] <= 1);
    ASSERT_TRUE(u.uv[i * 2 + 1] >= 0 && u.uv[i * 2 + 1] <= 1);
  }
  // The faces keep their corners: face f's output vertices come from the
  // input face f's.
  for (std::size_t k = 0; k < u.indices.size(); ++k) {
    ASSERT_TRUE(u.xref[u.indices[k]] == m.indices[k]);
  }

  std::vector<float> tex;
  std::vector<std::uint8_t> mask;
  mesh::bake(m.positions, u, S, 3,
             [](const float* p, float* o) {
               field_(p, o);
               return true;
             },
             &tex, &mask);
  std::size_t written = 0;
  for (std::uint8_t b : mask) { written += b; }
  const double cover = (double)written / (S * S);
  std::printf("  baked: %.1f%% of the texels\n", 100.0 * cover);
  EXPECT_TRUE(cover > 0.5 * u.utilization && cover < 1.0);

  // Each face's centroid, looked up through its UVs (bilinear, as a
  // viewer samples), reads the field at its 3-D centroid.
  mesh::dilate(&tex, mask, S, 3, 12);
  double sum = 0, mx = 0;
  for (std::size_t f = 0; f < u.indices.size() / 3; ++f) {
    float c3[3] = {0, 0, 0}, cu = 0, cv = 0;
    for (int k = 0; k < 3; ++k) {
      const std::uint32_t v = u.indices[f * 3 + k];
      for (int d = 0; d < 3; ++d) {
        c3[d] += m.positions[u.xref[v] * 3 + d] / 3;
      }
      cu += u.uv[v * 2] / 3;
      cv += u.uv[v * 2 + 1] / 3;
    }
    float want[3];
    field_(c3, want);
    const float x = cu * S - 0.5f, y = cv * S - 0.5f;
    const int x0 = std::clamp((int)std::floor(x), 0, S - 2);
    const int y0 = std::clamp((int)std::floor(y), 0, S - 2);
    const float fx = std::clamp(x - x0, 0.0f, 1.0f),
                fy = std::clamp(y - y0, 0.0f, 1.0f);
    for (int c = 0; c < 3; ++c) {
      auto at = [&](int yy, int xx) {
        return tex[((std::size_t)yy * S + xx) * 3 + c];
      };
      const float got = (1 - fy) * ((1 - fx) * at(y0, x0) +
                                    fx * at(y0, x0 + 1)) +
                        fy * ((1 - fx) * at(y0 + 1, x0) +
                              fx * at(y0 + 1, x0 + 1));
      const double d = std::fabs(got - want[c]);
      sum += d;
      mx = std::max(mx, d);
    }
  }
  const double mean = sum / (u.indices.size());
  std::printf("  read back through the UVs: mean %.4f, worst %.4f\n", mean,
              mx);
  EXPECT_TRUE(mean < 0.01);
  EXPECT_TRUE(mx < 0.08);
}

TEST(mesh_tools, unify_orientation_turns_every_face_outward)
{
  mesh::Tris m = sphere_(3);
  // Flip every third face, and the whole of it inside out besides.
  for (std::size_t f = 0; f < m.faces(); ++f) {
    if (f % 3 != 0) { std::swap(m.indices[f * 3 + 1], m.indices[f * 3 + 2]); }
  }
  const std::size_t fl = mesh::unify_orientation(&m);
  ASSERT_TRUE(fl == m.faces() - (m.faces() + 2) / 3);
  std::vector<float> nrm;
  mesh::vertex_normals(m, &nrm);
  for (std::size_t f = 0; f < m.faces(); ++f) {
    const float* a = m.positions.data() + m.indices[f * 3] * 3;
    const float* b = m.positions.data() + m.indices[f * 3 + 1] * 3;
    const float* c = m.positions.data() + m.indices[f * 3 + 2] * 3;
    const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const float v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    const float n[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0]};
    ASSERT_TRUE(n[0] * a[0] + n[1] * a[1] + n[2] * a[2] > 0);
  }
  ASSERT_TRUE(mesh::unify_orientation(&m) == 0);
}

TEST(mesh_tools, dilation_fills_every_texel)
{
  const int S = 64;
  std::vector<float> tex((std::size_t)S * S, 0.0f);
  std::vector<std::uint8_t> mask((std::size_t)S * S, 0);
  for (int y = 20; y < 30; ++y) {
    for (int x = 20; x < 30; ++x) {
      tex[(std::size_t)y * S + x] = 0.75f;
      mask[(std::size_t)y * S + x] = 1;
    }
  }
  mesh::dilate(&tex, mask, S, 1, 3);
  for (float v : tex) { ASSERT_TRUE(std::fabs(v - 0.75f) < 1e-6f); }
}

TEST(trellis2, the_voxel_sampler_is_its_formula)
{
  // A random sparse volume at res 32; points anywhere, some outside it.
  const int res = 32, C = 2;
  std::mt19937 g(7);
  std::vector<std::int32_t> xyz;
  std::vector<float> feats;
  std::map<std::int64_t, std::size_t> at;
  for (int i = 0; i < 4000; ++i) {
    const int x = (int)(g() % res), y = (int)(g() % res),
              z = (int)(g() % res);
    const std::int64_t k = ((std::int64_t)x * res + y) * res + z;
    if (at.count(k)) { continue; }
    at[k] = xyz.size() / 3;
    xyz.insert(xyz.end(), {x, y, z});
    feats.push_back((float)(g() % 1000) / 1000.0f);
    feats.push_back((float)(g() % 1000) / 1000.0f);
  }
  const genai::trellis2::VoxelSampler vs(xyz, feats, C, res);
  std::uniform_real_distribution<float> U(-0.55f, 0.55f);
  int hits = 0, misses = 0;
  double worst = 0;
  for (int n = 0; n < 20000; ++n) {
    const float p[3] = {U(g), U(g), U(g)};
    float got[C];
    const bool ok = vs.sample(p, got);
    double w = 0, acc[C] = {0, 0};
    for (int i = 0; i < 8; ++i) {
      const double q[3] = {(p[0] + 0.5) * res, (p[1] + 0.5) * res,
                           (p[2] + 0.5) * res};
      int c[3];
      for (int d = 0; d < 3; ++d) {
        c[d] = (int)std::floor(q[d] - 0.5) + ((i >> d) & 1);
      }
      if (c[0] < 0 || c[0] >= res || c[1] < 0 || c[1] >= res || c[2] < 0 ||
          c[2] >= res) {
        continue;
      }
      auto it = at.find(((std::int64_t)c[0] * res + c[1]) * res + c[2]);
      if (it == at.end()) { continue; }
      double wi = 1;
      for (int d = 0; d < 3; ++d) { wi *= 1 - std::fabs(q[d] - c[d] - 0.5); }
      w += wi;
      for (int k = 0; k < C; ++k) { acc[k] += wi * feats[it->second * C + k]; }
    }
    if (w <= 0) {
      ++misses;
      EXPECT_TRUE(!ok);
      continue;
    }
    ++hits;
    ASSERT_TRUE(ok);
    for (int k = 0; k < C; ++k) {
      worst = std::max(worst, std::fabs(acc[k] / w - got[k]));
    }
  }
  std::printf("  %d sampled, %d with no neighbour; worst %.2e\n", hits,
              misses, worst);
  EXPECT_TRUE(hits > 1000 && misses > 100);
  EXPECT_TRUE(worst < 1e-4);   // f32 weights against f64
}

#include "stages/mesh/gltf-io.h"
#include "stages/mesh/mesh-format.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

// VPIPE_MESH_TOOLS_BENCH=<a .glb>: the export path on a real mesh --
// simplified to VPIPE_MESH_TOOLS_FACES (1,000,000), unwrapped and baked at
// 2048 -- timed, and checked as the sphere is.
TEST(mesh_tools, the_export_path_on_a_real_mesh)
{
  const char* path = std::getenv("VPIPE_MESH_TOOLS_BENCH");
  if (path == nullptr) { return; }
  const char* fs = std::getenv("VPIPE_MESH_TOOLS_FACES");
  const std::size_t target = fs != nullptr ? std::strtoull(fs, nullptr, 10)
                                           : 1000000;
  using clk = std::chrono::steady_clock;
  std::vector<std::unique_ptr<TensorListPayload>> meshes;
  std::vector<std::string> warn;
  std::string err;
  ASSERT_TRUE(mesh::read_gltf_file(path, mesh::GltfReadOptions{}, &meshes,
                                   &warn, &err));
  ASSERT_TRUE(!meshes.empty());
  const TensorBeat* pos = mesh::find_item(*meshes[0], mesh::kPositions);
  const TensorBeat* idx = mesh::find_item(*meshes[0], mesh::kIndices);
  ASSERT_TRUE(pos != nullptr && idx != nullptr);
  mesh::Tris m;
  m.positions.assign(pos->as_f32(), pos->as_f32() + pos->element_count());
  m.indices.resize(idx->element_count());
  if (idx->dtype == TensorBeat::DType::U32) {
    std::memcpy(m.indices.data(), idx->bytes_(), m.indices.size() * 4);
  } else {
    const auto* s = (const std::uint16_t*)idx->bytes_();
    for (std::size_t i = 0; i < m.indices.size(); ++i) { m.indices[i] = s[i]; }
  }
  meshes.clear();
  const std::size_t f0 = m.faces();
  const auto tor = clk::now();
  const std::size_t fl = mesh::unify_orientation(&m);
  std::printf("  %zu faces flipped in %.1f s\n", fl,
              std::chrono::duration<double>(clk::now() - tor).count());
  auto t0 = clk::now();
  const float se = mesh::simplify(&m, target);
  std::printf("  simplification error %.3e\n", se);
  const double ts = std::chrono::duration<double>(clk::now() - t0).count();
  t0 = clk::now();
  mesh::Unwrapped u;
  const bool unwrapped = mesh::unwrap(m, 2048, 4, &u, &err);
  if (!unwrapped) { std::printf("  unwrap: %s\n", err.c_str()); }
  ASSERT_TRUE(unwrapped);
  if (!unwrapped) { return; }
  const double tu = std::chrono::duration<double>(clk::now() - t0).count();
  t0 = clk::now();
  std::vector<float> tex;
  std::vector<std::uint8_t> mask;
  mesh::bake(m.positions, u, 2048, 3,
             [](const float* p, float* o) {
               field_(p, o);
               return true;
             },
             &tex, &mask);
  mesh::dilate(&tex, mask, 2048, 3, 12);
  const double tb = std::chrono::duration<double>(clk::now() - t0).count();
  std::printf("  %zu -> %zu faces in %.1f s; unwrapped (%zu vertices, %zu "
              "charts, %.0f%% used) in %.1f s; baked in %.1f s\n",
              f0, m.faces(), ts, u.xref.size(), u.charts,
              100.0f * u.utilization, tu, tb);
  for (std::size_t k = 0; k < u.indices.size(); ++k) {
    ASSERT_TRUE(u.xref[u.indices[k]] == m.indices[k]);
  }
  EXPECT_TRUE(u.utilization > 0.4f);
  // VPIPE_MESH_TOOLS_OUT: the oriented mesh with its normals and a grey
  // colour, for a shading check.
  if (const char* out = std::getenv("VPIPE_MESH_TOOLS_OUT")) {
    std::vector<float> nrm;
    mesh::vertex_normals(m, &nrm);
    TensorListPayload o;
    o.sideband = mesh::make_header("mesh-tools-bench");
    const std::int64_t V = (std::int64_t)m.vertices(),
                       F = (std::int64_t)m.faces();
    TensorBeat p = mesh::make_item(mesh::kPositions, TensorBeat::DType::F32,
                                   {V, 3});
    std::memcpy(p.bytes_(), m.positions.data(), (std::size_t)V * 12);
    TensorBeat n = mesh::make_item(mesh::kNormals, TensorBeat::DType::F32,
                                   {V, 3});
    std::memcpy(n.bytes_(), nrm.data(), (std::size_t)V * 12);
    TensorBeat ix = mesh::make_item(mesh::kIndices, TensorBeat::DType::U32,
                                    {F, 3});
    std::memcpy(ix.bytes_(), m.indices.data(), (std::size_t)F * 12);
    TensorBeat c = mesh::make_item(mesh::kColors, TensorBeat::DType::U8,
                                   {V, 4});
    std::memset(c.bytes_(), 160, (std::size_t)V * 4);
    mesh::put_item(o, std::move(p));
    mesh::put_item(o, std::move(n));
    mesh::put_item(o, std::move(ix));
    mesh::put_item(o, std::move(c));
    std::vector<std::uint8_t> bytes;
    ASSERT_TRUE(mesh::write_glb(o, mesh::GlbWriteOptions{}, &bytes, &err));
    FILE* fp = std::fopen(out, "wb");
    if (fp != nullptr) {
      std::fwrite(bytes.data(), 1, bytes.size(), fp);
      std::fclose(fp);
    }
  }
}

#include "heap-peak.h"

namespace {

using test::heap_in_use;

std::size_t
heap_()
{
  return heap_in_use();
}

template <class F>
std::size_t
peak_growth_(F&& f, std::size_t base = 0)
{
  return test::heap_peak_growth(std::forward<F>(f), base);
}

}  // namespace

namespace {

mesh::Tris
read_tris_(const char* path)
{
  std::vector<std::unique_ptr<TensorListPayload>> meshes;
  std::vector<std::string> warn;
  std::string err;
  mesh::Tris m;
  if (!mesh::read_gltf_file(path, mesh::GltfReadOptions{}, &meshes, &warn,
                            &err) ||
      meshes.empty()) {
    return m;
  }
  const TensorBeat* pos = mesh::find_item(*meshes[0], mesh::kPositions);
  const TensorBeat* idx = mesh::find_item(*meshes[0], mesh::kIndices);
  if (pos == nullptr || idx == nullptr ||
      idx->dtype != TensorBeat::DType::U32) {
    return m;
  }
  m.positions.assign(pos->as_f32(), pos->as_f32() + pos->element_count());
  m.indices.assign((const std::uint32_t*)idx->bytes_(),
                   (const std::uint32_t*)idx->bytes_() +
                       idx->element_count());
  return m;
}

// Each step's heap growth against its figure: under it, and (for the
// large steps) not far under, or the figure proves nothing.
// Returns the checks that failed.
int
check_steps_(mesh::Tris m, std::size_t target, int size)
{
  int bad = 0;
  auto check = [&bad](const char* what, std::size_t grew,
                      std::uint64_t booked, double floor) {
    std::printf("  %-9s grew %8.1f MB, booked %8.1f MB (%.2fx)\n", what,
                grew / 1048576.0, booked / 1048576.0,
                grew > 0 ? (double)booked / grew : 0.0);
    if (grew > booked) {
      std::printf("    over its figure\n");
      ++bad;
    }
    if ((double)grew < floor * (double)booked) {
      std::printf("    under %.2f of its figure\n", floor);
      ++bad;
    }
  };
  const std::size_t V = m.vertices(), F = m.faces();
  check("orient", peak_growth_([&] { mesh::unify_orientation(&m); }),
        mesh::orient_bytes(F), 0.8);
  std::vector<std::uint32_t> kept;
  check("simplify", peak_growth_([&] { mesh::simplify(&m, target, &kept); }),
        mesh::simplify_bytes(V, F), 0.6);
  if (m.indices.capacity() != m.indices.size()) { ++bad; }
  std::vector<float> nrm;
  check("normals", peak_growth_([&] { mesh::vertex_normals(m, &nrm); }),
        mesh::normals_bytes(m.vertices()), 0.4);
  mesh::Unwrapped u;
  std::string err;
  bool ok = false;
  check("unwrap",
        peak_growth_([&] { ok = mesh::unwrap(m, size, 4, &u, &err); }),
        mesh::unwrap_bytes(m.faces()), 0.3);
  if (!ok) { return bad + 1; }
  std::vector<float> tex;
  std::vector<std::uint8_t> mask;
  // The texels, the mask and the dilation's copies, fresh (a cached freed
  // block up to twice a request serves it and is counted whole).
  const std::size_t s2 = (std::size_t)size * size;
  test::CachedBlockDrain drain{s2 * 24, s2 * 24, s2, s2, s2};
  check("bake",
        peak_growth_([&] {
          mesh::bake(m.positions, u, size, 6,
                     [](const float* p, float* o) {
                       field_(p, o);
                       o[3] = o[4] = o[5] = 0.5f;
                       return true;
                     },
                     &tex, &mask);
          mesh::dilate(&tex, mask, size, 6, 12);
        }),
        mesh::bake_bytes(size, 6), 0.8);
  return bad;
}

}  // namespace

// The working sets mesh-tools states (what generate-mesh books for its
// finishing), against the heap's sampled peak: a 1.3 M-face sphere
// always; VPIPE_MESH_TOOLS_BENCH=<a .glb> a real mesh, simplified to
// VPIPE_MESH_TOOLS_FACES (1,000,000) and unwrapped at 2048.
TEST(mesh_tools, each_step_allocates_what_it_books)
{
  // The pools malloc keeps for small blocks: grown once before measuring
  // (this small run is not held to its figures).
  check_steps_(sphere_(5), 2000, 256);
  std::printf(" sphere, 1.3 M faces:\n");
  EXPECT_TRUE(check_steps_(sphere_(8), 300000, 1024) == 0);
  if (const char* path = std::getenv("VPIPE_MESH_TOOLS_BENCH")) {
    const char* fs = std::getenv("VPIPE_MESH_TOOLS_FACES");
    mesh::Tris m = read_tris_(path);
    ASSERT_TRUE(m.faces() > 0);
    std::printf(" %s, %zu faces:\n", path, m.faces());
    EXPECT_TRUE(check_steps_(std::move(m),
                             fs != nullptr ? std::strtoull(fs, nullptr, 10)
                                           : 1000000,
                             2048) == 0);
  }
}

#include "stages/mesh/generate-mesh-stage.h"

namespace {

// generate-mesh's finishing as the stage runs it, from what the model's
// run hands over: the mesh, per-vertex attributes, the texture's voxels
// (`voxels` of them, uv). Returns the heap's peak above `base` (taken
// before any of it existed) and fills `fin` with the counts the stage
// revises at.
std::size_t
finish_like_the_stage_(std::size_t base, mesh::Tris* t,
                       std::vector<float>* va, std::vector<std::int32_t>* xyz,
                       std::vector<float>* vfeats, bool uv,
                       std::size_t target, int size,
                       GenerateMeshStage::Finish* fin)
{
  return peak_growth_(
      [&] {
        mesh::unify_orientation(t);
        if (target > 0 && t->faces() > target) {
          std::vector<std::uint32_t> kept;
          mesh::simplify(t, target, &kept);
          if (!uv) {
            std::vector<float> a(kept.size() * 6);
            for (std::size_t i = 0; i < kept.size(); ++i) {
              std::copy(va->begin() + (std::ptrdiff_t)kept[i] * 6,
                        va->begin() + (std::ptrdiff_t)kept[i] * 6 + 6,
                        a.begin() + (std::ptrdiff_t)i * 6);
            }
            va->swap(a);
          }
        }
        if (uv) { std::vector<float>().swap(*va); }
        fin->kept_vertices = t->vertices();
        fin->kept_faces = t->faces();
        const std::size_t V = t->vertices(), F = t->faces();
        if (!uv) {
          std::vector<std::uint8_t> beat(V * 24 + F * 12, 1);
          return;
        }
        std::vector<float> normals;
        mesh::vertex_normals(*t, &normals);
        mesh::Unwrapped u;
        std::string err;
        if (!mesh::unwrap(*t, size, 4, &u, &err)) { return; }
        fin->split_vertices = u.xref.size();
        const genai::trellis2::VoxelSampler vs(*xyz, std::move(*vfeats), 6,
                                               256);
        std::vector<std::int32_t>().swap(*xyz);
        std::vector<float> texels;
        std::vector<std::uint8_t> written;
        mesh::bake(t->positions, u, size, 6,
                   [&vs](const float* p3, float* o6) {
                     return vs.sample(p3, o6);
                   },
                   &texels, &written);
        mesh::dilate(&texels, written, size, 6, 12);
        const std::size_t Vu = u.xref.size();
        std::vector<std::uint8_t> beat(Vu * 32 + F * 12 +
                                           7 * (std::size_t)size * size,
                                       1);
        std::vector<float>().swap(texels);
      },
      base);
}

}  // namespace

// generate-mesh's finishing booking (GenerateMeshStage::finish_bytes)
// against the heap's peak through the same steps on a 1.3 M-face sphere
// with a voxel volume beside it -- the uv export and the per-vertex one;
// VPIPE_MESH_TOOLS_BENCH a real mesh too. Held at the stage's first
// revision (the extracted counts, later ones estimated) and its last (the
// real counts).
TEST(generate_mesh, the_finishing_holds_what_it_books)
{
  check_steps_(sphere_(5), 2000, 256);   // malloc's small pools grown
  struct Arm {
    const char* name;
    bool uv;
    std::size_t target;
    int size;
  };
  std::vector<std::pair<std::string, int>> meshes = {{"", 8}};
  if (const char* path = std::getenv("VPIPE_MESH_TOOLS_BENCH")) {
    meshes.push_back({path, 0});
  }
  for (const auto& [path, levels] : meshes) {
    for (const Arm& a : {Arm{"uv", true, 300000, 1024},
                         Arm{"vertex", false, 0, 0}}) {
      const bool real = !path.empty();
      // Every array the finishing makes, fresh (see CachedBlockDrain).
      std::size_t dv = 655362, df = 1310720;
      if (real) {
        const mesh::Tris probe = read_tris_(path.c_str());
        dv = probe.vertices();
        df = probe.faces();
      }
      const std::size_t s2 = (std::size_t)2048 * 2048;
      test::CachedBlockDrain drain{
          dv * 24, dv * 24, dv * 12, dv * 12, dv * 12, dv * 4, dv * 4,
          df * 12, df * 12, df * 4, df * 76, s2 * 24, s2 * 24, s2,
          dv * 24 + df * 12, dv * 32 + df * 12 + 7 * s2};
      const std::size_t base = heap_();
      mesh::Tris t = real ? read_tris_(path.c_str()) : sphere_(levels);
      ASSERT_TRUE(t.faces() > 0);
      // As trellis2::compact hands them over: at their size.
      t.positions.shrink_to_fit();
      t.indices.shrink_to_fit();
      const std::size_t V = t.vertices();
      std::vector<float> va(V * 6, 0.5f);
      // The texture's voxels: a shell around the surface, one per vertex
      // (the dual grid's count), on a 256^3 grid.
      std::vector<std::int32_t> xyz;
      std::vector<float> vf;
      if (a.uv) {
        xyz.resize(V * 3);
        for (std::size_t i = 0; i < V; ++i) {
          for (int d = 0; d < 3; ++d) {
            xyz[i * 3 + d] = std::clamp(
                (int)((t.positions[i * 3 + d] + 0.5f) * 256), 0, 255);
          }
        }
        vf.assign(V * 6, 0.25f);
      }
      GenerateMeshStage::Finish fin;
      fin.vertices = V;
      fin.faces = t.faces();
      fin.target = a.uv ? (real ? 1000000 : a.target) : 0;
      fin.attrs = true;
      fin.uv = a.uv;
      fin.tex_size = a.uv ? (real ? 2048 : a.size) : 2048;
      fin.voxels = a.uv ? V : 0;
      const std::uint64_t first = GenerateMeshStage::finish_bytes(fin);
      const std::size_t grew = finish_like_the_stage_(
          base, &t, &va, &xyz, &vf, a.uv, fin.target, fin.tex_size, &fin);
      const std::uint64_t last = GenerateMeshStage::finish_bytes(fin);
      std::printf("  %s %s: %zu faces, grew %.1f MB, booked %.1f MB first "
                  "(%.2fx), %.1f MB last (%.2fx)\n",
                  real ? path.c_str() : "sphere", a.name, fin.faces,
                  grew / 1048576.0, first / 1048576.0, (double)first / grew,
                  last / 1048576.0, (double)last / grew);
      EXPECT_TRUE(grew <= first);
      EXPECT_TRUE(grew <= last);
      EXPECT_TRUE((double)grew >= 0.6 * (double)last);
    }
  }
}
