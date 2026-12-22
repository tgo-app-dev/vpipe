#include "stages/mesh/mesh-tools.h"

#include "common/vpipe-format.h"

#include <dispatch/dispatch.h>

#include <meshoptimizer.h>
#include <xatlas.h>

#include <algorithm>
#include <thread>
#include <chrono>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vpipe::mesh {

namespace {

// A cluster: faces within 90 degrees of its mean normal (the release's
// cone), at most this many. Charts never cross clusters, so smaller ones
// cost seams; larger ones cost xatlas time.
constexpr float kClusterCos = 0.0f;
constexpr std::size_t kClusterFaces = 20000;
// Candidate packs a round of the density search (each a core).
constexpr int kPackCandidates = 8;

float
env_f_(const char* k, float d)
{
  const char* v = std::getenv(k);
  return v != nullptr ? std::strtof(v, nullptr) : d;
}

template <class F>
void
parallel_(std::size_t n, std::size_t grain, F&& f)
{
  const std::size_t chunks = (n + grain - 1) / grain;
  if (chunks <= 1) {
    f(0, n);
    return;
  }
  dispatch_apply(chunks,
                 dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                 ^(std::size_t c) {
                   const std::size_t a = c * grain;
                   f(a, std::min(n, a + grain));
                 });
}

void
drop_unused_(Tris* m, std::vector<std::uint32_t>* kept)
{
  const std::size_t n = m->vertices();
  std::vector<std::uint32_t> remap(n, ~0u);
  std::vector<float> pos;
  std::vector<std::uint32_t> k;
  for (std::uint32_t& i : m->indices) {
    if (remap[i] == ~0u) {
      remap[i] = (std::uint32_t)k.size();
      k.push_back(i);
      pos.insert(pos.end(), m->positions.begin() + (std::ptrdiff_t)i * 3,
                 m->positions.begin() + (std::ptrdiff_t)i * 3 + 3);
    }
    i = remap[i];
  }
  m->positions.swap(pos);
  if (kept != nullptr) { kept->swap(k); }
}

// THE CLUSTERS: xatlas segments each connected, same-material face group
// on ONE thread, and its chart merging grows faster than linearly with a
// group's faces -- a 1 M-face object sat in it for minutes. As the
// release's unwrapper does (its own chart clustering, then xatlas), faces
// are first grown into clusters of a bounded normal cone and size, and
// each cluster is a material of its own: xatlas then works the clusters in
// parallel and never charts across them.
std::vector<std::uint32_t>
clusters_(const Tris& m, float cos_cone, std::size_t max_faces,
          std::size_t* count)
{
  const std::size_t F = m.faces();
  std::vector<float> fn(F * 3), fa(F);
  const float* P = m.positions.data();
  for (std::size_t f = 0; f < F; ++f) {
    const float* a = P + (std::size_t)m.indices[f * 3] * 3;
    const float* b = P + (std::size_t)m.indices[f * 3 + 1] * 3;
    const float* c = P + (std::size_t)m.indices[f * 3 + 2] * 3;
    const float u[3] = {b[0] - a[0], b[1] - a[1], b[2] - a[2]};
    const float v[3] = {c[0] - a[0], c[1] - a[1], c[2] - a[2]};
    float x[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                  u[0] * v[1] - u[1] * v[0]};
    const float l = std::sqrt(x[0] * x[0] + x[1] * x[1] + x[2] * x[2]);
    fa[f] = 0.5f * l;
    for (int d = 0; d < 3; ++d) { fn[f * 3 + d] = l > 0 ? x[d] / l : 0.0f; }
  }
  // Faces sharing an edge, by sorting the edges.
  struct E { std::uint64_t key; std::uint32_t face; };
  std::vector<E> edges(F * 3);
  for (std::size_t f = 0; f < F; ++f) {
    for (int k = 0; k < 3; ++k) {
      std::uint64_t a = m.indices[f * 3 + k];
      std::uint64_t b = m.indices[f * 3 + (k + 1) % 3];
      if (a > b) { std::swap(a, b); }
      edges[f * 3 + k] = {a << 32 | b, (std::uint32_t)f};
    }
  }
  std::sort(edges.begin(), edges.end(),
            [](const E& x, const E& y) { return x.key < y.key; });
  std::vector<std::uint32_t> deg(F + 1, 0);
  for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
    if (edges[i].key == edges[i + 1].key) {
      ++deg[edges[i].face + 1];
      ++deg[edges[i + 1].face + 1];
    }
  }
  for (std::size_t f = 0; f < F; ++f) { deg[f + 1] += deg[f]; }
  std::vector<std::uint32_t> adj(deg[F]), fill(deg.begin(), deg.end() - 1);
  for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
    if (edges[i].key == edges[i + 1].key) {
      adj[fill[edges[i].face]++] = edges[i + 1].face;
      adj[fill[edges[i + 1].face]++] = edges[i].face;
    }
  }
  std::vector<E>().swap(edges);
  if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
    std::size_t iso = 0;
    for (std::size_t f = 0; f < F; ++f) { iso += deg[f + 1] == deg[f]; }
    std::size_t neg = 0, half = 0;
    for (std::size_t f = 0; f < F; ++f) {
      for (std::uint32_t j = deg[f]; j < deg[f + 1]; ++j) {
        const std::uint32_t g = adj[j];
        const float d = fn[f * 3] * fn[g * 3] + fn[f * 3 + 1] * fn[g * 3 + 1] +
                        fn[f * 3 + 2] * fn[g * 3 + 2];
        neg += d < 0;
        half += d < 0.5f;
      }
    }
    std::fprintf(stderr, "adjacency: %u links, %zu faces with none, %zu "
                 "facing away, %zu past 60 degrees\n", deg[F], iso, neg,
                 half);
  }
  std::vector<std::uint32_t> id(F, ~0u), queue;
  std::uint32_t n = 0;
  for (std::size_t seed = 0; seed < F; ++seed) {
    if (id[seed] != ~0u) { continue; }
    double nx = 0, ny = 0, nz = 0;   // the cluster's area-weighted normal
    queue.assign(1, (std::uint32_t)seed);
    id[seed] = n;
    std::size_t size = 0;
    for (std::size_t q = 0; q < queue.size(); ++q) {
      const std::uint32_t f = queue[q];
      ++size;
      nx += fa[f] * fn[f * 3];
      ny += fa[f] * fn[f * 3 + 1];
      nz += fa[f] * fn[f * 3 + 2];
      const double l = std::sqrt(nx * nx + ny * ny + nz * nz);
      for (std::uint32_t j = deg[f]; j < deg[f + 1]; ++j) {
        const std::uint32_t g = adj[j];
        if (id[g] != ~0u || queue.size() >= max_faces) { continue; }
        const double d = l > 0 ? (fn[g * 3] * nx + fn[g * 3 + 1] * ny +
                                  fn[g * 3 + 2] * nz) / l
                               : 1.0;
        if (d < cos_cone) { continue; }
        id[g] = n;
        queue.push_back(g);
      }
    }
    (void)size;
    ++n;
  }
  *count = n;
  return id;
}

}  // namespace

int
pack_candidates()
{
  // VPIPE_MESH_PACK_PROBES: the A/B (2 is the serial search's two-way
  // split per round at the least).
  if (const char* e = std::getenv("VPIPE_MESH_PACK_PROBES")) {
    return std::clamp(std::atoi(e), 2, 64);
  }
  return std::clamp((int)std::thread::hardware_concurrency(), 2,
                    kPackCandidates);
}

float
simplify(Tris* m, std::size_t target_faces, std::vector<std::uint32_t>* kept)
{
  if (m->faces() <= target_faces || target_faces == 0) {
    if (kept != nullptr) {
      kept->resize(m->vertices());
      for (std::size_t i = 0; i < kept->size(); ++i) {
        (*kept)[i] = (std::uint32_t)i;
      }
    }
    return 0.0f;
  }
  const std::size_t target = target_faces * 3;
  std::vector<std::uint32_t> out(m->indices.size());
  float reached = 0.0f;
  std::size_t n = m->indices.size();
  // A relative error bound, doubled while the result stays over the
  // target and still shrinks.
  for (float e = 1e-3f; e <= 0.2f; e *= 2.0f) {
    float r = 0.0f;
    const std::size_t got = meshopt_simplify(
        out.data(), m->indices.data(), m->indices.size(),
        m->positions.data(), m->vertices(), 12, target, e,
        meshopt_SimplifyPrune, &r);
    if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
      std::fprintf(stderr, "simplify: bound %.4f -> %zu faces (error %.4f)\n",
                   e, got / 3, r);
    }
    const bool shrank = got < n;
    n = got;
    reached = r;
    if (got <= target || !shrank) { break; }
  }
  // Held through the rest of the export: at its size, not the input's.
  out.resize(n);
  out.shrink_to_fit();
  m->indices.swap(out);
  drop_unused_(m, kept);
  return reached;
}

std::size_t
unify_orientation(Tris* m)
{
  const std::size_t F = m->faces();
  if (F == 0) { return 0; }
  std::uint32_t* I = m->indices.data();
  // Each edge with its face and direction; an edge two faces share links
  // them, `same` when both walk it the same way (one must flip).
  struct E { std::uint64_t key; std::uint32_t face; std::uint32_t fwd; };
  std::vector<E> edges(F * 3);
  parallel_(F, 1 << 16, [&](std::size_t a, std::size_t b) {
    for (std::size_t f = a; f < b; ++f) {
      for (int k = 0; k < 3; ++k) {
        std::uint64_t u = I[f * 3 + k], v = I[f * 3 + (k + 1) % 3];
        const std::uint32_t fwd = u < v;
        if (u > v) { std::swap(u, v); }
        edges[f * 3 + k] = {u << 32 | v, (std::uint32_t)f, fwd};
      }
    }
  });
  std::sort(edges.begin(), edges.end(),
            [](const E& x, const E& y) { return x.key < y.key; });
  std::vector<std::uint32_t> deg(F + 1, 0);
  auto manifold = [&](std::size_t i) {
    return i + 1 < edges.size() && edges[i].key == edges[i + 1].key &&
           (i == 0 || edges[i - 1].key != edges[i].key) &&
           (i + 2 >= edges.size() || edges[i + 2].key != edges[i].key);
  };
  for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
    if (manifold(i)) {
      ++deg[edges[i].face + 1];
      ++deg[edges[i + 1].face + 1];
    }
  }
  for (std::size_t f = 0; f < F; ++f) { deg[f + 1] += deg[f]; }
  // adj: neighbour << 1 | same
  std::vector<std::uint32_t> adj(deg[F]), fill(deg.begin(), deg.end() - 1);
  for (std::size_t i = 0; i + 1 < edges.size(); ++i) {
    if (!manifold(i)) { continue; }
    const E& x = edges[i];
    const E& y = edges[i + 1];
    const std::uint32_t same = x.fwd == y.fwd;
    adj[fill[x.face]++] = y.face << 1 | same;
    adj[fill[y.face]++] = x.face << 1 | same;
  }
  std::vector<E>().swap(edges);
  std::vector<std::int8_t> o(F, 0);   // +1 kept, -1 flipped
  std::vector<std::uint32_t> queue;
  const float* P = m->positions.data();
  auto area_ = [&](std::uint32_t f) {
    const float* a = P + (std::size_t)I[f * 3] * 3;
    const float* b = P + (std::size_t)I[f * 3 + 1] * 3;
    const float* c = P + (std::size_t)I[f * 3 + 2] * 3;
    const double u[3] = {(double)b[0] - a[0], (double)b[1] - a[1],
                         (double)b[2] - a[2]};
    const double v[3] = {(double)c[0] - a[0], (double)c[1] - a[1],
                         (double)c[2] - a[2]};
    const double x = u[1] * v[2] - u[2] * v[1], y = u[2] * v[0] - u[0] * v[2],
                 z = u[0] * v[1] - u[1] * v[0];
    return std::sqrt(x * x + y * y + z * z);
  };
  // Each patch (faces joined by manifold edges) made consistent, as
  // CuMesh's unify_face_orientations does, then kept in whichever of its
  // two windings most of its AREA already had (the extraction is right on
  // ~90% of its edges; CuMesh keeps the root face's). A voxel surface's
  // thin walls join their two sheets through ordinary edges, so no
  // orientation is right everywhere -- which is why the export is double
  // sided, as the release's is. (Measured and dropped: a ray-parity vote
  // per patch or per face -- the surface's inner sheets and open edges
  // make parity wrong as often as right, and the mixed winding stalled the
  // simplifier at 4.3 M faces.)
  for (std::size_t seed = 0; seed < F; ++seed) {
    if (o[seed] != 0) { continue; }
    o[seed] = 1;
    queue.assign(1, (std::uint32_t)seed);
    double kept = 0, turned = 0;
    for (std::size_t q = 0; q < queue.size(); ++q) {
      const std::uint32_t f = queue[q];
      (o[f] > 0 ? kept : turned) += area_(f);
      for (std::uint32_t j = deg[f]; j < deg[f + 1]; ++j) {
        const std::uint32_t g = adj[j] >> 1;
        if (o[g] != 0) { continue; }
        o[g] = (std::int8_t)((adj[j] & 1) ? -o[f] : o[f]);
        queue.push_back(g);
      }
    }
    if (turned > kept) {
      for (std::uint32_t f : queue) { o[f] = (std::int8_t)-o[f]; }
    }
  }
  // Then the whole mesh outward: its signed volume positive.
  double vol = 0;
  for (std::size_t f = 0; f < F; ++f) {
    const float* a = P + (std::size_t)I[f * 3] * 3;
    const float* b = P + (std::size_t)I[f * 3 + 1] * 3;
    const float* c = P + (std::size_t)I[f * 3 + 2] * 3;
    const double v = a[0] * ((double)b[1] * c[2] - (double)b[2] * c[1]) -
                     a[1] * ((double)b[0] * c[2] - (double)b[2] * c[0]) +
                     a[2] * ((double)b[0] * c[1] - (double)b[1] * c[0]);
    vol += o[f] * v;
  }
  const std::int8_t outward = vol < 0 ? -1 : 1;
  std::size_t flipped = 0;
  for (std::size_t f = 0; f < F; ++f) {
    if (o[f] * outward < 0) {
      std::swap(I[f * 3 + 1], I[f * 3 + 2]);
      ++flipped;
    }
  }
  return flipped;
}

void
vertex_normals(const Tris& m, std::vector<float>* nrm)
{
  nrm->assign(m.positions.size(), 0.0f);
  float* n = nrm->data();
  const float* P = m.positions.data();
  for (std::size_t f = 0; f < m.faces(); ++f) {
    const std::uint32_t a = m.indices[f * 3], b = m.indices[f * 3 + 1],
                        c = m.indices[f * 3 + 2];
    const float* pa = P + a * 3;
    const float* pb = P + b * 3;
    const float* pc = P + c * 3;
    const float u[3] = {pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]};
    const float v[3] = {pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]};
    const float x[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                        u[0] * v[1] - u[1] * v[0]};
    for (std::uint32_t k : {a, b, c}) {
      n[k * 3] += x[0];
      n[k * 3 + 1] += x[1];
      n[k * 3 + 2] += x[2];
    }
  }
  for (std::size_t i = 0; i < m.vertices(); ++i) {
    float* q = n + i * 3;
    const float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]);
    if (l > 0.0f) {
      q[0] /= l;
      q[1] /= l;
      q[2] /= l;
    }
  }
}

bool
unwrap(const Tris& m, int size, int padding, Unwrapped* out,
       std::string* err, const std::function<bool(double)>& progress)
{
  xatlas::Atlas* atlas = xatlas::Create();
  struct Prog {
    const std::function<bool(double)>* fn;
    std::atomic<bool> cancelled{false};
  } prog{&progress};
  if (progress) {
    xatlas::SetProgressCallback(
        atlas,
        [](xatlas::ProgressCategory c, int p, void* u) {
          // Charts are most of the time, packing the rest.
          const double base =
              c == xatlas::ProgressCategory::AddMesh          ? 0.0
              : c == xatlas::ProgressCategory::ComputeCharts  ? 0.1
                                                              : 0.7;
          const double span =
              c == xatlas::ProgressCategory::AddMesh          ? 0.1
              : c == xatlas::ProgressCategory::ComputeCharts  ? 0.6
                                                              : 0.3;
          Prog* pr = (Prog*)u;
          if (!(*pr->fn)(base + span * p / 100.0)) {
            pr->cancelled = true;
            return false;
          }
          return !pr->cancelled;
        },
        &prog);
  }
  xatlas::MeshDecl d;
  d.vertexPositionData = m.positions.data();
  d.vertexCount = (std::uint32_t)m.vertices();
  d.vertexPositionStride = 12;
  d.indexData = m.indices.data();
  d.indexCount = (std::uint32_t)m.indices.size();
  d.indexFormat = xatlas::IndexFormat::UInt32;
  std::size_t nclusters = 0;
  const std::vector<std::uint32_t> mat =
      clusters_(m, env_f_("VPIPE_MESH_CLUSTER_COS", kClusterCos),
                (std::size_t)env_f_("VPIPE_MESH_CLUSTER_FACES",
                                    (float)kClusterFaces),
                &nclusters);
  d.faceMaterialData = mat.data();
  if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
    std::fprintf(stderr, "clusters: %zu over %zu faces\n", nclusters,
                 m.faces());
    if (std::getenv("VPIPE_MESH_UNWRAP_DRY") != nullptr) {
      xatlas::Destroy(atlas);
      return false;
    }
  }
  const xatlas::AddMeshError e = xatlas::AddMesh(atlas, d);
  if (e != xatlas::AddMeshError::Success) {
    if (err != nullptr) {
      *err = fmt("xatlas refused the mesh: {}", xatlas::StringForEnum(e))();
    }
    xatlas::Destroy(atlas);
    return false;
  }
  xatlas::ChartOptions co;
  co.maxCost = env_f_("VPIPE_MESH_CHART_COST", co.maxCost);
  co.maxIterations = (std::uint32_t)env_f_("VPIPE_MESH_CHART_ITERS", 1);
  const auto tc0 = std::chrono::steady_clock::now();
  xatlas::ComputeCharts(atlas, co);
  if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
    std::fprintf(stderr, "unwrap: charts %.1f s\n",
                 std::chrono::duration<double>(
                     std::chrono::steady_clock::now() - tc0).count());
  }
  auto cancelled = [&]() {
    if (!prog.cancelled) { return false; }
    if (err != nullptr) { err->clear(); }
    xatlas::Destroy(atlas);
    return true;
  };
  if (cancelled()) { return false; }
  if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
    std::fprintf(stderr, "xatlas: %zu clusters -> %u charts\n", nclusters,
                 atlas->chartCount);
  }
  // One atlas of `size`: xatlas estimates the texel density for it, and
  // packs into more than one where the estimate runs over -- then the
  // density is lowered and the charts packed again.
  // xatlas's density estimate for a resolution is a guess (it hands back
  // an atlas larger than asked, or several). So: one atlas (resolution 0,
  // its size following the density), the density searched for the largest
  // whose atlas fits `size`, starting from xatlas's estimate. A mesh of
  // very many charts (a detailed object has ~100k at 1 M faces) cannot fit
  // at any density with wide padding -- every chart costs its padding
  // around at least a texel -- so the padding steps down toward the
  // release's (0; the dilation then keeps a filtered edge on its chart's
  // colour).
  //
  // A pack is serial (~2 s at 125k charts), so the search packs its
  // candidates side by side, a core each (ProbePackCharts: private copies
  // of the charts' texcoords), in rounds; one real pack at the end. It
  // asks what the serial search asked -- does a padding's floor fit, the
  // largest density that fits -- several candidates a round, to a finer
  // density than the serial bisection reached.
  xatlas::PackOptions po;
  po.bilinear = true;
  po.resolution = 0;
  const float estimate = xatlas::EstimateTexelsPerUnit(
      atlas, (std::uint32_t)(size + 2 * padding));
  const bool dbg = std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr;
  const int per_round = pack_candidates();
  double done_rounds = 0;
  auto probe = [&](const std::vector<std::pair<int, float>>& c,
                   std::vector<bool>* fits) {
    std::vector<xatlas::PackOptions> o(c.size(), po);
    for (std::size_t i = 0; i < c.size(); ++i) {
      o[i].padding = (std::uint32_t)c[i].first;
      o[i].texelsPerUnit = c[i].second;
    }
    std::vector<std::uint32_t> side(c.size());
    const auto t0 = std::chrono::steady_clock::now();
    xatlas::ProbePackCharts(atlas, o.data(), (std::uint32_t)c.size(),
                            side.data());
    fits->assign(c.size(), false);
    for (std::size_t i = 0; i < c.size(); ++i) {
      (*fits)[i] = side[i] <= (std::uint32_t)size;
      if (dbg) {
        std::fprintf(stderr, "xatlas probe: padding %d tpu %.3f -> %u\n",
                     c[i].first, c[i].second, side[i]);
      }
    }
    if (dbg) {
      std::fprintf(stderr, "xatlas probe round: %zu packs in %.2f s\n",
                   c.size(), std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - t0)
                                 .count());
    }
    done_rounds += 1;
    if (progress && !progress(0.7 + 0.25 * std::min(1.0, done_rounds / 4))) {
      prog.cancelled = true;
    }
    return !prog.cancelled;
  };
  // Round 1: each padding's floor (a twentieth of the density: an atlas
  // too big there is too big at any density) and the estimate at each.
  std::vector<int> pads;
  for (int pad = padding; pad >= 0; pad = pad > 2 ? 2 : pad - 1) {
    pads.push_back(pad);
  }
  std::vector<std::pair<int, float>> c;
  for (int pad : pads) {
    if (pad > 0) { c.push_back({pad, estimate * 0.05f}); }
    c.push_back({pad, estimate});
  }
  std::vector<bool> fit;
  if (!probe(c, &fit)) { return !cancelled(); }
  int pad = 0;
  float lo = 0.0f, hi = 0.0f;
  for (std::size_t i = 0, k = 0; k < pads.size(); ++k) {
    const bool floor_fits = pads[k] == 0 || fit[i];
    const bool est_fits = fit[i + (pads[k] > 0 ? 1 : 0)];
    i += pads[k] > 0 ? 2 : 1;
    if (floor_fits) {
      pad = pads[k];
      (est_fits ? lo : hi) = estimate;
      break;
    }
  }
  // Bracket: geometric steps out from the estimate, per_round at once.
  for (int r = 0; r < 3 && (lo == 0.0f || hi == 0.0f); ++r) {
    c.clear();
    const float from = lo > 0.0f ? lo : hi;
    const float step = lo > 0.0f ? 1.25f : 0.7f;
    float t = from;
    for (int k = 0; k < per_round; ++k) {
      t *= step;
      c.push_back({pad, t});
    }
    if (!probe(c, &fit)) { return !cancelled(); }
    for (std::size_t i = 0; i < c.size(); ++i) {
      if (fit[i]) {
        lo = std::max(lo, c[i].second);
      } else if (hi == 0.0f || c[i].second < hi) {
        hi = c[i].second;
      }
    }
    // Keep the bracket tight: the smallest failing density above lo.
    if (lo > 0.0f && hi > 0.0f && hi < lo) { hi = 0.0f; }
  }
  // Refine: per_round densities evenly inside the bracket, twice.
  for (int r = 0; r < 2 && lo > 0.0f && hi > 0.0f && hi - lo > 0.005f * lo;
       ++r) {
    c.clear();
    for (int k = 1; k <= per_round; ++k) {
      c.push_back({pad, lo + (hi - lo) * (float)k / (per_round + 1)});
    }
    if (!probe(c, &fit)) { return !cancelled(); }
    float nlo = lo, nhi = hi;
    for (std::size_t i = 0; i < c.size(); ++i) {
      if (fit[i]) { nlo = std::max(nlo, c[i].second); }
    }
    for (std::size_t i = 0; i < c.size(); ++i) {
      if (!fit[i] && c[i].second > nlo) { nhi = std::min(nhi, c[i].second); }
    }
    lo = nlo;
    hi = nhi;
  }
  if (lo == 0.0f) { lo = estimate * 0.05f; }
  po.padding = (std::uint32_t)pad;
  po.texelsPerUnit = lo;
  {
    const auto t0 = std::chrono::steady_clock::now();
    xatlas::PackCharts(atlas, po);
    if (dbg) {
      std::fprintf(stderr, "xatlas pack: padding %d tpu %.3f -> %ux%u "
                   "(%.2f s)\n", pad, lo, atlas->width, atlas->height,
                   std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - t0).count());
    }
  }
  if (cancelled()) { return false; }
  if (atlas->width > (std::uint32_t)size ||
      atlas->height > (std::uint32_t)size) {
    if (err != nullptr) {
      *err = fmt("xatlas packed a {}x{} atlas where {} was asked",
                 atlas->width, atlas->height, size)();
    }
    xatlas::Destroy(atlas);
    return false;
  }
  if (atlas->atlasCount > 1 || atlas->meshCount != 1) {
    if (err != nullptr) {
      *err = fmt("xatlas packed {} atlases where one was asked",
                 atlas->atlasCount)();
    }
    xatlas::Destroy(atlas);
    return false;
  }
  const xatlas::Mesh& om = atlas->meshes[0];
  const float w = (float)atlas->width, h = (float)atlas->height;
  if (std::getenv("VPIPE_MESH_UNWRAP_DEBUG") != nullptr) {
    std::fprintf(stderr, "xatlas: %ux%u, %u atlases, tpu %.3f\n",
                 atlas->width, atlas->height, atlas->atlasCount,
                 atlas->texelsPerUnit);
  }
  // The atlas is `size` square when packed to a resolution; scaled to
  // 0..1 of that square (a smaller atlas keeps its place at the top-left).
  const float s = (float)size;
  (void)w;
  (void)h;
  out->uv.resize((std::size_t)om.vertexCount * 2);
  out->xref.resize(om.vertexCount);
  for (std::uint32_t i = 0; i < om.vertexCount; ++i) {
    out->uv[(std::size_t)i * 2] = om.vertexArray[i].uv[0] / s;
    out->uv[(std::size_t)i * 2 + 1] = om.vertexArray[i].uv[1] / s;
    out->xref[i] = om.vertexArray[i].xref;
  }
  out->indices.assign(om.indexArray, om.indexArray + om.indexCount);
  out->charts = atlas->chartCount;
  out->utilization = atlas->utilization != nullptr ? atlas->utilization[0]
                                                   : 0.0f;
  xatlas::Destroy(atlas);
  return true;
}

void
bake(const std::vector<float>& positions, const Unwrapped& u, int size,
     int channels, const Sampler& sample, std::vector<float>* texels,
     std::vector<std::uint8_t>* mask)
{
  const std::size_t T = (std::size_t)size * size;
  texels->assign(T * (std::size_t)channels, 0.0f);
  mask->assign(T, 0);
  const std::size_t F = u.indices.size() / 3;
  float* tx = texels->data();
  std::uint8_t* mk = mask->data();
  const float* uv = u.uv.data();
  const std::uint32_t* ix = u.indices.data();
  const std::uint32_t* xr = u.xref.data();
  const float* P = positions.data();
  const Sampler* smp = &sample;
  parallel_(F, 4096, [=](std::size_t a, std::size_t b) {
    std::vector<float> vals((std::size_t)channels);
    for (std::size_t f = a; f < b; ++f) {
      float x[3], y[3];
      const float* p[3];
      for (int k = 0; k < 3; ++k) {
        const std::uint32_t v = ix[f * 3 + k];
        x[k] = uv[v * 2] * size;
        y[k] = uv[v * 2 + 1] * size;
        p[k] = P + (std::size_t)xr[v] * 3;
      }
      float area = (x[1] - x[0]) * (y[2] - y[0]) -
                   (x[2] - x[0]) * (y[1] - y[0]);
      if (area == 0.0f) { continue; }
      int o1 = 1, o2 = 2;
      if (area < 0.0f) {
        std::swap(o1, o2);
        area = -area;
      }
      const int idx[3] = {0, o1, o2};
      // Edge e from vertex idx[e] to idx[(e + 1) % 3]; the point's weight
      // for the vertex opposite is its edge function over the area.
      auto edge = [&](int e, float px, float py) {
        const int i = idx[e], j = idx[(e + 1) % 3];
        return (x[j] - x[i]) * (py - y[i]) - (y[j] - y[i]) * (px - x[i]);
      };
      auto top_left = [&](int e) {
        const int i = idx[e], j = idx[(e + 1) % 3];
        const float dx = x[j] - x[i], dy = y[j] - y[i];
        // (y down) a top edge runs left to right horizontally, a left
        // edge runs upward... for counter-clockwise-in-y-down winding.
        return (dy == 0.0f && dx < 0.0f) || dy > 0.0f;
      };
      const int x0 = std::max(0, (int)std::floor(std::min({x[0], x[1], x[2]})));
      const int x1 = std::min(size - 1,
                              (int)std::ceil(std::max({x[0], x[1], x[2]})));
      const int y0 = std::max(0, (int)std::floor(std::min({y[0], y[1], y[2]})));
      const int y1 = std::min(size - 1,
                              (int)std::ceil(std::max({y[0], y[1], y[2]})));
      for (int ty = y0; ty <= y1; ++ty) {
        for (int txi = x0; txi <= x1; ++txi) {
          const float px = txi + 0.5f, py = ty + 0.5f;
          float w[3];
          bool in = true;
          for (int e = 0; e < 3 && in; ++e) {
            const float ev = edge(e, px, py);
            in = ev > 0.0f || (ev == 0.0f && top_left(e));
            // weight of the vertex opposite edge e
            w[(e + 2) % 3] = ev;
          }
          if (!in) { continue; }
          float q[3] = {0, 0, 0};
          for (int k = 0; k < 3; ++k) {
            const float wk = w[k] / area;
            const float* pk = p[idx[k]];
            q[0] += wk * pk[0];
            q[1] += wk * pk[1];
            q[2] += wk * pk[2];
          }
          if (!(*smp)(q, vals.data())) { continue; }
          const std::size_t t = (std::size_t)ty * size + txi;
          std::memcpy(tx + t * channels, vals.data(),
                      (std::size_t)channels * 4);
          mk[t] = 1;
        }
      }
    }
  });
}

void
dilate(std::vector<float>* texels, const std::vector<std::uint8_t>& mask0,
       int size, int channels, int passes)
{
  std::vector<std::uint8_t> m = mask0, next;
  float* tx = texels->data();
  const int C = channels;
  for (int pass = 0; pass < passes; ++pass) {
    next = m;
    const std::uint8_t* cur = m.data();
    std::uint8_t* nx = next.data();
    bool any = false;
    bool* anyp = &any;
    parallel_((std::size_t)size, 64, [=](std::size_t a, std::size_t b) {
      std::vector<float> acc((std::size_t)C);
      for (std::size_t y = a; y < b; ++y) {
        for (int x = 0; x < size; ++x) {
          const std::size_t t = y * size + x;
          if (cur[t]) { continue; }
          std::fill(acc.begin(), acc.end(), 0.0f);
          int cnt = 0;
          for (int dy = -1; dy <= 1; ++dy) {
            const long yy = (long)y + dy;
            if (yy < 0 || yy >= size) { continue; }
            for (int dx = -1; dx <= 1; ++dx) {
              const int xx = x + dx;
              if ((dx == 0 && dy == 0) || xx < 0 || xx >= size) { continue; }
              const std::size_t s = (std::size_t)yy * size + xx;
              if (!cur[s]) { continue; }
              for (int c = 0; c < C; ++c) { acc[c] += tx[s * C + c]; }
              ++cnt;
            }
          }
          if (cnt == 0) { continue; }
          for (int c = 0; c < C; ++c) { tx[t * C + c] = acc[c] / cnt; }
          nx[t] = 1;
          *anyp = true;
        }
      }
    });
    m.swap(next);
    if (!any) { break; }
  }
  // The rest: the mean of everything written.
  std::vector<double> mean((std::size_t)C, 0.0);
  std::size_t n = 0;
  const std::size_t T = (std::size_t)size * size;
  for (std::size_t t = 0; t < T; ++t) {
    if (!mask0[t]) { continue; }
    for (int c = 0; c < C; ++c) { mean[c] += tx[t * C + c]; }
    ++n;
  }
  if (n == 0) { return; }
  for (std::size_t t = 0; t < T; ++t) {
    if (m[t]) { continue; }
    for (int c = 0; c < C; ++c) { tx[t * C + c] = (float)(mean[c] / n); }
  }
}

std::uint64_t
orient_bytes(std::size_t faces)
{
  // Three 16-byte edges a face sorted, the face degrees, the adjacency
  // and its fill counters, a sign a face and the patch queue (73 B), with
  // the allocator's view of those blocks, which reads a few percent over
  // them by build (MEASURED 122.5 / 135.5 MB of one 1.3 M-face finishing).
  return 84ull * faces;
}

std::uint64_t
simplify_bytes(std::size_t vertices, std::size_t faces)
{
  // meshoptimizer: remap, wedge, hash table, kinds, loops, positions,
  // quadrics, components, collapse remap and locks a vertex; the edge
  // adjacency, the collapses (index_count of them at most) and their
  // order a corner; then the result and the kept vertices.
  return 110ull * vertices + 84ull * faces + 4ull * vertices;
}

std::uint64_t
normals_bytes(std::size_t vertices)
{
  return 24ull * vertices;
}

std::uint64_t
unwrap_bytes(std::size_t faces)
{
  // xatlas's charts and the final pack, then each concurrent probe's copy
  // of the texcoords, its pack charts and bitmaps (MEASURED at 1 M faces:
  // 625 MB with 2 probes, 648 with 8).
  return (160ull << 20) + 500ull * faces +
         (std::uint64_t)pack_candidates() * 4ull * faces;
}

std::uint64_t
bake_bytes(int size, int channels)
{
  // The texels and the mask, then the dilation's copy of the mask and
  // the next pass's; 4 MiB for the threads' rows and page rounding.
  const std::uint64_t t = (std::uint64_t)size * size;
  return t * (4ull * channels + 1) + 2 * t + (4ull << 20);
}

}  // namespace vpipe::mesh
