#include "generative-models/trellis2/trellis2-voxels.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace vpipe {
namespace genai {
namespace trellis2 {

namespace {

// An open-addressing table from a packed coordinate to its voxel index.
class VoxelHash {
 public:
  explicit VoxelHash(const std::vector<std::int32_t>& xyz)
  {
    const std::size_t n = xyz.size() / 3;
    std::size_t cap = 16;
    while (cap < 2 * n + 16) { cap <<= 1; }
    _mask = cap - 1;
    _keys.assign(cap, kEmpty);
    _vals.assign(cap, -1);
    for (std::size_t i = 0; i < n; ++i) {
      const std::uint64_t k = key(xyz[3 * i], xyz[3 * i + 1],
                                  xyz[3 * i + 2]);
      std::size_t h = mix(k) & _mask;
      while (_keys[h] != kEmpty && _keys[h] != k) { h = (h + 1) & _mask; }
      _keys[h] = k;
      _vals[h] = (std::int32_t)i;
    }
  }
  std::int32_t find(int x, int y, int z) const
  {
    if (x < 0 || y < 0 || z < 0) { return -1; }
    const std::uint64_t k = key(x, y, z);
    std::size_t h = mix(k) & _mask;
    while (_keys[h] != kEmpty) {
      if (_keys[h] == k) { return _vals[h]; }
      h = (h + 1) & _mask;
    }
    return -1;
  }

 private:
  static constexpr std::uint64_t kEmpty = ~0ull;
  static std::uint64_t key(int x, int y, int z)
  {
    return (std::uint64_t)(std::uint32_t)x << 42 |
           (std::uint64_t)(std::uint32_t)y << 21 | (std::uint32_t)z;
  }
  static std::size_t mix(std::uint64_t k)
  {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdull;
    k ^= k >> 33;
    return (std::size_t)k;
  }
  std::size_t _mask = 0;
  std::vector<std::uint64_t> _keys;
  std::vector<std::int32_t> _vals;
};

template <class F>
void
parallel_(std::size_t n, std::size_t grain, F&& f)
{
  const std::size_t chunks = (n + grain - 1) / grain;
  if (chunks <= 1) {
    f(0, n);
    return;
  }
  dispatch_apply(chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,
                                                   0),
                 ^(std::size_t c) {
                   const std::size_t a = c * grain;
                   f(a, std::min(n, a + grain));
                 });
}

}  // namespace

std::vector<std::int32_t>
neighbor_map(const std::vector<std::int32_t>& xyz)
{
  const std::size_t n = xyz.size() / 3;
  std::vector<std::int32_t> nb(n * 27);
  const VoxelHash h(xyz);
  const VoxelHash* hp = &h;
  std::int32_t* out = nb.data();
  const std::int32_t* c = xyz.data();
  parallel_(n, 16384, [=](std::size_t a, std::size_t b) {
    for (std::size_t i = a; i < b; ++i) {
      const int x = c[3 * i], y = c[3 * i + 1], z = c[3 * i + 2];
      std::int32_t* row = out + i * 27;
      for (int t = 0; t < 27; ++t) {
        row[t] = hp->find(x + t / 9 - 1, y + t / 3 % 3 - 1, z + t % 3 - 1);
      }
    }
  });
  return nb;
}

std::vector<std::int32_t>
dense_grid(int res)
{
  std::vector<std::int32_t> v((std::size_t)res * res * res * 3);
  std::size_t i = 0;
  for (int x = 0; x < res; ++x) {
    for (int y = 0; y < res; ++y) {
      for (int z = 0; z < res; ++z) {
        v[i++] = x;
        v[i++] = y;
        v[i++] = z;
      }
    }
  }
  return v;
}

Children
children(const std::vector<std::int32_t>& xyz,
         const std::vector<std::uint8_t>& mask)
{
  Children c;
  const std::size_t n = xyz.size() / 3;
  for (std::size_t i = 0; i < n; ++i) {
    for (int s = 0; s < 8; ++s) {
      if (!mask[i * 8 + (std::size_t)s]) { continue; }
      c.xyz.push_back(2 * xyz[3 * i] + (s & 1));
      c.xyz.push_back(2 * xyz[3 * i + 1] + (s >> 1 & 1));
      c.xyz.push_back(2 * xyz[3 * i + 2] + (s >> 2));
      c.idx.push_back((std::int32_t)i);
      c.sub.push_back(s);
    }
  }
  return c;
}

Children
all_children(const std::vector<std::int32_t>& xyz)
{
  return children(xyz, std::vector<std::uint8_t>(xyz.size() / 3 * 8, 1));
}

std::vector<std::int32_t>
occupied(const float* logits, int res, int ratio)
{
  const int r = res / ratio;
  std::vector<std::int32_t> v;
  for (int x = 0; x < r; ++x) {
    for (int y = 0; y < r; ++y) {
      for (int z = 0; z < r; ++z) {
        bool on = false;
        for (int a = 0; a < ratio && !on; ++a) {
          for (int b = 0; b < ratio && !on; ++b) {
            for (int c = 0; c < ratio && !on; ++c) {
              const std::size_t i =
                  ((std::size_t)(x * ratio + a) * res + (y * ratio + b)) *
                      res + (z * ratio + c);
              on = logits[i] > 0.0f;
            }
          }
        }
        if (on) {
          v.push_back(x);
          v.push_back(y);
          v.push_back(z);
        }
      }
    }
  }
  return v;
}

Mesh
dual_grid_mesh(const std::vector<std::int32_t>& xyz, const float* feats,
               int res)
{
  static const int kEdge[3][4][3] = {
      {{0, 0, 0}, {0, 0, 1}, {0, 1, 1}, {0, 1, 0}},
      {{0, 0, 0}, {1, 0, 0}, {1, 0, 1}, {0, 0, 1}},
      {{0, 0, 0}, {0, 1, 0}, {1, 1, 0}, {1, 0, 0}}};
  const std::size_t n = xyz.size() / 3;
  Mesh m;
  m.positions.resize(n * 3);
  std::vector<float> w(n);
  const float vs = 1.0f / (float)res;
  for (std::size_t i = 0; i < n; ++i) {
    const float* f = feats + i * 7;
    for (int d = 0; d < 3; ++d) {
      const float s = 1.0f / (1.0f + std::exp(-f[d]));
      const float dual = 2.0f * s - 0.5f;
      m.positions[i * 3 + d] = ((float)xyz[i * 3 + d] + dual) * vs - 0.5f;
    }
    // softplus, torch's: x past its threshold (20) passes as itself.
    const float x = f[6];
    w[i] = x > 20.0f ? x : std::log1p(std::exp(x));
  }
  const VoxelHash h(xyz);
  for (std::size_t i = 0; i < n; ++i) {
    for (int a = 0; a < 3; ++a) {
      if (!(feats[i * 7 + 3 + a] > 0.0f)) { continue; }
      std::int32_t q[4];
      bool ok = true;
      for (int k = 0; k < 4 && ok; ++k) {
        q[k] = h.find(xyz[i * 3] + kEdge[a][k][0],
                      xyz[i * 3 + 1] + kEdge[a][k][1],
                      xyz[i * 3 + 2] + kEdge[a][k][2]);
        ok = q[k] >= 0;
      }
      if (!ok) { continue; }
      const float s02 = w[(std::size_t)q[0]] * w[(std::size_t)q[2]];
      const float s13 = w[(std::size_t)q[1]] * w[(std::size_t)q[3]];
      static const int kS1[6] = {0, 1, 2, 0, 2, 3};
      static const int kS2[6] = {0, 1, 3, 3, 1, 2};
      const int* s = s02 > s13 ? kS1 : kS2;
      for (int k = 0; k < 6; ++k) {
        m.indices.push_back((std::uint32_t)q[s[k]]);
      }
    }
  }
  return m;
}

void
compact(Mesh* m, std::vector<std::uint32_t>* kept)
{
  const std::size_t n = m->positions.size() / 3;
  std::vector<std::uint32_t> remap(n, ~0u);
  std::vector<float> pos;
  if (kept != nullptr) { kept->clear(); }
  for (std::uint32_t& i : m->indices) {
    if (remap[i] == ~0u) {
      remap[i] = (std::uint32_t)(pos.size() / 3);
      pos.insert(pos.end(), m->positions.begin() + i * 3,
                 m->positions.begin() + i * 3 + 3);
      if (kept != nullptr) { kept->push_back(i); }
    }
    i = remap[i];
  }
  // Both were grown by appending: held from here to the export at their
  // size, not up to twice it.
  pos.shrink_to_fit();
  m->indices.shrink_to_fit();
  m->positions.swap(pos);
}

std::vector<double>
schedule(int steps, double r)
{
  std::vector<double> t((std::size_t)steps + 1);
  for (int i = 0; i <= steps; ++i) {
    // numpy's linspace: start + i * step, the last point exact.
    double v = i == steps ? 0.0 : 1.0 + (double)i * (-1.0 / steps);
    t[(std::size_t)i] = r * v / (1.0 + (r - 1.0) * v);
  }
  return t;
}

void
guide(const Guidance& g, double t, const float* x_t, float* pos,
      const float* neg, std::size_t n, bool population)
{
  const float s = g.strength;
  const float sm = g.sigma_min;
  const float tf = (float)t;
  const float k = sm + (1.0f - sm) * tf;
  if (g.rescale <= 0.0f) {
    for (std::size_t i = 0; i < n; ++i) {
      pos[i] = s * pos[i] + (1.0f - s) * neg[i];
    }
    return;
  }
  // x0 = (1 - sm) x_t - (sm + (1 - sm) t) pred, for both; their stds.
  double sp = 0, sp2 = 0, sc = 0, sc2 = 0;
  std::vector<float> cfg(n);
  for (std::size_t i = 0; i < n; ++i) {
    cfg[i] = s * pos[i] + (1.0f - s) * neg[i];
    const double xp = (1.0f - sm) * x_t[i] - k * pos[i];
    const double xc = (1.0f - sm) * x_t[i] - k * cfg[i];
    sp += xp; sp2 += xp * xp;
    sc += xc; sc2 += xc * xc;
  }
  const double nn = (double)n;
  const double dof = population ? nn : nn - 1;
  const double stdp = std::sqrt((sp2 - sp * sp / nn) / dof);
  const double stdc = std::sqrt((sc2 - sc * sc / nn) / dof);
  const float ratio = (float)(stdp / stdc);
  for (std::size_t i = 0; i < n; ++i) {
    const float xc = (1.0f - sm) * x_t[i] - k * cfg[i];
    const float x0 = g.rescale * (xc * ratio) + (1.0f - g.rescale) * xc;
    pos[i] = ((1.0f - sm) * x_t[i] - x0) / k;
  }
}

void
euler_step(float* x, const float* v, double t, double t_prev, std::size_t n)
{
  const float d = (float)(t - t_prev);
  for (std::size_t i = 0; i < n; ++i) { x[i] -= d * v[i]; }
}

VoxelSampler::VoxelSampler(const std::vector<std::int32_t>& xyz,
                           std::vector<float> feats, int channels, int res)
  : _feats(std::move(feats)), _c(channels), _res(res)
{
  const std::size_t n = xyz.size() / 3;
  std::size_t cap = 16;
  while (cap < n * 2) { cap <<= 1; }
  _mask = cap - 1;
  _keys.assign(cap, -1);
  _vals.assign(cap, 0);
  for (std::size_t i = 0; i < n; ++i) {
    const std::int64_t k =
        ((std::int64_t)xyz[i * 3] * res + xyz[i * 3 + 1]) * res +
        xyz[i * 3 + 2];
    std::size_t h = (std::size_t)((std::uint64_t)k * 0x9E3779B97F4A7C15ull
                                  >> 20) & _mask;
    while (_keys[h] != -1 && _keys[h] != k) { h = (h + 1) & _mask; }
    _keys[h] = k;
    _vals[h] = (std::uint32_t)i;
  }
}

std::uint32_t
VoxelSampler::find_(std::int64_t k) const
{
  std::size_t h = (std::size_t)((std::uint64_t)k * 0x9E3779B97F4A7C15ull
                                >> 20) & _mask;
  while (true) {
    if (_keys[h] == k) { return _vals[h]; }
    if (_keys[h] == -1) { return ~0u; }
    h = (h + 1) & _mask;
  }
}

std::size_t
VoxelSampler::bytes_for(std::size_t n, int channels)
{
  std::size_t cap = 16;
  while (cap < n * 2) { cap <<= 1; }
  return cap * 12 + n * (std::size_t)channels * 4;
}

std::size_t
VoxelSampler::bytes() const
{
  return _keys.size() * 8 + _vals.size() * 4 + _feats.size() * 4;
}

bool
VoxelSampler::sample(const float* p, float* out) const
{
  float q[3];
  int b[3];
  for (int d = 0; d < 3; ++d) {
    q[d] = (p[d] + 0.5f) * (float)_res;
    b[d] = (int)std::floor(q[d] - 0.5f);
  }
  float wsum = 0.0f;
  for (int c = 0; c < _c; ++c) { out[c] = 0.0f; }
  for (int i = 0; i < 8; ++i) {
    const int x = b[0] + (i & 1), y = b[1] + ((i >> 1) & 1),
              z = b[2] + ((i >> 2) & 1);
    if (x < 0 || x >= _res || y < 0 || y >= _res || z < 0 || z >= _res) {
      continue;
    }
    const std::uint32_t v =
        find_(((std::int64_t)x * _res + y) * _res + z);
    if (v == ~0u) { continue; }
    const float w = (1.0f - std::fabs(q[0] - x - 0.5f)) *
                    (1.0f - std::fabs(q[1] - y - 0.5f)) *
                    (1.0f - std::fabs(q[2] - z - 0.5f));
    wsum += w;
    const float* f = _feats.data() + (std::size_t)v * _c;
    for (int c = 0; c < _c; ++c) { out[c] += w * f[c]; }
  }
  if (wsum <= 0.0f) { return false; }
  const float r = 1.0f / std::max(wsum, 1e-12f);
  for (int c = 0; c < _c; ++c) { out[c] *= r; }
  return true;
}

}  // namespace trellis2
}  // namespace genai
}  // namespace vpipe
