#include "generative-models/depth-anything-3/metal-depth-anything3.h"

#define ACCELERATE_NEW_LAPACK

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/pil-resize.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::RawTensor;

namespace {

constexpr const char* kKey = "da3/";
constexpr int kHd = 64;        // the ViT's head dim
constexpr int kPatch = 14;
constexpr int kNaxBq = 64, kNaxBk = 32;
constexpr float kLnEps = 1e-6f;      // the ViT's own norms
constexpr float kLnEpsHead = 1e-5f;  // nn.LayerNorm's default

int
sage_min_rows_()
{
  if (const char* e = std::getenv("VPIPE_DA3_SAGE_MIN_ROWS")) {
    return std::max(1, std::atoi(e));
  }
  return 2048;
}

struct SteelAttnParams {
  int B, H, D;
  int qL, kL;
  int gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

// ---- the safetensors header ----------------------------------------------

struct TensorShape {
  std::string dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t numel() const
  {
    std::uint64_t n = 1;
    for (auto d : shape) { n *= (std::uint64_t)d; }
    return n;
  }
};
using Header = std::vector<std::pair<std::string, TensorShape>>;

bool
fail_(std::string* err, const std::string& m)
{
  if (err != nullptr) { *err = m; }
  return false;
}

// torch.linspace(a, b, n)[i] in f32: the first half from a, the second
// from b.
float
da3_linspace_host_(float a, float b, int n, int i)
{
  if (n == 1) { return a; }
  const float step = (b - a) / (float)(n - 1);
  return i < n / 2 ? a + step * (float)i : b - step * (float)(n - 1 - i);
}

bool
read_header_(const std::string& dir, Header* out, std::string* err)
{
  const fs::path p = fs::path(dir) / "model.safetensors";
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    return fail_(err, fmt("depth-anything-3: no model.safetensors under "
                          "'{}'", dir)());
  }
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64u << 20)) {
    return fail_(err, "depth-anything-3: a bad safetensors header");
  }
  std::string js(n, '\0');
  in.read(js.data(), (std::streamsize)n);
  const FlexData fd = FlexData::from_json(js);
  if (!fd.is_object()) {
    return fail_(err, "depth-anything-3: a bad safetensors header");
  }
  for (const auto& [k, v] : fd.as_object()) {
    if (k == "__metadata__" || !v.is_object()) { continue; }
    const auto o = v.as_object();
    TensorShape t;
    if (o.contains("dtype")) {
      const FlexData d = o.at("dtype");
      t.dtype = std::string(d.as_string(""));
    }
    if (o.contains("shape")) {
      const FlexData sh = o.at("shape");
      if (sh.is_array()) {
        for (const auto& d : sh.as_array()) {
          t.shape.push_back((std::int64_t)d.as_real(0));
        }
      }
    }
    out->emplace_back(std::string(k), std::move(t));
  }
  return true;
}

std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

bool
ends_(const std::string& s, const char* t)
{
  const std::size_t l = std::strlen(t);
  return s.size() >= l && s.compare(s.size() - l, l, t) == 0;
}

bool
has_(const std::string& s, const char* t)
{
  return s.find(t) != std::string::npos;
}

// A backbone block's projection: what an int8 tier holds in its layout.
bool
block_proj_(const std::string& k)
{
  if (!has_(k, "backbone.pretrained.blocks.")) { return false; }
  return ends_(k, ".attn.qkv.weight") || ends_(k, ".attn.proj.weight") ||
         ends_(k, ".mlp.fc1.weight") || ends_(k, ".mlp.fc2.weight") ||
         ends_(k, ".mlp.w12.weight") || ends_(k, ".mlp.w3.weight");
}

// How a load holds each tensor of the file. kSkip: the depth head's ray
// branch (never run); kHost: f32 on the host (the camera decoder, the
// pose MLP, the position table); kF32: an f32 device buffer (norms, layer
// scales, tokens, the heads' last 1x1, the Gaussian head's first conv);
// kConvT: a transposed conv's GEMM weight (f16) / its bias once per
// kernel pixel; kF16: f16 on the device.
enum class Held : int { kSkip, kHost, kF32, kConvT, kF16 };

Held
held_of_(const std::string& k)
{
  if (has_(k, "_aux")) { return Held::kSkip; }
  if (has_(k, "cam_dec.") || has_(k, "cam_enc.pose_branch.") ||
      ends_(k, "backbone.pretrained.pos_embed")) {
    return Held::kHost;
  }
  if (has_(k, ".norm1.") || has_(k, ".norm2.") || has_(k, ".q_norm.") ||
      has_(k, ".k_norm.") || ends_(k, ".gamma") || ends_(k, "cls_token") ||
      ends_(k, "camera_token") || has_(k, "backbone.pretrained.norm.") ||
      has_(k, "head.norm.") || has_(k, "cam_enc.token_norm.") ||
      has_(k, "cam_enc.trunk_norm.") || has_(k, "output_conv2.2.") ||
      has_(k, "images_merger.0.") || has_(k, "input_merger.0.") ||
      ends_(k, "temporal_embed")) {
    return Held::kF32;
  }
  if (has_(k, "resize_layers.0.") || has_(k, "resize_layers.1.")) {
    return Held::kConvT;
  }
  return Held::kF16;
}

// What one tensor is held as, in bytes (a device buffer rounded to its
// pages; the host's as is).
std::uint64_t
held_bytes_(const std::string& k, const TensorShape& t, int tier)
{
  const std::uint64_t n = t.numel();
  if (block_proj_(k) && t.shape.size() == 2 &&
      relayvsr::held_group((int)t.shape[1], tier) != 0) {
    return dev_bytes_(relayvsr::proj_bytes((int)t.shape[0],
                                           (int)t.shape[1], tier));
  }
  switch (held_of_(k)) {
    case Held::kSkip: return 0;
    case Held::kHost: return n * 4u;
    case Held::kF32:  return dev_bytes_(n * 4u);
    case Held::kConvT: {
      if (ends_(k, ".bias")) {
        const std::uint64_t s = has_(k, "resize_layers.0.") ? 4u : 2u;
        return dev_bytes_(n * s * s * 2u);
      }
      return dev_bytes_(n * 2u);
    }
    default: return dev_bytes_(n * 2u);
  }
}

// ---- small host math ------------------------------------------------------

float
gelu_(float x)
{
  return 0.5f * x * (1.0f + std::erf(x * 0.70710678118654752f));
}

float
sigmoid_(float x)
{
  return 1.0f / (1.0f + std::exp(-x));
}

// y[M, N] = x[M, K] W[N, K]^T + b, f32 (Accelerate).
void
linear_(const float* x, int M, int K, const std::vector<float>& W,
        const std::vector<float>& b, int N, float* y)
{
  for (int m = 0; m < M; ++m) {
    std::copy(b.begin(), b.end(), y + (std::size_t)m * N);
  }
  cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, x, K,
              W.data(), K, 1.0f, y, N);
}

using M4 = std::array<double, 16>;

M4
mat4_(const std::array<float, 16>& a)
{
  M4 m;
  for (int i = 0; i < 16; ++i) { m[i] = a[i]; }
  return m;
}

M4
mul4_(const M4& a, const M4& b)
{
  M4 c{};
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      double s = 0;
      for (int k = 0; k < 4; ++k) { s += a[i * 4 + k] * b[k * 4 + j]; }
      c[i * 4 + j] = s;
    }
  }
  return c;
}

// affine_inverse: [R^T | -R^T t; last row kept].
M4
affine_inv_(const M4& a)
{
  M4 r{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) { r[i * 4 + j] = a[j * 4 + i]; }
    double s = 0;
    for (int k = 0; k < 3; ++k) { s += a[k * 4 + i] * a[k * 4 + 3]; }
    r[i * 4 + 3] = -s;
  }
  for (int j = 0; j < 4; ++j) { r[12 + j] = a[12 + j]; }
  return r;
}

// The reference's quat_to_mat: (i, j, k, r) scalar last.
void
quat_to_mat_(const float q[4], float R[9])
{
  const float i = q[0], j = q[1], k = q[2], r = q[3];
  const float two_s = 2.0f / (i * i + j * j + k * k + r * r);
  R[0] = 1 - two_s * (j * j + k * k);
  R[1] = two_s * (i * j - k * r);
  R[2] = two_s * (i * k + j * r);
  R[3] = two_s * (i * j + k * r);
  R[4] = 1 - two_s * (i * i + k * k);
  R[5] = two_s * (j * k - i * r);
  R[6] = two_s * (i * k - j * r);
  R[7] = two_s * (j * k + i * r);
  R[8] = 1 - two_s * (i * i + j * j);
}

// The reference's mat_to_quat: (i, j, k, r), r >= 0 (standardized).
void
mat_to_quat_(const float m[9], float q[4])
{
  const float m00 = m[0], m01 = m[1], m02 = m[2], m10 = m[3], m11 = m[4],
              m12 = m[5], m20 = m[6], m21 = m[7], m22 = m[8];
  const float a[4] = {1.0f + m00 + m11 + m22, 1.0f + m00 - m11 - m22,
                      1.0f - m00 + m11 - m22, 1.0f - m00 - m11 + m22};
  float qa[4];
  for (int i = 0; i < 4; ++i) { qa[i] = a[i] > 0 ? std::sqrt(a[i]) : 0.0f; }
  const float c[4][4] = {
      {qa[0] * qa[0], m21 - m12, m02 - m20, m10 - m01},
      {m21 - m12, qa[1] * qa[1], m10 + m01, m02 + m20},
      {m02 - m20, m10 + m01, qa[2] * qa[2], m12 + m21},
      {m10 - m01, m20 + m02, m21 + m12, qa[3] * qa[3]},
  };
  int best = 0;
  for (int i = 1; i < 4; ++i) {
    if (qa[i] > qa[best]) { best = i; }
  }
  const float d = 2.0f * std::max(qa[best], 0.1f);
  // (r, i, j, k) -> (i, j, k, r)
  float o[4] = {c[best][1] / d, c[best][2] / d, c[best][3] / d,
                c[best][0] / d};
  if (o[3] < 0) {
    for (float& v : o) { v = -v; }
  }
  std::copy(o, o + 4, q);
}

// e3nn's degree-2 real spherical harmonics (component normalization; the
// common factor does not change a representation matrix).
void
sh2_(const double v[3], double y[5])
{
  const double x = v[0], yy = v[1], z = v[2];
  const double s15 = std::sqrt(15.0), s5 = std::sqrt(5.0);
  y[0] = s15 * x * z;
  y[1] = s15 * x * yy;
  y[2] = s5 * (yy * yy - 0.5 * (x * x + z * z));
  y[3] = s15 * yy * z;
  y[4] = 0.5 * s15 * (z * z - x * x);
}

bool
invert_(double* a, int n)
{
  // Gauss-Jordan with partial pivoting, n <= 5.
  double m[5][10];
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      m[i][j] = a[i * n + j];
      m[i][n + j] = i == j ? 1.0 : 0.0;
    }
  }
  for (int c = 0; c < n; ++c) {
    int p = c;
    for (int r = c + 1; r < n; ++r) {
      if (std::fabs(m[r][c]) > std::fabs(m[p][c])) { p = r; }
    }
    if (std::fabs(m[p][c]) < 1e-300) { return false; }
    for (int j = 0; j < 2 * n; ++j) { std::swap(m[c][j], m[p][j]); }
    const double d = m[c][c];
    for (int j = 0; j < 2 * n; ++j) { m[c][j] /= d; }
    for (int r = 0; r < n; ++r) {
      if (r == c) { continue; }
      const double f = m[r][c];
      for (int j = 0; j < 2 * n; ++j) { m[r][j] -= f * m[c][j]; }
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) { a[i * n + j] = m[i][n + j]; }
  }
  return true;
}

// Bicubic coefficients of torch (A = -0.75).
void
cubic_coeffs_(double t, double c[4])
{
  const double A = -0.75;
  auto c1 = [&](double x) { return ((A + 2) * x - (A + 3)) * x * x + 1; };
  auto c2 = [&](double x) {
    return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A;
  };
  c[0] = c2(t + 1);
  c[1] = c1(t);
  c[2] = c1(1 - t);
  c[3] = c2(2 - t);
}

}  // namespace

// ---- configuration --------------------------------------------------------

bool
DepthAnything3Params::from_flex(const FlexData& cfg,
                                DepthAnything3Params* out, std::string* err)
{
  DepthAnything3Params p;
  if (cfg.is_null()) {
    *out = p;
    return true;
  }
  if (!cfg.is_object()) {
    return fail_(err, "depth-anything-3: the model config is not an object");
  }
  auto o = cfg.as_object();
  auto num = [&](const char* k, double lo, double hi, double* v) {
    if (!o.contains(k)) { return true; }
    const FlexData x = o.at(k);
    if (!x.is_int() && !x.is_uint() && !x.is_real()) {
      return fail_(err, fmt("depth-anything-3: '{}' is not a number", k)());
    }
    const double d = x.as_real(0.0);
    if (!(d >= lo && d <= hi)) {
      return fail_(err, fmt("depth-anything-3: '{}' must be in [{}, {}], "
                            "got {}", k, lo, hi, d)());
    }
    *v = d;
    return true;
  };
  auto whole = [&](const char* k, int lo, int hi, int* v) {
    double d = *v;
    if (!num(k, lo, hi, &d)) { return false; }
    if (d != std::floor(d)) {
      return fail_(err, fmt("depth-anything-3: '{}' is a whole number",
                            k)());
    }
    *v = (int)d;
    return true;
  };
  auto str = [&](const char* k, std::string* v,
                 std::initializer_list<const char*> allowed) {
    if (!o.contains(k)) { return true; }
    const FlexData x = o.at(k);
    if (!x.is_string()) {
      return fail_(err, fmt("depth-anything-3: '{}' is not a string", k)());
    }
    const std::string s(x.as_string());
    for (const char* a : allowed) {
      if (s == a) {
        *v = s;
        return true;
      }
    }
    std::string list;
    for (const char* a : allowed) { list += (list.empty() ? "" : ", ") +
                                            std::string(a); }
    return fail_(err, fmt("depth-anything-3: '{}' is one of {}; got '{}'",
                          k, list, s)());
  };
  auto flag = [&](const char* k, bool* v) {
    if (!o.contains(k)) { return true; }
    const FlexData x = o.at(k);
    if (!x.is_bool()) {
      return fail_(err, fmt("depth-anything-3: '{}' is true or false",
                            k)());
    }
    *v = x.as_bool();
    return true;
  };
  if (!whole("process_res", 140, 2016, &p.process_res) ||
      !str("process_res_method", &p.process_res_method,
           {"upper_bound_resize", "upper_bound_crop", "lower_bound_resize",
            "lower_bound_crop"}) ||
      !str("ref_view_strategy", &p.ref_view_strategy,
           {"saddle_balanced", "saddle_sim_range", "first", "middle"}) ||
      !whole("sh_degree", 0, 3, &p.sh_degree) ||
      !flag("prune_border", &p.prune_border) ||
      !num("depth_percentile", 0.01, 1.0, &p.depth_percentile) ||
      !whole("views_interval", 1, 1024, &p.views_interval) ||
      !flag("use_cameras", &p.use_cameras) ||
      !whole("window", 1, 256, &p.window) ||
      !whole("overlap", 0, 255, &p.overlap)) {
    return false;
  }
  // Under half the window: a frame shared with the clip before is then
  // never held again for the clip after (its depth already cross-faded,
  // its camera not).
  if (p.window > 1 && 2 * p.overlap >= p.window) {
    return fail_(err, fmt("depth-anything-3: overlap {} must be under half "
                          "the window {}", p.overlap, p.window)());
  }
  if (p.window == 1) { p.overlap = 0; }
  *out = p;
  return true;
}

bool
NoPo4DParams::from_flex(const FlexData& cfg, NoPo4DParams* out,
                        std::string* err)
{
  NoPo4DParams p;
  if (cfg.is_null()) {
    *out = p;
    return true;
  }
  if (!cfg.is_object()) {
    return fail_(err, "nopo4d: the model config is not an object");
  }
  // The resize keys as Depth Anything 3's, at NoPo4D's default.
  {
    FlexData r = FlexData::make_object();
    auto ro = r.as_object();
    ro.insert_or_assign("process_res", FlexData::make_int(p.process_res));
    for (const char* k : {"process_res", "process_res_method"}) {
      if (cfg.as_object().contains(k)) {
        ro.insert_or_assign(k, cfg.as_object().at(k));
      }
    }
    DepthAnything3Params d;
    std::string e;
    if (!DepthAnything3Params::from_flex(r, &d, &e)) {
      return fail_(err, "nopo4d: " + e.substr(e.find(':') + 2));
    }
    p.process_res = d.process_res;
    p.process_res_method = d.process_res_method;
  }
  auto o = cfg.as_object();
  auto number = [&](const char* k, double lo, double hi, double* v) {
    if (!o.contains(k)) { return true; }
    const FlexData x = o.at(k);
    if (!x.is_int() && !x.is_uint() && !x.is_real()) {
      return fail_(err, fmt("nopo4d: '{}' is not a number", k)());
    }
    const double d = x.as_real(0.0);
    if (!(d >= lo && d <= hi)) {
      return fail_(err, fmt("nopo4d: '{}' must be in [{}, {}], got {}", k,
                            lo, hi, d)());
    }
    *v = d;
    return true;
  };
  double cams = p.cameras, deg = p.sh_degree;
  if (!number("cameras", 1, 64, &cams) ||
      !number("voxel_size", 0, 1, &p.voxel_size) ||
      !number("sh_degree", 0, 1, &deg)) {
    return false;
  }
  if (cams != std::floor(cams) || deg != std::floor(deg)) {
    return fail_(err, "nopo4d: 'cameras' and 'sh_degree' are whole numbers");
  }
  p.cameras = (int)cams;
  p.sh_degree = (int)deg;
  if (o.contains("still")) {
    if (!o.at("still").is_bool()) {
      return fail_(err, "nopo4d: 'still' is true or false");
    }
    p.still = o.at("still").as_bool();
  }
  if (o.contains("timestamps")) {
    const FlexData t = o.at("timestamps");
    if (!t.is_array()) {
      return fail_(err, "nopo4d: 'timestamps' is a list of numbers");
    }
    for (const auto& x : t.as_array()) {
      if (!x.is_int() && !x.is_uint() && !x.is_real()) {
        return fail_(err, "nopo4d: 'timestamps' is a list of numbers");
      }
      const double v = x.as_real(0.0);
      if (!(v >= 0.0 && v <= 1.0)) {
        return fail_(err, fmt("nopo4d: a timestamp is 0 .. 1, got {}",
                              v)());
      }
      p.timestamps.push_back(v);
    }
    if (p.still && !p.timestamps.empty()) {
      return fail_(err, "nopo4d: 'still' and 'timestamps' together");
    }
  }
  *out = p;
  return true;
}

DepthAnything3Params
NoPo4DParams::resize() const
{
  DepthAnything3Params d;
  d.process_res = process_res;
  d.process_res_method = process_res_method;
  return d;
}

bool
NoPo4DParams::times(int views, std::vector<float>* out,
                    std::string* err) const
{
  out->clear();
  if (still) { return true; }
  if (views % cameras != 0) {
    return fail_(err, fmt("nopo4d: {} views are not {} cameras' frames "
                          "(views come camera-major: cameras x frames)",
                          views, cameras)());
  }
  if (!timestamps.empty()) {
    if ((int)timestamps.size() != views) {
      return fail_(err, fmt("nopo4d: {} timestamps for {} views",
                            timestamps.size(), views)());
    }
    for (double t : timestamps) { out->push_back((float)t); }
    return true;
  }
  // torch.linspace(0, 1, F) repeated for each camera, in f32 as torch.
  const int F = views / cameras;
  for (int c = 0; c < cameras; ++c) {
    for (int f = 0; f < F; ++f) {
      out->push_back(da3_linspace_host_(0.0f, 1.0f, F, f));
    }
  }
  return true;
}

void
DepthAnything3Params::processed_size(int h, int w, int* ph, int* pw) const
{
  // The reference's InputProcessor: Python's round of the scaled sides,
  // then the nearest multiple of 14 (a tie up) or the floor (crop).
  const bool upper = process_res_method.rfind("upper", 0) == 0;
  const int edge = upper ? std::max(w, h) : std::min(w, h);
  int nw = w, nh = h;
  if (edge != process_res) {
    const double s = (double)process_res / (double)edge;
    nw = std::max(1, (int)std::nearbyint(w * s));
    nh = std::max(1, (int)std::nearbyint(h * s));
  }
  const bool crop = ends_(process_res_method, "crop");
  auto fit = [&](int x) {
    const int down = x / kPatch * kPatch;
    if (crop) { return std::max(down, kPatch); }
    const int up = down + kPatch;
    return std::max(std::abs(up - x) <= std::abs(x - down) ? up : down,
                    kPatch);
  };
  *ph = fit(nh);
  *pw = fit(nw);
}

bool
DepthAnything3Params::crops() const
{
  return ends_(process_res_method, "crop");
}

void
DepthAnything3Params::prepare(const std::uint8_t* rgb, int h, int w,
                              std::vector<std::uint8_t>* out,
                              float tr[4]) const
{
  int ph = 0, pw = 0;
  processed_size(h, w, &ph, &pw);
  int rh = ph, rw = pw;
  if (crops()) {
    // The bounded size before the crop.
    const bool upper = process_res_method.rfind("upper", 0) == 0;
    const int edge = upper ? std::max(w, h) : std::min(w, h);
    rh = h;
    rw = w;
    if (edge != process_res) {
      const double s = (double)process_res / (double)edge;
      rw = std::max(1, (int)std::nearbyint(w * s));
      rh = std::max(1, (int)std::nearbyint(h * s));
    }
  }
  const std::size_t hw = (std::size_t)h * w;
  std::vector<std::uint8_t> big;
  const std::uint8_t* src = rgb;
  if (rh != h || rw != w) {
    big.resize((std::size_t)3 * rh * rw);
    genai::pil_resize_u8(rgb, 3, h, w, big.data(), rh, rw,
                         genai::PilFilter::kBicubic);
    src = big.data();
  }
  const int top = (rh - ph) / 2, left = (rw - pw) / 2;
  out->resize((std::size_t)3 * ph * pw);
  if (top == 0 && left == 0 && rh == ph && rw == pw) {
    std::copy(src, src + (rh == h && rw == w ? 3 * hw : big.size()),
              out->begin());
  } else {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < ph; ++y) {
        std::copy_n(src + ((std::size_t)c * rh + top + y) * rw + left, pw,
                    out->data() + ((std::size_t)c * ph + y) * pw);
      }
    }
  }
  tr[0] = (float)rw / (float)w;
  tr[1] = (float)rh / (float)h;
  tr[2] = (float)left;
  tr[3] = (float)top;
}

bool
MetalDepthAnything3::recognizes(const std::string& path)
{
  std::error_code ec;
  if (!fs::is_regular_file(fs::path(path) / "model.safetensors", ec)) {
    return false;
  }
  std::ifstream in(fs::path(path) / "config.json");
  if (!in) { return false; }
  std::stringstream ss;
  ss << in.rdbuf();
  const FlexData root = FlexData::from_json(ss.str());
  if (!root.is_object() || !root.as_object().contains("config")) {
    return false;
  }
  const FlexData c = root.as_object().at("config");
  if (!c.is_object()) { return false; }
  const auto co = c.as_object();
  if (co.contains("anyview")) { return true; }
  if (!co.contains("net") || !co.at("net").is_object()) { return false; }
  const FlexData net = co.at("net");
  if (!net.as_object().contains("name")) { return false; }
  const std::string n(net.as_object().at("name").as_string(""));
  return n == "vits" || n == "vitb" || n == "vitl" || n == "vitg";
}

namespace {

// A folder's config.json, parsed (null where there is none or it is not
// JSON).
FlexData
dir_config_(const std::string& dir)
{
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) { return FlexData(); }
  std::stringstream ss;
  ss << in.rdbuf();
  return FlexData::from_json(ss.str());
}

const FlexData*
child_(const FlexData& o, const char* k, FlexData* hold)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return nullptr; }
  *hold = o.as_object().at(k);
  return hold;
}

// NoPo4D's config.json: {encoder_cfg: {name: nopo4d, backbone: {name:
// da3, backbone_checkpoint_name, intermediate_layer_idx, ...},
// gaussian_adapter, gaussian_head, motion_encoder}, decoder_cfg}.
bool
nopo4d_config_(const FlexData& root, MetalDepthAnything3::Config* out,
               std::string* err)
{
  FlexData e, bb, ga, gh, me, tmp;
  if (child_(root, "encoder_cfg", &e) == nullptr ||
      child_(e, "backbone", &bb) == nullptr) {
    return fail_(err, "nopo4d: config.json has no encoder_cfg.backbone");
  }
  auto str = [&](const FlexData& o, const char* k) {
    return child_(o, k, &tmp) != nullptr ? std::string(tmp.as_string(""))
                                         : std::string();
  };
  auto num = [&](const FlexData& o, const char* k, double d) {
    return child_(o, k, &tmp) != nullptr ? tmp.as_real(d) : d;
  };
  auto flag = [&](const FlexData& o, const char* k, bool d) {
    return child_(o, k, &tmp) != nullptr ? tmp.as_bool(d) : d;
  };
  if (str(e, "name") != "nopo4d" || str(bb, "name") != "da3") {
    return fail_(err, "nopo4d: not a NoPo4D encoder on a DA3 backbone");
  }
  // The backbone the release fine-tunes: DA3-LARGE(-1.1)'s ViT, DualDPT
  // depth head and camera encoder / decoder.
  const std::string ck = str(bb, "backbone_checkpoint_name");
  if (ck != "da3-large-1.1" && ck != "da3-large") {
    return fail_(err, fmt("nopo4d: the '{}' backbone is not supported "
                          "(DA3-LARGE's only)", ck)());
  }
  MetalDepthAnything3::Config c;
  c.net = "vitl";
  c.dim = 1024;
  c.depth = 24;
  c.heads = 16;
  c.ffn = 4096;
  c.alt_start = 8;
  c.qknorm_start = 8;
  c.rope_start = 8;
  c.cat_token = true;
  c.taps = {11, 15, 19, 23};
  if (child_(bb, "intermediate_layer_idx", &tmp) != nullptr &&
      tmp.is_array() && tmp.as_array().size() == 4) {
    const FlexData il = tmp;
    for (int i = 0; i < 4; ++i) {
      c.taps[i] = (int)il.as_array().at((std::size_t)i).as_int(0);
    }
  }
  c.head = MetalDepthAnything3::Config::Head::kDualDpt;
  c.head_in = 2048;
  c.head_out = 2;
  c.features = 256;
  c.reasm = {256, 512, 1024, 1024};
  c.cam_enc = true;
  c.cam_dec = true;
  c.gs = false;
  c.nopo4d = true;
  c.time_token = flag(bb, "backbone_temporal_encoding", true);
  if (child_(e, "gaussian_adapter", &ga) == nullptr) {
    return fail_(err, "nopo4d: config.json has no gaussian_adapter");
  }
  if (!flag(ga, "is_4d", true) || !flag(ga, "use_opacity_sh", true) ||
      num(ga, "max_dxyz", 0) != 0 || num(ga, "min_dxyz", 0) != 0) {
    return fail_(err, "nopo4d: a static adapter, one without an opacity "
                      "SH or one with a position residual is not "
                      "supported");
  }
  c.sh_degree = (int)num(ga, "sh_degree", 1);
  c.scale_min = (float)num(ga, "gaussian_scale_min", 0.5);
  c.scale_max = (float)num(ga, "gaussian_scale_max", 15.0);
  if (c.sh_degree < 0 || c.sh_degree > 3) {
    return fail_(err, "nopo4d: an SH degree past 3");
  }
  if (child_(e, "gaussian_head", &gh) != nullptr) {
    if ((int)num(gh, "dim_in", 2048) != 2048 ||
        (int)num(gh, "feature_dim", 256) != 256 ||
        (int)num(gh, "patch_size", 14) != 14) {
      return fail_(err, "nopo4d: an unexpected Gaussian head");
    }
    c.voxel_size = flag(gh, "use_voxelization", false)
                       ? (float)num(gh, "voxel_size", 0.002)
                       : 0.0f;
  }
  c.motion_dim = 2048;
  c.motion_ffn = 8192;
  if (child_(e, "motion_encoder", &me) != nullptr) {
    c.motion_heads = (int)num(me, "num_heads", 16);
    c.motion_blocks = (int)num(me, "num_layers", 1);
    c.motion_ffn = (int)(2048 * num(me, "mlp_ratio", 4.0));
    if (str(me, "velocity_space") != "camera" ||
        flag(me, "skip_motion_branch", false) ||
        !flag(me, "use_motion_prob", true)) {
      return fail_(err, "nopo4d: a world-space velocity, a skipped motion "
                        "branch or no motion probability is not "
                        "supported");
    }
  }
  if (2048 % c.motion_heads != 0 || 2048 / c.motion_heads != 128 ||
      c.motion_blocks < 1 || c.motion_blocks > 8) {
    return fail_(err, "nopo4d: an unexpected motion encoder");
  }
  *out = c;
  return true;
}

}  // namespace

bool
MetalDepthAnything3::recognizes_nopo4d(const std::string& path)
{
  std::error_code ec;
  if (!fs::is_regular_file(fs::path(path) / "model.safetensors", ec)) {
    return false;
  }
  const FlexData root = dir_config_(path);
  FlexData e, tmp;
  return child_(root, "encoder_cfg", &e) != nullptr &&
         child_(e, "name", &tmp) != nullptr &&
         std::string(tmp.as_string("")) == "nopo4d";
}

bool
MetalDepthAnything3::config_from_dir(const std::string& dir, Config* out,
                                     std::string* err)
{
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) {
    return fail_(err, fmt("depth-anything-3: no config.json under '{}'",
                          dir)());
  }
  std::stringstream ss;
  ss << in.rdbuf();
  const FlexData root = FlexData::from_json(ss.str());
  if (root.is_object() && root.as_object().contains("encoder_cfg")) {
    return nopo4d_config_(root, out, err);
  }
  if (!root.is_object() || !root.as_object().contains("config")) {
    return fail_(err, "depth-anything-3: config.json has no 'config'");
  }
  const FlexData c = root.as_object().at("config");
  if (!c.is_object()) {
    return fail_(err, "depth-anything-3: a bad config.json");
  }
  const auto co = c.as_object();
  if (co.contains("anyview") || co.contains("metric")) {
    return fail_(err, "depth-anything-3: a nested model (any-view + "
                      "metric in one file) is not supported; load "
                      "DA3-GIANT and DA3METRIC-LARGE apart");
  }
  if (!co.contains("net") || !co.contains("head")) {
    return fail_(err, "depth-anything-3: config.json has no net / head");
  }
  Config cfg;
  const FlexData net = co.at("net");
  const auto no = net.as_object();
  auto str = [](const FlexData& o, const char* k) {
    if (!o.is_object() || !o.as_object().contains(k)) {
      return std::string();
    }
    const FlexData v = o.as_object().at(k);
    return std::string(v.as_string(""));
  };
  auto num = [](const FlexData& o, const char* k, double d) {
    if (!o.is_object() || !o.as_object().contains(k)) { return d; }
    return o.as_object().at(k).as_real(d);
  };
  cfg.net = str(net, "name");
  if (cfg.net == "vits") {
    cfg.dim = 384, cfg.depth = 12;
  } else if (cfg.net == "vitb") {
    cfg.dim = 768, cfg.depth = 12;
  } else if (cfg.net == "vitl") {
    cfg.dim = 1024, cfg.depth = 24;
  } else if (cfg.net == "vitg") {
    cfg.dim = 1536, cfg.depth = 40, cfg.swiglu = true;
  } else {
    return fail_(err, fmt("depth-anything-3: unknown backbone '{}'",
                          cfg.net)());
  }
  cfg.heads = cfg.dim / kHd;
  cfg.ffn = cfg.swiglu ? ((int)(cfg.dim * 4 * 2 / 3) + 7) / 8 * 8
                       : cfg.dim * 4;
  if (no.contains("out_layers")) {
    const FlexData ol = no.at("out_layers");
    if (!ol.is_array() || ol.as_array().size() != 4) {
      return fail_(err, "depth-anything-3: out_layers is not four layers");
    }
    for (int i = 0; i < 4; ++i) {
      cfg.taps[i] = (int)ol.as_array().at((std::size_t)i).as_int(0);
    }
  }
  cfg.alt_start = (int)num(net, "alt_start", -1);
  cfg.qknorm_start = (int)num(net, "qknorm_start", -1);
  cfg.rope_start = (int)num(net, "rope_start", -1);
  cfg.cat_token = !no.contains("cat_token") ||
                  no.at("cat_token").as_bool(true);
  const FlexData head = co.at("head");
  std::string hname;
  if (head.is_object() && head.as_object().contains("__object__")) {
    hname = str(head.as_object().at("__object__"), "name");
  }
  auto flag = [](const FlexData& o, const char* k, bool d) {
    if (!o.is_object() || !o.as_object().contains(k)) { return d; }
    return o.as_object().at(k).as_bool(d);
  };
  if (hname == "DualDPT") {
    cfg.head = Config::Head::kDualDpt;
    cfg.head_out = (int)num(head, "output_dim", 2);
  } else if (hname == "DPT") {
    // The mono / metric models' head (dpt.py): no tap norm unless asked,
    // no position embedding unless asked, a sky branch by default.
    cfg.head = Config::Head::kDpt;
    cfg.head_out = (int)num(head, "output_dim", 1);
    cfg.head_norm = str(head, "norm_type") == "layer";
    cfg.head_pos = flag(head, "pos_embed", false);
    cfg.sky = flag(head, "use_sky_head", true);
    const std::string act = str(head, "activation");
    const std::string sact = str(head, "sky_activation");
    if ((!act.empty() && act != "exp") || (!sact.empty() && sact != "relu") ||
        flag(head, "use_ln_for_heads", false) ||
        (int)num(head, "down_ratio", 1) != 1 || cfg.head_out != 1) {
      return fail_(err, "depth-anything-3: a DPT head other than the mono "
                        "/ metric models' (one channel, exp, a ReLU sky)");
    }
    const std::string mn = str(root, "model_name");
    cfg.metric = mn.find("metric") != std::string::npos;
  } else {
    return fail_(err, fmt("depth-anything-3: the '{}' head is not "
                          "supported", hname)());
  }
  cfg.head_in = (int)num(head, "dim_in", 0);
  cfg.features = (int)num(head, "features", 256);
  if (head.as_object().contains("out_channels")) {
    const FlexData oc = head.as_object().at("out_channels");
    for (int i = 0; i < 4 && oc.is_array(); ++i) {
      cfg.reasm[i] = (int)oc.as_array().at((std::size_t)i).as_int(0);
    }
  }
  cfg.cam_enc = co.contains("cam_enc");
  cfg.cam_dec = co.contains("cam_dec");
  if (co.contains("gs_head") && co.contains("gs_adapter")) {
    const FlexData ga = co.at("gs_adapter");
    cfg.gs = true;
    cfg.gs_out = (int)num(co.at("gs_head"), "output_dim", 38);
    cfg.sh_degree = (int)num(ga, "sh_degree", 0);
    cfg.offset_depth = ga.as_object().contains("pred_offset_depth") &&
                       ga.as_object().at("pred_offset_depth").as_bool(false);
    cfg.offset_xy = !ga.as_object().contains("pred_offset_xy") ||
                    ga.as_object().at("pred_offset_xy").as_bool(true);
    cfg.scale_min = (float)num(ga, "gaussian_scale_min", 1e-5);
    cfg.scale_max = (float)num(ga, "gaussian_scale_max", 30.0);
    if (ga.as_object().contains("pred_color") &&
        ga.as_object().at("pred_color").as_bool(false)) {
      return fail_(err, "depth-anything-3: a Gaussian adapter predicting "
                        "colours is not supported");
    }
    const int d_sh = (cfg.sh_degree + 1) * (cfg.sh_degree + 1);
    const int din = (cfg.offset_xy ? 2 : 0) + 7 + 3 * d_sh +
                    (cfg.offset_depth ? 1 : 0);
    if (cfg.gs_out != din + 1 || cfg.sh_degree > 2) {
      return fail_(err, "depth-anything-3: the Gaussian head's width does "
                        "not match its adapter");
    }
  }
  const int need = cfg.cat_token ? 2 * cfg.dim : cfg.dim;
  if (cfg.head_in != need || cfg.taps[3] >= cfg.depth ||
      (cfg.head == Config::Head::kDualDpt && cfg.alt_start < 2) ||
      (cfg.head == Config::Head::kDpt &&
       (cfg.alt_start >= 0 || cfg.cam_dec || cfg.gs)) ||
      cfg.features % 32 != 0) {
    return fail_(err, "depth-anything-3: an unexpected configuration");
  }
  *out = cfg;
  return true;
}

bool
MetalDepthAnything3::ref_strategy_from(const std::string& s,
                                       RefStrategy* out)
{
  if (s.empty() || s == "saddle_balanced") {
    *out = RefStrategy::kSaddleBalanced;
  } else if (s == "saddle_sim_range") {
    *out = RefStrategy::kSaddleSimRange;
  } else if (s == "first") {
    *out = RefStrategy::kFirst;
  } else if (s == "middle") {
    *out = RefStrategy::kMiddle;
  } else {
    return false;
  }
  return true;
}

// ---- memory ---------------------------------------------------------------

namespace {

// A NoPo4D tensor's name as the DA3 part it is (its own heads keep
// theirs: their norms and last 1x1 read as a head's), so one table holds.
std::string
da3_name_(const std::string& k)
{
  static const std::pair<const char*, const char*> kMap[] = {
      {"encoder.backbone._aggregator.pretrained.", "backbone.pretrained."},
      {"encoder.backbone._depth_head.", "head."},
      {"encoder.backbone._camera_head.", "cam_dec."},
      {"encoder.backbone._camera_enc.", "cam_enc."},
  };
  for (const auto& [from, to] : kMap) {
    const std::size_t n = std::strlen(from);
    if (k.compare(0, n, from) == 0) { return to + k.substr(n); }
  }
  return k;
}

}  // namespace

std::uint64_t
MetalDepthAnything3::weight_bytes(const std::string& dir, int i8_tier,
                                  std::string* err)
{
  Header h;
  if (!read_header_(dir, &h, err)) { return 0; }
  std::uint64_t b = 0;
  for (const auto& [k, t] : h) {
    b += held_bytes_(da3_name_(k), t, i8_tier);
    // NoPo4D's motion blocks run the gated residual with a unit gate: one
    // f32 row of ones beside the temporal embedding.
    if (ends_(k, "motion_encoder.temporal_embed") && t.shape.size() == 2) {
      b += dev_bytes_((std::uint64_t)t.shape[1] * 4u);
    }
  }
  return b;
}

std::uint64_t
MetalDepthAnything3::load_transient_bytes(const std::string& dir,
                                          int i8_tier, std::string* err)
{
  Header h;
  if (!read_header_(dir, &h, err)) { return 0; }
  std::uint64_t most = 0;
  for (const auto& [kk, t] : h) {
    const std::string k = da3_name_(kk);
    if (held_of_(k) == Held::kSkip) { continue; }
    std::uint64_t b =
        dev_bytes_(t.numel() * (t.dtype == "F32" ? 4u : 2u));
    if (block_proj_(k) && t.shape.size() == 2 &&
        relayvsr::held_group((int)t.shape[1], i8_tier) != 0) {
      b += dev_bytes_(t.numel() * 2u);
    }
    most = std::max(most, b);
  }
  return most;
}

namespace {

// One call's buffers, in bytes.
struct Plan {
  // the backbone (every view at once)
  std::uint64_t src = 0, x = 0, lx = 0, n = 0, qkv = 0, att = 0, y = 0,
                hid = 0, hs = 0, tok = 0, tap = 0, camtok = 0;
  // the heads (a view at a time)
  std::uint64_t tn = 0, g1 = 0, g2 = 0, e0 = 0, e1 = 0, e2 = 0, e3 = 0,
                m = 0, up = 0, o1 = 0, full = 0, f2 = 0, out = 0, mg1 = 0,
                mg2 = 0, mg3 = 0;
  // NoPo4D: the motion encoder's backward tokens of each tap and its
  // time-token rows (both host-written, small).
  std::uint64_t btap = 0, ttok = 0;
  static std::uint64_t pg(std::uint64_t b) { return dev_bytes_(b); }
  std::uint64_t total() const
  {
    return pg(src) + pg(x) + pg(lx) + pg(n) + pg(qkv) + pg(att) + pg(y) +
           pg(hid) + pg(hs) + pg(tok) + 4u * pg(tap) + 4u * pg(camtok) +
           pg(tn) + pg(g1) + pg(g2) + pg(e0) + pg(e1) + pg(e2) + pg(e3) +
           5u * pg(m) + pg(up) + pg(o1) + pg(full) + pg(f2) + pg(out) +
           pg(mg1) + pg(mg2) + pg(mg3) + 4u * pg(btap) + pg(ttok);
  }
};

Plan
plan_(const MetalDepthAnything3::Config& c, int V, int h, int w, bool gs,
      int cameras = 1)
{
  Plan p;
  const std::uint64_t gh = (std::uint64_t)(h / kPatch),
                      gw = (std::uint64_t)(w / kPatch);
  // The time token (NoPo4D) is a second special row a view from
  // alt_start on: the stream is sized for it throughout.
  const std::uint64_t T = gh * gw, L = 1 + T + (c.time_token ? 1u : 0u),
                      Vv = (std::uint64_t)V;
  const std::uint64_t R = Vv * L, D = (std::uint64_t)c.dim;
  const std::uint64_t HW = (std::uint64_t)h * (std::uint64_t)w;
  p.src = Vv * 3u * HW * 4u;
  p.x = R * D * 4u;
  if (c.cat_token) { p.lx = R * D * 4u; }
  p.n = R * D * 2u;
  p.qkv = R * 3u * D * 2u;
  p.att = R * D * 2u;
  p.y = R * D * 2u;
  const std::uint64_t ffn = (std::uint64_t)c.ffn * (c.swiglu ? 2u : 1u);
  p.hid = std::max(R * ffn, Vv * T * 588u) * 2u;
  if (c.swiglu) { p.hs = R * (std::uint64_t)c.ffn * 2u; }
  p.tok = Vv * D * 4u;
  const std::uint64_t hin = (std::uint64_t)c.head_in;
  p.tap = Vv * T * hin * 4u;
  p.camtok = Vv * hin * 4u;
  const std::uint64_t F = (std::uint64_t)c.features;
  const std::uint64_t r0 = (std::uint64_t)c.reasm[0],
                      r1 = (std::uint64_t)c.reasm[1],
                      r2 = (std::uint64_t)c.reasm[2],
                      r3 = (std::uint64_t)c.reasm[3];
  const std::uint64_t h3 = (gh + 1) / 2, w3 = (gw + 1) / 2;
  p.tn = T * hin * 2u;
  p.g1 = T * std::max({r0, r1, r2, r3}) * 2u;
  p.g2 = std::max({16u * T * r0, 4u * T * r1, h3 * w3 * r3}) * 2u;
  p.e0 = 16u * T * F * 2u;
  p.e1 = 4u * T * F * 2u;
  p.e2 = T * F * 2u;
  p.e3 = h3 * w3 * F * 2u;
  p.m = 16u * T * F * 2u;      // R, U, V, Y, X at the finest fusion level
  p.up = 64u * T * F * 2u;     // the 8x map
  p.o1 = 64u * T * (F / 2u) * 2u;
  p.full = HW * (F / 2u) * 2u;
  p.f2 = HW * 32u * 2u;
  p.out = HW * (std::uint64_t)(gs ? c.gs_out
                                  : c.head_out + (c.sky ? 1 : 0)) * 4u;
  if (gs) {
    p.mg1 = HW * (F / 8u) * 2u;
    p.mg2 = HW * (F / 4u) * 2u;
    p.mg3 = HW * (F / 2u) * 2u;
  }
  if (c.nopo4d) {
    // The velocity head's 64-wide output_conv2, the Gaussian head's raw
    // channels, its picture shortcut at F / 2.
    const std::uint64_t d_sh =
        (std::uint64_t)((c.sh_degree + 1) * (c.sh_degree + 1));
    p.f2 = HW * 64u * 2u;
    p.out = HW * std::max<std::uint64_t>(9u, 9u + 4u * d_sh + 3u) * 4u;
    p.mg3 = HW * (F / 2u) * 2u;
    p.btap = p.tap;
    p.ttok = Vv * D * 4u;
    // THE MOTION ENCODER, a pair (2 C T tokens of 2 D) at a time, in the
    // backbone's own buffers.
    const std::uint64_t Rm = 2u * (std::uint64_t)std::max(cameras, 1) * T;
    const std::uint64_t Dm = (std::uint64_t)c.motion_dim,
                        Fm = (std::uint64_t)c.motion_ffn;
    p.x = std::max(p.x, Rm * Dm * 4u);
    p.n = std::max(p.n, Rm * Dm * 2u);
    p.qkv = std::max(p.qkv, Rm * 3u * Dm * 2u);
    p.att = std::max(p.att, Rm * Dm * 2u);
    p.y = std::max(p.y, Rm * Dm * 2u);
    p.hid = std::max(p.hid, Rm * Fm * 2u);
  }
  return p;
}

}  // namespace

std::uint64_t
MetalDepthAnything3::scratch_bytes(const Config& cfg, int views, int h,
                                   int w, bool gaussians)
{
  return scratch_total_(cfg, views, 1, h, w, gaussians && cfg.gs);
}

std::uint64_t
MetalDepthAnything3::nopo4d_scratch_bytes(const Config& cfg, int views,
                                          int cameras, int h, int w)
{
  return scratch_total_(cfg, views, cameras, h, w, false);
}

std::uint64_t
MetalDepthAnything3::scratch_total_(const Config& cfg, int views,
                                    int cameras, int h, int w, bool gs)
{
  const int V = std::max(views, 1);
  const Plan p = plan_(cfg, V, h, w, gs, cameras);
  const int gh = h / kPatch, gw = w / kPatch, T = gh * gw;
  std::uint64_t b = p.total();
  // The position table of the grid and the camera tokens' upload.
  b += dev_bytes_((std::uint64_t)(1 + T) * cfg.dim * 4u);
  const int Lt = 1 + T + (cfg.time_token ? 1 : 0);
  if (cfg.i8_tier >= 0) {
    const int D = cfg.dim, Fh = cfg.ffn;
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, V * Lt,
        {{3 * D, D}, {D, D}, {(cfg.swiglu ? 2 : 1) * Fh, D}, {D, Fh}});
  }
  if (cfg.sage_mode() > 0) {
    // The cross-view blocks' attention (every view's tokens), or a view's.
    const int L = Lt, q = cfg.alt_start >= 0 ? V * L : L;
    if (q >= sage_min_rows_()) {
      b += MetalSageAttention::scratch_bytes(cfg.heads, cfg.heads, q, q, kHd,
                                             kNaxBq, kNaxBk,
                                             cfg.sage_mode() == 2) +
           10u * 16384u;
    }
  }
  return b;
}

std::uint64_t
MetalDepthAnything3::result_bytes(const Config& cfg, int views, int h,
                                  int w, bool gaussians)
{
  const std::uint64_t V = (std::uint64_t)std::max(views, 1);
  const std::uint64_t HW = (std::uint64_t)h * (std::uint64_t)w;
  std::uint64_t b = V * HW * 4u * 2u + V * 100u * 4u;
  if (gaussians && cfg.gs) {
    const std::uint64_t d_sh =
        (std::uint64_t)((cfg.sh_degree + 1) * (cfg.sh_degree + 1));
    // The cloud (means, scales, rotations, SH, opacities), and the head's
    // raw output read back a view at a time.
    b += V * HW * (3u + 3u + 4u + 3u * d_sh + 1u) * 4u;
    b += HW * (std::uint64_t)cfg.gs_out * 4u;
  }
  return b;
}

// ---- the model's parts ----------------------------------------------------

struct MetalDepthAnything3::Block {
  SharedBuffer n1w, n1b, n2w, n2b, g1, g2, qw, qb, kw, kb;   // f32
  relayvsr::Proj qkv, proj, fc1, fc2;
};

struct MetalDepthAnything3::Dpt {
  bool norm = true, pos = true, gs = false;
  bool merger7 = false;   // NoPo4D's 7 x 7 picture shortcut
  // VGGT's residual units (NoPo4D's heads) run their first ReLU in place,
  // so the skip adds relu(x), not x.
  bool relu_skip = false;
  int oc2 = 32;           // output_conv2's width
  int out = 2;
  SharedBuffer nw, nb;                         // f32 (the tap norm)
  SharedBuffer pw[4], pb[4];                   // the 1x1 projections
  SharedBuffer tw[2], tb[2];                   // the transposed convs
  SharedBuffer r3w, r3b;                       // level 3's stride-2 conv
  SharedBuffer rn[4];                          // layerK_rn (no bias)
  struct Rcu {
    SharedBuffer w1, b1, w2, b2;
  };
  Rcu rcu1[4], rcu2[4];                        // refinenet1..4 (rcu1[3] none)
  SharedBuffer ow[4], ob[4];                   // their out_conv
  SharedBuffer oc1w, oc1b, oc2w, oc2b;         // output_conv1, conv2.0
  SharedBuffer lw, lb;                         // conv2.2, f32 [K, 32]
  bool sky = false;                            // DPT's sky branch
  SharedBuffer s2w, s2b, slw, slb;             // sky_output_conv2.0 / .2
  SharedBuffer m0w, m0b;                       // the merger's first, f32
  SharedBuffer m1w, m1b, m2w, m2b;             // its 2nd and 3rd
  SharedBuffer m7w, m7b;                       // NoPo4D's, f32
};

struct MetalDepthAnything3::CamEnc {
  std::vector<float> f1w, f1b, f2w, f2b;       // the pose MLP (host)
  SharedBuffer tnw, tnb, onw, onb;             // token / trunk norm
  struct Blk {
    SharedBuffer n1w, n1b, n2w, n2b, g1, g2;
    SharedBuffer qkvw, qkvb, pw, pb, f1w, f1b, f2w, f2b;
  };
  std::vector<Blk> blk;
  int heads = 16;
};

struct MetalDepthAnything3::CamDec {
  std::vector<float> w0, b0, w1, b1, tw, tb, qw, qb, fw, fb;
};

struct MetalDepthAnything3::Scratch {
  int V = 0, h = 0, w = 0, C = 1;
  bool gs = false;
  SharedBuffer btap[4], ttok;   // NoPo4D
  SharedBuffer src, x, lx, n, qkv, att, y, hid, hs, tok, tap[4], camtok[4];
  SharedBuffer tn, g1, g2, e[4], R, U, Vb, Y, X, up, o1, full, f2, out,
      mg1, mg2, mg3;
  std::uint64_t bytes() const
  {
    std::uint64_t b = 0;
    for (const SharedBuffer* s :
         {&src, &x, &lx, &n, &qkv, &att, &y, &hid, &hs, &tok, &tap[0],
          &tap[1], &tap[2], &tap[3], &camtok[0], &camtok[1], &camtok[2],
          &camtok[3], &tn, &g1, &g2, &e[0], &e[1], &e[2], &e[3], &R, &U,
          &Vb, &Y, &X, &up, &o1, &full, &f2, &out, &mg1, &mg2, &mg3,
          &btap[0], &btap[1], &btap[2], &btap[3], &ttok}) {
      b += s->byte_size();
    }
    return b;
  }
};

MetalDepthAnything3::~MetalDepthAnything3() = default;

bool
MetalDepthAnything3::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

int
MetalDepthAnything3::i8_tier() const noexcept
{
  return _ops ? _ops->i8_tier() : -1;
}

long
MetalDepthAnything3::i8_gemms() const noexcept
{
  return _ops ? _ops->i8_gemms() : 0;
}

long
MetalDepthAnything3::dense_gemms() const noexcept
{
  return _ops ? _ops->dense_gemms() : 0;
}

std::uint64_t
MetalDepthAnything3::scratch_held() const
{
  std::uint64_t b = _s ? _s->bytes() : 0;
  for (const Pos& p : _poss) { b += p.tab.byte_size(); }
  if (_sage) { b += _sage->private_held(); }
  return b;
}

void
MetalDepthAnything3::release_scratch()
{
  _s.reset();
  _poss.clear();
  if (_ops) { _ops->release_i8(); }
  if (_sage) {
    bool fatal = false;
    _sage = MetalSageAttention::load_for_model(_mc, false, _sage_cfg,
                                               "depth-anything-3", &fatal);
  }
}

// ---- loading --------------------------------------------------------------

namespace {

SharedBuffer
f32_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "f32/" + name, [&]() {
    std::vector<float> v;
    std::vector<std::int64_t> shape;
    if (!relayvsr::read_f32(ws, mc, name, &v, &shape)) {
      return SharedBuffer{};
    }
    return relayvsr::upload_f32(mc, v);
  });
}

SharedBuffer
tap_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "tap/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r)) { return SharedBuffer{}; }
    return relayvsr::tap_major_elt(mc, r, false);
  });
}

// A stride == kernel transposed conv's weight [Cin, Cout, s, s] as the
// GEMM weight [(dy s + dx) Cout + c, Cin] of its output pixels' rows.
SharedBuffer
convt_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "convt/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r) || r.shape.size() != 4 ||
        r.shape[2] != r.shape[3]) {
      return SharedBuffer{};
    }
    const std::int64_t ci = r.shape[0], co = r.shape[1], s = r.shape[2];
    SharedBuffer b =
        mc->make_shared_buffer((std::size_t)(ci * co * s * s) * 2u);
    if (b.empty()) { return b; }
    auto* o = static_cast<std::uint16_t*>(b.contents());
    for (std::int64_t i = 0; i < ci; ++i) {
      for (std::int64_t c = 0; c < co; ++c) {
        for (std::int64_t d = 0; d < s * s; ++d) {
          const float v = r.at((std::size_t)((i * co + c) * s * s + d));
          o[(std::size_t)((d * co + c) * ci + i)] = relayvsr::to_f16(v);
        }
      }
    }
    return b;
  });
}

SharedBuffer
convt_bias_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name,
                  int s2)
{
  return ws.derived(std::string(kKey) + "convt/" + name, [&]() {
    std::vector<float> v;
    std::vector<std::int64_t> shape;
    if (!relayvsr::read_f32(ws, mc, name, &v, &shape)) {
      return SharedBuffer{};
    }
    std::vector<float> r;
    r.reserve(v.size() * (std::size_t)s2);
    for (int d = 0; d < s2; ++d) { r.insert(r.end(), v.begin(), v.end()); }
    return relayvsr::upload_elt(mc, r, false);
  });
}

// A tensor's f32 values on the host, read through a buffer (not the heap's
// own copy of the file's bytes).
bool
host_f32_(WeightSet& ws, MetalCompute* mc, const std::string& name,
          std::vector<float>* out)
{
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r)) { return false; }
  out->resize(r.n);
  for (std::size_t i = 0; i < r.n; ++i) { (*out)[i] = r.at(i); }
  return true;
}

}  // namespace

std::unique_ptr<MetalDepthAnything3>
MetalDepthAnything3::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                          const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m)
      -> std::unique_ptr<MetalDepthAnything3> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("depth-anything-3: no weights"); }
  auto m = std::unique_ptr<MetalDepthAnything3>(new MetalDepthAnything3());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  if (cfg.i8_tier >= 0) { m->_ops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("depth_anything3");
  m->_lib_gemm = mc->load_library("dense_gemm");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_DA3_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_gemm.valid() || !m->_lib_attn.valid()) {
    return fail("depth-anything-3: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const metal_compute::ComputeLibrary* lib;
    const char* name;
  };
  const auto* L = &m->_lib;
  const auto* G = &m->_lib_gemm;
  ComputeFunction merger[3];
  const Want want[] = {
      {&m->_fn_patch[0], L, "da3_patch_rows_u8"},
      {&m->_fn_patch[1], L, "da3_patch_rows_f16"},
      {&m->_fn_patch[2], L, "da3_patch_rows_f32"},
      {&m->_fn_embed, L, "da3_embed"},
      {&m->_fn_ln, L, "da3_ln"},
      {&m->_fn_ln32, L, "da3_ln32"},
      {&m->_fn_qk, L, "da3_qk"},
      {&m->_fn_gadd, L, "da3_gated_add"},
      {&m->_fn_swiglu, L, "da3_swiglu"},
      {&m->_fn_gelu, L, "da3_gelu"},
      {&m->_fn_settok, L, "da3_settok"},
      {&m->_fn_copy, L, "da3_copy_f32"},
      {&m->_fn_tapc, L, "da3_tap_copy"},
      {&m->_fn_cast, L, "da3_cast"},
      {&m->_fn_pe, L, "da3_pe_add"},
      {&m->_fn_resize, L, "da3_resize"},
      {&m->_fn_elt, L, "da3_elt"},
      {&m->_fn_head, L, "da3_head_out"},
      {&merger[0], L, "da3_merger_u8"},
      {&merger[1], L, "da3_merger_f16"},
      {&merger[2], L, "da3_merger_f32"},
      {&m->_fn_sattn, L, "da3_small_attn"},
      {&m->_fn_widen, L, "da3_widen"},
      {&m->_fn_pair, L, "n4_pair"},
      {&m->_fn_unpair, L, "n4_unpair"},
      {&m->_fn_mergers7[0], L, "n4_merger_u8"},
      {&m->_fn_mergers7[1], L, "n4_merger_f16"},
      {&m->_fn_mergers7[2], L, "n4_merger_f32"},
      {&m->_cv_s1[0], G, "conv3x3_gemm_s1_bn128_f16"},
      {&m->_cv_s1[1], G, "conv3x3_gemm_s1_bn64_f16"},
      {&m->_cv_s1[2], G, "conv3x3_gemm_s1_bn32_f16"},
      {&m->_cv_relu[0], G, "conv3x3_gemm_s1_bn64_relu_f16"},
      {&m->_cv_relu[1], G, "conv3x3_gemm_s1_bn32_relu_f16"},
      {&m->_cv_add[0], G, "conv3x3_gemm_s1_bn64_add_f16"},
      {&m->_cv_add[1], G, "conv3x3_gemm_s1_bn32_add_f16"},
      {&m->_cv_s2, G, "conv3x3_gemm_s2p1_bn128_f16"},
      {&m->_cv_sh2[0], G, "conv3x3_gemm_shuf2_bn128_f16"},
      {&m->_cv_sh2[1], G, "conv3x3_gemm_shuf2_bn64_f16"},
      {&m->_cv_sh2[2], G, "conv3x3_gemm_shuf2_bn32_f16"},
      {&m->_cv_sh4[0], G, "conv3x3_gemm_shuf4_bn128_f16"},
      {&m->_cv_sh4[1], G, "conv3x3_gemm_shuf4_bn64_f16"},
  };
  for (const Want& wt : want) {
    *wt.fn = wt.lib->function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("depth-anything-3: kernel '{}' did not load",
                      wt.name)());
    }
  }
  m->_fn_mergers[0] = std::move(merger[0]);
  m->_fn_mergers[1] = std::move(merger[1]);
  m->_fn_mergers[2] = std::move(merger[2]);
  if (cfg.sage_attn && m->_nax) {
    m->_sage_cfg.enabled = true;
    m->_sage_cfg.pv8 = cfg.sage_pv8;
    m->_sage_cfg.pv8_all_rows = true;
    bool fatal = false;
    m->_sage = MetalSageAttention::load_for_model(mc, false, m->_sage_cfg,
                                                  "depth-anything-3",
                                                  &fatal);
    if (fatal) {
      return fail("depth-anything-3: SageAttention's kernels did not load");
    }
  }
  const int modes = !m->_sage ? 1 : m->_sage->pv8_for(m->_sage_cfg) ? 3 : 2;
  for (int i = 0; i < 4 * modes; ++i) {
    if (m->attention_fn_((i & 2) != 0, (i & 1) != 0, i / 4) == nullptr) {
      return fail("depth-anything-3: the head-dim-64 attention did not "
                  "load");
    }
  }
  if (cfg.nopo4d) {
    m->_pre = "encoder.";
    m->_p_vit = "encoder.backbone._aggregator.pretrained.";
    m->_p_head = "encoder.backbone._depth_head.";
    m->_p_dec = "encoder.backbone._camera_head.";
    m->_p_enc = "encoder.backbone._camera_enc.";
  } else {
    m->_pre = m->_ws->src().info("model.backbone.pretrained.cls_token") !=
                      nullptr
                  ? "model."
                  : "";
    m->_p_vit = m->_pre + "backbone.pretrained.";
    m->_p_head = m->_pre + "head.";
    m->_p_gs = m->_pre + "gs_head.";
    m->_p_dec = m->_pre + "cam_dec.";
    m->_p_enc = m->_pre + "cam_enc.";
  }
  if (!m->load_backbone_(err)) { return nullptr; }
  m->_head = std::make_unique<Dpt>();
  if (!m->load_dpt_(m->_p_head, DptKind::kDepth, m->_head.get(), err)) {
    return nullptr;
  }
  if (cfg.gs && !cfg.nopo4d) {
    m->_gs = std::make_unique<Dpt>();
    if (!m->load_dpt_(m->_p_gs, DptKind::kDa3Gs, m->_gs.get(), err)) {
      return nullptr;
    }
  }
  if (!m->load_cameras_(err)) { return nullptr; }
  if (cfg.nopo4d && !m->load_nopo4d_(err)) { return nullptr; }
  return m;
}

bool
MetalDepthAnything3::load_backbone_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  const std::string pre = _p_vit;
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) {
      if (ok) {
        fail_(err, fmt("depth-anything-3: tensor '{}' is missing or not "
                       "its shape", what)());
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, pre + n, false, kKey), pre + n);
  };
  auto f = [&](const std::string& n) {
    return keep(f32_entry_(w, mc, pre + n), pre + n);
  };
  auto proj = [&](const std::string& wn, const std::string& bn, int N,
                  int K) {
    relayvsr::Proj pr = _ops->load_proj(w, pre + wn, pre + bn, N, K, kKey);
    if (!pr.valid()) {
      if (ok) {
        fail_(err, fmt("depth-anything-3: tensor '{}' is missing or not "
                       "its shape", pre + wn)());
      }
      ok = false;
      return pr;
    }
    _held += dev_bytes_(pr.weight_bytes());
    if (!pr.b.empty()) { _held += dev_bytes_(pr.b.byte_size()); }
    return pr;
  };
  _pe_w = t("patch_embed.proj.weight");
  _pe_b = t("patch_embed.proj.bias");
  _cls = f("cls_token");
  if (_cfg.alt_start >= 0) { _camtok = f("camera_token"); }
  _norm_w = f("norm.weight");
  _norm_b = f("norm.bias");
  if (!host_f32_(w, mc, pre + "pos_embed", &_pos) ||
      _pos.size() != (std::size_t)(1 + _cfg.pos_grid * _cfg.pos_grid) *
                         _cfg.dim) {
    return fail_(err, "depth-anything-3: the position table is missing or "
                      "not its shape");
  }
  _held += _pos.size() * 4u;
  const int D = _cfg.dim, Fh = _cfg.ffn;
  _blocks.clear();
  for (int i = 0; i < _cfg.depth && ok; ++i) {
    auto b = std::make_unique<Block>();
    const std::string p = fmt("blocks.{}.", i)();
    b->n1w = f(p + "norm1.weight");
    b->n1b = f(p + "norm1.bias");
    b->n2w = f(p + "norm2.weight");
    b->n2b = f(p + "norm2.bias");
    b->g1 = f(p + "ls1.gamma");
    b->g2 = f(p + "ls2.gamma");
    if (_cfg.qknorm_start >= 0 && i >= _cfg.qknorm_start) {
      b->qw = f(p + "attn.q_norm.weight");
      b->qb = f(p + "attn.q_norm.bias");
      b->kw = f(p + "attn.k_norm.weight");
      b->kb = f(p + "attn.k_norm.bias");
    }
    b->qkv = proj(p + "attn.qkv.weight", p + "attn.qkv.bias", 3 * D, D);
    b->proj = proj(p + "attn.proj.weight", p + "attn.proj.bias", D, D);
    if (_cfg.swiglu) {
      b->fc1 = proj(p + "mlp.w12.weight", p + "mlp.w12.bias", 2 * Fh, D);
      b->fc2 = proj(p + "mlp.w3.weight", p + "mlp.w3.bias", D, Fh);
    } else {
      b->fc1 = proj(p + "mlp.fc1.weight", p + "mlp.fc1.bias", Fh, D);
      b->fc2 = proj(p + "mlp.fc2.weight", p + "mlp.fc2.bias", D, Fh);
    }
    _blocks.push_back(std::move(b));
  }
  return ok;
}

bool
MetalDepthAnything3::load_dpt_(const std::string& pre, DptKind kind, Dpt* d,
                               std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  const bool gs = kind == DptKind::kDa3Gs;
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) {
      if (ok) {
        fail_(err, fmt("depth-anything-3: tensor '{}' is missing or not "
                       "its shape", what)());
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, pre + n, false, kKey), pre + n);
  };
  auto f = [&](const std::string& n) {
    return keep(f32_entry_(w, mc, pre + n), pre + n);
  };
  auto tap = [&](const std::string& n) {
    return keep(tap_entry_(w, mc, pre + n), pre + n);
  };
  d->gs = gs;
  d->merger7 = kind == DptKind::kN4Gs;
  d->relu_skip = kind == DptKind::kN4Gs || kind == DptKind::kN4Vel;
  d->norm = !gs && (kind != DptKind::kDepth || _cfg.head_norm);
  d->pos = kind != DptKind::kDepth || _cfg.head_pos;
  d->oc2 = kind == DptKind::kN4Vel ? 64 : 32;
  switch (kind) {
    case DptKind::kDepth: d->out = _cfg.head_out; break;
    case DptKind::kDa3Gs: d->out = _cfg.gs_out; break;
    case DptKind::kN4Vel: d->out = 9; break;
    case DptKind::kN4Gs:
      d->out = 1 + 3 + 4 + 3 * (_cfg.sh_degree + 1) * (_cfg.sh_degree + 1) +
               3 + (_cfg.sh_degree + 1) * (_cfg.sh_degree + 1) + 1;
      break;
  }
  if (d->norm) {
    d->nw = f("norm.weight");
    d->nb = f("norm.bias");
  }
  for (int k = 0; k < 4; ++k) {
    d->pw[k] = t(fmt("projects.{}.weight", k)());
    d->pb[k] = t(fmt("projects.{}.bias", k)());
    d->rn[k] = tap(fmt("scratch.layer{}_rn.weight", k + 1)());
  }
  for (int k = 0; k < 2; ++k) {
    const std::string n = fmt("resize_layers.{}.", k)();
    d->tw[k] = keep(convt_entry_(w, mc, pre + n + "weight"), pre + n);
    d->tb[k] = keep(convt_bias_entry_(w, mc, pre + n + "bias",
                                      k == 0 ? 16 : 4),
                    pre + n);
  }
  d->r3w = tap("resize_layers.3.weight");
  d->r3b = t("resize_layers.3.bias");
  for (int k = 0; k < 4; ++k) {
    const std::string r = fmt("scratch.refinenet{}.", k + 1)();
    auto rcu = [&](const std::string& u, Dpt::Rcu* o) {
      o->w1 = tap(r + u + ".conv1.weight");
      o->b1 = t(r + u + ".conv1.bias");
      o->w2 = tap(r + u + ".conv2.weight");
      o->b2 = t(r + u + ".conv2.bias");
    };
    if (k < 3) { rcu("resConfUnit1", &d->rcu1[k]); }
    rcu("resConfUnit2", &d->rcu2[k]);
    d->ow[k] = t(r + "out_conv.weight");
    d->ob[k] = t(r + "out_conv.bias");
  }
  d->oc1w = tap("scratch.output_conv1.weight");
  d->oc1b = t("scratch.output_conv1.bias");
  d->oc2w = tap("scratch.output_conv2.0.weight");
  d->oc2b = t("scratch.output_conv2.0.bias");
  d->lw = f("scratch.output_conv2.2.weight");
  d->lb = f("scratch.output_conv2.2.bias");
  if (kind == DptKind::kDepth && _cfg.sky) {
    d->sky = true;
    d->s2w = tap("scratch.sky_output_conv2.0.weight");
    d->s2b = t("scratch.sky_output_conv2.0.bias");
    d->slw = f("scratch.sky_output_conv2.2.weight");
    d->slb = f("scratch.sky_output_conv2.2.bias");
  }
  if (d->merger7) {
    d->m7w = f("input_merger.0.weight");
    d->m7b = f("input_merger.0.bias");
  }
  if (gs) {
    d->m0w = f("images_merger.0.weight");
    d->m0b = f("images_merger.0.bias");
    d->m1w = tap("images_merger.2.weight");
    d->m1b = t("images_merger.2.bias");
    d->m2w = tap("images_merger.4.weight");
    d->m2b = t("images_merger.4.bias");
  }
  return ok;
}

bool
MetalDepthAnything3::load_cameras_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto host = [&](const std::string& n, std::vector<float>* v) {
    if (!host_f32_(w, mc, n, v)) {
      if (ok) {
        fail_(err, fmt("depth-anything-3: tensor '{}' is missing", n)());
      }
      ok = false;
    }
    _held += v->size() * 4u;
  };
  if (_cfg.cam_dec) {
    _dec = std::make_unique<CamDec>();
    const std::string p = _p_dec;
    host(p + "backbone.0.weight", &_dec->w0);
    host(p + "backbone.0.bias", &_dec->b0);
    host(p + "backbone.2.weight", &_dec->w1);
    host(p + "backbone.2.bias", &_dec->b1);
    host(p + "fc_t.weight", &_dec->tw);
    host(p + "fc_t.bias", &_dec->tb);
    host(p + "fc_qvec.weight", &_dec->qw);
    host(p + "fc_qvec.bias", &_dec->qb);
    host(p + "fc_fov.0.weight", &_dec->fw);
    host(p + "fc_fov.0.bias", &_dec->fb);
  }
  if (_cfg.cam_enc && ok) {
    _enc = std::make_unique<CamEnc>();
    _enc->heads = _cfg.cam_heads;
    const std::string p = _p_enc;
    host(p + "pose_branch.fc1.weight", &_enc->f1w);
    host(p + "pose_branch.fc1.bias", &_enc->f1b);
    host(p + "pose_branch.fc2.weight", &_enc->f2w);
    host(p + "pose_branch.fc2.bias", &_enc->f2b);
    auto keep = [&](SharedBuffer b, const std::string& what) {
      if (b.empty()) {
        if (ok) {
          fail_(err, fmt("depth-anything-3: tensor '{}' is missing",
                         what)());
        }
        ok = false;
      }
      _held += dev_bytes_(b.byte_size());
      return b;
    };
    auto f = [&](const std::string& n) {
      return keep(f32_entry_(w, mc, p + n), p + n);
    };
    auto t = [&](const std::string& n) {
      return keep(relayvsr::tensor_elt(w, mc, p + n, false, kKey), p + n);
    };
    _enc->tnw = f("token_norm.weight");
    _enc->tnb = f("token_norm.bias");
    _enc->onw = f("trunk_norm.weight");
    _enc->onb = f("trunk_norm.bias");
    for (int i = 0; ok; ++i) {
      const std::string b = fmt("trunk.{}.", i)();
      if (w.src().info(p + b + "norm1.weight") == nullptr) { break; }
      CamEnc::Blk k;
      k.n1w = f(b + "norm1.weight");
      k.n1b = f(b + "norm1.bias");
      k.n2w = f(b + "norm2.weight");
      k.n2b = f(b + "norm2.bias");
      k.g1 = f(b + "ls1.gamma");
      k.g2 = f(b + "ls2.gamma");
      k.qkvw = t(b + "attn.qkv.weight");
      k.qkvb = t(b + "attn.qkv.bias");
      k.pw = t(b + "attn.proj.weight");
      k.pb = t(b + "attn.proj.bias");
      k.f1w = t(b + "mlp.fc1.weight");
      k.f1b = t(b + "mlp.fc1.bias");
      k.f2w = t(b + "mlp.fc2.weight");
      k.f2b = t(b + "mlp.fc2.bias");
      _enc->blk.push_back(std::move(k));
    }
    if (ok && _enc->blk.empty()) {
      return fail_(err, "depth-anything-3: the camera encoder has no "
                        "blocks");
    }
  }
  return ok;
}

// ---- the working set ------------------------------------------------------

bool
MetalDepthAnything3::ensure_scratch_(int V, int h, int w, bool gs,
                                     std::string* err, int cameras)
{
  if (_s && _s->V == V && _s->h == h && _s->w == w && _s->gs == gs &&
      _s->C == cameras) {
    return true;
  }
  _s.reset();
  const Plan p = plan_(_cfg, V, h, w, gs, cameras);
  auto s = std::make_unique<Scratch>();
  s->V = V;
  s->h = h;
  s->w = w;
  s->C = cameras;
  s->gs = gs;
  bool ok = true;
  auto mk = [&](SharedBuffer* b, std::uint64_t bytes) {
    if (bytes == 0 || !ok) { return; }
    *b = _mc->make_shared_buffer((std::size_t)bytes);
    if (b->empty()) { ok = false; }
  };
  mk(&s->src, p.src);
  mk(&s->x, p.x);
  mk(&s->lx, p.lx);
  mk(&s->n, p.n);
  mk(&s->qkv, p.qkv);
  mk(&s->att, p.att);
  mk(&s->y, p.y);
  mk(&s->hid, p.hid);
  mk(&s->hs, p.hs);
  mk(&s->tok, p.tok);
  for (int k = 0; k < 4; ++k) {
    mk(&s->tap[k], p.tap);
    mk(&s->camtok[k], p.camtok);
  }
  mk(&s->tn, p.tn);
  mk(&s->g1, p.g1);
  mk(&s->g2, p.g2);
  mk(&s->e[0], p.e0);
  mk(&s->e[1], p.e1);
  mk(&s->e[2], p.e2);
  mk(&s->e[3], p.e3);
  for (SharedBuffer* b : {&s->R, &s->U, &s->Vb, &s->Y, &s->X}) { mk(b, p.m); }
  mk(&s->up, p.up);
  mk(&s->o1, p.o1);
  mk(&s->full, p.full);
  mk(&s->f2, p.f2);
  mk(&s->out, p.out);
  mk(&s->mg1, p.mg1);
  mk(&s->mg2, p.mg2);
  mk(&s->mg3, p.mg3);
  for (int k = 0; k < 4; ++k) { mk(&s->btap[k], p.btap); }
  mk(&s->ttok, p.ttok);
  if (!ok) {
    return fail_(err, "depth-anything-3: the working set did not allocate");
  }
  _s = std::move(s);
  return true;
}

// The learned 37 x 37 position table resampled to the grid, as DINOv2's
// interpolate_pos_encoding does it: bicubic (A -0.75, borders clamped, no
// antialias) at scale factors ((gh + 0.1) / 37, (gw + 0.1) / 37), the
// source coordinate (dst + 0.5) / scale - 0.5; the table as it is where
// the grid is 37 x 37 and the picture square.
const SharedBuffer&
MetalDepthAnything3::pos_table_(int gh, int gw)
{
  for (const Pos& p : _poss) {
    if (p.gh == gh && p.gw == gw) { return p.tab; }
  }
  const int D = _cfg.dim, M = _cfg.pos_grid;
  std::vector<float> tab((std::size_t)(1 + gh * gw) * D);
  std::copy(_pos.begin(), _pos.begin() + D, tab.begin());
  if (gh == M && gw == M) {
    std::copy(_pos.begin(), _pos.end(), tab.begin());
  } else {
    // Torch computes in f32: the scale and the source coordinates.
    const float sy = (float)((double)((float)gh + 0.1f) / M);
    const float sx = (float)((double)((float)gw + 0.1f) / M);
    auto taps = [&](int n, float scale, std::vector<int>* idx,
                    std::vector<double>* wt) {
      idx->resize((std::size_t)n * 4);
      wt->resize((std::size_t)n * 4);
      const float inv = 1.0f / scale;
      for (int o = 0; o < n; ++o) {
        const float src = inv * ((float)o + 0.5f) - 0.5f;
        const float fl = std::floor(src);
        double c[4];
        cubic_coeffs_((double)(src - fl), c);
        for (int k = 0; k < 4; ++k) {
          const int i = std::clamp((int)fl - 1 + k, 0, M - 1);
          (*idx)[(std::size_t)o * 4 + k] = i;
          (*wt)[(std::size_t)o * 4 + k] = c[k];
        }
      }
    };
    std::vector<int> iy, ix;
    std::vector<double> wy, wx;
    taps(gh, sy, &iy, &wy);
    taps(gw, sx, &ix, &wx);
    const float* src = _pos.data() + D;
    std::vector<double> acc((std::size_t)D);
    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) {
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int a = 0; a < 4; ++a) {
          for (int b = 0; b < 4; ++b) {
            const double wgt = wy[(std::size_t)y * 4 + a] *
                               wx[(std::size_t)x * 4 + b];
            const float* row =
                src + ((std::size_t)iy[(std::size_t)y * 4 + a] * M +
                       ix[(std::size_t)x * 4 + b]) * D;
            for (int c = 0; c < D; ++c) { acc[c] += wgt * row[c]; }
          }
        }
        float* o = tab.data() + (std::size_t)(1 + y * gw + x) * D;
        for (int c = 0; c < D; ++c) { o[c] = (float)acc[c]; }
      }
    }
  }
  _poss.push_back({gh, gw, relayvsr::upload_f32(_mc, tab)});
  return _poss.back().tab;
}

const ComputeFunction*
MetalDepthAnything3::attention_fn_(bool aq, bool ak, int i8)
{
  const int i = 4 * i8 + (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, i8 >= 1);
    MetalSageAttention::pv8_constants(fc, i8 >= 2);
    _fn_attn[i] = _lib_attn.function(
        _nax ? "attn_steel_nax_h_bd64" : "attn_steel_h_bd64", fc);
    _have_attn[i] = _fn_attn[i].valid();
    if (!_have_attn[i]) { return nullptr; }
  }
  return &_fn_attn[i];
}

// The q|k|v buffer's B sequences of L tokens through the head-dim-64
// flash attention, into att [B L, D].
void
MetalDepthAnything3::attend_(ComputeEncoder& enc, int B, int L)
{
  const int D = _cfg.dim, H = _cfg.heads;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  const std::int64_t row = 3 * (std::int64_t)D, batch = (std::int64_t)L * row;
  Scratch& s = *_s;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = kHd;
  p.qL = L;
  p.kL = L;
  p.gqa_factor = 1;
  p.scale = 1.0f / std::sqrt((float)kHd);
  p.NQ = (L + bq - 1) / bq;
  p.NK = (L + bk - 1) / bk;
  p.NQ_aligned = L / bq;
  p.NK_aligned = L / bk;
  p.qL_rem = L - p.NQ_aligned * bq;
  p.kL_rem = L - p.NK_aligned * bk;
  for (auto* st : {p.Q_strides, p.K_strides, p.V_strides}) {
    st[0] = batch;
    st[1] = kHd;
    st[2] = row;
  }
  p.O_strides[0] = (std::int64_t)L * D;
  p.O_strides[1] = kHd;
  p.O_strides[2] = D;
  _flops.attention((long long)B * H, (long long)L * L, kHd);
  const std::size_t ko = (std::size_t)D * 2u, vo = (std::size_t)D * 4u;
  if (_sage && _nax && L >= sage_min_rows_()) {
    const bool want_pv8 = _sage->pv8_for(_sage_cfg);
    const ComputeFunction* fn8 =
        attention_fn_(L % bq == 0, L % bk == 0, want_pv8 ? 2 : 1);
    int f = 0;
    for (; f < B && fn8 != nullptr; ++f) {
      const std::size_t qe = (std::size_t)f * batch;
      const MetalSageAttention::Operand qo{&s.qkv, qe, (int)row, kHd};
      const MetalSageAttention::Operand kop{&s.qkv, qe + (std::size_t)D,
                                            (int)row, kHd};
      const MetalSageAttention::Operand vop{&s.qkv, qe + 2u * D, (int)row,
                                            kHd};
      std::string serr;
      if (!_sage->prepare(enc, qo, kop, H, H, L, L, kHd, bq, bk, _sage_cfg,
                          &serr, &vop) ||
          _sage->pv8_ready() != want_pv8) {
        break;
      }
      SteelAttnParams r = p;
      r.B = 1;
      enc.set_function(*fn8);
      enc.set_buffer(0, s.qkv, qe * 2u);
      enc.set_buffer(1, s.qkv, qe * 2u + ko);
      enc.set_buffer(2, s.qkv, qe * 2u + vo);
      enc.set_buffer(3, s.att, (std::size_t)f * L * D * 2u);
      enc.set_constant_bytes(4, &r, sizeof(r));
      _sage->bind(enc);
      enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u},
                   {32, 4, 1});
      ++_sage_calls;
      if (want_pv8) { ++_sage_pv8_calls; }
    }
    if (f == B) { return; }
    // The rest densely.
    SteelAttnParams r = p;
    r.B = B - f;
    const ComputeFunction* fn = attention_fn_(L % bq == 0, L % bk == 0);
    if (fn == nullptr) { return; }
    const std::size_t qe = (std::size_t)f * batch;
    enc.set_function(*fn);
    enc.set_buffer(0, s.qkv, qe * 2u);
    enc.set_buffer(1, s.qkv, qe * 2u + ko);
    enc.set_buffer(2, s.qkv, qe * 2u + vo);
    enc.set_buffer(3, s.att, (std::size_t)f * L * D * 2u);
    enc.set_constant_bytes(4, &r, sizeof(r));
    enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H,
                  (unsigned)(B - f)},
                 {32, 4, 1});
    return;
  }
  const ComputeFunction* fn = attention_fn_(L % bq == 0, L % bk == 0);
  if (fn == nullptr) { return; }
  enc.set_function(*fn);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, s.qkv, ko);
  enc.set_buffer(2, s.qkv, vo);
  enc.set_buffer(3, s.att, 0);
  enc.set_constant_bytes(4, &p, sizeof(p));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)B},
               {32, 4, 1});
}

bool
MetalDepthAnything3::reserve_accel_(int V, int T, std::string* err)
{
  _ops->tune_pending();
  const int D = _cfg.dim, Fh = _cfg.ffn;
  const int M = V * (1 + T + (_cfg.time_token ? 1 : 0));
  if (_ops->i8_tier() >= 0) {
    const int tier = _ops->i8_tier();
    int ka = 0;
    std::int64_t wmax = 0;
    int wn = 0, wk = 0;
    const int n1 = (_cfg.swiglu ? 2 : 1) * Fh;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {3 * D, D}, {D, D}, {n1, D}, {D, Fh}}) {
      const bool held = relayvsr::held_group(k, tier) != 0;
      const bool acc = !held && k >= 1024;
      if (!held && !acc) { continue; }
      ka = std::max(ka, k);
      if (acc && (std::int64_t)n * k > wmax) {
        wmax = (std::int64_t)n * k;
        wn = n;
        wk = k;
      }
    }
    if (ka > 0 && !_ops->reserve_i8(M, ka, wn, wk)) {
      return fail_(err, "depth-anything-3: the int8 GEMMs' scratch did not "
                        "allocate");
    }
  }
  if (_sage) {
    const int L = 1 + T + (_cfg.time_token ? 1 : 0);
    const int q = _cfg.alt_start >= 0 ? V * L : L;
    std::string serr;
    _sage->reserve_pv8(_sage->pv8_for(_sage_cfg));
    if (q >= sage_min_rows_() &&
        !_sage->reserve(_cfg.heads, _cfg.heads, q, q, kHd, kNaxBq, kNaxBk,
                        _sage->pv8_for(_sage_cfg), &serr)) {
      return fail_(err, "depth-anything-3: SageAttention's scratch did not "
                        "allocate: " + serr);
    }
  }
  return true;
}

// ---- encoding helpers -----------------------------------------------------

namespace {

void
ln_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
    std::size_t x_off, const SharedBuffer& w, const SharedBuffer& b,
    const SharedBuffer& out, std::size_t out_off, int D, float eps, int rows,
    int per, int L, int first)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, out, out_off);
  enc.set_constant(4, D);
  enc.set_constant(5, eps);
  enc.set_constant(6, per);
  enc.set_constant(7, L);
  enc.set_constant(8, first);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

// da3_ln32: rows into columns [off, off + D) of f32 rows `ld` wide.
void
ln32_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
      const SharedBuffer& w, const SharedBuffer& b, const SharedBuffer& out,
      int D, float eps, int rows, int per, int L, int first, int ld, int off)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, out, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, eps);
  enc.set_constant(6, per);
  enc.set_constant(7, L);
  enc.set_constant(8, first);
  enc.set_constant(9, ld);
  enc.set_constant(10, off);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

void
gated_add_(ComputeEncoder& enc, const ComputeFunction& fn,
           const SharedBuffer& x, const SharedBuffer& g,
           const SharedBuffer& y, int D, int rows)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, g, 0);
  enc.set_buffer(2, y, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, rows);
  enc.dispatch({(unsigned)D, (unsigned)rows, 1}, {64, 4, 1});
}

void
gelu_n_(ComputeEncoder& enc, const ComputeFunction& fn,
        const SharedBuffer& x, std::size_t n)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_constant(1, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

}  // namespace

void
MetalDepthAnything3::block_(ComputeEncoder& enc, int i, int V, int L,
                            int gh, int gw)
{
  const Block& b = *_blocks[(std::size_t)i];
  const int D = _cfg.dim, H = _cfg.heads, Fh = _cfg.ffn;
  const int rows = V * L;
  const bool global =
      _cfg.alt_start >= 0 && i >= _cfg.alt_start && i % 2 == 1;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  ln_(enc, _fn_ln, s.x, 0, b.n1w, b.n1b, s.n, 0, D, kLnEps, rows, rows,
      rows, 0);
  op.proj(enc, s.n, 0, b.qkv, s.qkv, 0, rows);
  const int norm = _cfg.qknorm_start >= 0 && i >= _cfg.qknorm_start ? 1 : 0;
  const int rope = _cfg.rope_start >= 0 && i >= _cfg.rope_start ? 1 : 0;
  if (norm != 0 || rope != 0) {
    // inv_freq over a half of 32: 100^(-2k / 32), in f32 as torch.
    static const std::array<float, 16> invf = [] {
      std::array<float, 16> a{};
      for (int k = 0; k < 16; ++k) {
        a[k] = 1.0f / std::pow(100.0f, (float)(2 * k) / 32.0f);
      }
      return a;
    }();
    enc.set_function(_fn_qk);
    enc.set_buffer(0, s.qkv, 0);
    const SharedBuffer& dummy = b.n1w;
    enc.set_buffer(1, norm != 0 ? b.qw : dummy, 0);
    enc.set_buffer(2, norm != 0 ? b.qb : dummy, 0);
    enc.set_buffer(3, norm != 0 ? b.kw : dummy, 0);
    enc.set_buffer(4, norm != 0 ? b.kb : dummy, 0);
    enc.set_constant_bytes(5, invf.data(), sizeof(float) * 16);
    enc.set_constant(6, D);
    enc.set_constant(7, L);
    enc.set_constant(8, gw);
    enc.set_constant(9, rows);
    enc.set_constant(10, norm);
    enc.set_constant(11, rope);
    enc.set_constant(12, global ? 1 : 0);
    enc.set_constant(13, _tail);
    enc.dispatch({32, 2u * (unsigned)H, (unsigned)rows}, {32, 1, 1});
  }
  (void)gh;
  if (global) {
    attend_(enc, 1, rows);
  } else {
    attend_(enc, V, L);
  }
  op.proj(enc, s.att, 0, b.proj, s.y, 0, rows);
  gated_add_(enc, _fn_gadd, s.x, b.g1, s.y, D, rows);
  ln_(enc, _fn_ln, s.x, 0, b.n2w, b.n2b, s.n, 0, D, kLnEps, rows, rows,
      rows, 0);
  if (_cfg.swiglu) {
    op.proj(enc, s.n, 0, b.fc1, s.hid, 0, rows);
    enc.set_function(_fn_swiglu);
    enc.set_buffer(0, s.hid, 0);
    enc.set_buffer(1, s.hs, 0);
    enc.set_constant(2, Fh);
    enc.set_constant(3, rows);
    enc.dispatch({(unsigned)Fh, (unsigned)rows, 1}, {64, 4, 1});
    op.proj(enc, s.hs, 0, b.fc2, s.y, 0, rows);
  } else {
    op.proj(enc, s.n, 0, b.fc1, s.hid, 0, rows);
    gelu_n_(enc, _fn_gelu, s.hid, (std::size_t)rows * Fh);
    op.proj(enc, s.hid, 0, b.fc2, s.y, 0, rows);
  }
  gated_add_(enc, _fn_gadd, s.x, b.g2, s.y, D, rows);
}

void
MetalDepthAnything3::embed_(ComputeEncoder& enc, const Input& in, int gh,
                            int gw)
{
  Scratch& s = *_s;
  const int V = (int)in.views.size(), D = _cfg.dim, T = gh * gw;
  const std::size_t px = (std::size_t)3 * in.h * in.w;
  const int kind = (int)in.views[0].kind;
  const std::size_t es = kind == 0 ? 1u : kind == 1 ? 2u : 4u;
  for (int v = 0; v < V; ++v) {
    enc.set_function(_fn_patch[kind]);
    enc.set_buffer(0, s.src, (std::size_t)v * px * es);
    enc.set_buffer(1, s.hid, (std::size_t)v * T * 588u * 2u);
    enc.set_constant(2, in.h);
    enc.set_constant(3, in.w);
    enc.set_constant(4, gw);
    enc.set_constant(5, kind == 0 ? 1 : 0);
    enc.set_constant(6, T);
    enc.dispatch({588, (unsigned)T, 1}, {64, 4, 1});
  }
  _ops->gemm(enc, s.hid, 0, _pe_w, &_pe_b, s.y, 0, V * T, D, 588);
  enc.set_function(_fn_embed);
  enc.set_buffer(0, s.y, 0);
  enc.set_buffer(1, _cls, 0);
  enc.set_buffer(2, pos_table_(gh, gw), 0);
  enc.set_buffer(3, s.x, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, T);
  enc.set_constant(6, V);
  enc.dispatch({(unsigned)D, (unsigned)(1 + T), (unsigned)V}, {64, 4, 1});
}

// Tap k: [the last within-view block's tokens | this block's, normalized]
// (cat_token) of the patch rows into tap[k] f32 [V T, head_in], and the
// raw tokens' cls rows into camtok[k] f32 [V, head_in].
void
MetalDepthAnything3::tap_(ComputeEncoder& enc, int k, int V, int L,
                          bool local_is_x)
{
  Scratch& s = *_s;
  const int D = _cfg.dim, T = L - 1 - _tail, ld = _cfg.head_in;
  const SharedBuffer& lx = local_is_x ? s.x : s.lx;
  auto copy = [&](const SharedBuffer& src, const SharedBuffer& out, int off,
                  int rows, int cls) {
    enc.set_function(_fn_tapc);
    enc.set_buffer(0, src, 0);
    enc.set_buffer(1, out, 0);
    enc.set_constant(2, D);
    enc.set_constant(3, L);
    enc.set_constant(4, ld);
    enc.set_constant(5, off);
    enc.set_constant(6, rows);
    enc.set_constant(7, cls);
    enc.set_constant(8, _tail);
    enc.dispatch({(unsigned)D, (unsigned)rows, 1}, {64, 4, 1});
  };
  const int noff = _cfg.cat_token ? D : 0;
  if (_cfg.cat_token) {
    copy(lx, s.tap[k], 0, V * T, 0);
    copy(lx, s.camtok[k], 0, V, 1);
  }
  copy(s.x, s.camtok[k], noff, V, 1);
  ln32_(enc, _fn_ln32, s.x, _norm_w, _norm_b, s.tap[k], D, kLnEps, V * T, T,
        L, 1, ld, noff);
}

void
MetalDepthAnything3::conv_(ComputeEncoder& enc, int kind,
                           const SharedBuffer& in, std::size_t in_off,
                           const SharedBuffer& w, const SharedBuffer* b,
                           const SharedBuffer& out, const SharedBuffer* res,
                           int H, int W, int Cin, int Cout, int OH, int OW)
{
  // kind 0 plain, 1 + ReLU, 2 + residual, 3 stride 2, 4 / 5 reading a 2x /
  // 4x transposed conv's GEMM rows in place. The widest channel tile that
  // divides Cout.
  const ComputeFunction* fn = nullptr;
  int bn = 32;
  switch (kind) {
    case 0:
      bn = Cout % 128 == 0 ? 128 : Cout % 64 == 0 ? 64 : 32;
      fn = &_cv_s1[bn == 128 ? 0 : bn == 64 ? 1 : 2];
      break;
    case 1:
      bn = Cout % 64 == 0 ? 64 : 32;
      fn = &_cv_relu[bn == 64 ? 0 : 1];
      break;
    case 2:
      bn = Cout % 64 == 0 ? 64 : 32;
      fn = &_cv_add[bn == 64 ? 0 : 1];
      break;
    case 3:
      bn = 128;
      fn = &_cv_s2;
      break;
    case 4:
      bn = Cout % 128 == 0 ? 128 : Cout % 64 == 0 ? 64 : 32;
      fn = &_cv_sh2[bn == 128 ? 0 : bn == 64 ? 1 : 2];
      break;
    default:
      bn = Cout % 128 == 0 ? 128 : 64;
      fn = &_cv_sh4[bn == 128 ? 0 : 1];
      break;
  }
  enc.set_function(*fn);
  enc.set_buffer(0, in, in_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b != nullptr ? *b : w, 0);
  enc.set_buffer(3, out, 0);
  enc.set_constant(4, H);
  enc.set_constant(5, W);
  enc.set_constant(6, Cin);
  enc.set_constant(7, Cout);
  enc.set_constant(8, OH);
  enc.set_constant(9, OW);
  enc.set_constant(10, b != nullptr ? 1 : 0);
  enc.set_buffer(11, res != nullptr ? *res : in, 0);
  const unsigned m = (unsigned)((OH * OW + 63) / 64);
  enc.dispatch({(unsigned)((Cout + bn - 1) / bn) * 32u, m * 2u, 2},
               {32, 2, 2});
  _flops.gemm((long long)OH * OW, Cout, 9LL * Cin);
}

void
MetalDepthAnything3::resize_(ComputeEncoder& enc, const SharedBuffer& in,
                             int H, int W, const SharedBuffer& out, int OH,
                             int OW, int C, const SharedBuffer* add, bool pe,
                             int ph, int pw, int h, int w)
{
  (void)ph;
  (void)pw;
  const float aspect = (float)w / (float)h;
  enc.set_function(_fn_resize);
  enc.set_buffer(0, in, 0);
  enc.set_buffer(1, out, 0);
  enc.set_buffer(2, add != nullptr ? *add : in, 0);
  enc.set_constant(3, H);
  enc.set_constant(4, W);
  enc.set_constant(5, OH);
  enc.set_constant(6, OW);
  enc.set_constant(7, C);
  enc.set_constant(8, add != nullptr ? 1 : 0);
  enc.set_constant(9, pe ? 1 : 0);
  enc.set_constant(10, aspect);
  enc.dispatch({(unsigned)C, (unsigned)(OH * OW), 1}, {64, 4, 1});
}

void
MetalDepthAnything3::add_pe_(ComputeEncoder& enc, const SharedBuffer& x,
                             int H, int W, int C, int h, int w)
{
  const float aspect = (float)w / (float)h;
  enc.set_function(_fn_pe);
  enc.set_buffer(0, x, 0);
  enc.set_constant(1, H);
  enc.set_constant(2, W);
  enc.set_constant(3, C);
  enc.set_constant(4, aspect);
  enc.dispatch({(unsigned)C, (unsigned)(H * W), 1}, {64, 4, 1});
}

void
MetalDepthAnything3::elt_(ComputeEncoder& enc, int op, const SharedBuffer& a,
                          const SharedBuffer* b, const SharedBuffer& out,
                          const SharedBuffer* out2, std::size_t n)
{
  enc.set_function(_fn_elt);
  enc.set_buffer(0, a, 0);
  enc.set_buffer(1, b != nullptr ? *b : a, 0);
  enc.set_buffer(2, out, 0);
  enc.set_buffer(3, out2 != nullptr ? *out2 : out, 0);
  enc.set_constant(4, (unsigned)n);
  enc.set_constant(5, op);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

// A DPT head over view v's taps, into out [h w, K] f32.
void
MetalDepthAnything3::dpt_view_(ComputeEncoder& enc, const Dpt& d, int v,
                               int V, int gh, int gw, int h, int w,
                               const Input& in, const SharedBuffer* taps)
{
  (void)V;
  Scratch& s = *_s;
  if (taps == nullptr) { taps = s.tap; }
  const relayvsr::Ops& op = *_ops;
  const int T = gh * gw, hin = _cfg.head_in, F = _cfg.features;
  const int h3 = (gh + 1) / 2, w3 = (gw + 1) / 2;
  const auto& oc = _cfg.reasm;
  // THE REASSEMBLY of each tap to its level.
  for (int k = 0; k < 4; ++k) {
    const std::size_t off = (std::size_t)v * T * hin * 4u;
    if (d.norm) {
      ln_(enc, _fn_ln, taps[k], off, d.nw, d.nb, s.tn, 0, hin, kLnEpsHead,
          T, T, T, 0);
    } else {
      const unsigned n = (unsigned)T * (unsigned)hin;
      enc.set_function(_fn_cast);
      enc.set_buffer(0, taps[k], off);
      enc.set_buffer(1, s.tn, 0);
      enc.set_constant(2, n);
      enc.dispatch({n, 1, 1}, {256, 1, 1});
    }
    op.gemm(enc, s.tn, 0, d.pw[k], &d.pb[k], s.g1, 0, T, oc[k], hin);
    if (d.pos) { add_pe_(enc, s.g1, gh, gw, oc[k], h, w); }
    switch (k) {
      case 0:
        op.gemm(enc, s.g1, 0, d.tw[0], &d.tb[0], s.g2, 0, T, 16 * oc[0],
                oc[0]);
        conv_(enc, 5, s.g2, 0, d.rn[0], nullptr, s.e[0], nullptr, gh, gw,
              oc[0], F, 4 * gh, 4 * gw);
        break;
      case 1:
        op.gemm(enc, s.g1, 0, d.tw[1], &d.tb[1], s.g2, 0, T, 4 * oc[1],
                oc[1]);
        conv_(enc, 4, s.g2, 0, d.rn[1], nullptr, s.e[1], nullptr, gh, gw,
              oc[1], F, 2 * gh, 2 * gw);
        break;
      case 2:
        conv_(enc, 0, s.g1, 0, d.rn[2], nullptr, s.e[2], nullptr, gh, gw,
              oc[2], F, gh, gw);
        break;
      default:
        conv_(enc, 3, s.g1, 0, d.r3w, &d.r3b, s.g2, nullptr, gh, gw, oc[3],
              oc[3], h3, w3);
        conv_(enc, 0, s.g2, 0, d.rn[3], nullptr, s.e[3], nullptr, h3, w3,
              oc[3], F, h3, w3);
        break;
    }
  }
  // THE FUSIONS, coarse to fine: a residual unit on the lateral, added to
  // the coarser level's output, a second unit, the 1x1 (before the
  // upsample: both are linear), bilinear with aligned corners to the next
  // level.
  auto rcu = [&](const SharedBuffer& x, const Dpt::Rcu& u,
                 const SharedBuffer& out, int H, int W) {
    elt_(enc, 1, x, nullptr, s.R, nullptr, (std::size_t)H * W * F);
    conv_(enc, 1, s.R, 0, u.w1, &u.b1, s.U, nullptr, H, W, F, F, H, W);
    conv_(enc, 2, s.U, 0, u.w2, &u.b2, out, d.relu_skip ? &s.R : &x, H, W,
          F, F, H, W);
  };
  rcu(s.e[3], d.rcu2[3], s.Vb, h3, w3);
  op.gemm(enc, s.Vb, 0, d.ow[3], &d.ob[3], s.X, 0, h3 * w3, F, F);
  resize_(enc, s.X, h3, w3, s.up, gh, gw, F, nullptr, false, 0, 0, h, w);
  const int sizes[3][2] = {{gh, gw}, {2 * gh, 2 * gw}, {4 * gh, 4 * gw}};
  for (int lvl = 2; lvl >= 0; --lvl) {
    const int H = sizes[2 - lvl][0], W = sizes[2 - lvl][1];
    const int OH = lvl > 0 ? sizes[3 - lvl][0] : 8 * gh;
    const int OW = lvl > 0 ? sizes[3 - lvl][1] : 8 * gw;
    rcu(s.e[lvl], d.rcu1[lvl], s.Vb, H, W);
    elt_(enc, 0, s.Vb, &s.up, s.Y, &s.R, (std::size_t)H * W * F);
    conv_(enc, 1, s.R, 0, d.rcu2[lvl].w1, &d.rcu2[lvl].b1, s.U, nullptr, H,
          W, F, F, H, W);
    conv_(enc, 2, s.U, 0, d.rcu2[lvl].w2, &d.rcu2[lvl].b2, s.Vb,
          d.relu_skip ? &s.R : &s.Y, H, W, F, F, H, W);
    op.gemm(enc, s.Vb, 0, d.ow[lvl], &d.ob[lvl], s.X, 0, H * W, F, F);
    resize_(enc, s.X, H, W, s.up, OH, OW, F, nullptr, false, 0, 0, h, w);
  }
  // output_conv1 at 8x, bilinear to the picture (plus the picture's own
  // features on the Gaussian head), the position embedding, then 3x3 +
  // ReLU and the last 1x1.
  conv_(enc, 0, s.up, 0, d.oc1w, &d.oc1b, s.o1, nullptr, 8 * gh, 8 * gw, F,
        F / 2, 8 * gh, 8 * gw);
  const SharedBuffer* add = nullptr;
  if (d.gs) {
    const std::size_t px = (std::size_t)3 * h * w;
    const int kind = (int)in.views[0].kind;
    const std::size_t es = kind == 0 ? 1u : kind == 1 ? 2u : 4u;
    const std::size_t hw = (std::size_t)h * w;
    enc.set_function(_fn_mergers[kind]);
    enc.set_buffer(0, s.src, (std::size_t)v * px * es);
    enc.set_buffer(1, d.m0w, 0);
    enc.set_buffer(2, d.m0b, 0);
    enc.set_buffer(3, s.mg1, 0);
    enc.set_constant(4, h);
    enc.set_constant(5, w);
    enc.set_constant(6, F / 8);
    enc.set_constant(7, kind == 0 ? 1 : 0);
    enc.dispatch({(unsigned)(F / 8), (unsigned)hw, 1}, {32, 8, 1});
    _flops.gemm((long long)hw, F / 8, 27);
    conv_(enc, 0, s.mg1, 0, d.m1w, &d.m1b, s.mg2, nullptr, h, w, F / 8,
          F / 4, h, w);
    gelu_n_(enc, _fn_gelu, s.mg2, hw * (std::size_t)(F / 4));
    conv_(enc, 0, s.mg2, 0, d.m2w, &d.m2b, s.mg3, nullptr, h, w, F / 4,
          F / 2, h, w);
    gelu_n_(enc, _fn_gelu, s.mg3, hw * (std::size_t)(F / 2));
    add = &s.mg3;
  }
  if (d.merger7) {
    // NoPo4D's shortcut: one 7 x 7 conv + ReLU to F / 2 over the
    // normalized picture.
    const std::size_t px = (std::size_t)3 * h * w;
    const int kind = (int)in.views[0].kind;
    const std::size_t es = kind == 0 ? 1u : kind == 1 ? 2u : 4u;
    const std::size_t hw = (std::size_t)h * w;
    enc.set_function(_fn_mergers7[kind]);
    enc.set_buffer(0, s.src, (std::size_t)v * px * es);
    enc.set_buffer(1, d.m7w, 0);
    enc.set_buffer(2, d.m7b, 0);
    enc.set_buffer(3, s.mg3, 0);
    enc.set_constant(4, h);
    enc.set_constant(5, w);
    enc.set_constant(6, F / 2);
    enc.set_constant(7, kind == 0 ? 1 : 0);
    enc.dispatch({(unsigned)(F / 2), (unsigned)hw, 1}, {32, 8, 1});
    _flops.gemm((long long)hw, F / 2, 147);
    add = &s.mg3;
  }
  resize_(enc, s.o1, 8 * gh, 8 * gw, s.full, h, w, F / 2, add, d.pos, 0, 0,
          h, w);
  conv_(enc, 1, s.full, 0, d.oc2w, &d.oc2b, s.f2, nullptr, h, w, F / 2,
        d.oc2, h, w);
  const int n = h * w;
  enc.set_function(_fn_head);
  enc.set_buffer(0, s.f2, 0);
  enc.set_buffer(1, d.lw, 0);
  enc.set_buffer(2, d.lb, 0);
  enc.set_buffer(3, s.out, 0);
  enc.set_constant(4, d.out);
  enc.set_constant(5, n);
  enc.set_constant(6, d.oc2);
  enc.dispatch({(unsigned)d.out, (unsigned)n, 1}, {8, 32, 1});
  _flops.gemm((long long)n, d.out, d.oc2);
  if (d.sky) {
    // The sky branch over the same features: 3x3 + ReLU, a 1x1 to one
    // channel after the main output (its ReLU on the host).
    conv_(enc, 1, s.full, 0, d.s2w, &d.s2b, s.f2, nullptr, h, w, F / 2,
          d.oc2, h, w);
    const int one = 1;
    enc.set_function(_fn_head);
    enc.set_buffer(0, s.f2, 0);
    enc.set_buffer(1, d.slw, 0);
    enc.set_buffer(2, d.slb, 0);
    enc.set_buffer(3, s.out, (std::size_t)n * d.out * 4u);
    enc.set_constant(4, one);
    enc.set_constant(5, n);
    enc.set_constant(6, d.oc2);
    enc.dispatch({1u, (unsigned)n, 1}, {8, 32, 1});
    _flops.gemm((long long)n, 1, d.oc2);
  }
}

bool
MetalDepthAnything3::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, fmt("depth-anything-3: {} failed: {}", what, ge)());
  }
  return true;
}

// ---- the cameras ----------------------------------------------------------

namespace {

// The reference's extrinsic normalization before the camera encoder: every
// camera relative to the first (w2c_i inv(w2c_0)), the translations over
// the median camera distance (torch.median: the lower middle; >= 0.1).
std::vector<M4>
normalize_w2c_(const std::vector<std::array<float, 16>>& w2c)
{
  std::vector<M4> n;
  const M4 t = affine_inv_(mat4_(w2c[0]));
  std::vector<double> dist;
  for (const auto& e : w2c) {
    n.push_back(mul4_(mat4_(e), t));
    const M4 c = affine_inv_(n.back());
    dist.push_back(std::sqrt(c[3] * c[3] + c[7] * c[7] + c[11] * c[11]));
  }
  std::vector<double> s = dist;
  std::sort(s.begin(), s.end());
  const double md = std::max(s[(s.size() - 1) / 2], 0.1);
  for (M4& m : n) {
    m[3] /= md;
    m[7] /= md;
    m[11] /= md;
  }
  return n;
}

}  // namespace

bool
MetalDepthAnything3::cam_encode_(const Input& in, std::vector<float>* tok,
                                 std::string* err)
{
  (void)err;
  const int V = (int)in.views.size(), D = _cfg.dim;
  const std::vector<M4> n = normalize_w2c_(in.w2c);
  if (_debug != nullptr) {
    _debug->normalized_w2c.clear();
    for (const M4& m : n) {
      std::array<float, 16> a;
      for (int i = 0; i < 16; ++i) { a[i] = (float)m[i]; }
      _debug->normalized_w2c.push_back(a);
    }
  }
  // extri_intri_to_pose_encoding of the cameras' c2w: translation,
  // quaternion (x y z w), the two fields of view; in f32.
  std::vector<float> pe((std::size_t)V * 9);
  for (int v = 0; v < V; ++v) {
    const M4 c = affine_inv_(n[(std::size_t)v]);
    float R[9];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { R[i * 3 + j] = (float)c[i * 4 + j]; }
    }
    float q[4];
    mat_to_quat_(R, q);
    float* o = pe.data() + (std::size_t)v * 9;
    o[0] = (float)c[3];
    o[1] = (float)c[7];
    o[2] = (float)c[11];
    std::copy(q, q + 4, o + 3);
    const auto& K = in.K[(std::size_t)v];
    o[7] = 2.0f * std::atan(((float)in.h / 2.0f) / K[4]);
    o[8] = 2.0f * std::atan(((float)in.w / 2.0f) / K[0]);
  }
  // The pose MLP (9 -> D / 2, GELU, -> D), on the host in f32.
  const int Dh = (int)_enc->f1b.size();
  std::vector<float> h1((std::size_t)V * Dh);
  linear_(pe.data(), V, 9, _enc->f1w, _enc->f1b, Dh, h1.data());
  for (float& x : h1) { x = gelu_(x); }
  tok->resize((std::size_t)V * D);
  linear_(h1.data(), V, Dh, _enc->f2w, _enc->f2b, D, tok->data());
  return true;
}

void
MetalDepthAnything3::cam_decode_(const std::vector<float>& tok, int V, int h,
                                 int w, int groups, Result* out) const
{
  const int N = _cfg.head_in;
  std::vector<float> a((std::size_t)V * N), b((std::size_t)V * N);
  linear_(tok.data(), V, N, _dec->w0, _dec->b0, N, a.data());
  for (float& x : a) { x = std::max(x, 0.0f); }
  linear_(a.data(), V, N, _dec->w1, _dec->b1, N, b.data());
  for (float& x : b) { x = std::max(x, 0.0f); }
  std::vector<float> t((std::size_t)V * 3), q((std::size_t)V * 4),
      fov((std::size_t)V * 2);
  linear_(b.data(), V, N, _dec->tw, _dec->tb, 3, t.data());
  linear_(b.data(), V, N, _dec->qw, _dec->qb, 4, q.data());
  linear_(b.data(), V, N, _dec->fw, _dec->fb, 2, fov.data());
  // The decoder's fc_fov ends in a ReLU.
  for (float& x : fov) { x = std::max(x, 0.0f); }
  if (_debug != nullptr) {
    _debug->pose_raw.assign((std::size_t)V * 9, 0.0f);
    for (int v = 0; v < V; ++v) {
      float* o = &_debug->pose_raw[(std::size_t)v * 9];
      std::copy_n(&t[(std::size_t)v * 3], 3, o);
      std::copy_n(&q[(std::size_t)v * 4], 4, o + 3);
      std::copy_n(&fov[(std::size_t)v * 2], 2, o + 7);
    }
  }
  if (groups > 0 && V % groups == 0) {
    // NoPo4D: each camera's encodings averaged over its frames (views
    // camera-major), the quaternion as a plain mean (its rotation matrix
    // normalizes it), in f32 as torch's mean.
    const int per = V / groups;
    auto avg = [&](std::vector<float>& a, int k) {
      for (int g = 0; g < groups; ++g) {
        for (int j = 0; j < k; ++j) {
          float sum = 0;
          for (int f = 0; f < per; ++f) {
            sum += a[(std::size_t)(g * per + f) * k + j];
          }
          const float m = sum / (float)per;
          for (int f = 0; f < per; ++f) {
            a[(std::size_t)(g * per + f) * k + j] = m;
          }
        }
      }
    };
    avg(t, 3);
    avg(q, 4);
    avg(fov, 2);
  }
  out->w2c.clear();
  out->K.clear();
  for (int v = 0; v < V; ++v) {
    float R[9];
    quat_to_mat_(&q[(std::size_t)v * 4], R);
    M4 c2w{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { c2w[i * 4 + j] = R[i * 3 + j]; }
      c2w[i * 4 + 3] = t[(std::size_t)v * 3 + i];
    }
    c2w[15] = 1.0;
    // affine_inverse in f32 as the reference.
    std::array<float, 16> e{};
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { e[i * 4 + j] = R[j * 3 + i]; }
      float s = 0;
      for (int k = 0; k < 3; ++k) {
        s += R[k * 3 + i] * t[(std::size_t)v * 3 + k];
      }
      e[i * 4 + 3] = -s;
    }
    e[15] = 1.0f;
    out->w2c.push_back(e);
    const float fh = fov[(std::size_t)v * 2];
    const float fw = fov[(std::size_t)v * 2 + 1];
    std::array<float, 9> K{};
    K[0] = ((float)w / 2.0f) / std::max(std::tan(fw / 2.0f), 1e-6f);
    K[4] = ((float)h / 2.0f) / std::max(std::tan(fh / 2.0f), 1e-6f);
    K[2] = (float)w / 2.0f;
    K[5] = (float)h / 2.0f;
    K[8] = 1.0f;
    out->K.push_back(K);
  }
}

double
MetalDepthAnything3::umeyama_scale(
    const std::vector<std::array<float, 16>>& ref,
    const std::vector<std::array<float, 16>>& est)
{
  // evo's umeyama_alignment(x = est centres, y = ref centres, scale).
  const std::size_t n = std::min(ref.size(), est.size());
  if (n < 2) { return 1.0; }
  std::vector<std::array<double, 3>> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) {
    const M4 a = affine_inv_(mat4_(est[i])), b = affine_inv_(mat4_(ref[i]));
    x[i] = {a[3], a[7], a[11]};
    y[i] = {b[3], b[7], b[11]};
  }
  double mx[3] = {0, 0, 0}, my[3] = {0, 0, 0};
  for (std::size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      mx[k] += x[i][k] / (double)n;
      my[k] += y[i][k] / (double)n;
    }
  }
  double sx = 0, cov[9] = {};
  for (std::size_t i = 0; i < n; ++i) {
    double dx[3], dy[3];
    for (int k = 0; k < 3; ++k) {
      dx[k] = x[i][k] - mx[k];
      dy[k] = y[i][k] - my[k];
      sx += dx[k] * dx[k];
    }
    for (int a = 0; a < 3; ++a) {
      for (int b = 0; b < 3; ++b) { cov[a * 3 + b] += dy[a] * dx[b]; }
    }
  }
  sx /= (double)n;
  for (double& c : cov) { c /= (double)n; }
  // SVD of the 3 x 3 covariance (LAPACK, column-major: pass its
  // transpose and read U / V^T swapped).
  double a[9];
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) { a[j * 3 + i] = cov[i * 3 + j]; }
  }
  double sv[3], u[9], vt[9], wq;
  __LAPACK_int m3 = 3, lw = -1, info = 0;
  char jobz = 'A';
  dgesvd_(&jobz, &jobz, &m3, &m3, a, &m3, sv, u, &m3, vt, &m3, &wq, &lw,
          &info);
  lw = (__LAPACK_int)wq;
  std::vector<double> work((std::size_t)std::max<__LAPACK_int>(lw, 16));
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) { a[j * 3 + i] = cov[i * 3 + j]; }
  }
  dgesvd_(&jobz, &jobz, &m3, &m3, a, &m3, sv, u, &m3, vt, &m3, work.data(),
          &lw, &info);
  if (info != 0 || sx <= 0) { return 1.0; }
  auto det3 = [](const double* m) {
    return m[0] * (m[4] * m[8] - m[5] * m[7]) -
           m[1] * (m[3] * m[8] - m[5] * m[6]) +
           m[2] * (m[3] * m[7] - m[4] * m[6]);
  };
  const double sgn = det3(u) * det3(vt) < 0 ? -1.0 : 1.0;
  const double tr = sv[0] + sv[1] + sgn * sv[2];
  return tr / sx;
}

void
MetalDepthAnything3::sh_rotation(const float Rf[9], float D1[9],
                                 float D2[25])
{
  // rotate_sh: R' = P^-1 R P (P = [[0,0,1],[1,0,0],[0,1,0]]) projected to
  // SO(3), e3nn's angles of it, then wigner_D(l, alpha, -beta, gamma) --
  // the representation of Q = Ry(alpha) Rx(-beta) Ry(gamma), degree 1 Q
  // itself, degree 2 solved from the harmonics: Y2(Q x) = D2 Y2(x).
  double R[9];
  for (int i = 0; i < 9; ++i) { R[i] = Rf[i]; }
  // P^-1 R P: (P^-1 R P)[i][j] = R[p(i)][p(j)] with p = (1, 2, 0)... P maps
  // e_0 -> e_1, e_1 -> e_2, e_2 -> e_0 as columns; compute directly.
  const double P[9] = {0, 0, 1, 1, 0, 0, 0, 1, 0};
  double PR[9] = {}, M[9] = {};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        PR[i * 3 + j] += P[k * 3 + i] * R[k * 3 + j];   // P^T = P^-1
      }
    }
  }
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      for (int k = 0; k < 3; ++k) {
        M[i * 3 + j] += PR[i * 3 + k] * P[k * 3 + j];
      }
    }
  }
  // The orthogonal polar factor (an orthonormal R is unchanged by it).
  for (int it = 0; it < 4; ++it) {
    double inv[9];
    std::copy(M, M + 9, inv);
    if (!invert_(inv, 3)) { break; }
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        M[i * 3 + j] = 0.5 * (M[i * 3 + j] + inv[j * 3 + i]);
      }
    }
  }
  // matrix_to_angles: x = M e_y; alpha = atan2(x0, x2), beta = acos(x1);
  // gamma from angles_to_matrix(alpha, beta, 0)^T M.
  double xv[3] = {M[1], M[4], M[7]};
  const double xn = std::sqrt(xv[0] * xv[0] + xv[1] * xv[1] + xv[2] * xv[2]);
  for (double& c : xv) { c = std::clamp(c / xn, -1.0, 1.0); }
  const double beta = std::acos(xv[1]);
  const double alpha = std::atan2(xv[0], xv[2]);
  auto ry = [](double a, double* m) {
    const double c = std::cos(a), s = std::sin(a);
    const double r[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
    std::copy(r, r + 9, m);
  };
  auto rx = [](double a, double* m) {
    const double c = std::cos(a), s = std::sin(a);
    const double r[9] = {1, 0, 0, 0, c, -s, 0, s, c};
    std::copy(r, r + 9, m);
  };
  auto mm = [](const double* a, const double* b, double* c) {
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double s = 0;
        for (int k = 0; k < 3; ++k) { s += a[i * 3 + k] * b[k * 3 + j]; }
        c[i * 3 + j] = s;
      }
    }
  };
  double A[9], B[9], AB[9], R2[9];
  ry(alpha, A);
  rx(beta, B);
  mm(A, B, AB);
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      double s = 0;
      for (int k = 0; k < 3; ++k) { s += AB[k * 3 + i] * M[k * 3 + j]; }
      R2[i * 3 + j] = s;
    }
  }
  const double gamma = std::atan2(R2[2], R2[0]);
  double C[9], Q[9], t1[9];
  ry(alpha, A);
  rx(-beta, B);
  ry(gamma, C);
  mm(A, B, t1);
  mm(t1, C, Q);
  for (int i = 0; i < 9; ++i) { D1[i] = (float)Q[i]; }
  // Degree 2 from five directions.
  const double dirs[5][3] = {{1, 0, 0},
                             {0, 1, 0},
                             {0.6, 0, 0.8},
                             {0.6, 0.8, 0},
                             {0, 0.6, 0.8}};
  double Yx[25], Yq[25];
  for (int s = 0; s < 5; ++s) {
    double qx[3];
    for (int i = 0; i < 3; ++i) {
      qx[i] = Q[i * 3] * dirs[s][0] + Q[i * 3 + 1] * dirs[s][1] +
              Q[i * 3 + 2] * dirs[s][2];
    }
    double y0[5], y1[5];
    sh2_(dirs[s], y0);
    sh2_(qx, y1);
    for (int k = 0; k < 5; ++k) {
      Yx[k * 5 + s] = y0[k];   // columns: the directions
      Yq[k * 5 + s] = y1[k];
    }
  }
  invert_(Yx, 5);
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j < 5; ++j) {
      double s = 0;
      for (int k = 0; k < 5; ++k) { s += Yq[i * 5 + k] * Yx[k * 5 + j]; }
      D2[i * 5 + j] = (float)s;
    }
  }
}

// THE GAUSSIAN ADAPTER (host, f32), as the reference's GaussianAdapter.
void
MetalDepthAnything3::gaussians_(const Result& r,
                                const std::vector<float>& raw,
                                const std::vector<std::array<float, 16>>* gt,
                                Result* out) const
{
  const int V = r.views, H = r.h, W = r.w;
  const int K = _cfg.gs_out - 1;   // raw channels (the density apart)
  const int d_sh = (_cfg.sh_degree + 1) * (_cfg.sh_degree + 1);
  float scale = 1.0f;
  if (gt != nullptr && !gt->empty()) {
    bool same = gt->size() == r.w2c.size();
    for (std::size_t i = 0; same && i < gt->size(); ++i) {
      same = (*gt)[i] == r.w2c[i];
    }
    if (!same) {
      scale = (float)std::clamp(umeyama_scale(*gt, r.w2c), 1.0 / 3.0, 3.0);
    }
  }
  out->pose_scale = scale;
  float mask[9];
  for (int l = 0; l <= _cfg.sh_degree; ++l) {
    for (int k = l * l; k < (l + 1) * (l + 1); ++k) {
      mask[k] = l == 0 ? 1.0f : 0.1f * std::pow(0.25f, (float)l);
    }
  }
  Gaussians& g = out->gaussians;
  const std::size_t N = (std::size_t)V * H * W;
  g.d_sh = d_sh;
  g.means.resize(N * 3);
  g.scales.resize(N * 3);
  g.rotations.resize(N * 4);
  g.sh.resize(N * 3 * (std::size_t)d_sh);
  g.opacities.resize(N);
  const std::size_t hw = (std::size_t)H * W;
  for (int v = 0; v < V; ++v) {
    // c2w (f32), its translation scaled; the normalized intrinsics.
    float c2w[16];
    const auto& e = r.w2c[(std::size_t)v];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { c2w[i * 4 + j] = e[j * 4 + i]; }
      float s = 0;
      for (int k = 0; k < 3; ++k) { s += e[k * 4 + i] * e[k * 4 + 3]; }
      c2w[i * 4 + 3] = -s * scale;
    }
    float Rc[9];
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) { Rc[i * 3 + j] = c2w[i * 4 + j]; }
    }
    const auto& Kv = r.K[(std::size_t)v];
    double Kn[9];
    for (int j = 0; j < 3; ++j) {
      Kn[j] = Kv[j] / W;
      Kn[3 + j] = Kv[3 + j] / H;
      Kn[6 + j] = Kv[6 + j];
    }
    double Ki[9];
    std::copy(Kn, Kn + 9, Ki);
    invert_(Ki, 3);
    double K2[4] = {Kn[0], Kn[1], Kn[3], Kn[4]};
    const double det = K2[0] * K2[3] - K2[1] * K2[2];
    const double i00 = K2[3] / det, i01 = -K2[1] / det, i10 = -K2[2] / det,
                 i11 = K2[0] / det;
    const float mult = (float)(0.1 * ((i00 / W + i01 / H) +
                                      (i10 / W + i11 / H)));
    float D1[9], D2[25];
    sh_rotation(Rc, D1, D2);
    for (std::size_t p = 0; p < hw; ++p) {
      const int y = (int)(p / W), x = (int)(p % W);
      const float* rg = raw.data() + ((std::size_t)v * hw + p) * K;
      const std::size_t gi = (std::size_t)v * hw + p;
      float depth = r.depth[gi];
      int c = 0;
      if (_cfg.offset_depth) { depth += rg[K - 1]; }
      depth *= scale;
      float u = ((float)x + 0.5f) / (float)W;
      float vv = ((float)y + 0.5f) / (float)H;
      if (_cfg.offset_xy) {
        u += rg[0] * (1.0f / (float)W);
        vv += rg[1] * (1.0f / (float)H);
        c = 2;
      }
      double dir[3] = {Ki[0] * u + Ki[1] * vv + Ki[2],
                       Ki[3] * u + Ki[4] * vv + Ki[5],
                       Ki[6] * u + Ki[7] * vv + Ki[8]};
      const double dn =
          std::sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
      for (double& d : dir) { d /= dn; }
      for (int i = 0; i < 3; ++i) {
        const double wd = Rc[i * 3] * dir[0] + Rc[i * 3 + 1] * dir[1] +
                          Rc[i * 3 + 2] * dir[2];
        g.means[gi * 3 + i] = (float)(c2w[i * 4 + 3] + wd * depth);
      }
      for (int i = 0; i < 3; ++i) {
        const float s = _cfg.scale_min +
                        (_cfg.scale_max - _cfg.scale_min) *
                            sigmoid_(rg[c + i]);
        g.scales[gi * 3 + i] = s * depth * mult;
      }
      c += 3;
      // The quaternion as the reference turns it: normalized, read as
      // (x y z w), passed to quat_to_mat as (w x y z), turned by c2w,
      // back through mat_to_quat.
      float q[4] = {rg[c], rg[c + 1], rg[c + 2], rg[c + 3]};
      c += 4;
      const float qn =
          std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]) +
          1e-8f;
      for (float& t : q) { t /= qn; }
      const float qw[4] = {q[3], q[0], q[1], q[2]};
      float Rm[9], Rw[9];
      quat_to_mat_(qw, Rm);
      for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
          Rw[i * 3 + j] = Rc[i * 3] * Rm[j] + Rc[i * 3 + 1] * Rm[3 + j] +
                          Rc[i * 3 + 2] * Rm[6 + j];
        }
      }
      mat_to_quat_(Rw, &g.rotations[gi * 4]);
      // The SH, masked, each degree turned.
      for (int ch = 0; ch < 3; ++ch) {
        float sh[9];
        for (int k = 0; k < d_sh; ++k) {
          sh[k] = rg[c + ch * d_sh + k] * mask[k];
        }
        float* o = &g.sh[(gi * 3 + (std::size_t)ch) * (std::size_t)d_sh];
        o[0] = sh[0];
        if (_cfg.sh_degree >= 1) {
          for (int i = 0; i < 3; ++i) {
            o[1 + i] = D1[i * 3] * sh[1] + D1[i * 3 + 1] * sh[2] +
                       D1[i * 3 + 2] * sh[3];
          }
        }
        if (_cfg.sh_degree >= 2) {
          for (int i = 0; i < 5; ++i) {
            float s = 0;
            for (int j = 0; j < 5; ++j) { s += D2[i * 5 + j] * sh[4 + j]; }
            o[4 + i] = s;
          }
        }
      }
    }
  }
}

// ---- a call ---------------------------------------------------------------

// The reference's _process_mono_sky_estimation over every view at once:
// sky where the sky branch reads 0.3 or more, set to the 0.99 quantile
// (torch.quantile's linear rule) of the rest, unless either side has 10
// pixels or fewer. The reference takes the quantile of 100,000 pixels
// drawn at random past that many; this takes all of them.
bool
MetalDepthAnything3::sky_to_far(const std::vector<float>& sky,
                                std::vector<float>* depth)
{
  if (sky.size() != depth->size()) { return false; }
  std::vector<float> rest;
  rest.reserve(depth->size());
  std::size_t n_sky = 0;
  for (std::size_t i = 0; i < sky.size(); ++i) {
    if (sky[i] < kSkyThreshold) {
      rest.push_back((*depth)[i]);
    } else {
      ++n_sky;
    }
  }
  if (rest.size() <= 10 || n_sky <= 10) { return false; }
  const double pos = 0.99 * (double)(rest.size() - 1);
  const std::size_t lo = (std::size_t)std::floor(pos);
  const std::size_t hi = std::min(lo + 1, rest.size() - 1);
  std::nth_element(rest.begin(), rest.begin() + (std::ptrdiff_t)lo,
                   rest.end());
  const float a = rest[lo];
  float b = a;
  if (hi != lo) {
    b = *std::min_element(rest.begin() + (std::ptrdiff_t)hi, rest.end());
  }
  const float far = (float)((double)a + ((double)b - a) * (pos - lo));
  for (std::size_t i = 0; i < sky.size(); ++i) {
    if (sky[i] >= kSkyThreshold) { (*depth)[i] = far; }
  }
  return true;
}

bool
MetalDepthAnything3::predict(const Input& in, Result* out, std::string* err,
                             const Progress& progress, const Stop& stop)
{
  const int V = (int)in.views.size();
  if (V < 1 || in.h < kPatch || in.w < kPatch || in.h % kPatch != 0 ||
      in.w % kPatch != 0) {
    return fail_(err, "depth-anything-3: views of a size that is a multiple "
                      "of 14");
  }
  for (const Picture& p : in.views) {
    if (p.data == nullptr || p.kind != in.views[0].kind) {
      return fail_(err, "depth-anything-3: every view of one kind");
    }
  }
  const bool posed = !in.w2c.empty();
  if (posed && ((int)in.w2c.size() != V || (int)in.K.size() != V)) {
    return fail_(err, "depth-anything-3: a camera a view, or none");
  }
  const bool use_cams = posed && _enc != nullptr;
  const bool gs = in.gaussians && _gs != nullptr;
  if (_cfg.nopo4d) {
    if (posed) {
      return fail_(err, "nopo4d: cameras in are not supported (the "
                        "release normalizes them as world-to-camera "
                        "where its encoder reads camera-to-world)");
    }
    if (!in.timestamps.empty() && (int)in.timestamps.size() != V) {
      return fail_(err, "nopo4d: a timestamp a view, or none");
    }
    if (in.cameras < 1 || V % in.cameras != 0) {
      return fail_(err, fmt("nopo4d: {} views are not {} cameras' frames",
                            V, in.cameras)());
    }
  } else if (in.dynamic) {
    return fail_(err, "depth-anything-3: only NoPo4D has 4-D heads");
  }
  if (in.gaussians && _gs == nullptr) {
    return fail_(err, "depth-anything-3: this model has no Gaussian head "
                      "(only the Giant models do)");
  }
  if (gs && _dec == nullptr) {
    return fail_(err, "depth-anything-3: the Gaussians need the cameras");
  }
  const int h = in.h, w = in.w, gh = h / kPatch, gw = w / kPatch;
  const int T = gh * gw, L = 1 + T, D = _cfg.dim, hin = _cfg.head_in;
  _tail = 0;
  if (!ensure_scratch_(V, h, w, gs, err,
                       _cfg.nopo4d ? std::max(in.cameras, 1) : 1) ||
      !reserve_accel_(V, T, err)) {
    return false;
  }
  // NoPo4D's time token (a timestamp a view, the backbone trained with
  // them): from alt_start each view's rows are L + 1.
  const bool timed = _cfg.time_token && !in.timestamps.empty();
  int Lc = L;
  if (!_have_stream) {
    _stream = _mc->make_command_stream();
    _have_stream = true;
  }
  auto stopped = [&]() {
    if (stop && stop()) {
      if (err != nullptr) { err->clear(); }
      return true;
    }
    return false;
  };
  _flops.begin();
  Scratch& s = *_s;
  *out = Result{};
  out->views = V;
  out->h = h;
  out->w = w;
  // The pictures, as they arrive.
  {
    const int kind = (int)in.views[0].kind;
    const std::size_t es = kind == 0 ? 1u : kind == 1 ? 2u : 4u;
    const std::size_t px = (std::size_t)3 * h * w * es;
    for (int v = 0; v < V; ++v) {
      std::memcpy(static_cast<char*>(s.src.contents()) + (std::size_t)v * px,
                  in.views[(std::size_t)v].data, px);
    }
  }
  std::vector<float> enc_tok;
  if (use_cams && !cam_encode_(in, &enc_tok, err)) { return false; }
  // THE REFERENCE VIEW: chosen after block alt_start - 2 (three views or
  // more, no cameras); with fewer views the first.
  const bool select = !use_cams && V >= 3 && _cfg.alt_start >= 0;
  int ref = 0;
  auto write_tokens = [&]() {
    // Each view's camera token: the reference token on the reference view,
    // the source token on the rest.
    const float* ct = static_cast<const float*>(_camtok.contents());
    float* o = static_cast<float*>(s.tok.contents());
    for (int v = 0; v < V; ++v) {
      std::memcpy(o + (std::size_t)v * D, ct + (v == ref ? 0 : D),
                  (std::size_t)D * 4u);
    }
  };
  if (!select && !use_cams && _cfg.alt_start >= 0) { write_tokens(); }
  auto cam_tokens_on_gpu = [&](ComputeEncoder& enc) {
    // The pose tokens' norm, the trunk across views, its norm -> tok.
    std::memcpy(s.tok.contents(), enc_tok.data(), enc_tok.size() * 4u);
    const CamEnc& ce = *_enc;
    ln32_(enc, _fn_ln32, s.tok, ce.tnw, ce.tnb, s.x, D, kLnEpsHead, V, V, V,
          0, D, 0);
    const int H = ce.heads, F4 = 4 * D;
    for (const CamEnc::Blk& b : ce.blk) {
      ln_(enc, _fn_ln, s.x, 0, b.n1w, b.n1b, s.n, 0, D, kLnEpsHead, V, V, V,
          0);
      _ops->gemm(enc, s.n, 0, b.qkvw, &b.qkvb, s.qkv, 0, V, 3 * D, D);
      enc.set_function(_fn_sattn);
      enc.set_buffer(0, s.qkv, 0);
      enc.set_buffer(1, s.att, 0);
      enc.set_constant(2, D);
      enc.set_constant(3, H);
      enc.set_constant(4, V);
      enc.dispatch({32u * (unsigned)V, (unsigned)H, 1}, {32, 1, 1});
      _flops.attention(H, (long long)V * V, D / H);
      _ops->gemm(enc, s.att, 0, b.pw, &b.pb, s.y, 0, V, D, D);
      gated_add_(enc, _fn_gadd, s.x, b.g1, s.y, D, V);
      ln_(enc, _fn_ln, s.x, 0, b.n2w, b.n2b, s.n, 0, D, kLnEpsHead, V, V, V,
          0);
      _ops->gemm(enc, s.n, 0, b.f1w, &b.f1b, s.hid, 0, V, F4, D);
      gelu_n_(enc, _fn_gelu, s.hid, (std::size_t)V * F4);
      _ops->gemm(enc, s.hid, 0, b.f2w, &b.f2b, s.y, 0, V, D, F4);
      gated_add_(enc, _fn_gadd, s.x, b.g2, s.y, D, V);
    }
    ln32_(enc, _fn_ln32, s.x, ce.onw, ce.onb, s.tok, D, kLnEpsHead, V, V, V,
          0, D, 0);
  };
  // THE BACKBONE.
  const auto& taps = _cfg.taps;
  int tap_next = 0;
  bool last_local = true;
  const int commit_every = stop ? 4 : 1 << 20;
  ComputeEncoder enc = _stream.begin_compute();
  if (use_cams) { cam_tokens_on_gpu(enc); }
  embed_(enc, in, gh, gw);
  for (int i = 0; i < _cfg.depth; ++i) {
    if (select && i == _cfg.alt_start - 1) {
      enc.end();
      if (!commit_("the backbone", err)) { return false; }
      // saddle_balanced (or the asked strategy) over the cls tokens.
      const float* xp = static_cast<const float*>(s.x.contents());
      std::vector<std::vector<double>> cls((std::size_t)V,
                                           std::vector<double>(D));
      for (int v = 0; v < V; ++v) {
        for (int c = 0; c < D; ++c) {
          cls[(std::size_t)v][(std::size_t)c] =
              xp[(std::size_t)v * L * D + (std::size_t)c];
        }
      }
      int pick = 0;
      if (in.ref_strategy == RefStrategy::kMiddle) {
        pick = V / 2;
      } else if (in.ref_strategy != RefStrategy::kFirst) {
        // In f32 as the reference.
        std::vector<std::vector<float>> nf((std::size_t)V,
                                           std::vector<float>(D));
        std::vector<float> norm((std::size_t)V), var((std::size_t)V);
        for (int v = 0; v < V; ++v) {
          float ss = 0;
          for (int c = 0; c < D; ++c) {
            const float a = (float)cls[(std::size_t)v][(std::size_t)c];
            ss += a * a;
          }
          norm[(std::size_t)v] = std::sqrt(ss);
          float mean = 0;
          for (int c = 0; c < D; ++c) {
            nf[(std::size_t)v][(std::size_t)c] =
                (float)cls[(std::size_t)v][(std::size_t)c] /
                norm[(std::size_t)v];
            mean += nf[(std::size_t)v][(std::size_t)c];
          }
          mean /= (float)D;
          float q = 0;
          for (int c = 0; c < D; ++c) {
            const float d = nf[(std::size_t)v][(std::size_t)c] - mean;
            q += d * d;
          }
          var[(std::size_t)v] = q / (float)(D - 1);
        }
        std::vector<float> sim((std::size_t)V * V);
        for (int a = 0; a < V; ++a) {
          for (int b = 0; b < V; ++b) {
            float d = 0;
            for (int c = 0; c < D; ++c) {
              d += nf[(std::size_t)a][(std::size_t)c] *
                   nf[(std::size_t)b][(std::size_t)c];
            }
            sim[(std::size_t)a * V + b] = d - (a == b ? 1.0f : 0.0f);
          }
        }
        if (in.ref_strategy == RefStrategy::kSaddleSimRange) {
          float best = -INFINITY;
          for (int a = 0; a < V; ++a) {
            float mx = -INFINITY, mn = INFINITY;
            for (int b = 0; b < V; ++b) {
              mx = std::max(mx, sim[(std::size_t)a * V + b]);
              mn = std::min(mn, sim[(std::size_t)a * V + b]);
            }
            if (mx - mn > best) {
              best = mx - mn;
              pick = a;
            }
          }
        } else {
          std::vector<float> score((std::size_t)V);
          for (int a = 0; a < V; ++a) {
            float t = 0;
            for (int b = 0; b < V; ++b) { t += sim[(std::size_t)a * V + b]; }
            score[(std::size_t)a] = t / (float)(V - 1);
          }
          auto nz = [&](std::vector<float>& m) {
            const auto [lo, hi] = std::minmax_element(m.begin(), m.end());
            const float l = *lo, d = *hi - *lo + 1e-8f;
            for (float& x : m) { x = (x - l) / d; }
          };
          nz(score);
          nz(norm);
          nz(var);
          float best = INFINITY;
          for (int a = 0; a < V; ++a) {
            const float b = std::fabs(score[(std::size_t)a] - 0.5f) +
                            std::fabs(norm[(std::size_t)a] - 0.5f) +
                            std::fabs(var[(std::size_t)a] - 0.5f);
            if (b < best) {
              best = b;
              pick = a;
            }
          }
        }
      }
      out->natural_ref_view = pick;
      ref = in.force_ref >= 0 && in.force_ref < V ? in.force_ref : pick;
      out->ref_view = ref;
      write_tokens();
      if (stopped()) { return false; }
      enc = _stream.begin_compute();
    }
    if (i == _cfg.alt_start) {
      enc.set_function(_fn_settok);
      enc.set_buffer(0, s.x, 0);
      enc.set_buffer(1, s.tok, 0);
      enc.set_constant(2, D);
      enc.set_constant(3, L);
      enc.set_constant(4, V);
      enc.dispatch({(unsigned)D, (unsigned)V, 1}, {64, 4, 1});
      if (timed) {
        // The reference inserts the time tokens into the REORDERED views
        // (the reference first, the views before it one later) with the
        // timestamps in their own order: view v carries the timestamp of
        // the position it was moved to. With no reference picked, its own.
        float* tt = static_cast<float*>(s.ttok.contents());
        const int half_ = D / 2;
        for (int v = 0; v < V; ++v) {
          const int pos = !select ? v : v == ref ? 0 : v < ref ? v + 1 : v;
          const float ts = in.timestamps[(std::size_t)pos];
          for (int k = 0; k < half_; ++k) {
            // In f32 as torch: 10000 ** (k / half), its reciprocal.
            const float fq = 1.0f / std::pow(10000.0f,
                                             (float)k / (float)half_);
            const float a = ts * fq;
            tt[(std::size_t)v * D + k] = std::sin(a);
            tt[(std::size_t)v * D + half_ + k] = std::cos(a);
          }
        }
        const unsigned n = (unsigned)(V * L * D);
        enc.set_function(_fn_copy);
        enc.set_buffer(0, s.x, 0);
        enc.set_buffer(1, s.hid, 0);
        enc.set_constant(2, n);
        enc.dispatch({n, 1, 1}, {256, 1, 1});
        enc.set_function(_fn_widen);
        enc.set_buffer(0, s.hid, 0);
        enc.set_buffer(1, s.ttok, 0);
        enc.set_buffer(2, s.x, 0);
        enc.set_constant(3, D);
        enc.set_constant(4, L);
        enc.set_constant(5, V);
        enc.dispatch({(unsigned)D, (unsigned)(L + 1), (unsigned)V},
                     {64, 4, 1});
        Lc = L + 1;
        _tail = 1;
      }
    }
    block_(enc, i, V, Lc, gh, gw);
    const bool global =
        _cfg.alt_start >= 0 && i >= _cfg.alt_start && i % 2 == 1;
    last_local = !global;
    if (!global && _cfg.cat_token) {
      const unsigned n = (unsigned)(V * Lc * D);
      enc.set_function(_fn_copy);
      enc.set_buffer(0, s.x, 0);
      enc.set_buffer(1, s.lx, 0);
      enc.set_constant(2, n);
      enc.dispatch({n, 1, 1}, {256, 1, 1});
    }
    if (tap_next < 4 && i == taps[tap_next]) {
      tap_(enc, tap_next, V, Lc, last_local);
      ++tap_next;
    }
    if ((i + 1) % commit_every == 0 && i + 1 < _cfg.depth) {
      enc.end();
      if (!commit_("the backbone", err)) { return false; }
      if (stopped()) { return false; }
      enc = _stream.begin_compute();
    }
    if (progress) {
      progress(0.7 * (double)(i + 1) / _cfg.depth, "backbone");
    }
  }
  enc.end();
  if (!commit_("the backbone", err)) { return false; }
  if (stopped()) { return false; }
  if (!select) {
    out->ref_view = V >= 3 && !use_cams && _cfg.alt_start >= 0 ? 0 : -1;
  }
  if (_debug != nullptr) {
    _debug->taps.assign(4, {});
    _debug->cam_tokens.assign(4, {});
    for (int k = 0; k < 4; ++k) {
      const float* t = static_cast<const float*>(s.tap[k].contents());
      _debug->taps[k].assign(t, t + (std::size_t)V * T * hin);
      const float* c = static_cast<const float*>(s.camtok[k].contents());
      _debug->cam_tokens[k].assign(c, c + (std::size_t)V * hin);
    }
    if (use_cams) {
      const float* t = static_cast<const float*>(s.tok.contents());
      _debug->enc_tokens.assign(t, t + (std::size_t)V * D);
    }
  }
  // THE CAMERAS from the last tap's camera tokens.
  if (_dec) {
    const float* c = static_cast<const float*>(s.camtok[3].contents());
    std::vector<float> tok(c, c + (std::size_t)V * hin);
    cam_decode_(tok, V, h, w, _cfg.nopo4d ? std::max(in.cameras, 1) : 0, out);
  }
  // THE DEPTH, a view at a time.
  const std::size_t hw = (std::size_t)h * w;
  const bool has_conf = _head->out > 1;
  out->depth.resize((std::size_t)V * hw);
  if (has_conf) { out->conf.resize((std::size_t)V * hw); }
  if (_head->sky) { out->sky.resize((std::size_t)V * hw); }
  for (int v = 0; v < V; ++v) {
    ComputeEncoder e = _stream.begin_compute();
    dpt_view_(e, *_head, v, V, gh, gw, h, w, in);
    e.end();
    if (!commit_("the depth head", err)) { return false; }
    const float* o = static_cast<const float*>(s.out.contents());
    const int K = _head->out;
    for (std::size_t p = 0; p < hw; ++p) {
      out->depth[(std::size_t)v * hw + p] = std::exp(o[p * K]);
      if (has_conf) {
        out->conf[(std::size_t)v * hw + p] = std::exp(o[p * K + K - 1]) + 1;
      }
    }
    if (_head->sky) {
      const float* sk = o + hw * (std::size_t)K;
      for (std::size_t p = 0; p < hw; ++p) {
        out->sky[(std::size_t)v * hw + p] = std::max(sk[p], 0.0f);
      }
    }
    if (stopped()) { return false; }
    if (progress) {
      progress(0.7 + (gs || in.dynamic ? 0.1 : 0.3) * (double)(v + 1) / V,
               "depth");
    }
  }
  _tail = 0;
  if (_head->sky && in.sky_to_far) {
    out->raw_depth = out->depth;
    sky_to_far(out->sky, &out->depth);
  }
  if (_cfg.nopo4d && in.dynamic) {
    return nopo4d_heads_(in, gh, gw, out, err, progress, stop);
  }
  if (!gs) { return true; }
  // THE GAUSSIAN HEAD, a view at a time, then the adapter.
  const int K = _gs->out, Kr = K - 1;
  std::vector<float> raw((std::size_t)V * hw * Kr);
  std::vector<float> dens((std::size_t)V * hw);
  for (int v = 0; v < V; ++v) {
    ComputeEncoder e = _stream.begin_compute();
    dpt_view_(e, *_gs, v, V, gh, gw, h, w, in);
    e.end();
    if (!commit_("the Gaussian head", err)) { return false; }
    const float* o = static_cast<const float*>(s.out.contents());
    for (std::size_t p = 0; p < hw; ++p) {
      std::memcpy(&raw[((std::size_t)v * hw + p) * Kr], o + p * K,
                  (std::size_t)Kr * 4u);
      dens[(std::size_t)v * hw + p] = sigmoid_(o[p * K + Kr]);
    }
    if (stopped()) { return false; }
    if (progress) { progress(0.8 + 0.15 * (double)(v + 1) / V, "Gaussians"); }
  }
  std::vector<std::array<float, 16>> gt;
  if (posed) {
    for (const M4& m : normalize_w2c_(in.w2c)) {
      std::array<float, 16> a;
      for (int i = 0; i < 16; ++i) { a[i] = (float)m[i]; }
      gt.push_back(a);
    }
  }
  gaussians_(*out, raw, posed ? &gt : nullptr, out);
  out->gaussians.opacities = std::move(dens);
  if (_debug != nullptr) {
    _debug->raw_gs = std::move(raw);
    _debug->densities = out->gaussians.opacities;
  }
  if (progress) { progress(1.0, "Gaussians"); }
  return true;
}

// ---- NoPo4D -----------------------------------------------------------------

struct MetalDepthAnything3::Motion {
  struct Blk {
    SharedBuffer n1w, n1b, n2w, n2b;            // f32
    SharedBuffer qkv, pw, pb, f1w, f1b, f2w, f2b;
  };
  std::vector<std::vector<Blk>> layers;         // a stack a tap
  SharedBuffer te;                              // f32 [2, Dm]
  SharedBuffer ones;                            // f32 [Dm]: no layer scale
};

namespace {

constexpr int kHd128 = 128;
// The Gaussian adapter's damping of the higher SH degrees: colour 1 then
// 0.1 * 0.25^l, opacity 0.1 then the same.
float
sh_mask_(int k, bool opacity)
{
  if (k == 0) { return opacity ? 0.1f : 1.0f; }
  int l = 0;
  while ((l + 1) * (l + 1) <= k) { ++l; }
  return 0.1f * std::pow(0.25f, (float)l);
}

}  // namespace

bool
MetalDepthAnything3::load_nopo4d_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  const std::string pre = "encoder.motion_encoder.";
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) {
      if (ok) {
        fail_(err, fmt("nopo4d: tensor '{}' is missing or not its shape",
                       what)());
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, n, false, kKey), n);
  };
  auto f = [&](const std::string& n) {
    return keep(f32_entry_(w, mc, n), n);
  };
  _motion = std::make_unique<Motion>();
  Motion& m = *_motion;
  m.layers.resize(4);
  for (int k = 0; k < 4 && ok; ++k) {
    for (int j = 0; j < _cfg.motion_blocks && ok; ++j) {
      const std::string p = fmt("{}layer_blocks.{}.{}.", pre, k, j)();
      Motion::Blk b;
      b.n1w = f(p + "norm1.weight");
      b.n1b = f(p + "norm1.bias");
      b.n2w = f(p + "norm2.weight");
      b.n2b = f(p + "norm2.bias");
      b.qkv = t(p + "attn.qkv.weight");
      b.pw = t(p + "attn.proj.weight");
      b.pb = t(p + "attn.proj.bias");
      b.f1w = t(p + "mlp.fc1.weight");
      b.f1b = t(p + "mlp.fc1.bias");
      b.f2w = t(p + "mlp.fc2.weight");
      b.f2b = t(p + "mlp.fc2.bias");
      m.layers[(std::size_t)k].push_back(std::move(b));
    }
  }
  m.te = f(pre + "temporal_embed");
  if (!ok) { return false; }
  m.ones = relayvsr::upload_f32(
      mc, std::vector<float>((std::size_t)_cfg.motion_dim, 1.0f));
  _held += dev_bytes_(m.ones.byte_size());
  _vel = std::make_unique<Dpt>();
  if (!load_dpt_(pre + "velocity_head.", DptKind::kN4Vel, _vel.get(),
                 err)) {
    return false;
  }
  _n4gs = std::make_unique<Dpt>();
  if (!load_dpt_("encoder.gaussian_head.gaussian_param_head.",
                 DptKind::kN4Gs, _n4gs.get(), err)) {
    return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (attention128_fn_((i & 2) != 0, (i & 1) != 0) == nullptr) {
      return fail_(err, "nopo4d: the head-dim-128 attention did not load");
    }
  }
  return true;
}

const ComputeFunction*
MetalDepthAnything3::attention128_fn_(bool aq, bool ak)
{
  const int i = (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn128[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, false);
    MetalSageAttention::pv8_constants(fc, false);
    _fn_attn128[i] = _lib_attn.function(
        _nax ? "attn_steel_nax_h_bd128" : "attn_steel_h_bd128", fc);
    _have_attn128[i] = _fn_attn128[i].valid();
    if (!_have_attn128[i]) { return nullptr; }
  }
  return &_fn_attn128[i];
}

// The motion block's q|k|v [B L, 3 H 128] through the head-dim-128 flash
// attention into att [B L, H 128].
void
MetalDepthAnything3::attend128_(ComputeEncoder& enc, int B, int L, int H)
{
  const int D = H * kHd128;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  const std::int64_t row = 3 * (std::int64_t)D, batch = (std::int64_t)L * row;
  Scratch& s = *_s;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = kHd128;
  p.qL = L;
  p.kL = L;
  p.gqa_factor = 1;
  p.scale = 1.0f / std::sqrt((float)kHd128);
  p.NQ = (L + bq - 1) / bq;
  p.NK = (L + bk - 1) / bk;
  p.NQ_aligned = L / bq;
  p.NK_aligned = L / bk;
  p.qL_rem = L - p.NQ_aligned * bq;
  p.kL_rem = L - p.NK_aligned * bk;
  for (auto* st : {p.Q_strides, p.K_strides, p.V_strides}) {
    st[0] = batch;
    st[1] = kHd128;
    st[2] = row;
  }
  p.O_strides[0] = (std::int64_t)L * D;
  p.O_strides[1] = kHd128;
  p.O_strides[2] = D;
  _flops.attention((long long)B * H, (long long)L * L, kHd128);
  const ComputeFunction* fn = attention128_fn_(L % bq == 0, L % bk == 0);
  if (fn == nullptr) { return; }
  enc.set_function(*fn);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, s.qkv, (std::size_t)D * 2u);
  enc.set_buffer(2, s.qkv, (std::size_t)D * 4u);
  enc.set_buffer(3, s.att, 0);
  enc.set_constant_bytes(4, &p, sizeof(p));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)B},
               {32, 4, 1});
}

// One plain ViT block of the motion encoder over a pair's tokens (f32
// stream s.x [rows, Dm]): LayerNorm (eps 1e-6), q|k|v (no bias), dense
// attention, the projection, the residual; LayerNorm, GELU MLP, residual.
void
MetalDepthAnything3::motion_block_(ComputeEncoder& enc, int k, int rows)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int Dm = _cfg.motion_dim, Fm = _cfg.motion_ffn;
  for (const Motion::Blk& b : _motion->layers[(std::size_t)k]) {
    ln_(enc, _fn_ln, s.x, 0, b.n1w, b.n1b, s.n, 0, Dm, kLnEps, rows, rows,
        rows, 0);
    op.gemm(enc, s.n, 0, b.qkv, nullptr, s.qkv, 0, rows, 3 * Dm, Dm);
    attend128_(enc, 1, rows, _cfg.motion_heads);
    op.gemm(enc, s.att, 0, b.pw, &b.pb, s.y, 0, rows, Dm, Dm);
    gated_add_(enc, _fn_gadd, s.x, _motion->ones, s.y, Dm, rows);
    ln_(enc, _fn_ln, s.x, 0, b.n2w, b.n2b, s.n, 0, Dm, kLnEps, rows, rows,
        rows, 0);
    op.gemm(enc, s.n, 0, b.f1w, &b.f1b, s.hid, 0, rows, Fm, Dm);
    gelu_n_(enc, _fn_gelu, s.hid, (std::size_t)rows * Fm);
    op.gemm(enc, s.hid, 0, b.f2w, &b.f2b, s.y, 0, rows, Dm, Fm);
    gated_add_(enc, _fn_gadd, s.x, _motion->ones, s.y, Dm, rows);
  }
}

void
MetalDepthAnything3::nopo4d_voxelize(const float* feats, int C,
                                     const float* pts, const float* conf,
                                     const float* times, int frames,
                                     std::size_t n, float voxel,
                                     std::vector<float>* out_feats,
                                     std::vector<float>* out_pts,
                                     std::vector<float>* out_times)
{
  // Each point's bin, as torch: f32 quotients rounded half to even.
  struct Key {
    std::int64_t b[4];
  };
  std::vector<Key> key(n);
  for (std::size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 3; ++c) {
      key[i].b[c] = (std::int64_t)std::nearbyint(pts[i * 3 + c] / voxel);
    }
    key[i].b[3] = times != nullptr
                      ? (std::int64_t)std::nearbyint(times[i] *
                                                     (float)frames)
                      : 0;
  }
  std::vector<std::uint32_t> ord(n);
  std::iota(ord.begin(), ord.end(), 0u);
  // torch.unique's order (the bins lexicographically); within a voxel the
  // points in their own order, as index_add_ sums them.
  std::sort(ord.begin(), ord.end(), [&](std::uint32_t a, std::uint32_t b) {
    for (int c = 0; c < 4; ++c) {
      if (key[a].b[c] != key[b].b[c]) { return key[a].b[c] < key[b].b[c]; }
    }
    return a < b;
  });
  auto same = [&](std::uint32_t a, std::uint32_t b) {
    return std::memcmp(key[a].b, key[b].b, sizeof(Key)) == 0;
  };
  // The voxels counted first, so each output is made once at its size (a
  // vector grown a voxel at a time holds up to twice it, and three times
  // while it moves).
  std::size_t G = n > 0 ? 1 : 0;
  for (std::size_t i = 1; i < n; ++i) { G += same(ord[i - 1], ord[i]) ? 0 : 1; }
  out_feats->assign(G * (std::size_t)C, 0.0f);
  out_pts->assign(G * 3, 0.0f);
  if (out_times != nullptr) {
    if (times != nullptr) {
      out_times->assign(G, 0.0f);
    } else {
      out_times->clear();
    }
  }
  std::vector<float> e;
  std::size_t gi = 0;
  for (std::size_t g = 0; g < n;) {
    std::size_t end = g + 1;
    while (end < n && same(ord[g], ord[end])) { ++end; }
    // The confidence's softmax over the voxel (scatter_softmax: the max
    // taken off, exp, over the sum), in f32.
    float mx = -INFINITY;
    for (std::size_t i = g; i < end; ++i) { mx = std::max(mx, conf[ord[i]]); }
    e.resize(end - g);
    float sum = 0;
    for (std::size_t i = g; i < end; ++i) {
      e[i - g] = std::exp(conf[ord[i]] - mx);
      sum += e[i - g];
    }
    const std::size_t of = gi * (std::size_t)C, op = gi * 3;
    float tsum = 0;
    for (std::size_t i = g; i < end; ++i) {
      const float wgt = e[i - g] / sum;
      const std::size_t s = ord[i];
      for (int c = 0; c < C; ++c) {
        (*out_feats)[of + (std::size_t)c] += feats[s * C + c] * wgt;
      }
      for (int c = 0; c < 3; ++c) {
        (*out_pts)[op + (std::size_t)c] += pts[s * 3 + c] * wgt;
      }
      if (times != nullptr) { tsum += times[s] * wgt; }
    }
    if (out_times != nullptr && times != nullptr) { (*out_times)[gi] = tsum; }
    ++gi;
    g = end;
  }
}

bool
MetalDepthAnything3::nopo4d_heads_(const Input& in, int gh, int gw,
                                   Result* out, std::string* err,
                                   const Progress& progress,
                                   const Stop& stop)
{
  auto stopped = [&]() {
    if (stop && stop()) {
      if (err != nullptr) { err->clear(); }
      return true;
    }
    return false;
  };
  Scratch& s = *_s;
  const int V = out->views, h = out->h, w = out->w, T = gh * gw;
  const int hin = _cfg.head_in, Dm = _cfg.motion_dim;
  const int C = std::max(in.cameras, 1), F = V / C;
  const bool timed = !in.timestamps.empty();
  const bool moving = timed && F > 1;
  const std::size_t hw = (std::size_t)h * w;
  // THE GAUSSIAN HEAD a view at a time (the taps are overwritten by the
  // motion encoder next), its raw channels read back.
  const int K = _n4gs->out;
  std::vector<float> raw((std::size_t)V * hw * K);
  for (int v = 0; v < V; ++v) {
    ComputeEncoder e = _stream.begin_compute();
    dpt_view_(e, *_n4gs, v, V, gh, gw, h, w, in);
    e.end();
    if (!commit_("the Gaussian head", err)) { return false; }
    std::memcpy(&raw[(std::size_t)v * hw * K], s.out.contents(),
                hw * (std::size_t)K * 4u);
    if (stopped()) { return false; }
    if (progress) { progress(0.8 + 0.05 * (double)(v + 1) / V, "Gaussians"); }
  }
  // THE MOTION ENCODER, a tap and a frame pair at a time: the forward
  // tokens over the tap in place, the backward ones into btap.
  std::vector<float> vf, vb;
  if (moving) {
    const int rows = 2 * C * T;
    for (int k = 0; k < 4; ++k) {
      for (int p = 0; p + 1 < F; ++p) {
        ComputeEncoder e = _stream.begin_compute();
        e.set_function(_fn_pair);
        e.set_buffer(0, s.tap[k], 0);
        e.set_buffer(1, _motion->te, 0);
        e.set_buffer(2, s.x, 0);
        e.set_constant(3, Dm);
        e.set_constant(4, T);
        e.set_constant(5, C);
        e.set_constant(6, F);
        e.set_constant(7, p);
        e.dispatch({(unsigned)Dm, (unsigned)rows, 1}, {64, 4, 1});
        motion_block_(e, k, rows);
        e.set_function(_fn_unpair);
        e.set_buffer(0, s.x, 0);
        e.set_buffer(1, s.tap[k], 0);
        e.set_buffer(2, s.btap[k], 0);
        e.set_constant(3, Dm);
        e.set_constant(4, T);
        e.set_constant(5, C);
        e.set_constant(6, F);
        e.set_constant(7, p);
        e.set_constant(8, p + 2 == F ? 1 : 0);
        e.dispatch({(unsigned)Dm, (unsigned)rows, 1}, {64, 4, 1});
        e.end();
        if (!commit_("the motion encoder", err)) { return false; }
        if (stopped()) { return false; }
      }
      if (progress) {
        progress(0.85 + 0.05 * (double)(k + 1) / 4, "motion");
      }
    }
    if (_debug != nullptr) {
      _debug->mfwd.assign(4, {});
      _debug->mbwd.assign(4, {});
      for (int k = 0; k < 4; ++k) {
        const float* a = static_cast<const float*>(s.tap[k].contents());
        const float* b = static_cast<const float*>(s.btap[k].contents());
        _debug->mfwd[k].assign(a, a + (std::size_t)V * T * hin);
        _debug->mbwd[k].assign(b, b + (std::size_t)V * T * hin);
      }
    }
    // THE VELOCITY HEAD on the forward and the backward tokens.
    vf.resize((std::size_t)V * hw * 9);
    vb.resize((std::size_t)V * hw * 9);
    for (int dir = 0; dir < 2; ++dir) {
      std::vector<float>& dst = dir == 0 ? vf : vb;
      for (int v = 0; v < V; ++v) {
        ComputeEncoder e = _stream.begin_compute();
        dpt_view_(e, *_vel, v, V, gh, gw, h, w, in,
                  dir == 0 ? s.tap : s.btap);
        e.end();
        if (!commit_("the velocity head", err)) { return false; }
        std::memcpy(&dst[(std::size_t)v * hw * 9], s.out.contents(),
                    hw * 9u * 4u);
        if (stopped()) { return false; }
      }
      if (progress) {
        progress(0.9 + 0.04 * (double)(dir + 1) / 2, "velocity");
      }
    }
  }
  // THE GAUSSIANS a pixel: the point, the velocity (camera-space shift
  // and depth change turned into the world), the scale in the world, then
  // the raw parameters [40] and the fusion's confidence, as the release
  // assembles them -- in f32.
  const int d_sh = (_cfg.sh_degree + 1) * (_cfg.sh_degree + 1);
  const int kRaw = K - 1;              // opacity .. opacity_sh
  const int kFeat = kRaw + 13;         // + cov_t, velocities, omegas
  const std::size_t N = (std::size_t)V * hw;
  std::vector<float> feats(N * kFeat), pts(N * 3), conf(N), times;
  if (timed) { times.resize(N); }
  // Each view's time step forward and backward (the boundary frames
  // repeat their neighbour's).
  std::vector<float> dtf((std::size_t)V, 0.0f), dtb((std::size_t)V, 0.0f);
  if (moving) {
    for (int c = 0; c < C; ++c) {
      for (int fr = 0; fr < F; ++fr) {
        const float* ts = &in.timestamps[(std::size_t)c * F];
        const int a = std::min(fr, F - 2), b = std::max(fr, 1);
        dtf[(std::size_t)(c * F + fr)] = ts[a + 1] - ts[a];
        dtb[(std::size_t)(c * F + fr)] = ts[b] - ts[b - 1];
      }
    }
  }
  for (int v = 0; v < V; ++v) {
    const std::array<float, 16>& E = out->w2c[(std::size_t)v];
    const std::array<float, 9>& Kc = out->K[(std::size_t)v];
    const float fx = Kc[0], fy = Kc[4], cx = Kc[2], cy = Kc[5];
    // The renderer-facing scale: 0.1 (w / fx / w + h / fy / h), as the
    // adapter takes it off the normalized intrinsics' inverse.
    const float mult =
        0.1f * (((float)w / fx) * (1.0f / (float)w) +
                ((float)h / fy) * (1.0f / (float)h));
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const std::size_t px = (std::size_t)y * w + x;
        const std::size_t i = (std::size_t)v * hw + px;
        const float Z = out->depth[i];
        const float xc = ((float)x - cx) * Z / fx;
        const float yc = ((float)y - cy) * Z / fy;
        float* P = &pts[i * 3];
        for (int r = 0; r < 3; ++r) {
          // c2w = [R^T | -R^T t] (the closed-form inverse of w2c).
          const float tr = -(E[0 * 4 + r] * E[3] + E[1 * 4 + r] * E[7] +
                             E[2 * 4 + r] * E[11]);
          P[r] = E[0 * 4 + r] * xc + E[1 * 4 + r] * yc + E[2 * 4 + r] * Z +
                 tr;
        }
        const float* r = &raw[i * K];
        float* o = &feats[i * kFeat];
        o[0] = r[0];
        const float smin = _cfg.scale_min, smax = _cfg.scale_max;
        for (int c = 0; c < 3; ++c) {
          o[1 + c] = (smin + (smax - smin) * sigmoid_(r[1 + c])) * Z * mult;
        }
        std::copy(r + 4, r + kRaw, o + 4);
        conf[i] = r[kRaw];
        if (timed) { times[i] = in.timestamps[(std::size_t)v]; }
        float* m = o + kRaw;   // cov_t, vel f, vel b, omega f, omega b
        std::fill(m, m + 13, 0.0f);
        if (!moving) { continue; }
        float cov[2];
        for (int dir = 0; dir < 2; ++dir) {
          const float* q = &(dir == 0 ? vf : vb)[i * 9];
          const float dt = dir == 0 ? dtf[(std::size_t)v]
                                    : dtb[(std::size_t)v];
          const float prob = sigmoid_(q[7]);
          cov[dir] = dt + q[8];
          const float du = std::tanh(q[0]) * (float)w * prob;
          const float dv = std::tanh(q[1]) * (float)h * prob;
          const float dZ = std::tanh(q[2]) * prob;
          const float Z2 = std::max(Z + dZ, 1e-6f);
          const float dX =
              (((float)x + du - cx) * Z2 - ((float)x - cx) * Z) / fx;
          const float dY =
              (((float)y + dv - cy) * Z2 - ((float)y - cy) * Z) / fy;
          const float d[3] = {dX, dY, Z2 - Z};
          const float inv = std::max(dt, 1e-6f);
          float* vel = m + 1 + 3 * dir;
          for (int a = 0; a < 3; ++a) {
            // R_c2w = R_w2c^T.
            vel[a] = (E[0 * 4 + a] * d[0] + E[1 * 4 + a] * d[1] +
                      E[2 * 4 + a] * d[2]) / inv;
          }
          std::copy(q + 3, q + 6, m + 7 + 3 * dir);
        }
        m[0] = (cov[0] + cov[1]) / 2.0f;
      }
    }
  }
  if (_debug != nullptr) {
    _debug->raw_gs = raw;
    _debug->vel_fwd = vf;
    _debug->vel_bwd = vb;
    _debug->anchor = feats;
    _debug->points = pts;
  }
  raw.clear();
  raw.shrink_to_fit();
  vf.clear();
  vf.shrink_to_fit();
  vb.clear();
  vb.shrink_to_fit();
  // THE FUSION (or one a pixel), then the adapter.
  std::vector<float> gf, gp, gt;
  if (_cfg.voxel_size > 0) {
    nopo4d_voxelize(feats.data(), kFeat, pts.data(), conf.data(),
                    timed ? times.data() : nullptr, F, N, _cfg.voxel_size,
                    &gf, &gp, timed ? &gt : nullptr);
  } else {
    gf = std::move(feats);
    gp = std::move(pts);
    gt = std::move(times);
  }
  feats.clear();
  feats.shrink_to_fit();
  const std::size_t G = gp.size() / 3;
  Dynamic& d = out->dynamic;
  d = Dynamic{};
  d.d_sh = d_sh;
  d.means = std::move(gp);
  d.scales.resize(G * 3);
  d.rotations.resize(G * 4);
  d.sh.resize(G * 3 * d_sh);
  d.opacities.resize(G);
  d.opacity_sh.resize(G * d_sh);
  if (moving) {
    d.t = std::move(gt);
    d.cov_t.resize(G);
    d.ms3_fwd.resize(G * 3);
    d.ms3_bwd.resize(G * 3);
    d.omega_fwd.resize(G * 3);
    d.omega_bwd.resize(G * 3);
  }
  const float cov_div = std::log(0.05f) / -0.5f;
  for (std::size_t g = 0; g < G; ++g) {
    const float* f = &gf[g * kFeat];
    d.opacities[g] = sigmoid_(f[0]);
    std::copy(f + 1, f + 4, &d.scales[g * 3]);
    const float nr = std::sqrt(f[4] * f[4] + f[5] * f[5] + f[6] * f[6] +
                               f[7] * f[7]) + 1e-8f;
    for (int c = 0; c < 4; ++c) { d.rotations[g * 4 + c] = f[4 + c] / nr; }
    const float* sh = f + 8;
    for (int ch = 0; ch < 3; ++ch) {
      for (int k = 0; k < d_sh; ++k) {
        d.sh[(g * 3 + ch) * d_sh + k] = sh[ch * d_sh + k] * sh_mask_(k, false);
      }
    }
    const float* osh = sh + 3 * d_sh + 3;   // past the position residual
    for (int k = 0; k < d_sh; ++k) {
      d.opacity_sh[g * d_sh + k] = osh[k] * sh_mask_(k, true);
    }
    if (moving) {
      const float* m = osh + d_sh;
      d.cov_t[g] = m[0] * m[0] / cov_div;
      std::copy(m + 1, m + 4, &d.ms3_fwd[g * 3]);
      std::copy(m + 4, m + 7, &d.ms3_bwd[g * 3]);
      std::copy(m + 7, m + 10, &d.omega_fwd[g * 3]);
      std::copy(m + 10, m + 13, &d.omega_bwd[g * 3]);
    }
  }
  if (progress) { progress(1.0, "Gaussians"); }
  return true;
}

std::uint64_t
MetalDepthAnything3::nopo4d_result_bytes(const Config& cfg, int views, int h,
                                         int w)
{
  const std::uint64_t N = (std::uint64_t)std::max(views, 1) *
                          (std::uint64_t)h * (std::uint64_t)w;
  const std::uint64_t d_sh =
      (std::uint64_t)((cfg.sh_degree + 1) * (cfg.sh_degree + 1));
  const std::uint64_t kRaw = 9u + 4u * d_sh + 2u, kFeat = kRaw + 13u;
  // The depth, confidence and cameras (result_bytes); the raw Gaussian and
  // velocity channels; the features, points, confidences and times; the
  // fusion's keys and order and its output; the cloud.
  std::uint64_t b = result_bytes(cfg, views, h, w, false);
  b += N * (kRaw + 1u) * 4u + N * 18u * 4u;
  b += N * (kFeat + 3u + 1u + 1u) * 4u;
  if (cfg.voxel_size > 0) {
    b += N * (32u + 4u) + N * (kFeat + 3u + 1u) * 4u;
  }
  b += N * (3u + 3u + 4u + 3u * d_sh + 1u + d_sh + 2u + 12u) * 4u;
  return b;
}

}  // namespace genai
}  // namespace vpipe
