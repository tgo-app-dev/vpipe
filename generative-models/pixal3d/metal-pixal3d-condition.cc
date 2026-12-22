#include "generative-models/pixal3d/metal-pixal3d-condition.h"

#include "common/vpipe-format.h"
#include "generative-models/pil-resize.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

// 4x4 row-major helpers, in double (the reference's fp32 inverse and
// products land within an ulp or two of these, far inside its bar).
using M4 = std::array<double, 16>;

M4
mul_(const M4& a, const M4& b)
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

bool
inv_(const M4& m, M4* out)
{
  // Gauss-Jordan with partial pivoting.
  double a[4][8];
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      a[i][j] = m[i * 4 + j];
      a[i][4 + j] = i == j ? 1 : 0;
    }
  }
  for (int c = 0; c < 4; ++c) {
    int p = c;
    for (int r = c + 1; r < 4; ++r) {
      if (std::fabs(a[r][c]) > std::fabs(a[p][c])) { p = r; }
    }
    if (std::fabs(a[p][c]) < 1e-12) { return false; }
    if (p != c) {
      for (int j = 0; j < 8; ++j) { std::swap(a[p][j], a[c][j]); }
    }
    const double d = a[c][c];
    for (int j = 0; j < 8; ++j) { a[c][j] /= d; }
    for (int r = 0; r < 4; ++r) {
      if (r == c) { continue; }
      const double f = a[r][c];
      for (int j = 0; j < 8; ++j) { a[r][j] -= f * a[c][j]; }
    }
  }
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) { (*out)[i * 4 + j] = a[i][4 + j]; }
  }
  return true;
}

M4
to_d_(const std::array<float, 16>& f)
{
  M4 d{};
  for (int i = 0; i < 16; ++i) { d[i] = f[i]; }
  return d;
}

// torch.linspace(-1, 1, n) in float, as ATen's CPU kernel makes it: the
// first half from the start, the rest from the end.
std::vector<float>
linspace_(int n)
{
  std::vector<float> v((std::size_t)n);
  if (n == 1) {
    v[0] = -1.0f;
    return v;
  }
  const float step = 2.0f / (float)(n - 1);
  const int half = n / 2;
  for (int i = 0; i < n; ++i) {
    v[(std::size_t)i] = i < half ? -1.0f + step * (float)i
                                 : 1.0f - step * (float)(n - i - 1);
  }
  return v;
}

}  // namespace

MetalPixal3dCondition::~MetalPixal3dCondition() = default;

std::unique_ptr<MetalPixal3dCondition>
MetalPixal3dCondition::load(std::shared_ptr<WeightSet> naf,
                            metal_compute::MetalCompute* mc,
                            std::string* err)
{
  std::unique_ptr<MetalPixal3dCondition> m(new MetalPixal3dCondition());
  m->_ws = naf;
  m->_mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  m->_lib = mc->load_library("pixal3d");
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_first, "px_first_conv"}, {&m->_fn_gnp, "px_gn_partial"},
      {&m->_fn_gnr, "px_gn_reduce"},    {&m->_fn_gns, "px_gn_silu"},
      {&m->_fn_keys, "px_keys"},        {&m->_fn_sample, "px_sample"},
      {&m->_fn_scale, "px_scale"}};
  for (const auto& [fn, name] : fns) {
    *fn = m->_lib.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("pixal3d: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  WeightSet& w = *naf;
  bool ok = true;
  auto f32 = [&](const std::string& n, std::vector<float>* v) {
    if (!relayvsr::read_f32(w, mc, "image_encoder." + n, v)) {
      ok = false;
      fail_(err, fmt("pixal3d: NAF tensor 'image_encoder.{}' missing", n)());
    }
  };
  std::vector<float> v;
  auto up = [&](const std::string& n) {
    f32(n, &v);
    return relayvsr::upload_f32(mc, v);
  };
  auto up16 = [&](const std::string& n) {
    f32(n, &v);
    return relayvsr::upload_elt(mc, v, false);
  };
  m->_w1 = up("encoder.0.weight");
  m->_b1 = up("encoder.0.bias");
  m->_w3 = up("sem_encoder.0.weight");
  m->_b3 = up("sem_encoder.0.bias");
  m->_periods = up("rope.periods");
  if (ok && v.size() != 16) {
    return fail_(err, "pixal3d: NAF's rope.periods is not 16 long"),
           nullptr;
  }
  for (int br = 0; br < 2 && ok; ++br) {
    for (int b = 0; b < 2 && ok; ++b) {
      Block& B = br == 0 ? m->_enc[b] : m->_sem[b];
      const std::string p =
          fmt("{}.{}.", br == 0 ? "encoder" : "sem_encoder", b + 1)();
      B.n1w = up(p + "norm1.weight");
      B.n1b = up(p + "norm1.bias");
      B.n2w = up(p + "norm2.weight");
      B.n2b = up(p + "norm2.bias");
      B.c1b = up16(p + "conv1.bias");
      B.c2b = up16(p + "conv2.bias");
      for (int c = 1; c <= 2 && ok; ++c) {
        f32(fmt("{}conv{}.weight", p, c)(), &v);
        if (!ok) { break; }
        std::vector<float> t;
        if (br == 0) {
          if (v.size() != 128 * 128) { ok = false; break; }
          t = v;   // [128, 128, 1, 1] is [128, 128]
        } else {
          if (v.size() != 128 * 128 * 9) { ok = false; break; }
          t.resize(v.size());
          // [Co, Ci, 3, 3] -> [Co, 9 Ci], k = tap * Ci + ci.
          for (int co = 0; co < 128; ++co) {
            for (int ci = 0; ci < 128; ++ci) {
              for (int tp = 0; tp < 9; ++tp) {
                t[(std::size_t)co * 1152 + (std::size_t)tp * 128 + ci] =
                    v[((std::size_t)co * 128 + ci) * 9 + tp];
              }
            }
          }
        }
        (c == 1 ? B.c1w : B.c2w) = relayvsr::upload_elt(mc, t, false);
      }
    }
  }
  if (!ok) {
    if (err != nullptr && err->empty()) {
      *err = "pixal3d: NAF's encoder is not 128 wide";
    }
    return nullptr;
  }
  m->_stats = mc->make_shared_buffer(16 * 4);
  m->_stream = mc->make_command_stream();
  return m;
}

bool
MetalPixal3dCondition::set_views(std::vector<View> views, float mesh_scale,
                                 std::string* err)
{
  if (views.empty()) { return fail_(err, "pixal3d: no views"); }
  for (const View& v : views) {
    if (v.w <= 0 || v.h <= 0 ||
        v.rgba.size() != (std::size_t)4 * v.w * v.h) {
      return fail_(err, "pixal3d: a view is not an RGBA picture");
    }
    if (!(v.fov > 0.0f && v.fov < 3.14f)) {
      return fail_(err, "pixal3d: a view's field of view is not an angle "
                        "in (0, pi)");
    }
  }
  if (!(mesh_scale > 0.0f)) {
    return fail_(err, "pixal3d: mesh_scale is not positive");
  }
  _views = std::move(views);
  _mesh_scale = mesh_scale;
  _tok.clear();
  return true;
}

std::vector<float>
MetalPixal3dCondition::picture(const View& v, int size)
{
  // Pillow resizes "RGBA" premultiplied: convert to RGBa (MULDIV255),
  // resample, convert back (integer unpremultiply, as Convert.c's
  // rgba2rgbA: alpha 0 or 255 left as they are).
  const std::size_t n = (std::size_t)v.w * v.h;
  if (v.w == size && v.h == size) {
    // Pillow hands the picture back as it is (a copy, no round trip).
    std::vector<float> out(3 * n);
    for (std::size_t i = 0; i < n; ++i) {
      const float a = (float)v.rgba[3 * n + i] / 255.0f;
      for (int c = 0; c < 3; ++c) {
        out[(std::size_t)c * n + i] =
            ((float)v.rgba[(std::size_t)c * n + i] / 255.0f) * a;
      }
    }
    return out;
  }
  std::vector<std::uint8_t> pm(4 * n);
  for (std::size_t i = 0; i < n; ++i) {
    const unsigned a = v.rgba[3 * n + i];
    for (int c = 0; c < 3; ++c) {
      const unsigned t = (unsigned)v.rgba[(std::size_t)c * n + i] * a + 128;
      pm[(std::size_t)c * n + i] = (std::uint8_t)(((t >> 8) + t) >> 8);
    }
    pm[3 * n + i] = (std::uint8_t)a;
  }
  const std::size_t m = (std::size_t)size * size;
  std::vector<std::uint8_t> rs(4 * m);
  pil_resize_u8(pm.data(), 4, v.h, v.w, rs.data(), size, size,
                PilFilter::kLanczos);
  std::vector<float> out(3 * m);
  for (std::size_t i = 0; i < m; ++i) {
    const unsigned a = rs[3 * m + i];
    for (int c = 0; c < 3; ++c) {
      unsigned x = rs[(std::size_t)c * m + i];
      if (a != 0 && a != 255) { x = std::min(255u, 255u * x / a); }
      out[(std::size_t)c * m + i] =
          ((float)x / 255.0f) * ((float)a / 255.0f);
    }
  }
  return out;
}

std::vector<std::array<float, 16>>
MetalPixal3dCondition::relative_cameras(const std::vector<View>& views)
{
  std::vector<std::array<float, 16>> out;
  if (views.empty()) { return out; }
  const M4 c0 = to_d_(views[0].c2w);
  M4 i0{};
  if (!inv_(c0, &i0)) { return out; }
  // The front camera: on -y at the first view's distance, looking at the
  // origin, z up.
  const double d0 = std::sqrt(c0[3] * c0[3] + c0[7] * c0[7] +
                              c0[11] * c0[11]);
  const M4 F = {1, 0, 0, 0, 0, 0, -1, -d0, 0, 1, 0, 0, 0, 0, 0, 1};
  for (const View& v : views) {
    const M4 r = mul_(F, mul_(i0, to_d_(v.c2w)));
    std::array<float, 16> f{};
    for (int i = 0; i < 16; ++i) { f[i] = (float)r[i]; }
    out.push_back(f);
  }
  return out;
}

std::vector<float>
MetalPixal3dCondition::project(const std::array<float, 16>& calc, float fov,
                               float mesh_scale, int grid, int size,
                               const std::vector<std::int32_t>& coords)
{
  const std::size_t N = coords.size() / 3;
  std::vector<float> out(2 * N);
  M4 w2cd{};
  inv_(to_d_(calc), &w2cd);
  float w2c[16];
  for (int i = 0; i < 16; ++i) { w2c[i] = (float)w2cd[i]; }
  const std::vector<float> ls = linspace_(grid);
  const float f = 16.0f / std::tan(fov / 2.0f);
  const float fp = f * (float)size / 32.0f;
  const float half = (float)size / 2.0f;
  for (std::size_t n = 0; n < N; ++n) {
    const float gx = ls[(std::size_t)coords[3 * n]];
    const float gy = ls[(std::size_t)coords[3 * n + 1]];
    const float gz = ls[(std::size_t)coords[3 * n + 2]];
    // (x, y, z) -> (x, -z, y), then / mesh_scale / 2.
    const float p[4] = {gx / mesh_scale / 2.0f, -gz / mesh_scale / 2.0f,
                        gy / mesh_scale / 2.0f, 1.0f};
    float pc[3];
    for (int j = 0; j < 3; ++j) {
      float s = 0.0f;
      for (int k = 0; k < 4; ++k) { s += p[k] * w2c[j * 4 + k]; }
      pc[j] = s;
    }
    const float den = -pc[2] + 1e-8f;
    out[2 * n] = fp * pc[0] / den + half;
    out[2 * n + 1] = -(fp * pc[1] / den) + half;
  }
  return out;
}

bool
MetalPixal3dCondition::encode_view_(int v, int size, int target,
                                    std::string* err)
{
  const int S = size, Sp = S + 2;
  const std::size_t n = (std::size_t)S * S, np = (std::size_t)Sp * Sp;
  if (_enc_size != S) {
    _e0 = SharedBuffer{};
    _e1 = SharedBuffer{};
    _p0 = SharedBuffer{};
    _p1 = SharedBuffer{};
    _e0 = _mc->make_shared_buffer(n * 128 * 2);
    _e1 = _mc->make_shared_buffer(n * 128 * 2);
    _p0 = _mc->make_shared_buffer(np * 128 * 2);
    _p1 = _mc->make_shared_buffer(np * 128 * 2);
    _enc_size = S;
  }
  const int rows = std::max(1, (S + 63) / 64);
  const int blocks = (S + rows - 1) / rows;
  if (_part.byte_size() < (std::size_t)blocks * 8 * 4) {
    _part = _mc->make_shared_buffer((std::size_t)blocks * 8 * 4);
  }
  const std::vector<float> pic = picture(_views[(std::size_t)v], S);
  SharedBuffer img = relayvsr::upload_f32(_mc, pic);
  const relayvsr::Ops& op = *_ops;
  ComputeEncoder enc = _stream.begin_compute();
  enc.set_function(_fn_first);
  enc.set_buffer(0, img);
  enc.set_buffer(1, _w1); enc.set_buffer(2, _b1);
  enc.set_buffer(3, _w3); enc.set_buffer(4, _b3);
  enc.set_buffer(5, _e0); enc.set_buffer(6, _p1);
  enc.set_constant(7, S);
  enc.dispatch({128, (unsigned)S, (unsigned)S}, {128, 1, 1});
  _flops.gemm((long long)n, 256, 3 * 5);
  // GroupNorm(8) of x (ld wide from `border`), then SiLU, into y (pad: a
  // reflected border of 1 for a 3x3 conv).
  auto gn = [&](const SharedBuffer& x, int ld, int border,
                const SharedBuffer& g, const SharedBuffer& b,
                const SharedBuffer& y, int pad) {
    for (int pass = 0; pass < 2; ++pass) {
      enc.set_function(_fn_gnp);
      enc.set_buffer(0, x); enc.set_buffer(1, _part);
      enc.set_buffer(2, _stats);
      enc.set_constant(3, S); enc.set_constant(4, ld);
      enc.set_constant(5, border); enc.set_constant(6, pass);
      enc.set_constant(7, rows);
      enc.dispatch({8 * 256, (unsigned)blocks, 1}, {256, 1, 1});
      enc.set_function(_fn_gnr);
      enc.set_buffer(0, _part); enc.set_buffer(1, _stats);
      enc.set_constant(2, blocks);
      enc.set_constant(3, (float)((double)n * 16));
      enc.set_constant(4, pass); enc.set_constant(5, 1e-5f);
      enc.dispatch({8, 1, 1}, {8, 1, 1});
    }
    const int O = S + 2 * pad;
    enc.set_function(_fn_gns);
    enc.set_buffer(0, x); enc.set_buffer(1, _stats);
    enc.set_buffer(2, g); enc.set_buffer(3, b); enc.set_buffer(4, y);
    enc.set_constant(5, S); enc.set_constant(6, ld);
    enc.set_constant(7, border); enc.set_constant(8, pad);
    enc.dispatch({128, (unsigned)O, (unsigned)O}, {128, 1, 1});
  };
  // The encoder: 1x1 blocks, ping-pong e0 -> e1 -> e0.
  for (const Block& B : _enc) {
    gn(_e0, S, 0, B.n1w, B.n1b, _e1, 0);
    op.gemm(enc, _e1, 0, B.c1w, &B.c1b, _e0, 0, (int)n, 128, 128);
    gn(_e0, S, 0, B.n2w, B.n2b, _e1, 0);
    op.gemm(enc, _e1, 0, B.c2w, &B.c2b, _e0, 0, (int)n, 128, 128);
  }
  // The sem encoder: 3x3 blocks on padded maps, p1 (inside) -> p0
  // (reflected border) -> p1 (the conv's inside).
  for (const Block& B : _sem) {
    gn(_p1, Sp, 1, B.n1w, B.n1b, _p0, 1);
    op.conv3x3(enc, _p0, B.c1w, B.c1b, _p1, Sp, Sp, 128, 128, 1, false);
    gn(_p1, Sp, 1, B.n2w, B.n2b, _p0, 1);
    op.conv3x3(enc, _p0, B.c2w, B.c2b, _p1, Sp, Sp, 128, 128, 1, false);
  }
  // The keys at the feature grid.
  const int P = S / 16, r = S / target;
  enc.set_function(_fn_keys);
  enc.set_buffer(0, _e0); enc.set_buffer(1, _p1);
  enc.set_buffer(2, _periods); enc.set_buffer(3, _keys);
  enc.set_constant(4, target); enc.set_constant(5, P);
  enc.set_constant(6, r);
  enc.set_constant(7, S); enc.set_constant(8, 0);
  enc.set_constant(9, Sp); enc.set_constant(10, 1);
  enc.dispatch({128, (unsigned)P, (unsigned)P}, {128, 1, 1});
  enc.end();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, "pixal3d: NAF's encoder failed: " + ge);
  }
  return true;
}

bool
MetalPixal3dCondition::encode(MetalDinov3& dino, int size, std::string* err)
{
  if (_views.empty()) { return fail_(err, "pixal3d: no views set"); }
  if (size % 16 != 0 || size < 64) {
    return fail_(err, "pixal3d: the picture size is not a multiple of 16");
  }
  for (const auto& [s, t] : _tok) {
    if (s == size) { return true; }
  }
  std::vector<std::vector<float>> tok;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float stdv[3] = {0.229f, 0.224f, 0.225f};
  const std::size_t T = (std::size_t)(5 + (size / 16) * (size / 16));
  for (const View& v : _views) {
    std::vector<float> px = picture(v, size);
    const std::size_t m = (std::size_t)size * size;
    for (int c = 0; c < 3; ++c) {
      for (std::size_t i = 0; i < m; ++i) {
        float& x = px[(std::size_t)c * m + i];
        x = (x - mean[c]) / stdv[c];
      }
    }
    std::vector<float> f;
    if (!dino.features(px, size, &f, err)) { return false; }
    if (f.size() != T * 1024) {
      return fail_(err, "pixal3d: DINOv3 gave a token count the patch grid "
                        "does not (an encoder with other than 4 registers)");
    }
    tok.push_back(std::move(f));
  }
  _tok.emplace_back(size, std::move(tok));
  return true;
}

bool
MetalPixal3dCondition::condition(int size, int grid, int target,
                                 const std::vector<std::int32_t>& coords,
                                 std::vector<float>* global,
                                 std::vector<float>* proj, std::string* err)
{
  if (_views.empty()) { return fail_(err, "pixal3d: no views set"); }
  const int P = size / 16;
  if (target != 0 &&
      (target % P != 0 || size % target != 0 || target / P < 1)) {
    return fail_(err, fmt("pixal3d: NAF's {} is not a whole multiple of "
                          "the {} patch grid and a divisor of {}",
                          target, P, size)());
  }
  const int V = (int)_views.size();
  const std::size_t N = coords.size() / 3;
  for (std::size_t i = 0; i < coords.size(); ++i) {
    if (coords[i] < 0 || coords[i] >= grid) {
      return fail_(err, "pixal3d: a voxel is outside the lattice");
    }
  }
  const std::vector<std::vector<float>>* tok = nullptr;
  for (const auto& [s, t] : _tok) {
    if (s == size) { tok = &t; }
  }
  if (tok == nullptr) {
    return fail_(err, fmt("pixal3d: the views were not encoded at {}",
                          size)());
  }
  global->assign((std::size_t)5 * 1024, 0.0f);
  for (int v = 0; v < V; ++v) {
    const auto& t = (*tok)[(std::size_t)v];
    for (std::size_t i = 0; i < (std::size_t)5 * 1024; ++i) {
      (*global)[i] += t[i];
    }
  }
  for (float& x : *global) { x /= (float)V; }
  const int C = target ? 2048 : 1024;
  SharedBuffer outb = _mc->make_shared_buffer(N * (std::size_t)C * 4);
  if (target != 0) {
    _keys = _mc->make_shared_buffer((std::size_t)P * P * 256 * 4);
  }
  const auto calc = relative_cameras(_views);
  if ((int)calc.size() != V) {
    return fail_(err, "pixal3d: the first view's camera is not invertible");
  }
  for (int v = 0; v < V; ++v) {
    if (target != 0 && !encode_view_(v, size, target, err)) { return false; }
    const std::vector<float> pts =
        project(calc[(std::size_t)v], _views[(std::size_t)v].fov,
                _mesh_scale, grid, size, coords);
    SharedBuffer pb = relayvsr::upload_f32(_mc, pts);
    SharedBuffer fb = relayvsr::upload_f32(_mc, (*tok)[(std::size_t)v]);
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_sample);
    enc.set_buffer(0, pb);
    enc.set_buffer(1, fb, (std::size_t)5 * 1024 * 4);
    enc.set_buffer(2, target ? _e0 : fb);
    enc.set_buffer(3, target ? _keys : fb);
    enc.set_buffer(4, outb);
    enc.set_constant(5, (int)N); enc.set_constant(6, size);
    enc.set_constant(7, P); enc.set_constant(8, std::max(target, 1));
    enc.set_constant(9, target ? 1 : 0); enc.set_constant(10, v == 0 ? 1 : 0);
    enc.set_buffer(11, target ? _p1 : fb);
    enc.set_buffer(12, _periods);
    enc.set_constant(13, target ? size / target : 1);
    enc.set_constant(14, size); enc.set_constant(15, 0);
    enc.set_constant(16, size + 2); enc.set_constant(17, 1);
    enc.dispatch({256 * (unsigned)N, 1, 1}, {256, 1, 1});
    if (v == V - 1 && V > 1) {
      const unsigned tot = (unsigned)(N * (std::size_t)C);
      enc.set_function(_fn_scale);
      enc.set_buffer(0, outb);
      enc.set_constant(1, tot);
      enc.set_constant(2, 1.0f / (float)V);
      enc.dispatch({tot, 1, 1}, {256, 1, 1});
    }
    enc.end();
    _flops.gemm((long long)N, 4, 1024);
    if (target != 0) { _flops.gemm((long long)N, 16 * 81, 320); }
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail_(err, "pixal3d: the projection failed: " + ge);
    }
  }
  const auto* op = (const float*)outb.contents();
  proj->assign(op, op + N * (std::size_t)C);
  // The encoder's maps go with the stage (the next one may run another
  // size, and the denoise wants the room).
  _e0 = SharedBuffer{};
  _e1 = SharedBuffer{};
  _p0 = SharedBuffer{};
  _p1 = SharedBuffer{};
  _keys = SharedBuffer{};
  _enc_size = 0;
  return true;
}

std::uint64_t
MetalPixal3dCondition::held_bytes() const
{
  std::uint64_t s = _w1.byte_size() + _b1.byte_size() + _w3.byte_size() +
                    _b3.byte_size() + _periods.byte_size() +
                    _stats.byte_size();
  for (const Block* B : {&_enc[0], &_enc[1], &_sem[0], &_sem[1]}) {
    for (const SharedBuffer* b : {&B->n1w, &B->n1b, &B->n2w, &B->n2b,
                                  &B->c1w, &B->c1b, &B->c2w, &B->c2b}) {
      s += b->byte_size();
    }
  }
  return s;
}

std::uint64_t
MetalPixal3dCondition::weight_bytes()
{
  // First convs and periods f32, norms f32, the block convs f16.
  const std::uint64_t first = (128 * 3 + 128 + 128 * 27 + 128) * 4 + 16 * 4;
  const std::uint64_t enc = 2 * (4 * 128 * 4 + 2 * (128 * 128 + 128) * 2);
  const std::uint64_t sem = 2 * (4 * 128 * 4 + 2 * (128 * 1152 + 128) * 2);
  return first + enc + sem + 16 * 4;
}

std::uint64_t
MetalPixal3dCondition::scratch_bytes(int size, int target,
                                     std::uint64_t points)
{
  using U = std::uint64_t;
  const U S = (U)size, P = S / 16, C = target ? 2048 : 1024;
  U b = points * C * 4 + points * 2 * 4 + (5 + P * P) * 1024 * 4;
  if (target != 0) {
    b += 2 * S * S * 128 * 2 + 2 * (S + 2) * (S + 2) * 128 * 2 +
         P * P * 256 * 4 + 3 * S * S * 4 + 64 * 8 * 4;
  }
  return b;
}

std::uint64_t
MetalPixal3dCondition::host_bytes(int views, std::uint64_t points)
{
  using U = std::uint64_t;
  // The DINOv3 tokens kept at both sizes, a picture being made (RGBa,
  // resized, float), the condition handed back.
  const U tok = (U)views * ((5 + 32 * 32) + (5 + 64 * 64)) * 1024 * 4;
  const U pic = (U)1024 * 1024 * (4 + 4 + 12);
  return tok + pic + points * 2048 * 4 + 5 * 1024 * 4;
}

}  // namespace genai
}  // namespace vpipe
