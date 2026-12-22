#include "stages/gaussians/gaussians-format.h"

#include "common/vpipe-format.h"
#include "stages/mesh/mesh-format.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <utility>

// Every expression rounded as written (numpy's float32 arithmetic, which
// a .splat's colour bytes are compared against): no fused multiply-adds.
#pragma clang fp contract(off)

namespace vpipe::gaussians {

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

int
coeffs_(int degree)
{
  return (degree + 1) * (degree + 1);
}

TensorBeat
item_(std::string_view name, std::vector<float>&& v,
      std::vector<std::int64_t> shape)
{
  TensorBeat t = mesh::make_item(name, TensorBeat::DType::F32,
                                 std::move(shape));
  const std::size_t n = std::min(v.size(), (std::size_t)t.element_count());
  if (n > 0) { std::memcpy(t.bytes_(), v.data(), n * sizeof(float)); }
  std::vector<float>().swap(v);
  return t;
}

bool
check_(const TensorListPayload& m, const char* name,
       std::vector<std::int64_t> shape, std::string* err)
{
  const TensorBeat* t = mesh::find_item(m, name);
  if (t == nullptr) {
    return fail_(err, fmt("the cloud has no '{}'", name)());
  }
  if (t->dtype != TensorBeat::DType::F32) {
    return fail_(err, fmt("'{}' is {}, not F32", name, t->dtype_name())());
  }
  if (t->shape != shape) {
    std::string w, g;
    for (auto s : shape) { w += (w.empty() ? "" : ", ") + std::to_string(s); }
    for (auto s : t->shape) {
      g += (g.empty() ? "" : ", ") + std::to_string(s);
    }
    return fail_(err, fmt("'{}' is [{}], not [{}]", name, g, w)());
  }
  return true;
}

void
copy_out_(const TensorBeat& t, std::vector<float>* v)
{
  if (t.is_contiguous()) {
    const float* p = t.as_f32();
    v->assign(p, p + t.element_count());
  } else {
    const auto c = t.materialize_contiguous();
    const auto* p = reinterpret_cast<const float*>(c.data());
    v->assign(p, p + t.element_count());
  }
}

float
logit_(float p)
{
  return std::log(p / (1.0f - p));
}

}  // namespace

float
opencv_sh_sign(int k) noexcept
{
  // Each real SH basis function's parity under (y, z) -> (-y, -z): the
  // 3DGS order (degree 1: y, z, x; degree 2: xy, yz, 3z^2 - 1, xz,
  // x^2 - y^2; degree 3: y(3x^2 - y^2), xyz, y(5z^2 - 1), z(5z^2 - 3),
  // x(5z^2 - 1), z(x^2 - y^2), x(x^2 - 3y^2)).
  static constexpr float s[16] = {1, -1, -1, 1, -1, 1, 1, -1,
                                  1, -1, 1,  -1, -1, 1, -1, 1};
  return k >= 0 && k < 16 ? s[k] : 1.0f;
}

TensorListPayload
make_record(Cloud c, std::string_view generator, const FlexData& extra)
{
  const std::int64_t N = (std::int64_t)c.count();
  const int K = coeffs_(c.sh_degree);
  TensorListPayload m;
  FlexData h = FlexData::make_object();
  if (extra.is_object()) {
    for (auto e : extra.as_object()) {
      h.as_object().insert_or_assign(std::string(e.first), e.second);
    }
  }
  float lo[3] = {0, 0, 0}, hi[3] = {0, 0, 0};
  for (std::int64_t i = 0; i < N; ++i) {
    for (int a = 0; a < 3; ++a) {
      const float v = c.positions[(std::size_t)(i * 3 + a)];
      lo[a] = i == 0 ? v : std::min(lo[a], v);
      hi[a] = i == 0 ? v : std::max(hi[a], v);
    }
  }
  FlexData b = FlexData::make_array();
  for (const float* e : {lo, hi}) {
    FlexData r = FlexData::make_array();
    for (int a = 0; a < 3; ++a) {
      r.as_array().push_back(FlexData::make_real(e[a]));
    }
    b.as_array().push_back(r);
  }
  auto o = h.as_object();
  o.insert_or_assign(kKeyFormat, FlexData::make_string(kFormat));
  o.insert_or_assign(kKeyShDegree, FlexData::make_int(c.sh_degree));
  o.insert_or_assign(kKeyBounds, b);
  if (!generator.empty()) {
    o.insert_or_assign(kKeyGenerator, FlexData::make_string(generator));
  }
  m.sideband = h;
  m.items.push_back(item_(kPositions, std::move(c.positions), {N, 3}));
  m.items.push_back(item_(kScales, std::move(c.scales), {N, 3}));
  m.items.push_back(item_(kRotations, std::move(c.rotations), {N, 4}));
  m.items.push_back(item_(kOpacities, std::move(c.opacities), {N}));
  m.items.push_back(item_(kSh, std::move(c.sh), {N, (std::int64_t)K, 3}));
  if (c.temporal()) {
    m.sideband.as_object().insert_or_assign(kKeyTemporal,
                                            FlexData::make_bool(true));
    m.items.push_back(item_(kTimes, std::move(c.times), {N}));
    m.items.push_back(item_(kTimeVariances, std::move(c.time_variances),
                            {N}));
    m.items.push_back(item_(kVelocitiesFwd, std::move(c.vel_fwd), {N, 3}));
    m.items.push_back(item_(kVelocitiesBwd, std::move(c.vel_bwd), {N, 3}));
    m.items.push_back(item_(kAngularFwd, std::move(c.omega_fwd), {N, 3}));
    m.items.push_back(item_(kAngularBwd, std::move(c.omega_bwd), {N, 3}));
    m.items.push_back(item_(kOpacitySh, std::move(c.opacity_sh),
                            {N, (std::int64_t)K}));
  }
  return m;
}

namespace {

bool
temporal_(const TensorListPayload& m)
{
  if (!m.sideband.is_object()) { return false; }
  auto obj = m.sideband.as_object();
  auto it = obj.find(kKeyTemporal);
  return it != obj.end() && (*it).second.as_bool(false);
}

}  // namespace

int
sh_degree(const TensorListPayload& m)
{
  if (!m.sideband.is_object()) { return -1; }
  auto obj = m.sideband.as_object();
  auto it = obj.find(kKeyShDegree);
  return it == obj.end() ? -1 : (int)(*it).second.as_int(-1);
}

std::int64_t
count(const TensorListPayload& m)
{
  const TensorBeat* t = mesh::find_item(m, kOpacities);
  return t != nullptr && !t->shape.empty() ? t->shape[0] : 0;
}

bool
validate(const TensorListPayload& m, std::string* err)
{
  if (!m.sideband.is_object()) {
    return fail_(err, "the header (the list's sideband) is not an object");
  }
  auto obj = m.sideband.as_object();
  auto f = obj.find(kKeyFormat);
  if (f == obj.end() || (*f).second.as_string() != kFormat) {
    return fail_(err, fmt("not a {} record", kFormat)());
  }
  const int deg = sh_degree(m);
  if (deg < 0 || deg > kMaxShDegree) {
    return fail_(err, fmt("sh_degree {} is not 0..3", deg)());
  }
  const std::int64_t N = count(m);
  const std::int64_t K = (std::int64_t)coeffs_(deg);
  if (!check_(m, kOpacities, {N}, err) ||
      !check_(m, kPositions, {N, 3}, err) ||
      !check_(m, kScales, {N, 3}, err) ||
      !check_(m, kRotations, {N, 4}, err) || !check_(m, kSh, {N, K, 3}, err)) {
    return false;
  }
  if (!temporal_(m)) { return true; }
  return check_(m, kTimes, {N}, err) &&
         check_(m, kTimeVariances, {N}, err) &&
         check_(m, kVelocitiesFwd, {N, 3}, err) &&
         check_(m, kVelocitiesBwd, {N, 3}, err) &&
         check_(m, kAngularFwd, {N, 3}, err) &&
         check_(m, kAngularBwd, {N, 3}, err) &&
         check_(m, kOpacitySh, {N, K}, err);
}

bool
read_record(const TensorListPayload& m, Cloud* out, std::string* err)
{
  if (!validate(m, err)) { return false; }
  Cloud c;
  c.sh_degree = sh_degree(m);
  copy_out_(*mesh::find_item(m, kPositions), &c.positions);
  copy_out_(*mesh::find_item(m, kScales), &c.scales);
  copy_out_(*mesh::find_item(m, kRotations), &c.rotations);
  copy_out_(*mesh::find_item(m, kOpacities), &c.opacities);
  copy_out_(*mesh::find_item(m, kSh), &c.sh);
  if (temporal_(m)) {
    copy_out_(*mesh::find_item(m, kTimes), &c.times);
    copy_out_(*mesh::find_item(m, kTimeVariances), &c.time_variances);
    copy_out_(*mesh::find_item(m, kVelocitiesFwd), &c.vel_fwd);
    copy_out_(*mesh::find_item(m, kVelocitiesBwd), &c.vel_bwd);
    copy_out_(*mesh::find_item(m, kAngularFwd), &c.omega_fwd);
    copy_out_(*mesh::find_item(m, kAngularBwd), &c.omega_bwd);
    copy_out_(*mesh::find_item(m, kOpacitySh), &c.opacity_sh);
  }
  *out = std::move(c);
  return true;
}

void
convert_frame(Cloud* c, Frame to)
{
  if (to == Frame::kGltf) { return; }   // glTF -> glTF
  const std::size_t N = c->count();
  const int K = coeffs_(c->sh_degree);
  for (std::size_t i = 0; i < N; ++i) {
    float* p = c->positions.data() + i * 3;
    p[1] = -p[1];
    p[2] = -p[2];
    float* q = c->rotations.data() + i * 4;
    const float w = q[0], x = q[1], y = q[2], z = q[3];
    q[0] = -x;
    q[1] = w;
    q[2] = -z;
    q[3] = y;
    float* s = c->sh.data() + i * (std::size_t)K * 3;
    for (int k = 1; k < K; ++k) {
      const float g = opencv_sh_sign(k);
      for (int ch = 0; ch < 3; ++ch) { s[k * 3 + ch] *= g; }
    }
    if (!c->temporal()) { continue; }
    // Velocities turn as positions do; an angular velocity is in the
    // Gaussian's own frame (it multiplies the rotation on the right), so
    // the frame change leaves it; the opacity SH turns as the colour's.
    for (std::vector<float>* v : {&c->vel_fwd, &c->vel_bwd}) {
      (*v)[i * 3 + 1] = -(*v)[i * 3 + 1];
      (*v)[i * 3 + 2] = -(*v)[i * 3 + 2];
    }
    float* o = c->opacity_sh.data() + i * (std::size_t)K;
    for (int k = 1; k < K; ++k) { o[k] *= opencv_sh_sign(k); }
  }
}

void
bake_at_time(const Cloud& src, float t, float min_opacity, Cloud* out)
{
  if (!src.temporal()) {
    *out = src;
    return;
  }
  const Cloud* c = &src;
  const std::size_t N = c->count();
  const int K = coeffs_(c->sh_degree);
  // Kept Gaussians are counted first, so the still cloud is made once at
  // its size.
  std::vector<float> op_at(N);
  std::size_t kept = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const float dt = t - c->times[i];
    float op = c->opacities[i] *
               std::exp(-0.5f * dt * dt / c->time_variances[i]);
    op = std::clamp(op + kC0 * c->opacity_sh[i * (std::size_t)K], 0.0f,
                    1.0f);
    op_at[i] = op;
    kept += op >= min_opacity ? 1 : 0;
  }
  Cloud o;
  o.sh_degree = c->sh_degree;
  o.positions.resize(kept * 3);
  o.rotations.resize(kept * 4);
  o.scales.resize(kept * 3);
  o.opacities.resize(kept);
  o.sh.resize(kept * (std::size_t)K * 3);
  std::size_t k = 0;
  for (std::size_t i = 0; i < N; ++i) {
    if (op_at[i] < min_opacity) { continue; }
    // As the reference (Gaussians.transform_to_target_time, then the
    // renderer's opacity SH), in f32.
    const float dt = t - c->times[i];
    const bool fwd = dt >= 0.0f;
    const float ad = std::fabs(dt);
    const float* v = &(fwd ? c->vel_fwd : c->vel_bwd)[i * 3];
    const float* w = &(fwd ? c->omega_fwd : c->omega_bwd)[i * 3];
    for (int a = 0; a < 3; ++a) {
      o.positions[k * 3 + a] = c->positions[i * 3 + a] + v[a] * ad;
      o.scales[k * 3 + a] = c->scales[i * 3 + a];
    }
    // angle_axis_to_quaternion(w |dt|): the half angle's sine and cosine
    // (their Taylor forms under 1e-6), the axis normalized.
    const float ax[3] = {w[0] * ad, w[1] * ad, w[2] * ad};
    const float ang =
        std::sqrt(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
    const float hh = 0.5f * ang;
    float sh_ = std::sin(hh), ch_ = std::cos(hh);
    if (ang < 1e-6f) {
      sh_ = hh - 0.5f * hh * hh * hh;
      ch_ = 1.0f - 0.5f * hh * hh;
    }
    const float nrm = std::max(ang, 1e-12f);
    const float r[4] = {ch_, sh_ * ax[0] / nrm, sh_ * ax[1] / nrm,
                        sh_ * ax[2] / nrm};
    const float* q = &c->rotations[i * 4];
    float* qq = &o.rotations[k * 4];
    qq[0] = q[0] * r[0] - q[1] * r[1] - q[2] * r[2] - q[3] * r[3];
    qq[1] = q[0] * r[1] + q[1] * r[0] + q[2] * r[3] - q[3] * r[2];
    qq[2] = q[0] * r[2] - q[1] * r[3] + q[2] * r[0] + q[3] * r[1];
    qq[3] = q[0] * r[3] + q[1] * r[2] - q[2] * r[1] + q[3] * r[0];
    o.opacities[k] = op_at[i];
    std::copy_n(&c->sh[i * (std::size_t)K * 3], (std::size_t)K * 3,
                &o.sh[k * (std::size_t)K * 3]);
    ++k;
  }
  *out = std::move(o);
}

void
bake_at_time(Cloud* c, float t, float min_opacity)
{
  if (!c->temporal()) { return; }
  Cloud o;
  bake_at_time(*c, t, min_opacity, &o);
  *c = std::move(o);
}

std::vector<std::uint8_t>
ply_bytes(const Cloud& in, Frame frame)
{
  Cloud c = in;
  convert_frame(&c, frame);
  const std::size_t N = c.count();
  const int K = coeffs_(c.sh_degree);
  const int R = 3 * (K - 1);
  std::ostringstream h;
  h << "ply\nformat binary_little_endian 1.0\nelement vertex " << N << "\n";
  for (const char* p : {"x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1",
                        "f_dc_2"}) {
    h << "property float " << p << "\n";
  }
  for (int r = 0; r < R; ++r) { h << "property float f_rest_" << r << "\n"; }
  for (const char* p : {"opacity", "scale_0", "scale_1", "scale_2", "rot_0",
                        "rot_1", "rot_2", "rot_3"}) {
    h << "property float " << p << "\n";
  }
  h << "end_header\n";
  const std::string head = h.str();
  const int W = 6 + 3 + R + 1 + 3 + 4;
  std::vector<std::uint8_t> out(head.size() + N * (std::size_t)W * 4);
  std::memcpy(out.data(), head.data(), head.size());
  auto* d = (float*)(out.data() + head.size());
  std::vector<float> row((std::size_t)W);
  for (std::size_t i = 0; i < N; ++i) {
    float* r = row.data();
    const float* s = c.sh.data() + i * (std::size_t)K * 3;
    for (int a = 0; a < 3; ++a) { r[a] = c.positions[i * 3 + a]; }
    r[3] = r[4] = r[5] = 0.0f;
    for (int ch = 0; ch < 3; ++ch) { r[6 + ch] = s[ch]; }
    for (int ch = 0; ch < 3; ++ch) {
      for (int k = 1; k < K; ++k) {
        r[9 + ch * (K - 1) + (k - 1)] = s[k * 3 + ch];
      }
    }
    int at = 9 + R;
    r[at++] = logit_(c.opacities[i]);
    for (int a = 0; a < 3; ++a) { r[at++] = std::log(c.scales[i * 3 + a]); }
    for (int a = 0; a < 4; ++a) { r[at++] = c.rotations[i * 4 + a]; }
    std::memcpy(d + i * (std::size_t)W, r, (std::size_t)W * 4);
  }
  return out;
}

bool
write_ply(const Cloud& c, const std::string& path, Frame frame,
          std::string* err)
{
  const std::vector<std::uint8_t> b = ply_bytes(c, frame);
  std::ofstream f(path, std::ios::binary);
  if (!f) { return fail_(err, "cannot write " + path); }
  f.write((const char*)b.data(), (std::streamsize)b.size());
  return f.good() ? true : fail_(err, "a write to " + path + " failed");
}

bool
read_ply_bytes(const std::uint8_t* data, std::size_t n, Frame frame,
               Cloud* out, std::string* err)
{
  const char* end_tag = "end_header\n";
  const std::string_view all((const char*)data, n);
  const std::size_t he = all.find(end_tag);
  if (all.substr(0, 4) != "ply\n" || he == std::string_view::npos) {
    return fail_(err, "not a PLY file");
  }
  std::istringstream hs(std::string(all.substr(0, he)));
  std::string line;
  std::size_t N = 0;
  bool in_vertex = false, seen_vertex = false;
  std::vector<std::string> props;
  while (std::getline(hs, line)) {
    std::istringstream ls(line);
    std::string w;
    ls >> w;
    if (w == "format") {
      std::string f;
      ls >> f;
      if (f != "binary_little_endian") {
        return fail_(err, "a PLY in " + f + " (only binary_little_endian "
                          "is read)");
      }
    } else if (w == "element") {
      std::string e;
      ls >> e;
      if (seen_vertex) { in_vertex = false; continue; }
      if (e != "vertex") {
        return fail_(err, "the PLY's first element is '" + e + "', not "
                          "vertex");
      }
      ls >> N;
      in_vertex = seen_vertex = true;
    } else if (w == "property" && in_vertex) {
      std::string type, name;
      ls >> type >> name;
      if (type != "float" && type != "float32") {
        return fail_(err, "the PLY's vertex property '" + name + "' is " +
                          type + " (only float is read)");
      }
      props.push_back(name);
    }
  }
  const std::size_t W = props.size();
  const std::size_t body = he + std::strlen(end_tag);
  if (N == 0 || W == 0 || body + N * W * 4 > n) {
    return fail_(err, "the PLY's vertex data is short or empty");
  }
  auto col = [&](const std::string& p) -> int {
    for (std::size_t i = 0; i < W; ++i) {
      if (props[i] == p) { return (int)i; }
    }
    return -1;
  };
  int R = 0;
  while (col("f_rest_" + std::to_string(R)) >= 0) { ++R; }
  int deg = -1;
  for (int dgr = 0; dgr <= kMaxShDegree; ++dgr) {
    if (3 * (coeffs_(dgr) - 1) == R) { deg = dgr; }
  }
  if (deg < 0) {
    return fail_(err, fmt("the PLY has {} f_rest properties, not an SH "
                          "degree's", R)());
  }
  const char* need[] = {"x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2",
                        "opacity", "scale_0", "scale_1", "scale_2",
                        "rot_0", "rot_1", "rot_2", "rot_3"};
  int ci[14];
  for (int i = 0; i < 14; ++i) {
    ci[i] = col(need[i]);
    if (ci[i] < 0) {
      return fail_(err, std::string("the PLY has no '") + need[i] +
                        "' (not a 3DGS cloud)");
    }
  }
  Cloud c;
  c.sh_degree = deg;
  const int K = coeffs_(deg);
  c.positions.resize(N * 3);
  c.scales.resize(N * 3);
  c.rotations.resize(N * 4);
  c.opacities.resize(N);
  c.sh.resize(N * (std::size_t)K * 3);
  std::vector<int> rest((std::size_t)R);
  for (int r = 0; r < R; ++r) { rest[r] = col("f_rest_" + std::to_string(r)); }
  std::vector<float> row(W);
  for (std::size_t i = 0; i < N; ++i) {
    std::memcpy(row.data(), data + body + i * W * 4, W * 4);
    for (int a = 0; a < 3; ++a) {
      c.positions[i * 3 + a] = row[(std::size_t)ci[a]];
      c.sh[i * K * 3 + a] = row[(std::size_t)ci[3 + a]];
      c.scales[i * 3 + a] = std::exp(row[(std::size_t)ci[7 + a]]);
    }
    for (int ch = 0; ch < 3; ++ch) {
      for (int k = 1; k < K; ++k) {
        c.sh[i * K * 3 + k * 3 + ch] =
            row[(std::size_t)rest[(std::size_t)(ch * (K - 1) + k - 1)]];
      }
    }
    c.opacities[i] = 1.0f / (1.0f + std::exp(-row[(std::size_t)ci[6]]));
    float q[4], l = 0.0f;
    for (int a = 0; a < 4; ++a) {
      q[a] = row[(std::size_t)ci[10 + a]];
      l += q[a] * q[a];
    }
    l = l > 0.0f ? 1.0f / std::sqrt(l) : 0.0f;
    for (int a = 0; a < 4; ++a) {
      c.rotations[i * 4 + a] = l > 0.0f ? q[a] * l : (a == 0 ? 1.0f : 0.0f);
    }
  }
  convert_frame(&c, frame);   // its frame back to glTF's
  *out = std::move(c);
  return true;
}

bool
read_ply(const std::string& path, Frame frame, Cloud* out, std::string* err)
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { return fail_(err, "cannot read " + path); }
  std::vector<std::uint8_t> b((std::istreambuf_iterator<char>(f)),
                              std::istreambuf_iterator<char>());
  return read_ply_bytes(b.data(), b.size(), frame, out, err);
}

std::vector<std::uint8_t>
splat_bytes(const Cloud& in, Frame frame)
{
  Cloud c = in;
  convert_frame(&c, frame);
  const std::size_t N = c.count();
  const int K = coeffs_(c.sh_degree);
  std::vector<float> key(N);
  for (std::size_t i = 0; i < N; ++i) {
    const float* s = c.scales.data() + i * 3;
    key[i] = -c.opacities[i] * (s[0] * s[1] * s[2]);
  }
  std::vector<std::uint32_t> order(N);
  std::iota(order.begin(), order.end(), 0u);
  std::stable_sort(order.begin(), order.end(),
                   [&](std::uint32_t a, std::uint32_t b) {
                     return key[a] < key[b];
                   });
  auto u8 = [](float v) {
    return (std::uint8_t)std::clamp(v, 0.0f, 255.0f);
  };
  std::vector<std::uint8_t> out(N * 32);
  for (std::size_t j = 0; j < N; ++j) {
    const std::size_t i = order[j];
    std::uint8_t* r = out.data() + j * 32;
    std::memcpy(r, c.positions.data() + i * 3, 12);
    std::memcpy(r + 12, c.scales.data() + i * 3, 12);
    const float* s = c.sh.data() + i * (std::size_t)K * 3;
    for (int ch = 0; ch < 3; ++ch) {
      r[24 + ch] = u8((s[ch] * kC0 + 0.5f) * 255.0f);
    }
    r[27] = u8(c.opacities[i] * 255.0f);
    // q and -q are one rotation: w >= 0, as the viewers' own writers
    // store it.
    const float* q = c.rotations.data() + i * 4;
    float l = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] +
                        q[3] * q[3]);
    l = l > 0.0f ? (q[0] < 0.0f ? -1.0f : 1.0f) / l : 0.0f;
    for (int a = 0; a < 4; ++a) {
      r[28 + a] = u8(q[a] * l * 128.0f + 128.0f);
    }
  }
  return out;
}

bool
write_splat(const Cloud& c, const std::string& path, Frame frame,
            std::string* err)
{
  const std::vector<std::uint8_t> b = splat_bytes(c, frame);
  std::ofstream f(path, std::ios::binary);
  if (!f) { return fail_(err, "cannot write " + path); }
  f.write((const char*)b.data(), (std::streamsize)b.size());
  return f.good() ? true : fail_(err, "a write to " + path + " failed");
}

std::size_t
host_bytes(const TensorListPayload& m)
{
  return mesh::host_bytes(m);
}

std::string
describe(const TensorListPayload& m)
{
  std::string s = fmt("{} {}Gaussians, SH degree {}", count(m),
                      temporal_(m) ? "moving " : "", sh_degree(m))();
  if (m.sideband.is_object()) {
    auto obj = m.sideband.as_object();
    auto it = obj.find(kKeyBounds);
    if (it != obj.end() && (*it).second.is_array() &&
        (*it).second.as_array().size() == 2) {
      s += ", bounds " + (*it).second.to_json();
    }
  }
  return s;
}

}  // namespace vpipe::gaussians
