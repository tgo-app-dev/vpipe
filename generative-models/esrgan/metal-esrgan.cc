// An RRDB ESRGAN (UltraSharp's old-arch keys, or basicsr's names).
// The 3x3s are dense_gemm's gather conv; on the matrix cores, conv2d_mma's
// f16 hardware conv when both widths are multiples of 32. With int8 on,
// a stride-1 3x3 the int8 hardware op can take (cout a multiple of 16,
// cin a multiple of 4, both sides multiples of 8) runs there instead:
// one scale per input channel, folded into the weight. Anything it
// declines keeps the tier's im2col GEMM, then the f16 conv. No attention.

#include "generative-models/esrgan/metal-esrgan.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/i8-gemm.h"
#include "generative-models/shared/mma-tile.h"
#include "generative-models/weight-set.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

namespace fs = std::filesystem;

namespace {

constexpr int kGcMax = 4;   // growth convs concatenated into conv5

bool
has_key_(const std::string& json, const std::string& key)
{
  return json.find("\"" + key + "\"") != std::string::npos;
}

bool
read_header_(const std::string& path, std::string* json)
{
  std::ifstream in(path, std::ios::binary);
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64ull << 20)) { return false; }
  json->assign((std::size_t)n, '\0');
  in.read(json->data(), (std::streamsize)n);
  return (bool)in;
}

// The first "shape" array after `key`. Safetensors writes it in that
// key's own record, a few dozen bytes later.
bool
shape_json_(const std::string& json, const std::string& key,
            std::vector<int>* shape)
{
  const auto pos = json.find("\"" + key + "\"");
  if (pos == std::string::npos) { return false; }
  const auto sh = json.find("\"shape\"", pos);
  if (sh == std::string::npos || sh - pos > 800) { return false; }
  const auto lb = json.find('[', sh);
  const auto rb = json.find(']', lb == std::string::npos ? sh : lb);
  if (lb == std::string::npos || rb == std::string::npos) {
    return false;
  }
  shape->clear();
  int v = 0;
  bool any = false;
  for (std::size_t i = lb + 1; i < rb; ++i) {
    const char c = json[i];
    if (c >= '0' && c <= '9') {
      v = v * 10 + (c - '0');
      any = true;
    } else if (any) {
      shape->push_back(v);
      v = 0;
      any = false;
    }
  }
  if (any) { shape->push_back(v); }
  return !shape->empty();
}

bool
conv_shape_(const std::string& json, const std::string& weight,
            std::vector<int>* shape)
{
  if (!shape_json_(json, weight, shape) || shape->size() != 4) {
    return false;
  }
  return (*shape)[2] == 3 && (*shape)[3] == 3;
}

bool
fits_u32_(std::uint64_t n)
{
  return n <= 0xffffffffu;
}

// [cout, cin, 3, 3] (torch) -> [cout, 9 * cin] with K = (ky*3+kx)*cin+ci.
std::vector<float>
gather_w_(const std::vector<float>& w, int cout, int cin)
{
  std::vector<float> g((std::size_t)cout * 9 * cin);
  for (int o = 0; o < cout; ++o) {
    for (int c = 0; c < cin; ++c) {
      for (int t = 0; t < 9; ++t) {
        g[(std::size_t)o * 9 * cin + (std::size_t)t * cin + c] =
            w[((std::size_t)o * cin + c) * 9 + t];
      }
    }
  }
  return g;
}

// [cout, 9 * cin] -> HWIO [3, 3, cin, cout], cout fastest.
std::vector<float>
hwio_(const std::vector<float>& g, int cout, int cin)
{
  std::vector<float> h(g.size());
  for (int o = 0; o < cout; ++o) {
    for (int t = 0; t < 9; ++t) {
      for (int c = 0; c < cin; ++c) {
        h[((std::size_t)t * cin + c) * cout + o] =
            g[(std::size_t)o * 9 * cin + (std::size_t)t * cin + c];
      }
    }
  }
  return h;
}

SharedBuffer
f16_buf_(MetalCompute* mc, const std::vector<float>& src)
{
  SharedBuffer b = mc->make_shared_buffer(src.size() * 2);
  if (b.empty()) { return {}; }
  auto* d = static_cast<_Float16*>(b.contents());
  for (std::size_t i = 0; i < src.size(); ++i) { d[i] = (_Float16)src[i]; }
  return b;
}

bool
read_host_(WeightSet& ws, MetalCompute* mc, const std::string& nm,
           std::vector<float>* out)
{
  const auto* info = ws.src().info(nm);
  if (info == nullptr) { return false; }
  std::size_t n = 1;
  for (auto d : info->shape) { n *= (std::size_t)d; }
  SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
  if (raw.empty() || raw.byte_size() < n * (info->dtype == "F32" ? 4 : 2)) {
    return false;
  }
  out->resize(n);
  if (info->dtype == "F32") {
    std::memcpy(out->data(), raw.contents(), n * 4);
  } else if (info->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { (*out)[i] = (float)s[i]; }
  } else {
    return false;
  }
  return true;
}

// A buffer as the device allocates it: whole 16 KB pages. A buffer the
// small-buffer heap serves may cost less; booked as a page, so what is
// held and what is booked are one figure (MEASURED on the M5 Ultra: 351
// one-row biases took ~1 MB past their byte sizes).
std::size_t
dev_bytes_(std::size_t b)
{
  return b == 0 ? 0 : (b + 16383u) / 16384u * 16384u;
}

struct Parts {
  std::size_t feat = 0, skip = 0, orig = 0, grow = 0, cat = 0;
  std::size_t in = 0, out = 0, col = 0, bound = 0;
  std::size_t xq = 0, wq = 0, astep = 0, wscale = 0;
  // Each buffer as the device holds it (dev_bytes_); the int8 context's
  // bound is a figure, not a buffer.
  std::size_t sum() const
  {
    return dev_bytes_(feat) * 2 + dev_bytes_(skip) + dev_bytes_(orig) +
           dev_bytes_(grow) * 4 + dev_bytes_(cat) + dev_bytes_(in) +
           dev_bytes_(out) + dev_bytes_(col) + bound +
           dev_bytes_(xq) + dev_bytes_(wq) + dev_bytes_(astep) +
           dev_bytes_(wscale);
  }
};

Parts
parts_for_(const EsrganArch& a, int h, int w, int tier)
{
  Parts p;
  if (h <= 0 || w <= 0 || a.nf <= 0 || a.gc <= 0 || a.scale <= 0) {
    return p;
  }
  const std::size_t lr = (std::size_t)h * (std::size_t)w;
  const std::size_t hr = lr * (std::size_t)a.scale * (std::size_t)a.scale;
  p.feat = hr * (std::size_t)a.nf * 2;
  p.skip = lr * (std::size_t)a.nf * 2;
  p.orig = p.skip;
  p.grow = lr * (std::size_t)a.gc * 2;
  p.cat = lr * (std::size_t)(a.nf + kGcMax * a.gc) * 2;
  p.in = lr * (std::size_t)a.in_ch * 2;
  p.out = hr * (std::size_t)a.out_ch * 2;
  if (tier >= 0) {
    const int K = 9 * (a.nf + kGcMax * a.gc);
    const std::size_t k = (std::size_t)K;
    // Body convs run at the input. The HR conv runs after the
    // upsamples, so its im2col is scale^2 larger. Only a tier that
    // actually accepts K = 9*nf (token_plain: K % 64 == 0; any tier
    // once that K reaches 1024) writes it.
    const int k_hr = 9 * a.nf;
    const bool hr_i8 =
        k_hr >= 1024 || (tier >= 3 && k_hr % 64 == 0) ||
        ((tier == 1 || tier == 2) && k_hr % 256 == 0);
    std::size_t nelt = lr * k;
    if (hr_i8) {
      const std::size_t hr_el = hr * (std::size_t)k_hr;
      if (hr_el > nelt) { nelt = hr_el; }
    }
    p.col = nelt * 2;
    const int M = lr > 0x7fffffffu ? 0x7fffffff : (int)lr;
    p.bound = I8GemmContext::forward_bytes_bound(M, K, a.nf, K, tier == 0);
    // The context grows its int8 activation to the HR conv. The
    // bound above is the body shape; add the extra rows.
    if (nelt > lr * k) {
      p.bound += nelt - lr * k;
      if (hr > lr) { p.bound += (hr - lr) * 4; }
    }
    // Int8 hardware conv, one call at a time. The HR conv is the
    // largest activation; conv5 is the largest weight. A window the
    // op declines still falls back to the GEMM above, so both stay.
    const int cin_b = a.nf + kGcMax * a.gc;
    const std::size_t xq_b = lr * (std::size_t)cin_b;
    const std::size_t xq_h = hr * (std::size_t)a.nf;
    p.xq = xq_b > xq_h ? xq_b : xq_h;
    std::size_t wq = (std::size_t)9 * (std::size_t)a.nf * (std::size_t)a.nf;
    const int cin5[5] = {a.nf, a.nf + a.gc, a.nf + 2 * a.gc,
                         a.nf + 3 * a.gc, cin_b};
    const int cout5[5] = {a.gc, a.gc, a.gc, a.gc, a.nf};
    for (int i = 0; i < 5; ++i) {
      const std::size_t n =
          (std::size_t)9 * (std::size_t)cin5[i] * (std::size_t)cout5[i];
      if (n > wq) { wq = n; }
    }
    p.wq = wq;
    const int cin_m = cin_b > a.nf ? cin_b : a.nf;
    const int cout_m = a.nf > a.gc ? a.nf : a.gc;
    p.astep = (std::size_t)cin_m * 4;
    p.wscale = (std::size_t)cout_m * 4;
  }
  return p;
}

std::size_t
conv_bytes_(int cin, int cout, bool twin)
{
  const std::size_t w = dev_bytes_((std::size_t)cout * (9 * cin) * 2);
  return w * (twin ? 2 : 1) + dev_bytes_((std::size_t)cout * 2);
}

bool
twin_(bool hw, int cin, int cout)
{
  return hw && cin % 32 == 0 && cout % 32 == 0;
}

std::string
rdb_stem_(const EsrganArch& a, int bi, int ri, int ci)
{
  const std::string b = std::to_string(bi);
  const std::string r = std::to_string(ri);
  const std::string c = std::to_string(ci);
  if (a.old_keys) {
    return a.prefix + "model.1.sub." + b + ".RDB" + r + ".conv" + c + ".0";
  }
  return a.prefix + "body." + b + ".rdb" + r + ".conv" + c;
}

}  // namespace

class MetalEsrgan::I8Holder {
 public:
  std::unique_ptr<I8GemmContext> ctx;
};

class MetalEsrgan::FlopsHolder {
 public:
  GpuFlopsTally tally;
};

MetalEsrgan::~MetalEsrgan() = default;

bool
MetalEsrgan::hw_conv_wanted(const MetalCompute* mc)
{
  return mc != nullptr && mc->supports_matrix_cores() &&
         std::getenv("VPIPE_ESRGAN_NO_HWCONV") == nullptr;
}

std::string
MetalEsrgan::resolve_file(const std::string& path)
{
  std::error_code ec;
  const fs::path p(path);
  auto take = [](const fs::path& f) -> std::string {
    if (is_appledouble(f)) { return {}; }
    if (f.extension() != ".safetensors") { return {}; }
    const std::string s = f.string();
    return is_checkpoint(s) ? s : std::string{};
  };
  if (fs::is_regular_file(p, ec) && !ec) { return take(p); }
  if (!fs::is_directory(p, ec) || ec) { return {}; }
  const std::string model = take(p / "model.safetensors");
  if (!model.empty()) { return model; }
  std::vector<std::string> hits;
  for (fs::directory_iterator it(p, ec), end; !ec && it != end;
       it.increment(ec)) {
    if (!it->is_regular_file(ec)) { continue; }
    const std::string s = take(it->path());
    if (!s.empty()) { hits.push_back(s); }
  }
  return hits.size() == 1 ? hits[0] : std::string{};
}

bool
MetalEsrgan::is_checkpoint(const std::string& path)
{
  std::string json;
  if (!read_header_(path, &json)) { return false; }
  const char* pres[] = {"", "params.", "params_ema."};
  for (const char* p : pres) {
    const std::string pre(p);
    if (has_key_(json, pre + "model.1.sub.0.RDB1.conv1.0.weight") ||
        has_key_(json, pre + "body.0.rdb1.conv1.weight")) {
      return true;
    }
  }
  return false;
}

bool
MetalEsrgan::read_arch(const std::string& file, EsrganArch* arch,
                       std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  std::string json;
  if (!read_header_(file, &json)) {
    return fail("not a safetensors checkpoint");
  }
  EsrganArch a;
  bool found = false;
  const char* pres[] = {"", "params.", "params_ema."};
  for (const char* p : pres) {
    const std::string pre(p);
    if (has_key_(json, pre + "model.1.sub.0.RDB1.conv1.0.weight")) {
      a.prefix = pre;
      a.old_keys = true;
      found = true;
      break;
    }
    if (has_key_(json, pre + "body.0.rdb1.conv1.weight")) {
      a.prefix = pre;
      a.old_keys = false;
      found = true;
      break;
    }
  }
  if (!found) { return fail("not an RRDB ESRGAN checkpoint"); }
  std::vector<int> sh;
  const std::string first =
      a.prefix + (a.old_keys ? "model.0.weight" : "conv_first.weight");
  if (!conv_shape_(json, first, &sh)) {
    return fail("conv_first is missing");
  }
  a.nf = sh[0];
  a.in_ch = sh[1];
  const std::string c1 = rdb_stem_(a, 0, 1, 1) + ".weight";
  if (!conv_shape_(json, c1, &sh) || sh[1] != a.nf) {
    return fail("the first dense block is not an RRDB conv");
  }
  a.gc = sh[0];
  a.blocks = 0;
  while (has_key_(json, rdb_stem_(a, a.blocks, 1, 1) + ".weight")) {
    ++a.blocks;
    if (a.blocks > 64) { return fail("too many RRDB blocks"); }
  }
  if (a.blocks < 1) { return fail("no RRDB blocks"); }
  // One block's growth, so a checkpoint with the keys but not the widths
  // fails here rather than at the first pixel.
  const int cin[5] = {a.nf, a.nf + a.gc, a.nf + 2 * a.gc, a.nf + 3 * a.gc,
                      a.nf + 4 * a.gc};
  const int cout[5] = {a.gc, a.gc, a.gc, a.gc, a.nf};
  for (int ci = 1; ci <= 5; ++ci) {
    if (!conv_shape_(json, rdb_stem_(a, 0, 1, ci) + ".weight", &sh) ||
        sh[0] != cout[ci - 1] || sh[1] != cin[ci - 1]) {
      return fail("an RRDB conv has an unexpected shape");
    }
  }
  const std::string trunk =
      a.old_keys ? a.prefix + "model.1.sub." + std::to_string(a.blocks) +
                       ".weight"
                 : a.prefix + "conv_body.weight";
  if (!conv_shape_(json, trunk, &sh) || sh[0] != a.nf || sh[1] != a.nf) {
    return fail("the trunk conv is missing");
  }
  std::vector<int> ups;
  if (a.old_keys) {
    std::vector<int> idx;
    for (int i = 0; i < 32; ++i) {
      const std::string k =
          a.prefix + "model." + std::to_string(i) + ".weight";
      if (has_key_(json, k)) { idx.push_back(i); }
    }
    if (idx.empty() || idx[0] != 0) {
      return fail("the sequential has no conv_first");
    }
    a.last_at = idx.back();
    a.hr_at = -1;
    for (int i : idx) {
      if (i < a.last_at) { a.hr_at = i; }
    }
    if (a.hr_at < 0 || a.hr_at != a.last_at - 2) {
      return fail("the HR conv is not where a nearest RRDB puts it");
    }
    for (int i : idx) {
      if (i > 1 && i < a.hr_at) { ups.push_back(i); }
    }
    for (int i = 0; i < (int)ups.size() && i < 3; ++i) {
      a.up_at[i] = ups[i];
    }
  } else {
    for (int i = 1; i <= 3; ++i) {
      const std::string k =
          a.prefix + "conv_up" + std::to_string(i) + ".weight";
      if (!has_key_(json, k)) { break; }
      ups.push_back(i);
    }
  }
  if (ups.size() > 3) { return fail("more than three upsamplers"); }
  for (std::size_t i = 0; i < ups.size(); ++i) {
    const std::string k =
        a.old_keys ? a.prefix + "model." + std::to_string(ups[i]) + ".weight"
                   : a.prefix + "conv_up" + std::to_string((int)i + 1) +
                         ".weight";
    if (!conv_shape_(json, k, &sh) || sh[1] != a.nf) {
      return fail("an upsampler conv has an unexpected shape");
    }
    if (sh[0] == a.nf * 4) {
      a.pixel_shuffle = true;
      return fail("pixel-shuffle upsampling is not supported "
                  "(this loader is the nearest-neighbour RRDB)");
    }
    if (sh[0] != a.nf) {
      return fail("an upsampler conv is neither nearest nor pixel-shuffle");
    }
  }
  const std::string hr =
      a.old_keys ? a.prefix + "model." + std::to_string(a.hr_at) + ".weight"
                 : a.prefix + "conv_hr.weight";
  const std::string last =
      a.old_keys ? a.prefix + "model." + std::to_string(a.last_at) + ".weight"
                 : a.prefix + "conv_last.weight";
  if (!conv_shape_(json, hr, &sh) || sh[0] != a.nf || sh[1] != a.nf) {
    return fail("the HR conv is missing");
  }
  if (!conv_shape_(json, last, &sh) || sh[1] != a.nf) {
    return fail("conv_last is missing");
  }
  a.out_ch = sh[0];
  a.scale = 1 << (int)ups.size();
  if (a.scale != 1 && a.scale != 2 && a.scale != 4 && a.scale != 8) {
    return fail("the scale is not 1, 2, 4 or 8");
  }
  if (arch != nullptr) { *arch = std::move(a); }
  return true;
}

int
MetalEsrgan::held_group(int K, int cout, int i8_tier)
{
  if (i8_tier < 1 || K <= 0 || cout < 16) { return 0; }
  if (i8_tier >= 2) {
    if ((cout % 4) != 0) { return 0; }
    return (K % (i8_tier == 2 ? 256 : 64)) == 0
               ? I8GemmContext::kTokenGroup
               : 0;
  }
  int top = 512;
  if (const char* e = std::getenv("VPIPE_I8_FAST_GROUP")) {
    const int v = std::atoi(e);
    if (v == 256 || v == 512 || v == 1024) { top = v; }
  }
  for (int gc : {1024, 512, 256}) {
    if (gc <= top && (K % gc) == 0) { return gc; }
  }
  return 0;
}

std::size_t
MetalEsrgan::weight_bytes(const EsrganArch& a, bool hw, int i8_tier)
{
  if (a.blocks < 1 || a.nf <= 0 || a.gc <= 0) { return 0; }
  // A conv's int8 layout where the tier holds one: codes + its scales.
  auto codes = [&](int cin, int cout) -> std::size_t {
    const int K = 9 * cin;
    const int gc = held_group(K, cout, i8_tier);
    if (gc <= 0) { return 0; }
    return dev_bytes_((std::size_t)cout * (std::size_t)K) +
           dev_bytes_(I8GemmContext::fast_scale_bytes(cout, K, gc));
  };
  auto conv_bytes = [&](int cin, int cout, bool twin) {
    return conv_bytes_(cin, cout, twin) + codes(cin, cout);
  };
  std::size_t n = conv_bytes(a.in_ch, a.nf, twin_(hw, a.in_ch, a.nf));
  const int cin[5] = {a.nf, a.nf + a.gc, a.nf + 2 * a.gc, a.nf + 3 * a.gc,
                      a.nf + 4 * a.gc};
  const int cout[5] = {a.gc, a.gc, a.gc, a.gc, a.nf};
  for (int b = 0; b < a.blocks; ++b) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 5; ++c) {
        n += conv_bytes(cin[c], cout[c], twin_(hw, cin[c], cout[c]));
      }
    }
  }
  n += conv_bytes(a.nf, a.nf, twin_(hw, a.nf, a.nf));   // trunk
  int ups = 0;
  for (int s = a.scale; s > 1; s >>= 1) { ++ups; }
  for (int i = 0; i < ups; ++i) {
    n += conv_bytes(a.nf, a.nf, false);                 // nearest, no twin
  }
  n += conv_bytes(a.nf, a.nf, twin_(hw, a.nf, a.nf));   // hr
  n += conv_bytes(a.nf, a.out_ch, twin_(hw, a.nf, a.out_ch));
  return n;
}

std::size_t
MetalEsrgan::plan_scratch_bytes(const EsrganArch& a, int h, int w,
                                int i8_tier)
{
  return parts_for_(a, h, w, i8_tier).sum();
}

std::uint64_t
MetalEsrgan::flops_flushed() const noexcept
{
  return _flops != nullptr ? _flops->tally.flushed() : 0;
}

std::unique_ptr<MetalEsrgan>
MetalEsrgan::load(std::shared_ptr<WeightSet> wsp, MetalCompute* mc,
                  const EsrganAccel& accel, std::string* err)
{
  auto fail = [&](std::string m) -> std::unique_ptr<MetalEsrgan> {
    if (err != nullptr) { *err = std::move(m); }
    return nullptr;
  };
  if (mc == nullptr) { return fail("no GPU"); }
  if (wsp == nullptr) { return fail("no checkpoint"); }
  WeightSet& ws = *wsp;
  std::string file = ws.dir();
  EsrganArch arch;
  std::string e;
  if (!read_arch(file, &arch, &e)) {
    file = resolve_file(ws.dir());
    if (file.empty() || !read_arch(file, &arch, &e)) {
      return fail(e.empty() ? "not an RRDB ESRGAN checkpoint" : e);
    }
  }
  if (arch.pixel_shuffle) {
    return fail("pixel-shuffle upsampling is not supported");
  }
  std::unique_ptr<MetalEsrgan> r(new MetalEsrgan());
  r->_ws = wsp;
  r->_arch = arch;
  r->_mc = mc;
  r->_sage_attn = accel.sage_attn;
  r->_sage_pv8 = accel.sage_pv8;
  r->_use_hw = accel.hw_conv && hw_conv_wanted(mc);
  r->_flops = std::make_unique<FlopsHolder>();
  const bool hw = r->_use_hw;
  auto conv = [&](const std::string& stem, int cin, int cout, bool use_hw,
                  Conv* c) {
    std::vector<float> w, b;
    if (!read_host_(ws, mc, stem + ".weight", &w) ||
        !read_host_(ws, mc, stem + ".bias", &b)) {
      e = "missing " + stem;
      return false;
    }
    if ((int)w.size() != cout * cin * 9 || (int)b.size() != cout) {
      e = "bad rank " + stem;
      return false;
    }
    const std::vector<float> g = gather_w_(w, cout, cin);
    c->w = f16_buf_(mc, g);
    c->b = f16_buf_(mc, b);
    c->cin = cin;
    c->cout = cout;
    c->gc = 0;
    const bool twin = twin_(use_hw, cin, cout);
    if (twin) { c->whwio = f16_buf_(mc, hwio_(g, cout, cin)); }
    if (c->w.empty() || c->b.empty() || (twin && c->whwio.empty())) {
      e = "the conv buffers did not allocate";
      return false;
    }
    return true;
  };
  if (!conv(arch.prefix + (arch.old_keys ? "model.0" : "conv_first"),
            arch.in_ch, arch.nf, hw, &r->_first)) {
    return fail(e);
  }
  r->_body.resize((std::size_t)arch.blocks);
  const int cin[5] = {arch.nf, arch.nf + arch.gc, arch.nf + 2 * arch.gc,
                      arch.nf + 3 * arch.gc, arch.nf + 4 * arch.gc};
  const int cout[5] = {arch.gc, arch.gc, arch.gc, arch.gc, arch.nf};
  for (int bi = 0; bi < arch.blocks; ++bi) {
    for (int ri = 0; ri < 3; ++ri) {
      for (int ci = 0; ci < 5; ++ci) {
        if (!conv(rdb_stem_(arch, bi, ri + 1, ci + 1), cin[ci], cout[ci], hw,
                  &r->_body[(std::size_t)bi].r[ri].c[ci])) {
          return fail(e);
        }
      }
    }
  }
  const std::string trunk =
      arch.old_keys ? arch.prefix + "model.1.sub." +
                          std::to_string(arch.blocks)
                    : arch.prefix + "conv_body";
  if (!conv(trunk, arch.nf, arch.nf, hw, &r->_trunk)) { return fail(e); }
  int ups = 0;
  for (int s = arch.scale; s > 1; s >>= 1) { ++ups; }
  r->_up.resize((std::size_t)ups);
  for (int i = 0; i < ups; ++i) {
    const std::string stem =
        arch.old_keys ? arch.prefix + "model." + std::to_string(arch.up_at[i])
                      : arch.prefix + "conv_up" + std::to_string(i + 1);
    // Nearest stays on the fused gather. No hardware-conv twin.
    if (!conv(stem, arch.nf, arch.nf, false, &r->_up[(std::size_t)i])) {
      return fail(e);
    }
  }
  const std::string hr =
      arch.old_keys ? arch.prefix + "model." + std::to_string(arch.hr_at)
                    : arch.prefix + "conv_hr";
  const std::string last =
      arch.old_keys ? arch.prefix + "model." + std::to_string(arch.last_at)
                    : arch.prefix + "conv_last";
  if (!conv(hr, arch.nf, arch.nf, hw, &r->_hr) ||
      !conv(last, arch.nf, arch.out_ch, hw, &r->_last)) {
    return fail(e);
  }
  if (accel.i8_tier >= 0 && mc->supports_matrix_cores()) {
    auto ctx = std::make_unique<I8GemmContext>(mc, true);
    ctx->set_tier(accel.i8_tier >= 2   ? I8GemmContext::Tier::kToken
                  : accel.i8_tier == 1 ? I8GemmContext::Tier::kFast
                                       : I8GemmContext::Tier::kAccurate);
    ctx->set_token_rotation(accel.i8_tier == 2);
    ctx->set_autotune(accel.autotune);
    if (accel.i8_tier >= 1) { ctx->set_min_rows(1); }
    if (ctx->enabled()) {
      r->_i8 = std::make_unique<I8Holder>();
      r->_i8->ctx = std::move(ctx);
      r->_i8_tier = r->_i8->ctx->tier() == I8GemmContext::Tier::kAccurate ? 0
                    : r->_i8->ctx->tier() == I8GemmContext::Tier::kFast   ? 1
                    : r->_i8->ctx->token_rotated()                        ? 2
                                                                          : 3;
    }
  }
  if (accel.i8_tier >= 0) {
    if (const char* ev = std::getenv("VPIPE_VAE_I8_ALPHA")) {
      char* end = nullptr;
      const float a = std::strtof(ev, &end);
      if (end != ev && a >= 0.f && a <= 1.f) { r->_i8_alpha = a; }
    }
  }
  if (!r->build_(&e)) { return fail(e); }
  if (!r->_use_hw) {
    r->each_([](Conv& c) { c.whwio = SharedBuffer{}; });
  }
  if (r->_i8_tier >= 0 && !r->_fn_im2col.valid()) {
    r->_i8.reset();
    if (!r->_nax_i8) { r->_i8_tier = -1; }
  }
  if (r->_i8 && r->_i8_tier >= 1) {
    ComputeEncoder enc = r->_cs.begin_compute();
    r->each_([&](Conv& c) {
      // The layout weight_bytes books, where the context agrees.
      const int K = 9 * c.cin;
      const int gc = held_group(K, c.cout, r->_i8_tier);
      if (gc <= 0 || r->_i8->ctx->fast_group(K) != gc) { return; }
      c.codes = mc->make_shared_buffer((std::size_t)c.cout * (std::size_t)K);
      c.scales = mc->make_shared_buffer(
          I8GemmContext::fast_scale_bytes(c.cout, K, gc));
      if (c.codes.empty() || c.scales.empty() ||
          !r->_i8->ctx->encode_quant_fast(enc, c.w, c.codes, c.scales, gc,
                                         c.cout, K)) {
        c.codes = SharedBuffer{};
        c.scales = SharedBuffer{};
        c.gc = 0;
        return;
      }
      c.gc = gc;
    });
    enc.end();
    if (!r->_cs.commit().wait_ok(&e)) {
      r->each_([](Conv& c) {
        c.codes = SharedBuffer{};
        c.scales = SharedBuffer{};
        c.gc = 0;
      });
    }
  }
  std::size_t held = 0;
  r->each_([&](const Conv& c) {
    held += dev_bytes_(c.w.byte_size()) + dev_bytes_(c.b.byte_size()) +
            dev_bytes_(c.whwio.byte_size()) +
            dev_bytes_(c.codes.byte_size()) +
            dev_bytes_(c.scales.byte_size());
  });
  r->_weight_bytes = held;
  return r;
}

bool
MetalEsrgan::build_(std::string* err)
{
  auto fail = [&](const char* name) {
    if (err != nullptr) { *err = fmt("kernel {} did not load", name)(); }
    return false;
  };
  _lib_gemm = _mc->load_library("dense_gemm");
  _lib_esrgan = _mc->load_library("esrgan");
  _lib_elt = _mc->load_library("llm_elementwise");
  const char* s1[2][2] = {
      {"conv3x3_gemm_s1_bn32_f16", "conv3x3_gemm_s1_bn64_f16"},
      {"conv3x3_gemm_s1_bn32_lrelu_f16", "conv3x3_gemm_s1_bn64_lrelu_f16"},
  };
  for (int e = 0; e < 2; ++e) {
    for (int b = 0; b < 2; ++b) {
      _fn_s1[e][b] = _lib_gemm.function(s1[e][b]);
      if (!_fn_s1[e][b].valid()) { return fail(s1[e][b]); }
    }
  }
  const char* up[2] = {"conv3x3_gemm_up2_bn32_lrelu_f16",
                       "conv3x3_gemm_up2_bn64_lrelu_f16"};
  for (int b = 0; b < 2; ++b) {
    _fn_up[b] = _lib_gemm.function(up[b]);
    if (!_fn_up[b].valid()) { return fail(up[b]); }
  }
  const std::pair<const char*, metal_compute::ComputeFunction*> elt[] = {
      {"esrgan_copy_f16", &_fn_copy},
      {"esrgan_scale_add_f16", &_fn_add},
      {"esrgan_lrelu_f16", &_fn_lrelu},
      {"esrgan_pack_f16", &_fn_pack},
  };
  for (const auto& [name, fn] : elt) {
    *fn = _lib_esrgan.function(name);
    if (!fn->valid()) { return fail(name); }
  }
  _fn_im2col = _lib_elt.function("im2col_hwc_3x3_f16");
  if (_use_hw) {
    _lib_hw = _mc->load_library("conv2d_mma");
    const char* hw[2][2][2] = {
        {{"conv2d_hw_3x3_s1_epi_f16", "conv2d_hw_3x3_s1_epi_tail_f16"},
         {"conv2d_hw_3x3_s1_c32_epi_f16",
          "conv2d_hw_3x3_s1_c32_epi_tail_f16"}},
        {{"conv2d_hw_3x3_s1_epi_lrelu_f16",
          "conv2d_hw_3x3_s1_epi_lrelu_tail_f16"},
         {"conv2d_hw_3x3_s1_c32_epi_lrelu_f16",
          "conv2d_hw_3x3_s1_c32_epi_lrelu_tail_f16"}},
    };
    for (int e = 0; e < 2; ++e) {
      for (int t = 0; t < 2; ++t) {
        for (int k = 0; k < 2; ++k) {
          _fn_hw[e][t][k] = _lib_hw.function(hw[e][t][k]);
          if (!_fn_hw[e][t][k].valid()) { _use_hw = false; }
        }
      }
    }
    if (_i8_tier >= 0) {
      const char* nm[3] = {"conv2d_hw_3x3_s1_i8",
                           "conv2d_hw_3x3_s1_c32_i8",
                           "conv2d_hw_3x3_s1_c16_i8"};
      bool ok = true;
      for (int i = 0; i < 3; ++i) {
        _fn_nax[i] = _lib_hw.function(nm[i]);
        ok = ok && _fn_nax[i].valid();
      }
      const std::pair<const char*, metal_compute::ComputeFunction*> q[] = {
          {"vae_i8_zero_u32", &_fn_i8_zero},
          {"vae_i8_chan_amax_f16", &_fn_i8_amax},
          {"vae_i8_steps_f16", &_fn_i8_steps},
          {"vae_i8_weight_fold_f16", &_fn_i8_fold},
          {"vae_i8_quant_chan_f16", &_fn_i8_quant},
      };
      for (const auto& [name, fn] : q) {
        *fn = _lib_hw.function(name);
        ok = ok && fn->valid();
      }
      _nax_i8 = ok;
    }
  }
  _cs = _mc->make_command_stream();
  if (!_cs.valid()) {
    if (err != nullptr) { *err = "no command stream"; }
    return false;
  }
  return true;
}

bool
MetalEsrgan::ensure_(int h, int w, std::string* err)
{
  if (h <= _alloc_h && w <= _alloc_w && !_feat.empty()) { return true; }
  const Parts p = parts_for_(_arch, h, w, _i8_tier);
  std::size_t held = 0;
  auto take = [&](std::size_t bytes, SharedBuffer* b) {
    if (bytes == 0) {
      *b = SharedBuffer{};
      return true;
    }
    *b = _mc->make_shared_buffer(bytes);
    held += dev_bytes_(b->byte_size());
    return !b->empty();
  };
  const bool ok = take(p.feat, &_feat) && take(p.feat, &_tmp) &&
                  take(p.skip, &_skip) && take(p.orig, &_orig) &&
                  take(p.grow, &_g[0]) && take(p.grow, &_g[1]) &&
                  take(p.grow, &_g[2]) && take(p.grow, &_g[3]) &&
                  take(p.cat, &_cat) && take(p.in, &_in) &&
                  take(p.out, &_out) && take(p.col, &_col) &&
                  take(p.xq, &_xq) &&
                  take(p.wq, &_wq) && take(p.astep, &_astep) &&
                  take(p.wscale, &_wscale);
  if (!ok) {
    if (err != nullptr) { *err = "scratch did not allocate"; }
    _alloc_h = _alloc_w = 0;
    return false;
  }
  _scratch_bytes = held + p.bound;
  _alloc_h = h;
  _alloc_w = w;
  return true;
}

bool
MetalEsrgan::prepare(int h, int w, std::string* err)
{
  return ensure_(h, w, err);
}

void
MetalEsrgan::copy_(ComputeEncoder& enc, const SharedBuffer& src,
                   const SharedBuffer& dst, std::uint32_t n)
{
  enc.set_function(_fn_copy);
  enc.set_buffer(0, src);
  enc.set_buffer(1, dst);
  enc.set_constant(2, n);
  enc.dispatch({n, 1u, 1u}, {256u, 1u, 1u});
}

void
MetalEsrgan::scale_add_(ComputeEncoder& enc, const SharedBuffer& x,
                        const SharedBuffer& d, float s, std::uint32_t n)
{
  enc.set_function(_fn_add);
  enc.set_buffer(0, x);
  enc.set_buffer(1, d);
  enc.set_constant(2, s);
  enc.set_constant(3, n);
  enc.dispatch({n, 1u, 1u}, {256u, 1u, 1u});
}

bool
MetalEsrgan::nax_i8_(ComputeEncoder& enc, const Conv& c,
                     const SharedBuffer& in, const SharedBuffer& out, int h,
                     int w, int epi)
{
  // The op has no tail and no partial channel tile. cin % 4 is the
  // quantizer's (it reads four channels a thread). One scale a channel:
  // the 3x3 is summed in one pass, so a per-pixel scale cannot apply.
  if (!_nax_i8 || (c.cin % 4) != 0 || (h % 8) != 0 || (w % 8) != 0) {
    return false;
  }
  int tile = 0;
  int which = -1;
  if ((c.cout % 64) == 0 && _fn_nax[0].valid()) {
    tile = 64;
    which = 0;
  } else if ((c.cout % 32) == 0 && _fn_nax[1].valid()) {
    tile = 32;
    which = 1;
  } else if ((c.cout % 16) == 0 && _fn_nax[2].valid()) {
    tile = 16;
    which = 2;
  }
  if (which < 0) { return false; }
  const std::size_t rows = (std::size_t)h * (std::size_t)w;
  if (rows > 0x7fffffffu) { return false; }
  const std::uint64_t n4 = rows * (std::uint64_t)(c.cin / 4);
  if (n4 > 0xffffffffu) { return false; }
  if (!tensor_op_operand_fits(rows * (std::size_t)c.cin, 1) ||
      !tensor_op_operand_fits(rows * (std::size_t)c.cout, 2)) {
    return false;
  }
  if (_xq.byte_size() < rows * (std::size_t)c.cin ||
      _wq.byte_size() < (std::size_t)9 * c.cin * c.cout ||
      _astep.byte_size() < (std::size_t)c.cin * 4 ||
      _wscale.byte_size() < (std::size_t)c.cout * 4) {
    return false;
  }
  const int nrows = (int)rows;
  const int cin4 = c.cin / 4;
  const int rows_per = 256;
  const int chunks = (nrows + rows_per - 1) / rows_per;
  enc.set_function(_fn_i8_zero);
  enc.set_buffer(0, _astep);
  enc.set_constant(1, c.cin);
  enc.dispatch({(unsigned)c.cin, 1u, 1u}, {64u, 1u, 1u});
  enc.set_function(_fn_i8_amax);
  enc.set_buffer(0, in);
  enc.set_buffer(1, _astep);
  enc.set_constant(2, c.cin);
  enc.set_constant(3, nrows);
  enc.set_constant(4, rows_per);
  enc.set_constant(5, 0);
  enc.dispatch({(unsigned)(cin4 * chunks), 1u, 1u}, {256u, 1u, 1u});
  enc.set_function(_fn_i8_steps);
  enc.set_buffer(0, _astep);
  enc.set_constant(1, c.cin);
  enc.set_constant(2, _i8_alpha);
  enc.dispatch({256u, 1u, 1u}, {256u, 1u, 1u});
  enc.set_function(_fn_i8_fold);
  enc.set_buffer(0, c.w);
  enc.set_buffer(1, _astep);
  enc.set_buffer(2, _wq);
  enc.set_buffer(3, _wscale);
  enc.set_constant(4, c.cin);
  enc.set_constant(5, c.cout);
  enc.dispatch({(unsigned)c.cout * 256u, 1u, 1u}, {256u, 1u, 1u});
  enc.set_function(_fn_i8_quant);
  enc.set_buffer(0, in);
  enc.set_buffer(1, _xq);
  enc.set_buffer(2, _astep);
  enc.set_constant(3, c.cin);
  enc.set_constant(4, 0);
  enc.set_constant(5, (unsigned)n4);
  enc.dispatch({(unsigned)n4, 1u, 1u}, {256u, 1u, 1u});
  enc.set_function(_fn_nax[which]);
  enc.set_buffer(0, _xq);
  enc.set_buffer(1, _wq);
  enc.set_buffer(2, out);
  enc.set_constant(3, w);
  enc.set_constant(4, h);
  enc.set_constant(5, c.cin);
  enc.set_constant(6, c.cout);
  enc.set_buffer(7, _wscale);
  enc.set_buffer(8, c.b.empty() ? _wscale : c.b);
  enc.set_constant(9, c.b.empty() ? 0 : 1);
  enc.set_constant(10, 0);
  enc.dispatch({(unsigned)((w / 8) * 128), (unsigned)(h / 8),
                (unsigned)(c.cout / tile)},
               {128u, 1u, 1u});
  if (epi == 1) {
    const auto n = (std::uint32_t)nrows * (std::uint32_t)c.cout;
    enc.set_function(_fn_lrelu);
    enc.set_buffer(0, out);
    enc.set_constant(1, n);
    enc.dispatch({n, 1u, 1u}, {256u, 1u, 1u});
  }
  return true;
}

bool
MetalEsrgan::conv_(ComputeEncoder& enc, const Conv& c, const SharedBuffer& in,
                   const SharedBuffer& out, int h, int w, int epi, bool up2)
{
  const int OH = up2 ? h * 2 : h;
  const int OW = up2 ? w * 2 : w;
  const int M = OH * OW;
  const int K = 9 * c.cin;
  auto count = [&](int route) {
    if (_flops) { _flops->tally.gemm((long long)M, c.cout, K); }
    if (route == 0) { ++_i8_last; }
    else if (route == 1) { ++_hw_last; }
    else if (route == 3) { ++_nax_last; }
    else { ++_gather_last; }
  };
  if (!up2 && nax_i8_(enc, c, in, out, h, w, epi)) {
    count(3);
    return true;
  }
  if (!up2 && _i8 && _i8->ctx) {
    const bool held = c.gc > 0;
    const bool requant = _i8->ctx->accepts(M, c.cout, K);
    if ((held || requant) && _fn_im2col.valid()) {
      enc.set_function(_fn_im2col);
      enc.set_buffer(0, in);
      enc.set_buffer(1, _col);
      enc.set_constant(2, h);
      enc.set_constant(3, w);
      enc.set_constant(4, c.cin);
      enc.dispatch({(unsigned)K, (unsigned)(h * w), 1u}, {64u, 1u, 1u});
      bool took = false;
      if (held) {
        took = _i8->ctx->gemm_fast(enc, _col, 0, c.codes, c.scales, c.gc, c.b,
                                   out, 0, h * w, c.cout, K);
      }
      if (!took && requant) {
        took = _i8->ctx->gemm(enc, _col, 0, c.w, c.b, out, 0, h * w, c.cout,
                              K);
      }
      if (took) {
        if (epi == 1) {
          const auto n = (std::uint32_t)M * (std::uint32_t)c.cout;
          enc.set_function(_fn_lrelu);
          enc.set_buffer(0, out);
          enc.set_constant(1, n);
          enc.dispatch({n, 1u, 1u}, {256u, 1u, 1u});
        }
        count(0);
        return true;
      }
    }
  }
  if (!up2 && _use_hw && !c.whwio.empty() && c.cin % 32 == 0 &&
      c.cout % 32 == 0) {
    const int tile = c.cout % 64 == 0 ? 0 : 1;
    const int tail = (OH % 8 != 0 || OW % 8 != 0) ? 1 : 0;
    const int ei = epi == 1 ? 1 : 0;
    const auto& fn = _fn_hw[ei][tile][tail];
    if (fn.valid()) {
      const int tc = tile == 0 ? 64 : 32;
      enc.set_function(fn);
      enc.set_buffer(0, in);
      enc.set_buffer(1, c.whwio);
      enc.set_buffer(2, out);
      enc.set_constant(3, w);
      enc.set_constant(4, h);
      enc.set_constant(5, c.cin);
      enc.set_constant(6, c.cout);
      enc.set_buffer(7, c.b);
      enc.set_buffer(8, in);
      enc.dispatch({(unsigned)(((OW + 7) / 8) * 128),
                    (unsigned)((OH + 7) / 8),
                    (unsigned)(c.cout / tc)},
                   {128u, 1u, 1u});
      count(1);
      return true;
    }
  }
  const int bn = c.cout >= 64 ? 1 : 0;
  const auto& fn = up2 ? _fn_up[bn] : _fn_s1[epi == 1 ? 1 : 0][bn];
  if (!fn.valid()) { return false; }
  enc.set_function(fn);
  enc.set_buffer(0, in);
  enc.set_buffer(1, c.w);
  enc.set_buffer(2, c.b);
  enc.set_buffer(3, out);
  enc.set_constant(4, h);
  enc.set_constant(5, w);
  enc.set_constant(6, c.cin);
  enc.set_constant(7, c.cout);
  enc.set_constant(8, OH);
  enc.set_constant(9, OW);
  enc.set_constant(10, 1);
  if (epi == 1 || up2) { enc.set_buffer(11, in); }
  if (up2) { enc.set_buffer(12, in); }
  enc.dispatch({(unsigned)(((c.cout + (bn ? 64 : 32) - 1) / (bn ? 64 : 32)) *
                           32),
                (unsigned)(((M + 63) / 64) * 2), 2u},
               {32u, 2u, 2u});
  count(2);
  return true;
}

bool
MetalEsrgan::rdb_(ComputeEncoder& enc, const Rdb& r, int h, int w)
{
  const int HW = h * w;
  const int nf = _arch.nf;
  const int gc = _arch.gc;
  auto pack = [&](int ng) {
    const int C = nf + ng * gc;
    enc.set_function(_fn_pack);
    enc.set_buffer(0, _feat);
    enc.set_buffer(1, _g[0]);
    enc.set_buffer(2, _g[1]);
    enc.set_buffer(3, _g[2]);
    enc.set_buffer(4, _g[3]);
    enc.set_buffer(5, _cat);
    enc.set_constant(6, HW);
    enc.set_constant(7, nf);
    enc.set_constant(8, gc);
    enc.set_constant(9, ng);
    enc.dispatch({(unsigned)C, (unsigned)HW, 1u}, {64u, 1u, 1u});
  };
  if (!conv_(enc, r.c[0], _feat, _g[0], h, w, 1, false)) { return false; }
  for (int i = 1; i < 4; ++i) {
    pack(i);
    if (!conv_(enc, r.c[i], _cat, _g[i], h, w, 1, false)) { return false; }
  }
  pack(4);
  if (!conv_(enc, r.c[4], _cat, _tmp, h, w, 0, false)) { return false; }
  scale_add_(enc, _feat, _tmp, 0.2f, (std::uint32_t)HW * (std::uint32_t)nf);
  return true;
}

bool
MetalEsrgan::forward(const float* nchw, int h, int w, float* out_nchw,
                     std::string* err)
{
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return false;
  };
  if (nchw == nullptr || out_nchw == nullptr || h <= 0 || w <= 0) {
    return fail("empty picture");
  }
  const int s = _arch.scale;
  const int nf = _arch.nf;
  const std::uint64_t lr = (std::uint64_t)h * (std::uint64_t)w;
  const std::uint64_t hr = lr * (std::uint64_t)s * (std::uint64_t)s;
  if (!fits_u32_(hr * (std::uint64_t)nf) ||
      !fits_u32_(lr * (std::uint64_t)(nf + kGcMax * _arch.gc)) ||
      !fits_u32_(hr * (std::uint64_t)_arch.out_ch)) {
    return fail("the window is too large for this forward");
  }
  if (!ensure_(h, w, err)) { return false; }
  _i8_last = _nax_last = _hw_last = _gather_last = 0;
  if (_flops) { _flops->tally.begin(); }
  {
    auto* d = static_cast<_Float16*>(_in.contents());
    const int ch = _arch.in_ch;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        for (int c = 0; c < ch; ++c) {
          d[((std::size_t)y * w + x) * ch + c] =
              (_Float16)nchw[((std::size_t)c * h + y) * w + x];
        }
      }
    }
  }
  const std::uint32_t nfeat = (std::uint32_t)h * (std::uint32_t)w *
                              (std::uint32_t)nf;
  bool ok = true;
  {
    ComputeEncoder enc = _cs.begin_compute();
    ok = conv_(enc, _first, _in, _feat, h, w, 0, false);
    if (ok) { copy_(enc, _feat, _orig, nfeat); }
    for (int bi = 0; ok && bi < _arch.blocks; ++bi) {
      copy_(enc, _feat, _skip, nfeat);
      for (int ri = 0; ok && ri < 3; ++ri) {
        ok = rdb_(enc, _body[(std::size_t)bi].r[ri], h, w);
      }
      if (!ok) { break; }
      scale_add_(enc, _skip, _feat, 0.2f, nfeat);
      copy_(enc, _skip, _feat, nfeat);
    }
    if (ok) { ok = conv_(enc, _trunk, _feat, _tmp, h, w, 0, false); }
    // fea = conv_first + trunk(body). _orig still holds conv_first.
    if (ok) {
      scale_add_(enc, _orig, _tmp, 1.0f, nfeat);
      copy_(enc, _orig, _feat, nfeat);
    }
    SharedBuffer* cur = &_feat;
    SharedBuffer* alt = &_tmp;
    int H = h, W = w;
    for (const Conv& up : _up) {
      if (!ok) { break; }
      ok = conv_(enc, up, *cur, *alt, H, W, 1, true);
      std::swap(cur, alt);
      H *= 2;
      W *= 2;
    }
    if (ok) { ok = conv_(enc, _hr, *cur, *alt, H, W, 1, false); }
    if (ok) {
      std::swap(cur, alt);
      ok = conv_(enc, _last, *cur, _out, H, W, 0, false);
    }
    enc.end();
    if (!ok) {
      _cs.commit().wait_ok();
      return fail("a conv did not encode");
    }
  }
  if (_flops) { _flops->tally.flush(_cs); }
  std::string ferr;
  if (!_cs.commit().wait_ok(&ferr)) {
    return fail(ferr.empty() ? "GPU failure" : ferr);
  }
  const int H = h * s, W = w * s, ch = _arch.out_ch;
  const auto* src = static_cast<const _Float16*>(_out.contents());
  for (int c = 0; c < ch; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        out_nchw[((std::size_t)c * H + y) * W + x] =
            (float)src[((std::size_t)y * W + x) * ch + c];
      }
    }
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
