#include "generative-models/sapiens2/metal-sapiens2.h"

#include "common/flex-data.h"
#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/pose/pose-skeleton.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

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

constexpr const char* kKey = "sapiens2/";
constexpr int kT = MetalSapiens2::kGridH * MetalSapiens2::kGridW;
constexpr int kTok = MetalSapiens2::kPrefix + kT;
constexpr int kNaxBq = 64, kNaxBk = 32;

int
sage_min_rows_()
{
  if (const char* e = std::getenv("VPIPE_SAPIENS2_SAGE_MIN_ROWS")) {
    return std::max(1, std::atoi(e));
  }
  return 2048;
}

// The steel flash-attention parameter block, as attn_steel.metal reads it.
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

std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

// ---- the checkpoint's header ----------------------------------------------

struct TensorInfo {
  std::string name, dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t nbytes = 0;
};
using Header = std::vector<TensorInfo>;

bool
read_header_(const std::string& file, Header* out, std::string* err)
{
  std::ifstream in(file, std::ios::binary);
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "sapiens2: " + m; }
    return false;
  };
  if (!in) { return fail(fmt("cannot open '{}'", file)()); }
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64u << 20)) {
    return fail(fmt("'{}' is not a safetensors file", file)());
  }
  std::string js(n, '\0');
  in.read(js.data(), (std::streamsize)n);
  if (!in) { return fail(fmt("'{}' is cut short", file)()); }
  const FlexData fd = FlexData::from_json(js);
  if (!fd.is_object()) {
    return fail(fmt("'{}' has a bad safetensors header", file)());
  }
  for (const auto& [k, v] : fd.as_object()) {
    if (k == "__metadata__" || !v.is_object()) { continue; }
    const auto o = v.as_object();
    TensorInfo t;
    t.name = std::string(k);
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
    if (o.contains("data_offsets")) {
      const FlexData off = o.at("data_offsets");
      if (off.is_array() && off.as_array().size() == 2) {
        t.nbytes = (std::uint64_t)(off.as_array().at(1).as_real(0) -
                                   off.as_array().at(0).as_real(0));
      }
    }
    out->push_back(std::move(t));
  }
  return true;
}

const TensorInfo*
find_(const Header& h, const std::string& name)
{
  for (const auto& t : h) {
    if (t.name == name) { return &t; }
  }
  return nullptr;
}

std::uint64_t
numel_(const TensorInfo& t)
{
  std::uint64_t n = 1;
  for (auto d : t.shape) { n *= (std::uint64_t)d; }
  return n;
}

// ---- the working set ------------------------------------------------------

// A forward's buffers: B images through the backbone, the head's two
// ping-pong maps and the InstanceNorm's partials, and the picture / the
// outputs.
struct Plan {
  std::uint64_t src = 0, pic = 0, x = 0, n = 0, qkv = 0, y = 0, hid = 0,
                g = 0, a = 0, b = 0, part = 0, stats = 0, heat = 0,
                nrm = 0, nout = 0, color = 0, zb = 0, taps = 0;
  static std::uint64_t pg(std::uint64_t v) { return v ? dev_bytes_(v) : 0; }
  std::uint64_t total() const
  {
    return pg(src) + pg(pic) + pg(x) + pg(n) + pg(qkv) + pg(y) + pg(hid) +
           pg(g) + pg(a) + pg(b) + pg(part) + pg(stats) + pg(heat) +
           pg(nrm) + pg(nout) + pg(color) + pg(zb) + pg(taps);
  }
};

// The head's maps, in order: each (pixels, channels) one conv writes, and
// the InstanceNorms (pixels, channels) after it.
struct Stage {
  std::uint64_t pixels, channels;   // what is written
  std::uint64_t in_n, in_c;         // the norm's view of it (0: none)
};

std::vector<Stage>
head_stages_(const MetalSapiens2::Config& c)
{
  std::vector<Stage> s;
  const std::uint64_t T = kT;
  if (c.head == MetalSapiens2::Head::kPose) {
    // deconv 0: [T, 4 C0] = [4T, C0]; deconv 1: [4T, 4 C1] = [16T, C1].
    s.push_back({T, 4u * (std::uint64_t)c.deconv[0], 4 * T,
                 (std::uint64_t)c.deconv[0]});
    s.push_back({4 * T, 4u * (std::uint64_t)c.deconv[1], 16 * T,
                 (std::uint64_t)c.deconv[1]});
    for (int w : c.conv) {
      s.push_back({16 * T, (std::uint64_t)w, 16 * T, (std::uint64_t)w});
    }
    s.push_back({16 * T, (std::uint64_t)c.keypoints, 0, 0});
  } else {
    s.push_back({T, (std::uint64_t)c.dim, T, (std::uint64_t)c.dim});
    std::uint64_t px = T;
    for (int u : c.up) {
      s.push_back({px, 4u * (std::uint64_t)u, 4 * px, (std::uint64_t)u});
      px *= 4;
    }
    for (int w : c.nconv) {
      s.push_back({px, (std::uint64_t)w, px, (std::uint64_t)w});
    }
  }
  return s;
}

Plan
plan_(const MetalSapiens2::Config& c, int crops, int h, int w)
{
  const bool pose = c.head == MetalSapiens2::Head::kPose;
  const int flips = pose && c.flip_test ? 2 : 1;
  const std::uint64_t B = pose ? (std::uint64_t)crops * flips : 1u;
  const std::uint64_t D = (std::uint64_t)c.dim;
  const std::uint64_t hp = (std::uint64_t)c.head_pad();
  const std::uint64_t Hq = (std::uint64_t)c.heads * hp;
  int kvmax = 0;
  for (int k : c.kv) { kvmax = std::max(kvmax, k); }
  const std::uint64_t F = (std::uint64_t)c.ffn;
  Plan p;
  p.src = (pose ? (std::uint64_t)crops : 1u) * 3u * MetalSapiens2::kInH *
          MetalSapiens2::kInW;
  p.x = B * kTok * D * 4u;
  p.n = B * kTok * std::max(D, Hq) * 2u;
  p.qkv = B * kTok * (Hq + 2u * (std::uint64_t)kvmax * hp) * 2u;
  p.y = B * kTok * D * 2u;
  p.hid = B * kTok * std::max<std::uint64_t>(2u * F, 768u) * 2u;
  p.g = B * kTok * F * 2u;
  // The head's ping-pong maps, and the norms' partials.
  std::uint64_t most = 0, part = 0, cmax = 0;
  for (const Stage& st : head_stages_(c)) {
    most = std::max(most, st.pixels * st.channels);
    if (st.in_n > 0) {
      part = std::max(part, (st.in_n + 255u) / 256u * st.in_c);
      cmax = std::max(cmax, st.in_c);
    }
  }
  p.a = B * most * 2u;
  p.b = B * most * 2u;
  p.part = B * part * 4u;
  p.stats = B * cmax * 2u * 4u;
  if (pose) {
    // The transposed convs' zero bias on the hardware convolution (its
    // epilogue always adds one); booked on every GPU, made where taken.
    p.zb = 4u * (std::uint64_t)std::max(c.deconv[0], c.deconv[1]) * 2u;
    p.heat = (std::uint64_t)crops * (std::uint64_t)c.keypoints * 16u * kT *
             4u;
  } else if (c.head == MetalSapiens2::Head::kNormal) {
    const std::uint64_t hw = (std::uint64_t)std::max(h, 1) *
                             (std::uint64_t)std::max(w, 1);
    p.pic = hw * 3u;
    p.nrm = 3u * MetalSapiens2::kInH * MetalSapiens2::kInW * 4u;
    p.nout = hw * 3u * 4u;
    p.color = hw * 3u;
  } else {
    // The matte: the picture, the four planes at 1024 x 768 and at the
    // picture's size, and the stretch's taps (ints and floats, at most
    // ceil(src / dst) + 2 a column or row).
    const std::uint64_t hh = (std::uint64_t)std::max(h, 1);
    const std::uint64_t ww = (std::uint64_t)std::max(w, 1);
    p.pic = hh * ww * 3u;
    p.nrm = 4u * MetalSapiens2::kInH * MetalSapiens2::kInW * 4u;
    p.nout = hh * ww * 4u * 4u;
    const std::uint64_t ow = MetalSapiens2::kInW, oh = MetalSapiens2::kInH;
    const std::uint64_t nx = ow * ((ww + ow - 1) / ow + 2);
    const std::uint64_t ny = oh * ((hh + oh - 1) / oh + 2);
    p.taps = (ow + 1 + oh + 1) * 4u + (nx + ny) * 8u;
  }
  return p;
}

// A block projection's kind by name: 1 a q / k / v weight (folded into
// one q|k|v), 2 the attention's output, 3 w12, 4 w3 (0 none).
int
proj_kind_(const std::string& k)
{
  if (k.rfind("backbone.blocks.", 0) != 0) { return 0; }
  auto ends = [&](const char* s) {
    const std::size_t l = std::strlen(s);
    return k.size() >= l && k.compare(k.size() - l, l, s) == 0;
  };
  if (ends(".attn.wq.weight") || ends(".attn.wk.weight") ||
      ends(".attn.wv.weight")) {
    return 1;
  }
  if (ends(".attn.proj.weight")) { return 2; }
  if (ends(".ffn.w12.weight")) { return 3; }
  if (ends(".ffn.w3.weight")) { return 4; }
  return 0;
}

// bf16 round-to-nearest-even, as an f32.
float
bf16_(float v)
{
  std::uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7f800000u) == 0x7f800000u) { return v; }
  u += 0x7fffu + ((u >> 16) & 1u);
  u &= 0xffff0000u;
  float r;
  std::memcpy(&r, &u, 4);
  return r;
}

}  // namespace

// ---- configuration --------------------------------------------------------

bool
MetalSapiens2::hw_conv_wanted(const MetalCompute* mc)
{
  return mc != nullptr && mc->supports_matrix_cores() &&
         std::getenv("VPIPE_SAPIENS2_NO_HWCONV") == nullptr;
}

const char*
MetalSapiens2::size_name(int dim) noexcept
{
  return dim == 768    ? "0.1B"
         : dim == 1024 ? "0.4B"
         : dim == 1280 ? "0.8B"
         : dim == 1536 ? "1B"
         : dim == 2432 ? "5B"
                       : "";
}

bool
MetalSapiens2::is_checkpoint(const std::string& file, Head* head)
{
  std::error_code ec;
  if (!fs::is_regular_file(file, ec) ||
      fs::path(file).extension() != ".safetensors") {
    return false;
  }
  Header h;
  if (!read_header_(file, &h, nullptr)) { return false; }
  if (find_(h, "backbone.storage_tokens") == nullptr ||
      find_(h, "backbone.rope_embed.periods") == nullptr) {
    return false;
  }
  const bool pose = find_(h, "decode_head.conv_pose.weight") != nullptr;
  const bool normal = find_(h, "decode_head.conv_normal.weight") != nullptr;
  const bool matte = find_(h, "decode_head.conv_matting.weight") != nullptr;
  if (!pose && !normal && !matte) { return false; }
  if (head != nullptr) {
    *head = pose ? Head::kPose : normal ? Head::kNormal : Head::kMatte;
  }
  return true;
}

std::string
MetalSapiens2::checkpoint_file(const std::string& path, Head want,
                               std::string* err)
{
  std::error_code ec;
  const fs::path p(path);
  const char* what = want == Head::kPose     ? "pose"
                     : want == Head::kNormal ? "normal"
                                             : "matting";
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "sapiens2: " + m; }
    return std::string();
  };
  if (fs::is_regular_file(p, ec)) {
    Head h;
    if (!is_checkpoint(path, &h)) {
      return fail(fmt("'{}' is not a Sapiens 2 checkpoint", path)());
    }
    if (h != want) {
      return fail(fmt("'{}' is not a Sapiens 2 {} checkpoint", path,
                      what)());
    }
    return path;
  }
  if (!fs::is_directory(p, ec)) {
    return fail(fmt("no checkpoint at '{}'", path)());
  }
  // The release's own name first (HF's model.safetensors is the same
  // bytes).
  std::string other;
  for (const fs::path& f : files_with_extension(p, ".safetensors")) {
    Head h;
    if (!is_checkpoint(f.string(), &h) || h != want) { continue; }
    if (f.filename() != "model.safetensors") { return f.string(); }
    other = f.string();
  }
  if (!other.empty()) { return other; }
  return fail(fmt("no Sapiens 2 {} checkpoint under '{}'", what, path)());
}

bool
MetalSapiens2::config_from_file(const std::string& file, Config* out,
                                std::string* err)
{
  Header h;
  if (!read_header_(file, &h, err)) { return false; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "sapiens2: " + m; }
    return false;
  };
  const auto* pe = find_(h, "backbone.patch_embed.projection.weight");
  const auto* st = find_(h, "backbone.storage_tokens");
  const auto* qn = find_(h, "backbone.blocks.0.attn.q_norm.weight");
  const auto* w12 = find_(h, "backbone.blocks.0.ffn.w12.weight");
  const auto* per = find_(h, "backbone.rope_embed.periods");
  if (pe == nullptr || st == nullptr || qn == nullptr || w12 == nullptr ||
      per == nullptr || find_(h, "backbone.cls_token") == nullptr ||
      find_(h, "backbone.ln1.weight") == nullptr) {
    return fail(fmt("'{}' is not a Sapiens 2 checkpoint (a backbone with "
                    "storage tokens and a rope)", file)());
  }
  Config c;
  c.dim = (int)pe->shape[0];
  if (pe->shape != std::vector<std::int64_t>{c.dim, 3, 16, 16}) {
    return fail("an unexpected patch embedding");
  }
  if (st->shape != std::vector<std::int64_t>{1, kPrefix - 1, c.dim}) {
    return fail("not 8 storage tokens");
  }
  c.hd = (int)qn->shape[0];
  if (c.hd <= 0 || c.dim % c.hd != 0 || c.hd > 128 || c.hd % 2 != 0) {
    return fail(fmt("a head dim of {} is not supported", c.hd)());
  }
  c.heads = c.dim / c.hd;
  c.ffn = (int)w12->shape[0] / 2;
  while (find_(h, fmt("backbone.blocks.{}.ln1.weight", c.depth)()) !=
         nullptr) {
    const auto* wk =
        find_(h, fmt("backbone.blocks.{}.attn.wk.weight", c.depth)());
    if (wk == nullptr || wk->shape.size() != 2 || wk->shape[0] % c.hd != 0) {
      return fail(fmt("block {}'s attention is not of the head dim",
                      c.depth)());
    }
    const int kv = (int)wk->shape[0] / c.hd;
    if (kv <= 0 || c.heads % kv != 0) {
      return fail(fmt("block {} has {} K / V heads for {} heads", c.depth,
                      kv, c.heads)());
    }
    c.kv.push_back(kv);
    ++c.depth;
  }
  if (c.depth == 0) { return fail("no blocks"); }
  if ((std::int64_t)per->shape.size() != 1 || per->shape[0] != c.hd / 4) {
    return fail("the rope's periods are not a quarter of the head");
  }
  if (find_(h, "decode_head.conv_pose.weight") != nullptr) {
    c.head = Head::kPose;
    for (int i = 0;; i += 3) {
      const auto* d =
          find_(h, fmt("decode_head.deconv_layers.{}.weight", i)());
      if (d == nullptr) { break; }
      if (d->shape.size() != 4 || d->shape[2] != 4 || d->shape[3] != 4) {
        return fail("a transposed conv not of kernel 4");
      }
      c.deconv.push_back((int)d->shape[1]);
    }
    for (int i = 0;; i += 3) {
      const auto* d = find_(h, fmt("decode_head.conv_layers.{}.weight", i)());
      if (d == nullptr) { break; }
      if (d->shape.size() != 4 || d->shape[2] != 1 || d->shape[3] != 1) {
        return fail("a pose head conv not of kernel 1");
      }
      c.conv.push_back((int)d->shape[0]);
    }
    const auto* fin = find_(h, "decode_head.conv_pose.weight");
    c.keypoints = (int)fin->shape[0];
    if (c.deconv.size() != 2) {
      return fail("a pose head of other than two transposed convs");
    }
  } else if (find_(h, "decode_head.conv_normal.weight") != nullptr ||
             find_(h, "decode_head.conv_matting.weight") != nullptr) {
    const bool normal =
        find_(h, "decode_head.conv_normal.weight") != nullptr;
    c.head = normal ? Head::kNormal : Head::kMatte;
    if (find_(h, "decode_head.input_conv.0.weight") == nullptr) {
      return fail("a dense head without its input conv");
    }
    for (int i = 0;; ++i) {
      const auto* d =
          find_(h, fmt("decode_head.upsample_blocks.{}.0.weight", i)());
      if (d == nullptr) { break; }
      if (d->shape.size() != 4 || d->shape[2] != 3 || d->shape[0] % 4) {
        return fail("an upsampling conv not of kernel 3");
      }
      c.up.push_back((int)d->shape[0] / 4);
    }
    for (int i = 0;; i += 3) {
      const auto* d = find_(h, fmt("decode_head.conv_layers.{}.weight", i)());
      if (d == nullptr) { break; }
      if (d->shape.size() != 4 || d->shape[2] != 3) {
        return fail("a dense head conv not of kernel 3");
      }
      c.nconv.push_back((int)d->shape[0]);
    }
    if (c.up.size() != 4) {
      return fail("a dense head of other than four upsamplings (to "
                  "1024 x 768)");
    }
    const auto* fin = find_(h, normal ? "decode_head.conv_normal.weight"
                                      : "decode_head.conv_matting.weight");
    if (fin->shape[0] != (normal ? 3 : 4)) {
      return fail(normal ? "a normal head not of 3"
                         : "a matting head not of 4 (colour and alpha)");
    }
  } else {
    return fail(fmt("'{}' has neither a pose, a normal nor a matting head",
                    file)());
  }
  for (const auto& t : h) {
    if (t.dtype != "F32" && t.dtype != "F16" && t.dtype != "BF16") {
      return fail(fmt("tensor '{}' is {}", t.name, t.dtype)());
    }
  }
  *out = c;
  return true;
}

MetalSapiens2::Fit
MetalSapiens2::fit(int h, int w)
{
  Fit f;
  const double s = std::min((double)kInW / w, (double)kInH / h);
  f.rw = std::max(1, std::min(kInW, (int)(w * s)));
  f.rh = std::max(1, std::min(kInH, (int)(h * s)));
  f.left = (kInW - f.rw) / 2;
  f.top = (kInH - f.rh) / 2;
  return f;
}

// ---- memory ---------------------------------------------------------------

std::uint64_t
MetalSapiens2::weight_bytes(const std::string& file, int i8_tier,
                            std::string* err)
{
  Config c;
  if (!config_from_file(file, &c, err)) { return 0; }
  Header h;
  if (!read_header_(file, &h, err)) { return 0; }
  const int D = c.dim, hp = c.head_pad(), Hq = c.heads * hp;
  auto proj = [&](int N, int K) {
    return relayvsr::held_group(K, i8_tier) != 0
               ? dev_bytes_(relayvsr::proj_bytes(N, K, i8_tier))
               : dev_bytes_((std::uint64_t)N * K * 2u);
  };
  std::uint64_t b = 0;
  for (int i = 0; i < c.depth; ++i) {
    const int N = Hq + 2 * c.kv[(std::size_t)i] * hp;
    b += proj(N, D) + dev_bytes_((std::uint64_t)N * 2u);   // q|k|v + bias
    b += proj(D, Hq) + dev_bytes_((std::uint64_t)D * 2u);  // out
    b += proj(2 * c.ffn, D) + dev_bytes_((std::uint64_t)c.ffn * 4u);
    b += proj(D, c.ffn) + dev_bytes_((std::uint64_t)D * 2u);
    // ln1, ln2, gamma f32 [D]; q / k norms f32 [hd]
    b += 3u * dev_bytes_((std::uint64_t)D * 4u) +
         2u * dev_bytes_((std::uint64_t)c.hd * 4u);
  }
  b += dev_bytes_((std::uint64_t)D * 768u * 2u) +      // patch embedding
       dev_bytes_((std::uint64_t)D * 2u) +
       dev_bytes_((std::uint64_t)kPrefix * D * 4u) +   // cls + storage
       dev_bytes_((std::uint64_t)D * 4u) +             // the final norm
       2u * dev_bytes_((std::uint64_t)kT * c.hd * 4u); // cos, sin
  for (const auto& t : h) {
    const std::string& k = t.name;
    if (k.rfind("decode_head.", 0) != 0) { continue; }
    const std::uint64_t n = numel_(t);
    const bool bias = k.size() > 5 && k.compare(k.size() - 5, 5, ".bias") == 0;
    if (k.find("deconv_layers.") != std::string::npos) {
      b += dev_bytes_((std::uint64_t)4 * t.shape[1] * 9 * t.shape[0] * 2u);
    } else if (k.find("conv_normal.") != std::string::npos ||
               k.find("conv_matting.") != std::string::npos) {
      b += dev_bytes_(n * 4u);
    } else {
      b += dev_bytes_(n * 2u);
      (void)bias;
    }
  }
  if (c.head == Head::kPose) {
    b += dev_bytes_((std::uint64_t)c.keypoints * 4u);   // the flip index
  }
  return b;
}

std::uint64_t
MetalSapiens2::load_transient_bytes(const std::string& file, int i8_tier,
                                    std::string* err)
{
  Header h;
  if (!read_header_(file, &h, err)) { return 0; }
  Config c;
  if (!config_from_file(file, &c, err)) { return 0; }
  const int D = c.dim, hp = c.head_pad(), Hq = c.heads * hp;
  std::uint64_t most = 0;
  for (const auto& t : h) {
    // one tensor read as stored, and what is built beside it
    std::uint64_t b = dev_bytes_(t.nbytes);
    switch (proj_kind_(t.name)) {
      case 1: {
        const std::uint64_t N = (std::uint64_t)Hq + 2u * Hq;
        b += dev_bytes_(N * D * 2u) *
             (relayvsr::held_group(D, i8_tier) != 0 ? 2u : 1u);
        break;
      }
      case 2:
        b += dev_bytes_((std::uint64_t)D * Hq * 2u) *
             (relayvsr::held_group(Hq, i8_tier) != 0 ? 2u : 1u);
        break;
      case 3:
      case 4:
        if (relayvsr::held_group((int)t.shape[1], i8_tier) != 0) {
          b += dev_bytes_(numel_(t) * 2u);
        }
        break;
      default:
        b += dev_bytes_(numel_(t) * 4u);   // a converted copy at most
        break;
    }
    most = std::max(most, b);
  }
  return most;
}

std::uint64_t
MetalSapiens2::scratch_bytes(const Config& cfg, int persons, int h, int w)
{
  const bool pose = cfg.head == Head::kPose;
  const int crops =
      pose ? std::max(1, std::min(persons, std::max(cfg.batch, 1))) : 1;
  const int B = pose ? crops * (cfg.flip_test ? 2 : 1) : 1;
  std::uint64_t b = plan_(cfg, crops, h, w).total();
  const int D = cfg.dim, Hq = cfg.heads * cfg.head_pad();
  if (cfg.i8_tier >= 0) {
    int kvmax = 0;
    for (int k : cfg.kv) { kvmax = std::max(kvmax, k); }
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, B * kTok,
        {{Hq + 2 * kvmax * cfg.head_pad(), D}, {D, Hq}, {2 * cfg.ffn, D},
         {D, cfg.ffn}});
  }
  if (cfg.sage_mode() > 0 && kTok >= sage_min_rows_()) {
    std::vector<int> kvs(cfg.kv);
    std::sort(kvs.begin(), kvs.end());
    kvs.erase(std::unique(kvs.begin(), kvs.end()), kvs.end());
    for (int kv : kvs) {
      b += MetalSageAttention::scratch_bytes(cfg.heads, kv, kTok, kTok,
                                             cfg.head_pad(), kNaxBq, kNaxBk,
                                             cfg.sage_mode() == 2) +
           10u * 16384u;
    }
  }
  return b;
}

// ---- the model's parts ----------------------------------------------------

struct MetalSapiens2::Block {
  int kv = 0;
  SharedBuffer n1w, n2w, qn, kn, gamma;   // f32
  relayvsr::Proj qkv, proj, w12, w3;
};

struct MetalSapiens2::Scratch {
  int crops = 0, h = 0, w = 0;
  SharedBuffer src, pic, x, n, qkv, y, hid, g, a, b, part, stats, heat, nrm,
      nout, color, zb, taps;
  // The stretch's tables in `taps`: the x / y offsets, the indices', the
  // weights' (elements of 4 bytes).
  int tx_ofs = 0, ty_ofs = 0, tx_idx = 0, ty_idx = 0, tx_wt = 0, ty_wt = 0;
  int taps_w = 0, taps_h = 0;   // the picture they were made for
  std::uint64_t bytes() const
  {
    std::uint64_t v = 0;
    for (const SharedBuffer* s : {&src, &pic, &x, &n, &qkv, &y, &hid, &g,
                                  &a, &b, &part, &stats, &heat, &nrm, &nout,
                                  &color, &zb, &taps}) {
      v += s->byte_size();
    }
    return v;
  }
};

MetalSapiens2::~MetalSapiens2() = default;

bool
MetalSapiens2::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

int
MetalSapiens2::i8_tier() const noexcept
{
  return _ops ? _ops->i8_tier() : -1;
}

long
MetalSapiens2::i8_gemms() const noexcept
{
  return _ops ? _ops->i8_gemms() : 0;
}

long
MetalSapiens2::dense_gemms() const noexcept
{
  return _ops ? _ops->dense_gemms() : 0;
}

std::uint64_t
MetalSapiens2::scratch_held() const
{
  std::uint64_t b = _s ? _s->bytes() : 0;
  for (const auto& [kv, sg] : _sage) { b += sg->private_held(); }
  return b;
}

void
MetalSapiens2::release_scratch()
{
  _s.reset();
  if (_ops) { _ops->release_i8(); }
  for (auto& [kv, sg] : _sage) {
    bool fatal = false;
    sg = MetalSageAttention::load_for_model(_mc, false, _sage_cfg,
                                            "sapiens2", &fatal);
  }
}

// ---- loading --------------------------------------------------------------

std::unique_ptr<MetalSapiens2>
MetalSapiens2::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                    const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalSapiens2> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("sapiens2: no weights"); }
  if (cfg.dim <= 0 || cfg.heads <= 0 || (int)cfg.kv.size() != cfg.depth) {
    return fail("sapiens2: no configuration");
  }
  const bool pose = cfg.head == Head::kPose;
  const pose::Skeleton* sk =
      pose ? pose::skeleton_for(cfg.keypoints) : nullptr;
  if (pose && cfg.flip_test && sk == nullptr) {
    return fail(fmt("sapiens2: {} keypoints name no skeleton the flip test "
                    "knows", cfg.keypoints)());
  }
  auto m = std::unique_ptr<MetalSapiens2>(new MetalSapiens2());
  m->_cfg = cfg;
  m->_cfg.batch = std::max(1, cfg.batch);
  if (!pose) { m->_cfg.flip_test = false; }
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_stream = mc->make_command_stream();
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  if (cfg.i8_tier >= 0) { m->_ops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("sapiens2");
  m->_lib_sp = mc->load_library("sapiens");
  m->_lib_gemm = mc->load_library("dense_gemm");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SAPIENS2_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_sp.valid() || !m->_lib_gemm.valid() ||
      !m->_lib_attn.valid()) {
    return fail("sapiens2: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const metal_compute::ComputeLibrary* lib;
    const char* name;
  };
  const auto* L = &m->_lib;
  const auto* S = &m->_lib_sp;
  const auto* G = &m->_lib_gemm;
  const Want want[] = {
      {&m->_fn_patch, L, "s2_patch_rows"},
      {&m->_fn_embed, L, "s2_embed"},
      {&m->_fn_rms, L, "s2_rms"},
      {&m->_fn_qk, L, "s2_qk_norm_rope"},
      {&m->_fn_add, L, "s2_add"},
      {&m->_fn_swiglu, L, "s2_swiglu"},
      {&m->_fn_resize, L, "s2_resize_pad"},
      {&m->_fn_nout, L, "s2_normal_out"},
      {&m->_fn_nresize, L, "s2_normal_resize"},
      {&m->_fn_mout, L, "s2_matte_out"},
      {&m->_fn_mresize, L, "s2_matte_resize"},
      {&m->_fn_stretch, L, "s2_resize_taps"},
      {&m->_fn_in_part, S, "sp_in_partial"},
      {&m->_fn_in_reduce, S, "sp_in_reduce"},
      {&m->_fn_in_apply, S, "sp_in_apply"},
      {&m->_fn_heat, S, "sp_heatmaps"},
      {&m->_cv[0][0], G, "conv3x3_gemm_s1_bn128_f16"},
      {&m->_cv[0][1], G, "conv3x3_gemm_s1_bn64_f16"},
      {&m->_cv[0][2], G, "conv3x3_gemm_s1_bn32_f16"},
      {&m->_cv[1][0], G, "conv3x3_gemm_shuf2_bn128_f16"},
      {&m->_cv[1][1], G, "conv3x3_gemm_shuf2_bn64_f16"},
      {&m->_cv[1][2], G, "conv3x3_gemm_shuf2_bn32_f16"},
  };
  for (const Want& wt : want) {
    *wt.fn = wt.lib->function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("sapiens2: kernel '{}' did not load", wt.name)());
    }
  }
  if (cfg.sage_attn && m->_nax) {
    m->_sage_cfg.enabled = true;
    m->_sage_cfg.pv8 = cfg.sage_pv8;
    m->_sage_cfg.pv8_all_rows = true;
    std::vector<int> kvs(cfg.kv);
    std::sort(kvs.begin(), kvs.end());
    kvs.erase(std::unique(kvs.begin(), kvs.end()), kvs.end());
    for (int kv : kvs) {
      bool fatal = false;
      auto sg = MetalSageAttention::load_for_model(mc, false, m->_sage_cfg,
                                                   "sapiens2", &fatal);
      if (fatal) {
        return fail("sapiens2: SageAttention's kernels did not load");
      }
      if (!sg) {
        m->_sage.clear();
        break;
      }
      m->_sage.emplace_back(kv, std::move(sg));
    }
  }
  const int modes = m->_sage.empty()                                ? 1
                    : m->_sage[0].second->pv8_for(m->_sage_cfg) ? 3
                                                                : 2;
  for (int i = 0; i < 4 * modes; ++i) {
    if (m->attention_fn_((i & 2) != 0, (i & 1) != 0, i / 4) == nullptr) {
      return fail("sapiens2: the attention kernel did not load");
    }
  }
  if (hw_conv_wanted(mc)) {
    // Runtime-compiled: a source error is an INVALID HANDLE. Every form
    // the heads need must load, or none of the route is taken.
    m->_lib_hw = mc->load_library("conv2d_mma");
    static const char* const kHw[3][2] = {
        {"conv2d_hw_3x3_s1_epi_f16", "conv2d_hw_3x3_s1_epi_tail_f16"},
        {"conv2d_hw_3x3_s1_c32_epi_f16", "conv2d_hw_3x3_s1_c32_epi_tail_f16"},
        {"conv2d_hw_3x3_s1_c16_epi_f16", "conv2d_hw_3x3_s1_c16_epi_tail_f16"},
    };
    m->_hwconv = m->_lib_hw.valid();
    for (int t = 0; t < 3 && m->_hwconv; ++t) {
      for (int k = 0; k < 2; ++k) {
        m->_cvh[t][k] = m->_lib_hw.function(kHw[t][k]);
        if (!m->_cvh[t][k].valid()) { m->_hwconv = false; }
      }
    }
    m->_fn_d2s = m->_lib.function("s2_d2s");
    if (!m->_fn_d2s.valid()) { m->_hwconv = false; }
  }
  if (!m->load_weights_(err)) { return nullptr; }
  if (sk != nullptr) {
    std::vector<int> f = pose::flip_index(*sk);
    m->_flip = mc->make_shared_buffer(f.size() * sizeof(int));
    if (m->_flip.empty()) { return fail("sapiens2: out of memory"); }
    std::memcpy(m->_flip.contents(), f.data(), f.size() * sizeof(int));
    m->_held += dev_bytes_(m->_flip.byte_size());
  }
  return m;
}

namespace {

SharedBuffer
f32_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "f32/" + name, [&]() {
    std::vector<float> v;
    if (!relayvsr::read_f32(ws, mc, name, &v)) { return SharedBuffer{}; }
    return relayvsr::upload_f32(mc, v);
  });
}

// Where a 3x3 conv weight's element (output row, tap, input channel) lies:
// tap-major [rows, 9 ci] (the gather conv) or HWIO [3, 3, ci, rows] (the
// hardware convolution).
std::size_t
widx_(bool hwio, std::int64_t row, int tap, std::int64_t c, std::int64_t ci,
      std::int64_t rows)
{
  return hwio ? (std::size_t)(((std::int64_t)tap * ci + c) * rows + row)
              : (std::size_t)((row * 9 + tap) * ci + c);
}

// A ConvTranspose2d(k4, s2, p1) weight [Cin, Cout, 4, 4] as a 3x3 conv's
// [4 Cout, 9 Cin] over the INPUT grid (see metal-sapiens-pose.cc), in the
// layout `hwio` says.
SharedBuffer
parity_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name,
              bool hwio)
{
  return ws.derived(std::string(kKey) + (hwio ? "parity-hwio/" : "parity/") +
                        name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r) || r.shape.size() != 4 ||
        r.shape[2] != 4 || r.shape[3] != 4) {
      return SharedBuffer{};
    }
    const std::int64_t ci = r.shape[0], co = r.shape[1];
    const std::size_t n = (std::size_t)(4 * co * 9 * ci);
    SharedBuffer b = mc->make_shared_buffer(n * 2u);
    if (b.empty()) { return b; }
    auto* o = static_cast<std::uint16_t*>(b.contents());
    std::memset(o, 0, n * 2u);
    for (int par = 0; par < 4; ++par) {
      const int py = par >> 1, px = par & 1;
      for (std::int64_t oc = 0; oc < co; ++oc) {
        const std::int64_t row = par * co + oc;
        for (int ky = 0; ky < 3; ++ky) {
          const int ty = 3 + py - 2 * ky;
          if (ty < 0 || ty > 3) { continue; }
          for (int kx = 0; kx < 3; ++kx) {
            const int tx = 3 + px - 2 * kx;
            if (tx < 0 || tx > 3) { continue; }
            for (std::int64_t c = 0; c < ci; ++c) {
              o[widx_(hwio, row, ky * 3 + kx, c, ci, 4 * co)] =
                  relayvsr::to_f16(r.at(
                      (std::size_t)(((c * co + oc) * 4 + ty) * 4 + tx)));
            }
          }
        }
      }
    }
    return b;
  });
}

// A 3x3 conv weight [Cout, Cin, 3, 3] tap-major [Cout, 9 Cin] f16 -- with
// `shuffle` set, a conv a PixelShuffle(2) follows: its output channel
// c * 4 + s laid at row s * (Cout / 4) + c, so the conv writes the
// shuffled map in the parity layout (the next gather conv reads it in
// place; the hardware convolution after s2_d2s). In the layout `hwio`
// says.
SharedBuffer
tap_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name,
           bool shuffle, bool hwio)
{
  return ws.derived(std::string(kKey) + (shuffle ? "tapshuf/" : "tap/") +
                        (hwio ? "hwio/" : "") + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r) || r.shape.size() != 4 ||
        r.shape[2] != 3 || r.shape[3] != 3) {
      return SharedBuffer{};
    }
    const std::int64_t co = r.shape[0], ci = r.shape[1], q = co / 4;
    SharedBuffer b = mc->make_shared_buffer(r.n * 2u);
    if (b.empty()) { return b; }
    auto* d = static_cast<std::uint16_t*>(b.contents());
    for (std::int64_t a = 0; a < co; ++a) {
      const std::int64_t row = shuffle ? (a % 4) * q + a / 4 : a;
      for (std::int64_t c = 0; c < ci; ++c) {
        for (int tap = 0; tap < 9; ++tap) {
          d[widx_(hwio, row, tap, c, ci, co)] = relayvsr::to_f16(
              r.at((std::size_t)((a * ci + c) * 9 + tap)));
        }
      }
    }
    return b;
  });
}

// A bias f16, its entries in parity order where `shuffle` (above).
SharedBuffer
bias_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name,
            bool shuffle)
{
  return ws.derived(std::string(kKey) + (shuffle ? "bshuf/" : "b/") + name,
                    [&]() {
    std::vector<float> v;
    if (!relayvsr::read_f32(ws, mc, name, &v)) { return SharedBuffer{}; }
    std::vector<float> o(v.size());
    const std::size_t q = v.size() / 4;
    for (std::size_t a = 0; a < v.size(); ++a) {
      o[shuffle ? (a % 4) * q + a / 4 : a] = v[a];
    }
    return relayvsr::upload_elt(mc, o, false);
  });
}

// q|k|v's weight [(Hq + 2 kv) hp, D] (or its bias) from wq, wk, wv, each
// head's rows at a stride of hp, the rest zero.
SharedBuffer
fused_qkv_(WeightSet& ws, MetalCompute* mc, const std::string& p, int Hq,
           int kv, int hd, int hp, bool bias)
{
  const char* suf = bias ? ".bias" : ".weight";
  std::size_t K = 1;
  const int heads[3] = {Hq, kv, kv};
  const std::size_t rows = (std::size_t)(Hq + 2 * kv) * hp;
  SharedBuffer b;
  std::uint16_t* o = nullptr;
  std::size_t base = 0;
  for (int w = 0; w < 3; ++w) {
    static const char* const kName[3] = {"wq", "wk", "wv"};
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, p + "attn." + kName[w] + suf, &r)) {
      return SharedBuffer{};
    }
    if (b.empty()) {
      K = r.shape.size() == 2 ? (std::size_t)r.shape[1] : 1;
      b = mc->make_shared_buffer(rows * K * 2u);
      if (b.empty()) { return b; }
      o = static_cast<std::uint16_t*>(b.contents());
      std::memset(o, 0, rows * K * 2u);
    }
    if (r.n != (std::size_t)heads[w] * hd * K) { return SharedBuffer{}; }
    for (int h = 0; h < heads[w]; ++h) {
      for (int j = 0; j < hd; ++j) {
        const std::size_t src = (std::size_t)(h * hd + j) * K;
        const std::size_t dst = (base + (std::size_t)(h * hp + j)) * K;
        for (std::size_t k = 0; k < K; ++k) {
          o[dst + k] = relayvsr::to_f16(r.at(src + k));
        }
      }
    }
    base += (std::size_t)heads[w] * hp;
  }
  return b;
}

// The attention output's projection [D, Hq hd] with each head's columns at
// a stride of hp: [D, Hq hp].
SharedBuffer
pad_proj_(WeightSet& ws, MetalCompute* mc, const std::string& name, int H,
          int hd, int hp)
{
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r) || r.shape.size() != 2) {
    return SharedBuffer{};
  }
  const std::size_t N = (std::size_t)r.shape[0];
  const std::size_t Kp = (std::size_t)(H * hp), K = (std::size_t)(H * hd);
  SharedBuffer b = mc->make_shared_buffer(N * Kp * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  std::memset(o, 0, N * Kp * 2u);
  for (std::size_t n = 0; n < N; ++n) {
    for (int h = 0; h < H; ++h) {
      for (int j = 0; j < hd; ++j) {
        o[n * Kp + (std::size_t)(h * hp + j)] =
            relayvsr::to_f16(r.at(n * K + (std::size_t)(h * hd + j)));
      }
    }
  }
  return b;
}

}  // namespace

bool
MetalSapiens2::load_weights_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto missing = [&](const std::string& what) {
    if (ok && err != nullptr) {
      *err = fmt("sapiens2: tensor '{}' is missing or not its shape",
                 what)();
    }
    ok = false;
  };
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) { missing(what); }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto t = [&](const std::string& n) {
    return keep(relayvsr::tensor_elt(w, mc, n, false, kKey), n);
  };
  auto f = [&](const std::string& n) { return keep(f32_entry_(w, mc, n), n); };
  auto held = [&](const relayvsr::Proj& pr, const std::string& what) {
    if (!pr.valid()) {
      missing(what);
      return;
    }
    _held += dev_bytes_(pr.weight_bytes());
    if (!pr.b.empty()) { _held += dev_bytes_(pr.b.byte_size()); }
  };
  const int D = _cfg.dim, H = _cfg.heads, hd = _cfg.hd;
  const int hp = _cfg.head_pad(), Hp = H * hp, F = _cfg.ffn;
  const bool pad = hp != hd;
  _pe_w = t("backbone.patch_embed.projection.weight");
  _pe_b = t("backbone.patch_embed.projection.bias");
  _prefix = keep(w.derived(std::string(kKey) + "prefix", [&]() {
    std::vector<float> cls, st;
    if (!relayvsr::read_f32(w, mc, "backbone.cls_token", &cls) ||
        !relayvsr::read_f32(w, mc, "backbone.storage_tokens", &st) ||
        cls.size() != (std::size_t)D ||
        st.size() != (std::size_t)(kPrefix - 1) * D) {
      return SharedBuffer{};
    }
    cls.insert(cls.end(), st.begin(), st.end());
    return relayvsr::upload_f32(mc, cls);
  }), "backbone.cls_token");
  // The rope's table, as the release computes it in bf16: coordinates
  // (i + 0.5) / n mapped to [-1, 1], angle 2 pi c / period, the first hd /
  // 4 periods for the row, the next for the column, tiled twice; every op
  // rounded to bf16.
  {
    std::vector<float> per;
    if (!relayvsr::read_f32(w, mc, "backbone.rope_embed.periods", &per) ||
        per.size() != (std::size_t)hd / 4) {
      missing("backbone.rope_embed.periods");
    } else {
      for (float& v : per) { v = bf16_(v); }
      std::vector<float> cs((std::size_t)kT * hd), sn(cs.size());
      const float two_pi = (float)(2.0 * M_PI);
      auto coord = [&](int i, int n) {
        const float c = bf16_(bf16_((float)i + 0.5f) / (float)n);
        return bf16_(bf16_(2.0f * c) - 1.0f);
      };
      const int q = hd / 4;
      for (int t0 = 0; t0 < kT; ++t0) {
        const float ch = coord(t0 / kGridW, kGridH);
        const float cw = coord(t0 % kGridW, kGridW);
        for (int j = 0; j < hd; ++j) {
          const int jj = j % (hd / 2);
          const float c = jj < q ? ch : cw;
          const float a = bf16_(bf16_(two_pi * c) / per[(std::size_t)(jj % q)]);
          cs[(std::size_t)t0 * hd + j] = bf16_(std::cos(a));
          sn[(std::size_t)t0 * hd + j] = bf16_(std::sin(a));
        }
      }
      _cos = keep(relayvsr::upload_f32(mc, cs), "rope");
      _sin = keep(relayvsr::upload_f32(mc, sn), "rope");
    }
  }
  _blocks.clear();
  for (int i = 0; i < _cfg.depth && ok; ++i) {
    auto b = std::make_unique<Block>();
    b->kv = _cfg.kv[(std::size_t)i];
    const std::string p = fmt("backbone.blocks.{}.", i)();
    b->n1w = f(p + "ln1.weight");
    b->n2w = f(p + "ln2.weight");
    b->qn = f(p + "attn.q_norm.weight");
    b->kn = f(p + "attn.k_norm.weight");
    b->gamma = f(p + "attn.gamma.weight");
    const int N = Hp + 2 * b->kv * hp;
    const std::string kq = std::string(kKey) + "qkv/" + p;
    const int kv = b->kv;
    SharedBuffer qb = w.derived(kq + "bias", [&]() {
      return fused_qkv_(w, mc, p, H, kv, hd, hp, true);
    });
    b->qkv = _ops->make_proj(
        w, kq + "weight/", N, D,
        [&]() { return fused_qkv_(w, mc, p, H, kv, hd, hp, false); },
        [&]() {
          return w.derived(kq + "weight", [&]() {
            return fused_qkv_(w, mc, p, H, kv, hd, hp, false);
          });
        },
        std::move(qb));
    if (!pad) {
      b->proj = _ops->load_proj(w, p + "attn.proj.weight",
                                p + "attn.proj.bias", D, D, kKey);
    } else {
      const std::string kp = std::string(kKey) + "pad/" + p + "proj";
      b->proj = _ops->make_proj(
          w, kp + ".weight/", D, Hp,
          [&]() { return pad_proj_(w, mc, p + "attn.proj.weight", H, hd, hp); },
          [&]() {
            return w.derived(kp + ".weight", [&]() {
              return pad_proj_(w, mc, p + "attn.proj.weight", H, hd, hp);
            });
          },
          relayvsr::tensor_elt(w, mc, p + "attn.proj.bias", false, kKey));
    }
    held(b->qkv, p + "attn.wq.weight");
    held(b->proj, p + "attn.proj.weight");
    b->w12 = _ops->load_proj(w, p + "ffn.w12.weight", p + "ffn.w12.bias",
                             2 * F, D, kKey);
    b->w3 = _ops->load_proj(w, p + "ffn.w3.weight", p + "ffn.w3.bias", D, F,
                            kKey);
    held(b->w12, p + "ffn.w12.weight");
    held(b->w3, p + "ffn.w3.weight");
    _blocks.push_back(std::move(b));
  }
  _ln_w = f("backbone.ln1.weight");
  _hw.clear();
  _hb.clear();
  _hio.clear();
  // The hardware convolution takes a conv whose input is whole 32-channel
  // blocks and whose output whole 16-channel tiles; any other stays on the
  // gather conv. A conv keeps ONE layout, so the bytes held are the same.
  auto hw_ok = [&](int cin, int cout) {
    return _hwconv && cin % 32 == 0 && cout % 16 == 0;
  };
  if (_cfg.head == Head::kPose) {
    const int cins[2] = {D, _cfg.deconv[0]};
    for (int i = 0; i < 2; ++i) {
      const std::string n = fmt("decode_head.deconv_layers.{}.weight",
                                3 * i)();
      const bool hio = hw_ok(cins[i], 4 * _cfg.deconv[(std::size_t)i]);
      _hw.push_back(keep(parity_entry_(w, mc, n, hio), n));
      _hb.emplace_back();
      _hio.push_back(hio);
    }
    for (std::size_t i = 0; i < _cfg.conv.size(); ++i) {
      const std::string p = fmt("decode_head.conv_layers.{}.", 3 * i)();
      _hw.push_back(t(p + "weight"));
      _hb.push_back(t(p + "bias"));
      _hio.push_back(false);
    }
    _fin_w = t("decode_head.conv_pose.weight");
    _fin_b = t("decode_head.conv_pose.bias");
  } else {
    auto conv = [&](const std::string& p, bool shuffle, int cin, int cout) {
      const bool hio = hw_ok(cin, cout);
      _hw.push_back(keep(tap_entry_(w, mc, p + "weight", shuffle, hio),
                         p + "weight"));
      _hb.push_back(keep(bias_entry_(w, mc, p + "bias", shuffle),
                         p + "bias"));
      _hio.push_back(hio);
    };
    conv("decode_head.input_conv.0.", false, D, D);
    int c = D;
    for (std::size_t i = 0; i < _cfg.up.size(); ++i) {
      conv(fmt("decode_head.upsample_blocks.{}.0.", i)(), true, c,
           4 * _cfg.up[i]);
      c = _cfg.up[i];
    }
    for (std::size_t i = 0; i < _cfg.nconv.size(); ++i) {
      conv(fmt("decode_head.conv_layers.{}.", 3 * i)(), false, c,
           _cfg.nconv[i]);
      c = _cfg.nconv[i];
    }
    const char* fin = _cfg.head == Head::kNormal
                          ? "decode_head.conv_normal."
                          : "decode_head.conv_matting.";
    _fin_w = f(std::string(fin) + "weight");
    _fin_b = f(std::string(fin) + "bias");
  }
  return ok;
}

// ---- the working set ------------------------------------------------------

bool
MetalSapiens2::ensure_scratch_(int crops, int h, int w, std::string* err)
{
  if (_s && _s->crops >= crops && _s->h == h && _s->w == w) { return true; }
  _s.reset();
  const Plan p = plan_(_cfg, crops, h, w);
  auto s = std::make_unique<Scratch>();
  s->crops = crops;
  s->h = h;
  s->w = w;
  bool ok = true;
  auto mk = [&](SharedBuffer* b, std::uint64_t bytes) {
    if (bytes == 0 || !ok) { return; }
    *b = _mc->make_shared_buffer((std::size_t)bytes);
    if (b->empty()) { ok = false; }
  };
  mk(&s->src, p.src);
  mk(&s->pic, p.pic);
  mk(&s->x, p.x);
  mk(&s->n, p.n);
  mk(&s->qkv, p.qkv);
  mk(&s->y, p.y);
  mk(&s->hid, p.hid);
  mk(&s->g, p.g);
  mk(&s->a, p.a);
  mk(&s->b, p.b);
  mk(&s->part, p.part);
  mk(&s->stats, p.stats);
  mk(&s->heat, p.heat);
  mk(&s->nrm, p.nrm);
  mk(&s->nout, p.nout);
  mk(&s->color, p.color);
  mk(&s->taps, p.taps);
  if (_hwconv) {
    mk(&s->zb, p.zb);
    if (ok && !s->zb.empty()) {
      std::memset(s->zb.contents(), 0, s->zb.byte_size());
    }
  }
  if (!ok) {
    if (err != nullptr) { *err = "sapiens2: the working set did not allocate"; }
    return false;
  }
  _s = std::move(s);
  return true;
}

bool
MetalSapiens2::reserve_accel_(int images, std::string* err)
{
  _ops->tune_pending();
  const int D = _cfg.dim, hp = _cfg.head_pad(), Hp = _cfg.heads * hp;
  const int F = _cfg.ffn;
  int kvmax = 0;
  for (int k : _cfg.kv) { kvmax = std::max(kvmax, k); }
  const int M = images * kTok;
  if (_ops->i8_tier() >= 0) {
    const int tier = _ops->i8_tier();
    int ka = 0, wn = 0, wk = 0;
    std::int64_t wmax = 0;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {Hp + 2 * kvmax * hp, D}, {D, Hp}, {2 * F, D}, {D, F}}) {
      const bool hold = relayvsr::held_group(k, tier) != 0;
      const bool acc = !hold && k >= 1024;
      if (!hold && !acc) { continue; }
      ka = std::max(ka, k);
      if (acc && (std::int64_t)n * k > wmax) {
        wmax = (std::int64_t)n * k;
        wn = n;
        wk = k;
      }
    }
    if (ka > 0 && !_ops->reserve_i8(M, ka, wn, wk)) {
      if (err != nullptr) {
        *err = "sapiens2: the int8 GEMMs' scratch did not allocate";
      }
      return false;
    }
  }
  for (auto& [kv, sg] : _sage) {
    if (kTok < sage_min_rows_()) { break; }
    std::string serr;
    const bool pv8 = sg->pv8_for(_sage_cfg);
    sg->reserve_pv8(pv8);
    if (!sg->reserve(_cfg.heads, kv, kTok, kTok, hp, kNaxBq, kNaxBk, pv8,
                     &serr)) {
      if (err != nullptr) {
        *err = "sapiens2: SageAttention's scratch did not allocate: " + serr;
      }
      return false;
    }
  }
  return true;
}

// ---- the backbone ---------------------------------------------------------

MetalSageAttention*
MetalSapiens2::sage_for_(int kv) const
{
  for (const auto& [k, sg] : _sage) {
    if (k == kv) { return sg.get(); }
  }
  return nullptr;
}

const ComputeFunction*
MetalSapiens2::attention_fn_(bool aq, bool ak, int i8)
{
  const int i = 4 * i8 + (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, i8 >= 1);
    MetalSageAttention::pv8_constants(fc, i8 >= 2);
    const bool wide = _cfg.head_pad() == 128;
    const char* name = _nax ? (wide ? "attn_steel_nax_h_bd128"
                                    : "attn_steel_nax_h_bd64")
                            : (wide ? "attn_steel_h_bd128"
                                    : "attn_steel_h_bd64");
    _fn_attn[i] = _lib_attn.function(name, fc);
    _have_attn[i] = _fn_attn[i].valid();
    if (!_have_attn[i]) { return nullptr; }
  }
  return &_fn_attn[i];
}

void
MetalSapiens2::attend_(ComputeEncoder& enc, int B, int kv)
{
  Scratch& s = *_s;
  const int H = _cfg.heads, hp = _cfg.head_pad(), Hp = H * hp;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16, L = kTok;
  const std::int64_t row = (std::int64_t)Hp + 2 * (std::int64_t)kv * hp;
  const std::size_t koff = (std::size_t)Hp;
  const std::size_t voff = (std::size_t)Hp + (std::size_t)kv * hp;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = hp;
  p.qL = L;
  p.kL = L;
  p.gqa_factor = H / kv;
  p.scale = 1.0f / std::sqrt((float)_cfg.hd);
  p.NQ = (L + bq - 1) / bq;
  p.NK = (L + bk - 1) / bk;
  p.NQ_aligned = L / bq;
  p.NK_aligned = L / bk;
  p.qL_rem = L - p.NQ_aligned * bq;
  p.kL_rem = L - p.NK_aligned * bk;
  for (auto* st : {p.Q_strides, p.K_strides, p.V_strides}) {
    st[0] = (std::int64_t)L * row;
    st[1] = hp;
    st[2] = row;
  }
  p.O_strides[0] = (std::int64_t)L * Hp;
  p.O_strides[1] = hp;
  p.O_strides[2] = Hp;
  _flops.attention((long long)B * H, (long long)L * L, _cfg.hd);
  const bool aq = L % bq == 0, ak = L % bk == 0;
  int done = 0;
  MetalSageAttention* sage = sage_for_(kv);
  if (sage != nullptr && _nax && L >= sage_min_rows_()) {
    // Sage quantizes ONE batch's operands: a picture at a time.
    const bool want_pv8 = sage->pv8_for(_sage_cfg);
    const ComputeFunction* fn8 = attention_fn_(aq, ak, want_pv8 ? 2 : 1);
    for (int f = 0; f < B && fn8 != nullptr; ++f) {
      const std::size_t qe = (std::size_t)f * L * row;
      const MetalSageAttention::Operand qo{&s.qkv, qe, (int)row, hp};
      const MetalSageAttention::Operand ko{&s.qkv, qe + koff, (int)row, hp};
      const MetalSageAttention::Operand vo{&s.qkv, qe + voff, (int)row, hp};
      std::string serr;
      if (!sage->prepare(enc, qo, ko, H, kv, L, L, hp, bq, bk, _sage_cfg,
                          &serr, &vo) ||
          sage->pv8_ready() != want_pv8) {
        break;
      }
      SteelAttnParams r = p;
      r.B = 1;
      enc.set_function(*fn8);
      enc.set_buffer(0, s.qkv, qe * 2u);
      enc.set_buffer(1, s.qkv, (qe + koff) * 2u);
      enc.set_buffer(2, s.qkv, (qe + voff) * 2u);
      enc.set_buffer(3, s.n, (std::size_t)f * L * Hp * 2u);
      enc.set_constant_bytes(4, &r, sizeof(r));
      sage->bind(enc);
      enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u},
                   {32, 4, 1});
      ++_sage_calls;
      done = f + 1;
    }
    if (done == B) { return; }
  }
  const ComputeFunction* fn = attention_fn_(aq, ak);
  if (fn == nullptr) { return; }
  const std::size_t qe = (std::size_t)done * L * row;
  SteelAttnParams r = p;
  r.B = B - done;
  enc.set_function(*fn);
  enc.set_buffer(0, s.qkv, qe * 2u);
  enc.set_buffer(1, s.qkv, (qe + koff) * 2u);
  enc.set_buffer(2, s.qkv, (qe + voff) * 2u);
  enc.set_buffer(3, s.n, (std::size_t)done * L * Hp * 2u);
  enc.set_constant_bytes(4, &r, sizeof(r));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)r.B},
               {32, 4, 1});
}

namespace {

void
rms_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
     const SharedBuffer& w, const SharedBuffer& out, int D, float eps,
     int rows)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, out, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, eps);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

void
add_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
     const SharedBuffer& y, const SharedBuffer* g, std::size_t n, int D)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, y, 0);
  enc.set_buffer(2, g != nullptr ? *g : y, 0);
  enc.set_constant(3, (unsigned)n);
  enc.set_constant(4, (unsigned)D);
  enc.set_constant(5, g != nullptr ? 1 : 0);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

}  // namespace

void
MetalSapiens2::block_(ComputeEncoder& enc, const Block& b, int B)
{
  const int D = _cfg.dim, F = _cfg.ffn, H = _cfg.heads;
  const int rows = B * kTok;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  rms_(enc, _fn_rms, s.x, b.n1w, s.n, D, _cfg.eps, rows);
  op.proj(enc, s.n, 0, b.qkv, s.qkv, 0, rows);
  enc.set_function(_fn_qk);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, b.qn, 0);
  enc.set_buffer(2, b.kn, 0);
  enc.set_buffer(3, _cos, 0);
  enc.set_buffer(4, _sin, 0);
  enc.set_constant(5, H);
  enc.set_constant(6, b.kv);
  enc.set_constant(7, _cfg.head_pad());
  enc.set_constant(8, _cfg.hd);
  enc.set_constant(9, kTok);
  enc.set_constant(10, kPrefix);
  enc.dispatch({32u, (unsigned)(H + b.kv), (unsigned)rows}, {32, 1, 1});
  attend_(enc, B, b.kv);   // into s.n
  op.proj(enc, s.n, 0, b.proj, s.y, 0, rows);
  add_(enc, _fn_add, s.x, s.y, &b.gamma, (std::size_t)rows * D, D);
  rms_(enc, _fn_rms, s.x, b.n2w, s.n, D, _cfg.eps, rows);
  op.proj(enc, s.n, 0, b.w12, s.hid, 0, rows);
  const unsigned n = (unsigned)rows * (unsigned)F;
  enc.set_function(_fn_swiglu);
  enc.set_buffer(0, s.hid, 0);
  enc.set_buffer(1, s.g, 0);
  enc.set_constant(2, (unsigned)F);
  enc.set_constant(3, n);
  enc.dispatch({n, 1, 1}, {256, 1, 1});
  op.proj(enc, s.g, 0, b.w3, s.y, 0, rows);
  add_(enc, _fn_add, s.x, s.y, nullptr, (std::size_t)rows * D, D);
}

void
MetalSapiens2::encode_(ComputeEncoder& enc, int B, int flips, int stop_after)
{
  Scratch& s = *_s;
  const int D = _cfg.dim;
  enc.set_function(_fn_patch);
  enc.set_buffer(0, s.src, 0);
  enc.set_buffer(1, s.hid, 0);
  enc.set_constant(2, kInH);
  enc.set_constant(3, kInW);
  enc.set_constant(4, kGridW);
  enc.set_constant(5, kT);
  enc.set_constant(6, flips > 1 ? 1 : 0);
  enc.dispatch({768, (unsigned)kT, (unsigned)B}, {256, 1, 1});
  _ops->gemm(enc, s.hid, 0, _pe_w, &_pe_b, s.y, 0, B * kT, D, 768);
  enc.set_function(_fn_embed);
  enc.set_buffer(0, s.y, 0);
  enc.set_buffer(1, _prefix, 0);
  enc.set_buffer(2, s.x, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, kT);
  enc.set_constant(5, kPrefix);
  enc.dispatch({(unsigned)D, (unsigned)kTok, (unsigned)B}, {64, 4, 1});
  for (int i = 0; i < _cfg.depth; ++i) {
    block_(enc, *_blocks[(std::size_t)i], B);
    if (i == stop_after) { return; }
  }
  // The final RMSNorm, into s.n: [B, P + T, D], the patch tokens the
  // head's input.
  rms_(enc, _fn_rms, s.x, _ln_w, s.n, D, _cfg.eps, B * kTok);
}

// ---- the heads ------------------------------------------------------------

void
MetalSapiens2::conv_(ComputeEncoder& enc, int shuf, int k3,
                     const SharedBuffer& in, std::size_t in_off,
                     std::size_t wi, const SharedBuffer* b,
                     const SharedBuffer& out, std::size_t out_off, int H,
                     int W, int Cin, int Cout, int OH, int OW)
{
  const SharedBuffer& w = _hw[wi];
  _flops.gemm((long long)OH * OW, Cout, (long long)k3 * Cin);
  if (_hio[wi] != 0) {
    // The hardware convolution over a plain map [OH, OW, Cin] (a parity
    // map is laid out first: s2_d2s), the bias in its epilogue, one
    // rounding; the widest destination tile the width divides by, the
    // guarded entry for a grid not of whole 8 x 8 tiles.
    const int tile = Cout % 64 == 0 ? 0 : Cout % 32 == 0 ? 1 : 2;
    const int tc = tile == 0 ? 64 : tile == 1 ? 32 : 16;
    const int tail = OH % 8 != 0 || OW % 8 != 0 ? 1 : 0;
    enc.set_function(_cvh[tile][tail]);
    enc.set_buffer(0, in, in_off);
    enc.set_buffer(1, w, 0);
    enc.set_buffer(2, out, out_off);
    enc.set_constant(3, OW);
    enc.set_constant(4, OH);
    enc.set_constant(5, Cin);
    enc.set_constant(6, Cout);
    enc.set_buffer(7, b != nullptr ? *b : _s->zb, 0);
    enc.set_buffer(8, out, out_off);   // unread (no residual)
    enc.dispatch({(unsigned)(((OW + 7) / 8) * 128), (unsigned)((OH + 7) / 8),
                  (unsigned)(Cout / tc)},
                 {128, 1, 1});
    ++_hw_dispatches;
    return;
  }
  const int ti = Cout >= 128 ? 0 : Cout >= 64 ? 1 : 2;
  const int bn = ti == 0 ? 128 : ti == 1 ? 64 : 32;
  enc.set_function(_cv[shuf][ti]);
  enc.set_buffer(0, in, in_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b != nullptr ? *b : w, 0);
  enc.set_buffer(3, out, out_off);
  enc.set_constant(4, H);
  enc.set_constant(5, W);
  enc.set_constant(6, Cin);
  enc.set_constant(7, Cout);
  enc.set_constant(8, OH);
  enc.set_constant(9, OW);
  enc.set_constant(10, b != nullptr ? 1 : 0);
  enc.set_buffer(11, in, in_off);
  const unsigned m = (unsigned)((OH * OW + 63) / 64);
  enc.dispatch({(unsigned)((Cout + bn - 1) / bn) * 32u, m * 2u, 2},
               {32, 2, 2});
  ++_gather_dispatches;
}

void
MetalSapiens2::d2s_(ComputeEncoder& enc, const SharedBuffer& in,
                    const SharedBuffer& out, int gh, int gw, int C,
                    int images)
{
  enc.set_function(_fn_d2s);
  enc.set_buffer(0, in, 0);
  enc.set_buffer(1, out, 0);
  enc.set_constant(2, gh);
  enc.set_constant(3, gw);
  enc.set_constant(4, C);
  enc.set_constant(5, images);
  enc.dispatch({(unsigned)C, (unsigned)(4 * gh * gw), (unsigned)images},
               {(unsigned)std::min(C, 64), 4, 1});
}

void
MetalSapiens2::instance_norm_silu_(ComputeEncoder& enc, const SharedBuffer& x,
                                   int B, int N, int C)
{
  Scratch& s = *_s;
  const int chunks = (N + 255) / 256;
  for (int pass = 0; pass < 2; ++pass) {
    enc.set_function(_fn_in_part);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, s.part, 0);
    enc.set_buffer(2, s.stats, 0);
    enc.set_constant(3, N);
    enc.set_constant(4, C);
    enc.set_constant(5, pass);
    enc.dispatch({(unsigned)((C + 63) / 64 * 64), 4u * (unsigned)chunks,
                  (unsigned)B},
                 {64, 4, 1});
    enc.set_function(_fn_in_reduce);
    enc.set_buffer(0, s.part, 0);
    enc.set_buffer(1, s.stats, 0);
    enc.set_constant(2, N);
    enc.set_constant(3, C);
    enc.set_constant(4, pass);
    enc.dispatch({(unsigned)C, (unsigned)B, 1}, {64, 1, 1});
  }
  const unsigned n = (unsigned)((std::uint64_t)B * N * C);
  enc.set_function(_fn_in_apply);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, s.stats, 0);
  enc.set_constant(2, N);
  enc.set_constant(3, C);
  enc.set_constant(4, n);
  enc.dispatch({n, 1, 1}, {256, 1, 1});
}

void
MetalSapiens2::pose_head_(ComputeEncoder& enc, int B)
{
  // As Sapiens' (metal-sapiens-pose.cc): the transposed convs as 3x3
  // convs of four output parities, each picture alone (the zero padding is
  // a picture's), the second reading the first's parity map in place; the
  // 1x1 convs and the norms take pixels in any order.
  Scratch& s = *_s;
  const int D = _cfg.dim, K = _cfg.keypoints;
  const int C0 = _cfg.deconv[0], C1 = _cfg.deconv[1];
  for (int b = 0; b < B; ++b) {
    conv_(enc, 0, 4, s.n, ((std::size_t)b * kTok + kPrefix) * D * 2u, 0,
          nullptr, s.a, (std::size_t)b * kT * 4 * C0 * 2u, kGridH, kGridW,
          D, 4 * C0, kGridH, kGridW);
  }
  instance_norm_silu_(enc, s.a, B, 4 * kT, C0);
  // The second reads the first's parity map: in place on the gather conv,
  // laid out plain first for the hardware convolution.
  const SharedBuffer* src1 = &s.a;
  const SharedBuffer* dst1 = &s.b;
  if (_hio[1] != 0) {
    d2s_(enc, s.a, s.b, kGridH, kGridW, C0, B);
    std::swap(src1, dst1);
  }
  for (int b = 0; b < B; ++b) {
    conv_(enc, _hio[1] != 0 ? 0 : 1, 4, *src1,
          (std::size_t)b * 4 * kT * C0 * 2u, 1, nullptr, *dst1,
          (std::size_t)b * 16 * kT * C1 * 2u, kGridH, kGridW, C0, 4 * C1,
          2 * kGridH, 2 * kGridW);
  }
  instance_norm_silu_(enc, *dst1, B, 16 * kT, C1);
  const int M = B * 16 * kT;
  const SharedBuffer* cur = dst1;
  const SharedBuffer* nxt = src1;
  int c = C1;
  for (std::size_t i = 0; i < _cfg.conv.size(); ++i) {
    const int o = _cfg.conv[i];
    _ops->gemm(enc, *cur, 0, _hw[2 + i], &_hb[2 + i], *nxt, 0, M, o, c);
    instance_norm_silu_(enc, *nxt, B, 16 * kT, o);
    std::swap(cur, nxt);
    c = o;
  }
  _ops->gemm(enc, *cur, 0, _fin_w, &_fin_b, *nxt, 0, M, K, c);
  // The heatmaps are read off *nxt by the caller: keep it in s.a.
  if (nxt != &s.a) {
    std::swap(s.a, s.b);
  }
}

void
MetalSapiens2::dense_head_(ComputeEncoder& enc)
{
  // A picture: the input conv over the 64 x 48 patch tokens, then each
  // upsampling conv writing its PixelShuffle's map in the parity layout
  // the next conv reads in place (SHUF 2), the 3x3 convs over the full
  // 1024 x 768 map.
  Scratch& s = *_s;
  const int D = _cfg.dim;
  int H = kGridH, W = kGridW, c = D;
  conv_(enc, 0, 9, s.n, (std::size_t)kPrefix * D * 2u, 0, &_hb[0], s.a, 0,
        H, W, D, D, H, W);
  instance_norm_silu_(enc, s.a, 1, H * W, D);
  const SharedBuffer* cur = &s.a;
  const SharedBuffer* nxt = &s.b;
  bool parity = false;   // *cur holds a shuffled (parity) map
  // Conv `wi` of `o` channels over the H x W map in *cur into *nxt.
  auto conv = [&](std::size_t wi, int o) {
    if (parity && _hio[wi] != 0) {
      d2s_(enc, *cur, *nxt, H / 2, W / 2, c, 1);
      std::swap(cur, nxt);
      parity = false;
    }
    const int ih = parity ? H / 2 : H, iw = parity ? W / 2 : W;
    conv_(enc, parity ? 1 : 0, 9, *cur, 0, wi, &_hb[wi], *nxt, 0, ih, iw,
          c, o, H, W);
  };
  for (std::size_t i = 0; i < _cfg.up.size(); ++i) {
    const int u = _cfg.up[i];
    conv(1 + i, 4 * u);
    // the conv's output, H x W pixels of 4 u, is the 2H x 2W map of u
    H *= 2;
    W *= 2;
    instance_norm_silu_(enc, *nxt, 1, H * W, u);
    std::swap(cur, nxt);
    c = u;
    parity = true;
  }
  for (std::size_t i = 0; i < _cfg.nconv.size(); ++i) {
    const int o = _cfg.nconv[i];
    conv(1 + _cfg.up.size() + i, o);
    instance_norm_silu_(enc, *nxt, 1, H * W, o);
    std::swap(cur, nxt);
    c = o;
    parity = false;
  }
  const unsigned N = (unsigned)(H * W);
  const bool matte = _cfg.head == Head::kMatte;
  enc.set_function(matte ? _fn_mout : _fn_nout);
  enc.set_buffer(0, *cur, 0);
  enc.set_buffer(1, _fin_w, 0);
  enc.set_buffer(2, _fin_b, 0);
  enc.set_buffer(3, s.nrm, 0);
  enc.set_constant(4, N);
  enc.set_constant(5, c);
  enc.dispatch({N, 1, 1}, {256, 1, 1});
  _flops.gemm((long long)N, matte ? 4 : 3, c);
}

void
MetalSapiens2::canvas_(ComputeEncoder& enc, int w, int h, std::size_t row)
{
  const Fit f = fit(h, w);
  const float sx = (float)((double)w / f.rw);
  const float sy = (float)((double)h / f.rh);
  enc.set_function(_fn_resize);
  enc.set_buffer(0, _s->pic, 0);
  enc.set_buffer(1, _s->src, 0);
  enc.set_constant(2, h);
  enc.set_constant(3, w);
  enc.set_constant(4, (int)row);
  enc.set_constant(5, f.rh);
  enc.set_constant(6, f.rw);
  enc.set_constant(7, f.top);
  enc.set_constant(8, f.left);
  enc.set_constant(9, kInH);
  enc.set_constant(10, kInW);
  enc.set_constant(11, sx);
  enc.set_constant(12, sy);
  enc.dispatch({(unsigned)kInW, (unsigned)kInH, 3}, {32, 8, 1});
}

// ---- the matte's picture -------------------------------------------------

void
MetalSapiens2::matte_resize_mode(int h, int w, bool* area, bool* area_linear)
{
  // MattingResize: INTER_AREA where the width shrinks, else INTER_LINEAR;
  // cv2 area-averages only where neither side grows (its scale >= 1 on
  // both axes), and otherwise runs INTER_AREA on its bilinear path with
  // INTER_AREA's own coefficients.
  const bool inter_area = kInW < w;
  *area = inter_area && h >= kInH;
  *area_linear = inter_area && !*area;
}

void
MetalSapiens2::matte_taps(int src, int dst, bool area, bool area_linear,
                          Taps* out)
{
  out->ofs.assign((std::size_t)dst + 1, 0);
  out->idx.clear();
  out->wt.clear();
  const double scale = (double)src / dst;
  for (int d = 0; d < dst; ++d) {
    out->ofs[(std::size_t)d] = (int)out->idx.size();
    if (area) {
      // cv2's computeResizeAreaTab (weights in double, stored float).
      const double fs1 = d * scale, fs2 = fs1 + scale;
      const double cell = std::min(scale, src - fs1);
      int s1 = (int)std::ceil(fs1), s2 = (int)std::floor(fs2);
      s2 = std::min(s2, src - 1);
      s1 = std::min(s1, s2);
      if (s1 - fs1 > 1e-3) {
        out->idx.push_back(s1 - 1);
        out->wt.push_back((float)((s1 - fs1) / cell));
      }
      for (int s = s1; s < s2; ++s) {
        out->idx.push_back(s);
        out->wt.push_back((float)(1.0 / cell));
      }
      if (fs2 - s2 > 1e-3) {
        out->idx.push_back(s2);
        out->wt.push_back(
            (float)(std::min(std::min(fs2 - s2, 1.0), cell) / cell));
      }
      continue;
    }
    int s;
    float f;
    if (area_linear) {
      s = (int)std::floor(d * scale);
      f = (float)((d + 1) - (s + 1) * (1.0 / scale));
      f = f <= 0 ? 0.0f : f - std::floor(f);
    } else {
      const float fx = (float)((d + 0.5) * scale - 0.5);
      s = (int)std::floor(fx);
      f = fx - (float)s;
    }
    if (s < 0) {
      s = 0;
      f = 0.0f;
    }
    if (s >= src - 1) {
      s = src - 1;
      f = 0.0f;
    }
    out->idx.push_back(s);
    out->wt.push_back(1.0f - f);
    out->idx.push_back(std::min(s + 1, src - 1));
    out->wt.push_back(f);
  }
  out->ofs[(std::size_t)dst] = (int)out->idx.size();
}

void
MetalSapiens2::stretch_(ComputeEncoder& enc, int w, int h, std::size_t row)
{
  Scratch& s = *_s;
  enc.set_function(_fn_stretch);
  enc.set_buffer(0, s.pic, 0);
  enc.set_buffer(1, s.src, 0);
  enc.set_buffer(2, s.taps, 0);
  enc.set_constant(3, h);
  enc.set_constant(4, (int)row);
  enc.set_constant(5, kInH);
  enc.set_constant(6, kInW);
  enc.set_constant(7, s.tx_ofs);
  enc.set_constant(8, s.ty_ofs);
  enc.set_constant(9, s.tx_idx);
  enc.set_constant(10, s.ty_idx);
  enc.set_constant(11, s.tx_wt);
  enc.set_constant(12, s.ty_wt);
  (void)w;
  enc.dispatch({(unsigned)kInW, (unsigned)kInH, 3}, {32, 8, 1});
}

bool
MetalSapiens2::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) { *err = fmt("sapiens2: {} failed: {}", what, ge)(); }
    return false;
  }
  return true;
}

// ---- the forwards ---------------------------------------------------------

bool
MetalSapiens2::heatmaps(const std::vector<const std::uint8_t*>& crops,
                        std::vector<float>* out, std::string* err)
{
  if (_cfg.head != Head::kPose) {
    if (err != nullptr) { *err = "sapiens2: not a pose model"; }
    return false;
  }
  if (crops.empty()) { return true; }
  const int flips = _cfg.flip_test ? 2 : 1;
  const int K = _cfg.keypoints;
  const std::size_t px = (std::size_t)3 * kInH * kInW;
  const std::size_t per = (std::size_t)K * kHeatH * kHeatW;
  if (!ensure_scratch_(std::min<int>((int)crops.size(), _cfg.batch), 0, 0,
                       err)) {
    return false;
  }
  for (std::size_t c0 = 0; c0 < crops.size(); c0 += (std::size_t)_cfg.batch) {
    const int n = (int)std::min<std::size_t>((std::size_t)_cfg.batch,
                                             crops.size() - c0);
    const int B = n * flips;
    if (!reserve_accel_(B, err)) { return false; }
    for (int i = 0; i < n; ++i) {
      std::memcpy(static_cast<std::uint8_t*>(_s->src.contents()) + i * px,
                  crops[c0 + (std::size_t)i], px);
    }
    _flops.begin();
    {
      ComputeEncoder enc = _stream.begin_compute();
      encode_(enc, B, flips, -1);
      pose_head_(enc, B);
      enc.set_function(_fn_heat);
      enc.set_buffer(0, _s->a, 0);
      enc.set_buffer(1, _flip.empty() ? _s->a : _flip, 0);
      enc.set_buffer(2, _s->heat, 0);
      enc.set_constant(3, K);
      enc.set_constant(4, kHeatH);
      enc.set_constant(5, kHeatW);
      enc.set_constant(6, flips > 1 ? 1 : 0);
      enc.dispatch({(unsigned)kHeatW, (unsigned)kHeatH, (unsigned)(n * K)},
                   {32, 8, 1});
    }
    if (!commit_("a forward", err)) { return false; }
    const auto* hm = static_cast<const float*>(_s->heat.contents());
    out->insert(out->end(), hm, hm + (std::size_t)n * per);
  }
  return true;
}

bool
MetalSapiens2::normals(const std::uint8_t* rgb, int w, int h,
                       std::size_t row, float* out, std::uint8_t* color,
                       std::string* err)
{
  if (_cfg.head != Head::kNormal) {
    if (err != nullptr) { *err = "sapiens2: not a normal model"; }
    return false;
  }
  if (w <= 0 || h <= 0 || row < (std::size_t)w) {
    if (err != nullptr) { *err = "sapiens2: an empty picture"; }
    return false;
  }
  // The picture rows are held `row` apart: the copy keeps them so.
  Plan p = plan_(_cfg, 1, h, (int)row);
  (void)p;
  if (!ensure_scratch_(1, h, (int)row, err) || !reserve_accel_(1, err)) {
    return false;
  }
  std::memcpy(_s->pic.contents(), rgb, (std::size_t)3 * h * row);
  const Fit f = fit(h, w);
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    canvas_(enc, w, h, row);
    encode_(enc, 1, 1, -1);
    dense_head_(enc);
    enc.set_function(_fn_nresize);
    enc.set_buffer(0, _s->nrm, 0);
    enc.set_buffer(1, _s->nout, 0);
    enc.set_buffer(2, _s->color, 0);
    enc.set_constant(3, kInH);
    enc.set_constant(4, kInW);
    enc.set_constant(5, f.top);
    enc.set_constant(6, f.left);
    enc.set_constant(7, f.rh);
    enc.set_constant(8, f.rw);
    enc.set_constant(9, h);
    enc.set_constant(10, w);
    enc.set_constant(11, color != nullptr ? 1 : 0);
    enc.dispatch({(unsigned)w, (unsigned)h, 1}, {32, 8, 1});
  }
  if (!commit_("a forward", err)) { return false; }
  const std::size_t hw = (std::size_t)h * w;
  std::memcpy(out, _s->nout.contents(), hw * 3u * sizeof(float));
  if (color != nullptr) { std::memcpy(color, _s->color.contents(), hw * 3u); }
  return true;
}

bool
MetalSapiens2::matte(const std::uint8_t* rgb, int w, int h, std::size_t row,
                     float* out, std::string* err)
{
  if (_cfg.head != Head::kMatte) {
    if (err != nullptr) { *err = "sapiens2: not a matting model"; }
    return false;
  }
  if (w <= 0 || h <= 0 || row < (std::size_t)w) {
    if (err != nullptr) { *err = "sapiens2: an empty picture"; }
    return false;
  }
  if (!ensure_scratch_(1, h, (int)row, err) || !reserve_accel_(1, err) ||
      !matte_tables_(w, h, err)) {
    return false;
  }
  std::memcpy(_s->pic.contents(), rgb, (std::size_t)3 * h * row);
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    stretch_(enc, w, h, row);
    encode_(enc, 1, 1, -1);
    dense_head_(enc);
    enc.set_function(_fn_mresize);
    enc.set_buffer(0, _s->nrm, 0);
    enc.set_buffer(1, _s->nout, 0);
    enc.set_constant(2, kInH);
    enc.set_constant(3, kInW);
    enc.set_constant(4, h);
    enc.set_constant(5, w);
    enc.dispatch({(unsigned)w, (unsigned)h, 1}, {32, 8, 1});
  }
  if (!commit_("a forward", err)) { return false; }
  std::memcpy(out, _s->nout.contents(),
              (std::size_t)h * w * 4u * sizeof(float));
  return true;
}

bool
MetalSapiens2::matte_tables_(int w, int h, std::string* err)
{
  Scratch& s = *_s;
  if (s.taps_w == w && s.taps_h == h) { return true; }
  bool area = false, al = false;
  matte_resize_mode(h, w, &area, &al);
  Taps tx, ty;
  matte_taps(w, kInW, area, al, &tx);
  matte_taps(h, kInH, area, al, &ty);
  const std::size_t n = tx.ofs.size() + ty.ofs.size() + 2u * tx.idx.size() +
                        2u * ty.idx.size();
  if (n * 4u > s.taps.byte_size()) {
    if (err != nullptr) { *err = "sapiens2: the stretch's taps overflow"; }
    return false;
  }
  auto* p = static_cast<std::int32_t*>(s.taps.contents());
  auto* f = static_cast<float*>(s.taps.contents());
  std::size_t at = 0;
  auto put_i = [&](const std::vector<int>& v) {
    const int o = (int)at;
    for (int x : v) { p[at++] = x; }
    return o;
  };
  auto put_f = [&](const std::vector<float>& v) {
    const int o = (int)at;
    for (float x : v) { f[at++] = x; }
    return o;
  };
  s.tx_ofs = put_i(tx.ofs);
  s.ty_ofs = put_i(ty.ofs);
  s.tx_idx = put_i(tx.idx);
  s.ty_idx = put_i(ty.idx);
  s.tx_wt = put_f(tx.wt);
  s.ty_wt = put_f(ty.wt);
  s.taps_w = w;
  s.taps_h = h;
  return true;
}

bool
MetalSapiens2::probe(const std::uint8_t* img, int w, int h, std::size_t row,
                     Probe* out, std::string* err, bool canvas)
{
  const int D = _cfg.dim;
  const bool pose = _cfg.head == Head::kPose;
  const bool matte = _cfg.head == Head::kMatte;
  if (canvas) {
    w = kInW;
    h = kInH;
    row = (std::size_t)kInW;
  }
  if (!pose && (w <= 0 || h <= 0)) {
    if (err != nullptr) { *err = "sapiens2: an empty picture"; }
    return false;
  }
  if (!ensure_scratch_(1, pose ? 0 : h, pose ? 0 : (int)row, err) ||
      !reserve_accel_(1, err) ||
      (matte && !canvas && !matte_tables_(w, h, err))) {
    return false;
  }
  auto load_input = [&](ComputeEncoder& e) {
    if (pose || canvas) { return; }
    if (matte) {
      stretch_(e, w, h, row);
    } else {
      canvas_(e, w, h, row);
    }
  };
  if (pose || canvas) {
    std::memcpy(_s->src.contents(), img, (std::size_t)3 * kInH * kInW);
  } else {
    std::memcpy(_s->pic.contents(), img, (std::size_t)3 * h * row);
  }
  auto run = [&](auto&& body) {
    _flops.begin();
    {
      ComputeEncoder enc = _stream.begin_compute();
      body(enc);
    }
    return commit_("a probe", err);
  };
  if (!run([&](ComputeEncoder& e) {
        load_input(e);
        encode_(e, 1, 1, 0);
      })) {
    return false;
  }
  {
    const auto* x = static_cast<const float*>(_s->x.contents());
    out->layer0.assign(x, x + (std::size_t)kTok * D);
  }
  if (!pose) {
    const auto* c = static_cast<const std::uint8_t*>(_s->src.contents());
    out->canvas.assign(c, c + (std::size_t)3 * kInH * kInW);
  }
  if (!run([&](ComputeEncoder& e) {
        load_input(e);
        encode_(e, 1, 1, -1);
        if (pose) {
          pose_head_(e, 1);
          e.set_function(_fn_heat);
          e.set_buffer(0, _s->a, 0);
          e.set_buffer(1, _s->a, 0);
          e.set_buffer(2, _s->heat, 0);
          e.set_constant(3, _cfg.keypoints);
          e.set_constant(4, kHeatH);
          e.set_constant(5, kHeatW);
          e.set_constant(6, 0);
          e.dispatch({(unsigned)kHeatW, (unsigned)kHeatH,
                      (unsigned)_cfg.keypoints},
                     {32, 8, 1});
        } else {
          dense_head_(e);
        }
      })) {
    return false;
  }
  {
    // the backbone's patch tokens [T, D] f16 -> [D, 64, 48]
    const auto* nn = static_cast<const std::uint16_t*>(_s->n.contents()) +
                     (std::size_t)kPrefix * D;
    out->backbone.resize((std::size_t)D * kT);
    for (int t = 0; t < kT; ++t) {
      for (int c = 0; c < D; ++c) {
        out->backbone[(std::size_t)c * kT + (std::size_t)t] =
            relayvsr::from_f16(nn[(std::size_t)t * D + (std::size_t)c]);
      }
    }
  }
  if (pose) {
    const auto* hm = static_cast<const float*>(_s->heat.contents());
    out->head.assign(hm, hm + (std::size_t)_cfg.keypoints * kHeatH * kHeatW);
  } else {
    const auto* nm = static_cast<const float*>(_s->nrm.contents());
    out->head.assign(nm,
                     nm + (std::size_t)(matte ? 4 : 3) * kInH * kInW);
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
