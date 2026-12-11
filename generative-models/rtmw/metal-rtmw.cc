#include "generative-models/rtmw/metal-rtmw.h"

#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::RawTensor;

namespace {

std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

// ---- the checkpoint's header ----------------------------------------------

using Header = std::map<std::string, std::vector<std::int64_t>>;

bool
read_header_(const std::string& dir, Header* out, std::string* err)
{
  const fs::path p = fs::path(dir) / "model.safetensors";
  std::ifstream in(p, std::ios::binary);
  if (!in) {
    if (err != nullptr) {
      *err = fmt("rtmw: no model.safetensors under '{}'", dir)();
    }
    return false;
  }
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64u << 20)) {
    if (err != nullptr) { *err = "rtmw: a bad safetensors header"; }
    return false;
  }
  std::string js(n, '\0');
  in.read(js.data(), (std::streamsize)n);
  const FlexData fd = FlexData::from_json(js);
  if (!fd.is_object()) {
    if (err != nullptr) { *err = "rtmw: a bad safetensors header"; }
    return false;
  }
  for (const auto& [k, v] : fd.as_object()) {
    if (k == "__metadata__" || !v.is_object()) { continue; }
    const auto o = v.as_object();
    std::vector<std::int64_t> shape;
    if (o.contains("shape")) {
      const FlexData sh = o.at("shape");
      if (sh.is_array()) {
        for (const auto& d : sh.as_array()) {
          shape.push_back((std::int64_t)d.as_real(0));
        }
      }
    }
    (*out)[std::string(k)] = std::move(shape);
  }
  return true;
}

const std::vector<std::int64_t>*
find_(const Header& h, const std::string& n)
{
  const auto it = h.find(n);
  return it == h.end() ? nullptr : &it->second;
}

bool
ends_with_(const std::string& s, const char* t)
{
  const std::size_t n = std::strlen(t);
  return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}

// The CSP layers, in the order a forward meets them.
const std::vector<std::string>&
csp_layers_()
{
  static const std::vector<std::string> v = {
      "backbone.stage1.1",          "backbone.stage2.1",
      "backbone.stage3.1",          "backbone.stage4.2",
      "neck.top_down_blocks.0",     "neck.top_down_blocks.1",
      "neck.bottom_up_blocks.0",    "neck.bottom_up_blocks.1"};
  return v;
}

// The head's f32 tensors, held as stored.
const std::vector<std::string>&
head_f32_()
{
  static const std::vector<std::string> v = {
      "head.mlp.1.weight",      "head.mlp2.1.weight", "head.gau.uv.weight",
      "head.gau.o.weight",      "head.gau.gamma",     "head.gau.beta",
      "head.gau.res_scale.scale", "head.cls_x.weight", "head.cls_y.weight"};
  return v;
}

int
odim_(const Header& h, const std::string& n, int axis)
{
  const auto* s = find_(h, n);
  return s != nullptr && (int)s->size() > axis ? (int)(*s)[(size_t)axis]
                                               : 0;
}

}  // namespace

bool
RtmwPoseParams::from_flex(const FlexData& fd, RtmwPoseParams* out,
                          std::string* err)
{
  RtmwPoseParams p;
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = m; }
    return false;
  };
  if (fd.is_null()) {
    *out = p;
    return true;
  }
  if (!fd.is_object()) { return fail("the model config is not an object"); }
  auto o = fd.as_object();
  if (o.contains("flip_test")) {
    const FlexData v = o.at("flip_test");
    if (!v.is_bool()) { return fail("flip_test must be true or false"); }
    p.flip_test = v.as_bool();
  }
  if (o.contains("batch")) {
    p.batch = (int)o.at("batch").as_int(0);
    if (p.batch < 1 || p.batch > 16) {
      return fail(fmt("batch {} is outside 1 .. 16", p.batch)());
    }
  }
  if (o.contains("box_padding")) {
    p.box_padding = (float)o.at("box_padding").as_real(0.0);
    if (!(p.box_padding >= 1.0f && p.box_padding <= 3.0f)) {
      return fail(fmt("box_padding {} is outside 1 .. 3",
                      p.box_padding)());
    }
  }
  *out = p;
  return true;
}

std::string
MetalRtmw::checkpoint_dir(const std::string& path, std::string* err)
{
  std::error_code ec;
  fs::path d(path);
  if (fs::is_regular_file(d, ec)) { d = d.parent_path(); }
  const fs::path cj = d / "config.json";
  std::ifstream f(cj);
  if (f && fs::is_regular_file(d / "model.safetensors", ec)) {
    const FlexData j = FlexData::from_json(f);
    if (j.is_object() && j.as_object().contains("model_type")) {
      const FlexData t = j.as_object().at("model_type");
      if (std::string(t.as_string("")) == "rtmw") { return d.string(); }
    }
  }
  if (err != nullptr) {
    *err = fmt("'{}' holds no RTMW checkpoint (config.json with "
               "model_type rtmw beside model.safetensors)", path)();
  }
  return {};
}

const char*
MetalRtmw::Config::size_name() const noexcept
{
  return stem == 48 ? "m" : stem == 64 ? "l" : stem == 80 ? "x" : "";
}

bool
MetalRtmw::config_from_dir(const std::string& dir, Config* out,
                           std::string* err)
{
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "rtmw: " + m; }
    return false;
  };
  Header h;
  if (!read_header_(dir, &h, err)) { return false; }
  Config c;
  for (const auto& [k, s] : h) {
    if (!ends_with_(k, ".conv.weight") || s.size() != 4) { continue; }
    const std::string p = k.substr(0, k.size() - 12);
    if (s[2] != s[3] || (s[2] & 1) == 0) {
      return fail(fmt("'{}' is not an odd square kernel", k)());
    }
    if (find_(h, p + ".bn.running_var") == nullptr) {
      return fail(fmt("'{}' has no BatchNorm", p)());
    }
    const bool dw = p.find("depthwise_conv") != std::string::npos;
    if (dw && s[1] != 1) {
      return fail(fmt("'{}' is not depthwise", p)());
    }
    c.conv[p] = {(int)s[0], dw ? (int)s[0] : (int)s[1], (int)s[2],
                 dw ? 1 : 0};
  }
  for (const std::string& l : csp_layers_()) {
    int n = 0;
    while (c.conv.count(fmt("{}.blocks.{}.conv1", l, n)()) != 0) { ++n; }
    if (c.conv.count(l + ".main_conv") == 0 ||
        c.conv.count(l + ".short_conv") == 0 ||
        c.conv.count(l + ".final_conv") == 0) {
      return fail(fmt("the CSP layer '{}' is missing", l)());
    }
    c.blocks[l] = n;
    if (find_(h, l + ".attention.fc.weight") != nullptr) {
      c.attention.insert(l);
    }
  }
  for (const char* n :
       {"backbone.stem.0", "backbone.stem.1", "backbone.stem.2",
        "backbone.stage1.0", "backbone.stage2.0", "backbone.stage3.0",
        "backbone.stage4.0", "backbone.stage4.1.conv1",
        "backbone.stage4.1.conv2", "neck.reduce_layers.0",
        "neck.reduce_layers.1", "neck.downsamples.0", "neck.downsamples.1",
        "head.final_layer", "head.conv_dec", "head.final_layer2"}) {
    if (c.conv.count(n) == 0) { return fail(fmt("'{}' is missing", n)()); }
  }
  for (const std::string& n : head_f32_()) {
    if (find_(h, n) == nullptr) {
      return fail(fmt("'{}' is missing", n)());
    }
  }
  c.stem = c.conv["backbone.stem.2"][0];
  c.keypoints = c.conv["head.final_layer"][0];
  c.mlp_d = odim_(h, "head.mlp.1.weight", 0);
  c.head_hw = odim_(h, "head.mlp.1.weight", 1);
  c.head_hw2 = odim_(h, "head.mlp2.1.weight", 1);
  c.gau_e = odim_(h, "head.gau.o.weight", 1);
  c.gau_s = odim_(h, "head.gau.gamma", 1);
  c.simcc_x = odim_(h, "head.cls_x.weight", 0);
  c.simcc_y = odim_(h, "head.cls_y.weight", 0);
  const fs::path cj = fs::path(dir) / "config.json";
  std::ifstream f(cj);
  if (!f) { return fail(fmt("no config.json under '{}'", dir)()); }
  const FlexData j = FlexData::from_json(f);
  const FlexData is = j.is_object() && j.as_object().contains("input_size")
                          ? j.as_object().at("input_size")
                          : FlexData{};
  if (!is.is_array() || is.as_array().size() != 2) {
    return fail("config.json has no input_size");
  }
  c.in_w = (int)is.as_array()[0].as_real(0);
  c.in_h = (int)is.as_array()[1].as_real(0);
  if (j.as_object().contains("simcc_split_ratio")) {
    c.split_ratio = (float)j.as_object().at("simcc_split_ratio").as_real(2);
  }
  const int fh = c.in_h / 32, fw = c.in_w / 32;
  if (c.in_w % 32 != 0 || c.in_h % 32 != 0 || c.head_hw != fh * fw ||
      c.head_hw2 != 4 * fh * fw ||
      c.simcc_x != (int)std::lround(c.in_w * c.split_ratio) ||
      c.simcc_y != (int)std::lround(c.in_h * c.split_ratio) ||
      2 * c.mlp_d != odim_(h, "head.gau.uv.weight", 1) ||
      odim_(h, "head.gau.uv.weight", 0) != 2 * c.gau_e + c.gau_s ||
      c.head_hw > 1024 || c.head_hw2 > 1024) {
    return fail(fmt("the head's shapes do not fit an input of {} x {}",
                    c.in_w, c.in_h)());
  }
  *out = std::move(c);
  return true;
}

std::uint64_t
MetalRtmw::weight_bytes(const std::string& dir, std::string* err)
{
  Config c;
  if (!config_from_dir(dir, &c, err)) { return 0; }
  Header h;
  if (!read_header_(dir, &h, err)) { return 0; }
  std::uint64_t b = 0;
  for (const auto& [n, s] : c.conv) {
    // A depthwise conv's [k k, C]: one input channel a filter.
    const std::uint64_t cin = s[3] != 0 ? 1u : (std::uint64_t)s[1];
    b += dev_bytes_((std::uint64_t)s[0] * cin * s[2] * s[2] * 2u);
    b += dev_bytes_((std::uint64_t)s[0] * 4u);
  }
  for (const std::string& l : c.attention) {
    const int C = odim_(h, l + ".attention.fc.weight", 0);
    b += dev_bytes_((std::uint64_t)C * C * 4u) +
         dev_bytes_((std::uint64_t)C * 4u);
  }
  for (const std::string& n : head_f32_()) {
    std::uint64_t e = 1;
    for (auto d : *find_(h, n)) { e *= (std::uint64_t)d; }
    b += dev_bytes_(e * 4u);
  }
  return b + dev_bytes_((std::uint64_t)c.keypoints * 4u);
}

// ---- the graph -------------------------------------------------------------

// One forward, laid out in one arena: run once to PLAN (offsets, the
// peak; no encoder, no model), then again to ENCODE with the same
// sequence, so every tensor lands where the plan put it.
struct MetalRtmw::Graph {
  // An activation: half NHWC [images, H, W, cs], channels [co, co + C).
  struct Tn {
    std::uint64_t off = 0;
    int H = 0, W = 0, C = 0, cs = 0, co = 0;
    Tn slice(int c0, int c) const
    {
      Tn t = *this;
      t.co = co + c0;
      t.C = c;
      return t;
    }
  };

  const Config& c;
  MetalRtmw* m;          // null: plan only
  ComputeEncoder* enc;   // null: plan only
  int persons, imgs;
  bool keep_all, dbg;

  std::map<std::uint64_t, std::uint64_t> live;  // off -> bytes
  std::uint64_t peak = 0;
  std::uint64_t minv_off = 0, cs_off = 0, out_off = 0, avg_off = 0,
                crop_off = 0;
  std::map<std::string, Tn> probe_t;
  std::map<std::string, std::array<std::uint64_t, 3>> probe_f;  // off, r, c

  Graph(const Config& cc, MetalRtmw* mm, ComputeEncoder* e, int n,
        bool probe)
    : c(cc), m(mm), enc(e), persons(n), imgs(n * (cc.flip_test ? 2 : 1)),
      keep_all(probe), dbg(probe)
  {
  }

  std::uint64_t alloc(std::uint64_t bytes)
  {
    bytes = (std::max<std::uint64_t>(bytes, 1) + 255u) / 256u * 256u;
    std::uint64_t at = 0;
    for (const auto& [o, b] : live) {
      if (o >= at + bytes) { break; }
      at = std::max(at, o + b);
    }
    live[at] = bytes;
    peak = std::max(peak, at + bytes);
    return at;
  }
  void release(const Tn& t)
  {
    if (!keep_all) { live.erase(t.off); }
  }
  void release(std::uint64_t off)
  {
    if (!keep_all) { live.erase(off); }
  }
  Tn act(int H, int W, int C)
  {
    Tn t;
    t.H = H;
    t.W = W;
    t.C = C;
    t.cs = C;
    t.off = alloc((std::uint64_t)imgs * H * W * C * 2u);
    return t;
  }

  void bind(unsigned i, std::uint64_t off)
  {
    enc->set_buffer(i, m->_arena, off);
  }

  // VPIPE_RTMW_PROFILE=1: every dispatch committed and waited for, its
  // time summed by kernel (a conv by kernel size and layer) -- read the
  // shares; the commits cost ~0.2 ms each.
  void tick(const std::string& what)
  {
    if (!profiling_()) { return; }
    (void)metal_compute::CommandStream::sync_and_reopen(*enc);
    const auto now = std::chrono::steady_clock::now();
    auto& e = prof_()[what];
    e.first += std::chrono::duration<double>(now - last).count();
    e.second += 1;
    last = now;
  }
  static bool profiling_()
  {
    static const bool on = [] {
      const char* v = std::getenv("VPIPE_RTMW_PROFILE");
      return v != nullptr && *v != '\0' && *v != '0';
    }();
    return on;
  }
  static std::map<std::string, std::pair<double, int>>& prof_()
  {
    static std::map<std::string, std::pair<double, int>> p;
    return p;
  }
  std::chrono::steady_clock::time_point last =
      std::chrono::steady_clock::now();
  static unsigned up_(long long n, unsigned d)
  {
    return (unsigned)((n + d - 1) / d * d);
  }

  // A conv `name` of `in` into `out` (ACT 0 none, 1 SiLU, 2 ReLU), and
  // `res` added after the activation.
  void conv(const std::string& name, const Tn& in, const Tn& out, int stride,
            int actv, const Tn* res = nullptr)
  {
    const auto& s = c.conv.at(name);
    if (enc == nullptr) { return; }
    const Conv& w = m->_conv.at(name);
    struct {
      int H, W, Cin, in_cs, in_co, OH, OW, Cout, out_cs, out_co, k, stride,
          act, res_cs, res_co;
    } p = {in.H,   in.W, in.C,   in.cs, in.co,  out.H,
           out.W,  s[0], out.cs, out.co, s[2],  stride,
           actv,   res != nullptr ? res->cs : 0,
           res != nullptr ? res->co : 0};
    enc->set_function(m->_nax ? m->_fn_conv_nax : m->_fn_conv);
    bind(0, in.off);
    enc->set_buffer(1, w.w);
    enc->set_buffer(2, w.b);
    bind(3, out.off);
    bind(4, res != nullptr ? res->off : out.off);
    enc->set_constant(5, p);
    const long long npix = (long long)out.H * out.W;
    // rtmw_conv: 8 simdgroups a 64 x 64 tile; rtmw_conv_nax: 4.
    const unsigned tgw = m->_nax ? 128u : 256u;
    enc->dispatch({(unsigned)((s[0] + 63) / 64) * tgw,
                   (unsigned)((npix + 63) / 64), (unsigned)imgs},
                  {tgw, 1, 1});
    if (m->_nax) { ++m->_nax_dispatches; }
    tick(fmt("conv k{} {}", s[2], name)());
    m->_flops.add(2ull * (std::uint64_t)npix * s[0] * s[2] * s[2] * s[1] *
                  imgs);
  }
  Tn conv_new(const std::string& name, const Tn& in, int stride, int actv)
  {
    const auto& s = c.conv.at(name);
    const int pad = s[2] / 2;
    const int OH = (in.H + 2 * pad - s[2]) / stride + 1;
    const int OW = (in.W + 2 * pad - s[2]) / stride + 1;
    Tn o = act(OH, OW, s[0]);
    conv(name, in, o, stride, actv);
    return o;
  }

  Tn dw(const std::string& name, const Tn& in)
  {
    const auto& s = c.conv.at(name);
    Tn o = act(in.H, in.W, in.C);
    if (enc != nullptr) {
      const Conv& w = m->_conv.at(name);
      struct {
        int H, W, C, k;
      } p = {in.H, in.W, in.C, s[2]};
      enc->set_function(m->_fn_dw);
      bind(0, in.off);
      enc->set_buffer(1, w.w);
      enc->set_buffer(2, w.b);
      bind(3, o.off);
      enc->set_constant(4, p);
      enc->dispatch({(unsigned)in.C, (unsigned)(in.H * in.W), (unsigned)imgs},
                    {64, 4, 1});
    tick("dw");
      m->_flops.add(2ull * in.H * in.W * in.C * s[2] * s[2] * imgs);
    }
    return o;
  }

  void copy(const Tn& src, const Tn& dst, int upf)
  {
    if (enc == nullptr) { return; }
    struct {
      int H, W, C, scs, sco, dcs, dco, up;
    } p = {src.H, src.W, src.C, src.cs, src.co, dst.cs, dst.co, upf};
    enc->set_function(m->_fn_copy);
    bind(0, src.off);
    bind(1, dst.off);
    enc->set_constant(2, p);
    enc->dispatch({(unsigned)src.C, (unsigned)(dst.H * dst.W), (unsigned)imgs},
                  {64, 4, 1});
    tick("copy");
  }

  // A CSP layer of `x` into `out` (a new tensor when null).
  Tn csp(const std::string& l, const Tn& x, bool add, const Tn* out = nullptr)
  {
    const int mid = c.conv.at(l + ".main_conv")[0];
    const int nb = c.blocks.at(l);
    Tn cat = act(x.H, x.W, 2 * mid);
    conv(l + ".short_conv", x, cat.slice(mid, mid), 1, 1);
    Tn mm = act(x.H, x.W, mid);
    conv(l + ".main_conv", x, nb == 0 ? cat.slice(0, mid) : mm, 1, 1);
    for (int i = 0; i < nb; ++i) {
      const std::string b = fmt("{}.blocks.{}", l, i)();
      Tn o1 = conv_new(b + ".conv1", mm, 1, 1);
      Tn o2 = dw(b + ".conv2.depthwise_conv", o1);
      release(o1);
      const bool last = i + 1 == nb;
      Tn o3 = last ? cat.slice(0, mid) : act(x.H, x.W, mid);
      conv(b + ".conv2.pointwise_conv", o2, o3, 1, 1, add ? &mm : nullptr);
      release(o2);
      if (!last) {
        release(mm);
        mm = o3;
      }
    }
    release(mm);
    if (c.attention.count(l) != 0) { attention(l, cat); }
    Tn o = out != nullptr
               ? *out
               : act(x.H, x.W, c.conv.at(l + ".final_conv")[0]);
    conv(l + ".final_conv", cat, o, 1, 1);
    release(cat);
    return o;
  }

  void attention(const std::string& l, const Tn& x)
  {
    const int C = x.C, HW = x.H * x.W;
    const std::uint64_t mean = alloc((std::uint64_t)imgs * C * 4u);
    const std::uint64_t a = alloc((std::uint64_t)imgs * C * 4u);
    if (enc != nullptr) {
      const Attn& w = m->_attn.at(l);
      enc->set_function(m->_fn_mean);
      bind(0, x.off);
      bind(1, mean);
      enc->set_constant(2, HW);
      enc->set_constant(3, C);
      enc->dispatch({(unsigned)((C + 31) / 32) * 256u, (unsigned)imgs, 1},
                    {256, 1, 1});
    tick("mean");
      enc->set_function(m->_fn_fc);
      bind(0, mean);
      enc->set_buffer(1, w.w);
      enc->set_buffer(2, w.b);
      bind(3, a);
      enc->set_constant(4, C);
      enc->dispatch({(unsigned)C, (unsigned)imgs, 1}, {64, 1, 1});
    tick("fc");
      enc->set_function(m->_fn_scale);
      bind(0, x.off);
      bind(1, a);
      enc->set_constant(2, HW);
      enc->set_constant(3, C);
      enc->dispatch({(unsigned)C, (unsigned)HW, (unsigned)imgs}, {64, 4, 1});
    tick("scale");
      m->_flops.add(2ull * C * C * imgs);
    }
    release(mean);
    release(a);
  }

  Tn spp(const std::string& l, const Tn& x)
  {
    const int mid = c.conv.at(l + ".conv1")[0];
    Tn cat = act(x.H, x.W, 4 * mid);
    conv(l + ".conv1", x, cat.slice(0, mid), 1, 1);
    if (enc != nullptr) {
      enc->set_function(m->_fn_pool);
      bind(0, cat.off);
      enc->set_constant(1, x.H);
      enc->set_constant(2, x.W);
      enc->set_constant(3, mid);
      enc->dispatch({(unsigned)mid, (unsigned)(x.H * x.W), (unsigned)imgs},
                    {64, 4, 1});
    tick("pool");
    }
    Tn o = conv_new(l + ".conv2", cat, 1, 1);
    release(cat);
    return o;
  }

  // C = A B^T (f32), its epilogue; see rtmw_mm.
  struct Mm {
    int M, N, K, lda, sbn, sbk, ldc, ldx;
    std::uint32_t sa, sb, sc, sx;
    int epi;
    float scale;
  };
  void mm(const Mm& p, int batch, std::uint64_t A, const SharedBuffer* Bw,
          std::uint64_t B, std::uint64_t C, std::uint64_t X = 0,
          const SharedBuffer* vec = nullptr)
  {
    if (enc == nullptr) { return; }
    enc->set_function(m->_nax ? m->_fn_mm_nax : m->_fn_mm);
    bind(0, A);
    if (Bw != nullptr) {
      enc->set_buffer(1, *Bw);
    } else {
      bind(1, B);
    }
    bind(2, C);
    bind(3, X);
    if (vec != nullptr) {
      enc->set_buffer(4, *vec);
    } else {
      bind(4, X);
    }
    enc->set_constant(5, p);
    if (m->_nax) {
      enc->dispatch({(unsigned)((p.N + 63) / 64) * 128u,
                     (unsigned)((p.M + 63) / 64), (unsigned)batch},
                    {128, 1, 1});
      ++m->_nax_dispatches;
    } else {
      enc->dispatch({(unsigned)p.N, (unsigned)p.M, (unsigned)batch},
                    {64, 4, 1});
    }
    tick("mm");
    m->_flops.add(2ull * (std::uint64_t)p.M * p.N * p.K * batch);
  }

  void head_mlp(const Tn& x, const SharedBuffer* w, std::uint64_t f, int D,
                int off, float g)
  {
    if (enc == nullptr) { return; }
    struct {
      int HW, K, D, ldf, off;
      float g;
    } p = {x.H * x.W, c.keypoints, D, 2 * c.mlp_d, off, g};
    enc->set_function(m->_fn_mlp);
    bind(0, x.off);
    enc->set_buffer(1, *w);
    bind(2, f);
    enc->set_constant(3, p);
    enc->dispatch({(unsigned)c.keypoints * 128u, (unsigned)imgs, 1},
                  {128, 1, 1});
    tick("mlp");
    m->_flops.add(2ull * (std::uint64_t)c.keypoints * D * x.H * x.W * imgs);
  }

  void run()
  {
    const int K = c.keypoints;
    minv_off = alloc((std::uint64_t)persons * 6u * 4u);
    cs_off = alloc((std::uint64_t)persons * 4u * 4u);
    out_off = alloc((std::uint64_t)persons * K * 3u * 4u);
    if (dbg) {
      avg_off = alloc((std::uint64_t)persons * K *
                      (c.simcc_x + c.simcc_y) * 4u);
      crop_off = alloc((std::uint64_t)persons * 3u * c.in_w * c.in_h);
    }
    // The crop.
    Tn x = act(c.in_h, c.in_w, 3);
    if (enc != nullptr) {
      struct {
        int w, h, iw, ih;
        std::uint32_t row, plane;
        int flip, dbg;
      } p = {m->_pic_w, m->_pic_h, c.in_w, c.in_h, (std::uint32_t)m->_pic_w,
             (std::uint32_t)(m->_pic_w * m->_pic_h), c.flip_test ? 1 : 0,
             dbg ? 1 : 0};
      enc->set_function(m->_fn_warp);
      enc->set_buffer(0, m->_pic);
      bind(1, minv_off);
      bind(2, x.off);
      bind(3, dbg ? crop_off : x.off);
      enc->set_constant(4, p);
      enc->dispatch({(unsigned)c.in_w, (unsigned)c.in_h, (unsigned)persons},
                    {32, 4, 1});
    tick("warp");
    }
    // CSPNeXt.
    Tn s0 = conv_new("backbone.stem.0", x, 2, 1);
    release(x);
    Tn s1 = conv_new("backbone.stem.1", s0, 1, 1);
    release(s0);
    Tn y = conv_new("backbone.stem.2", s1, 1, 1);
    release(s1);
    probe_t["stem"] = y;
    Tn outs[3];
    for (int i = 1; i <= 4; ++i) {
      const std::string s = fmt("backbone.stage{}", i)();
      Tn d = conv_new(s + ".0", y, 2, 1);
      if (!keep_all && i <= 2) { release(y); }
      if (i == 4) {
        Tn sp = spp(s + ".1", d);
        release(d);
        d = csp(s + ".2", sp, false);
        release(sp);
      } else {
        Tn o = csp(s + ".1", d, true);
        release(d);
        d = o;
      }
      probe_t[fmt("stage{}", i)()] = d;
      if (i >= 2) { outs[i - 2] = d; }
      y = d;
    }
    // CSPNeXtPAFPN.
    Tn r0 = conv_new("neck.reduce_layers.0", outs[2], 1, 1);
    release(outs[2]);
    Tn c0 = act(outs[1].H, outs[1].W, r0.C + outs[1].C);
    copy(r0, c0.slice(0, r0.C), 2);
    copy(outs[1], c0.slice(r0.C, outs[1].C), 1);
    release(outs[1]);
    Tn t0 = csp("neck.top_down_blocks.0", c0, false);
    release(c0);
    Tn r1 = conv_new("neck.reduce_layers.1", t0, 1, 1);
    release(t0);
    Tn c1 = act(outs[0].H, outs[0].W, r1.C + outs[0].C);
    copy(r1, c1.slice(0, r1.C), 2);
    copy(outs[0], c1.slice(r1.C, outs[0].C), 1);
    release(outs[0]);
    Tn t1 = csp("neck.top_down_blocks.1", c1, false);
    release(c1);
    const int dc0 = c.conv.at("neck.downsamples.0")[0];
    Tn c2 = act(r1.H, r1.W, dc0 + r1.C);
    conv("neck.downsamples.0", t1, c2.slice(0, dc0), 2, 1);
    release(t1);
    copy(r1, c2.slice(dc0, r1.C), 1);
    release(r1);
    Tn o1 = csp("neck.bottom_up_blocks.0", c2, false);
    release(c2);
    const int dc1 = c.conv.at("neck.downsamples.1")[0];
    Tn c3 = act(r0.H, r0.W, dc1 + r0.C);
    conv("neck.downsamples.1", o1, c3.slice(0, dc1), 2, 1);
    copy(r0, c3.slice(dc1, r0.C), 1);
    release(r0);
    Tn o2 = csp("neck.bottom_up_blocks.1", c3, false);
    release(c3);
    probe_t["neck_b"] = o1;
    probe_t["neck_t"] = o2;
    // RTMWHead.
    const int D2 = 2 * c.mlp_d;
    const std::uint64_t f = alloc((std::uint64_t)imgs * K * D2 * 4u);
    Tn fl = conv_new("head.final_layer", o2, 1, 2);
    head_mlp(fl, enc != nullptr ? &m->_mlp1 : nullptr, f, c.mlp_d, 0,
             c.g_mlp);
    release(fl);
    const int cq = o2.C / 4;
    Tn ps = act(2 * o2.H, 2 * o2.W, cq);
    if (enc != nullptr) {
      enc->set_function(m->_fn_shuf);
      bind(0, o2.off);
      bind(1, ps.off);
      enc->set_constant(2, o2.H);
      enc->set_constant(3, o2.W);
      enc->set_constant(4, o2.C);
      enc->set_constant(5, cq);
      enc->dispatch({(unsigned)cq, (unsigned)(4 * o2.H * o2.W),
                     (unsigned)imgs},
                    {64, 4, 1});
    tick("shuf");
    }
    release(o2);
    const int dcd = c.conv.at("head.conv_dec")[0];
    Tn c4 = act(ps.H, ps.W, dcd + o1.C);
    conv("head.conv_dec", ps, c4.slice(0, dcd), 1, 2);
    release(ps);
    copy(o1, c4.slice(dcd, o1.C), 1);
    release(o1);
    Tn fl2 = conv_new("head.final_layer2", c4, 1, 2);
    release(c4);
    head_mlp(fl2, enc != nullptr ? &m->_mlp2 : nullptr, f, c.mlp_d,
             c.mlp_d, c.g_mlp2);
    release(fl2);
    probe_f["feats"] = {f, (std::uint64_t)K, (std::uint64_t)D2};
    // The gated attention unit.
    const int R = imgs * K, E = c.gau_e, S = c.gau_s, U = 2 * E + S;
    const std::uint64_t xn = alloc((std::uint64_t)R * D2 * 4u);
    if (enc != nullptr) {
      enc->set_function(m->_fn_norm);
      bind(0, f);
      bind(1, xn);
      enc->set_constant(2, D2);
      enc->set_constant(3, c.g_gau);
      enc->dispatch({(unsigned)R * 64u, 1, 1}, {64, 1, 1});
    tick("norm");
    }
    const std::uint64_t uv = alloc((std::uint64_t)R * U * 4u);
    mm({R, U, D2, D2, D2, 1, U, 0, 0, 0, 0, 0, 1, 1.0f}, 1, xn,
       enc != nullptr ? &m->_uv : nullptr, 0, uv);
    release(xn);
    const std::uint64_t q = alloc((std::uint64_t)R * S * 4u);
    const std::uint64_t k = alloc((std::uint64_t)R * S * 4u);
    if (enc != nullptr) {
      enc->set_function(m->_fn_qk);
      bind(0, uv);
      enc->set_buffer(1, m->_gamma);
      enc->set_buffer(2, m->_beta);
      bind(3, q);
      bind(4, k);
      enc->set_constant(5, S);
      enc->set_constant(6, U);
      enc->set_constant(7, 2 * E);
      enc->dispatch({(unsigned)S, (unsigned)R, 1}, {64, 4, 1});
    tick("qk");
    }
    const std::uint64_t kern = alloc((std::uint64_t)imgs * K * K * 4u);
    const std::uint32_t kS = (std::uint32_t)(K * S);
    mm({K, K, S, S, S, 1, K, 0, kS, kS, (std::uint32_t)(K * K), 0, 2,
        1.0f / std::sqrt((float)S)},
       imgs, q, nullptr, k, kern);
    release(q);
    release(k);
    const std::uint64_t g = alloc((std::uint64_t)R * E * 4u);
    const std::uint32_t kU = (std::uint32_t)(K * U);
    mm({K, E, K, K, 1, U, E, U, (std::uint32_t)(K * K), kU,
        (std::uint32_t)(K * E), kU, 3, 1.0f},
       imgs, kern, nullptr, uv + (std::uint64_t)E * 4u, g, uv);
    release(kern);
    release(uv);
    const std::uint64_t f2 = alloc((std::uint64_t)R * D2 * 4u);
    mm({R, D2, E, E, E, 1, D2, D2, 0, 0, 0, 0, 4, 1.0f}, 1, g,
       enc != nullptr ? &m->_o : nullptr, 0, f2, f,
       enc != nullptr ? &m->_rs : nullptr);
    release(g);
    probe_f["gau"] = {f2, (std::uint64_t)K, (std::uint64_t)D2};
    if (!keep_all) { live.erase(f); }
    // SimCC.
    const int WX = c.simcc_x, WY = c.simcc_y;
    const std::uint64_t px = alloc((std::uint64_t)R * WX * 4u);
    const std::uint64_t py = alloc((std::uint64_t)R * WY * 4u);
    mm({R, WX, D2, D2, D2, 1, WX, 0, 0, 0, 0, 0, 0, 1.0f}, 1, f2,
       enc != nullptr ? &m->_clsx : nullptr, 0, px);
    mm({R, WY, D2, D2, D2, 1, WY, 0, 0, 0, 0, 0, 0, 1.0f}, 1, f2,
       enc != nullptr ? &m->_clsy : nullptr, 0, py);
    release(f2);
    probe_f["pred_x"] = {px, (std::uint64_t)K, (std::uint64_t)WX};
    probe_f["pred_y"] = {py, (std::uint64_t)K, (std::uint64_t)WY};
    if (c.flip_test) {
      probe_f["flip_x"] = {px + (std::uint64_t)K * WX * 4u, (std::uint64_t)K,
                           (std::uint64_t)WX};
      probe_f["flip_y"] = {py + (std::uint64_t)K * WY * 4u, (std::uint64_t)K,
                           (std::uint64_t)WY};
    }
    if (enc != nullptr) {
      struct {
        int K, Wx, Wy, flip, dbg;
        float ratio, in_w, in_h;
      } p = {K, WX, WY, c.flip_test ? 1 : 0, dbg ? 1 : 0, c.split_ratio,
             (float)c.in_w, (float)c.in_h};
      enc->set_function(m->_fn_dec);
      bind(0, px);
      bind(1, py);
      enc->set_buffer(2, m->_flip);
      bind(3, cs_off);
      bind(4, out_off);
      bind(5, dbg ? avg_off : out_off);
      enc->set_constant(6, p);
      enc->dispatch({(unsigned)K, (unsigned)persons, 1}, {64, 1, 1});
    tick("dec");
    }
    release(px);
    release(py);
  }
};

std::uint64_t
MetalRtmw::scratch_bytes(const Config& c, int persons, int w, int h)
{
  Graph g(c, nullptr, nullptr, std::max(1, persons), false);
  g.run();
  return dev_bytes_(g.peak) + dev_bytes_((std::uint64_t)3 * w * h);
}

// ---- the weights ------------------------------------------------------------

namespace {

// A conv's weight with its BatchNorm folded, f16 tap-major: [Cout, k k,
// Cin], or [k k, C] for a depthwise one; and its bias f32 [Cout].
bool
fold_(WeightSet& ws, MetalCompute* mc, const std::string& p,
      const std::array<int, 4>& s, SharedBuffer* w, SharedBuffer* b)
{
  std::vector<float> g, be, mu, var;
  if (!relayvsr::read_f32(ws, mc, p + ".bn.weight", &g) ||
      !relayvsr::read_f32(ws, mc, p + ".bn.bias", &be) ||
      !relayvsr::read_f32(ws, mc, p + ".bn.running_mean", &mu) ||
      !relayvsr::read_f32(ws, mc, p + ".bn.running_var", &var)) {
    return false;
  }
  const int Co = s[0], Ci = s[1], k = s[2], KK = k * k;
  const bool dw = s[3] != 0;
  if ((int)g.size() != Co || (int)be.size() != Co || (int)mu.size() != Co ||
      (int)var.size() != Co) {
    return false;
  }
  std::vector<double> sc(Co);
  for (int o = 0; o < Co; ++o) {
    sc[o] = (double)g[o] / std::sqrt((double)var[o] + 1e-5);
  }
  *w = ws.derived(std::string(MetalRtmw::kKey) + "w/" + p, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, p + ".conv.weight", &r) ||
        r.n != (std::size_t)Co * (dw ? 1 : Ci) * KK) {
      return SharedBuffer{};
    }
    SharedBuffer o = mc->make_shared_buffer(r.n * 2u);
    if (o.empty()) { return o; }
    auto* d = static_cast<std::uint16_t*>(o.contents());
    for (int oc = 0; oc < Co; ++oc) {
      for (int t = 0; t < KK; ++t) {
        if (dw) {
          d[(std::size_t)t * Co + oc] = relayvsr::to_f16(
              (float)((double)r.at((std::size_t)oc * KK + t) * sc[oc]));
          continue;
        }
        for (int ci = 0; ci < Ci; ++ci) {
          d[((std::size_t)oc * KK + t) * Ci + ci] = relayvsr::to_f16(
              (float)((double)r.at(((std::size_t)oc * Ci + ci) * KK + t) *
                      sc[oc]));
        }
      }
    }
    return o;
  });
  *b = ws.derived(std::string(MetalRtmw::kKey) + "b/" + p, [&]() {
    SharedBuffer o = mc->make_shared_buffer((std::size_t)Co * 4u);
    if (o.empty()) { return o; }
    auto* d = static_cast<float*>(o.contents());
    for (int oc = 0; oc < Co; ++oc) {
      d[oc] = (float)((double)be[oc] - (double)mu[oc] * sc[oc]);
    }
    return o;
  });
  return !w->empty() && !b->empty();
}

SharedBuffer
f32_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(MetalRtmw::kKey) + "f32/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r)) { return SharedBuffer{}; }
    SharedBuffer b = mc->make_shared_buffer(r.n * 4u);
    if (b.empty()) { return b; }
    auto* o = static_cast<float*>(b.contents());
    for (std::size_t i = 0; i < r.n; ++i) { o[i] = r.at(i); }
    return b;
  });
}

float
scalar_(WeightSet& ws, MetalCompute* mc, const std::string& name, bool* ok)
{
  std::vector<float> v;
  if (!relayvsr::read_f32(ws, mc, name, &v) || v.size() != 1) {
    *ok = false;
    return 1.0f;
  }
  return v[0];
}

}  // namespace

std::unique_ptr<MetalRtmw>
MetalRtmw::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                const Config& cfg, const std::vector<int>& flip_index,
                std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalRtmw> {
    if (err != nullptr) { *err = "rtmw: " + m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("no weights or no GPU"); }
  if ((int)flip_index.size() != cfg.keypoints) {
    return fail(fmt("a flip index of {} for {} keypoints",
                    flip_index.size(), cfg.keypoints)());
  }
  std::unique_ptr<MetalRtmw> m(new MetalRtmw());
  m->_cfg = cfg;
  m->_cfg.batch = std::clamp(cfg.batch, 1, 16);
  m->_ws = std::move(ws);
  m->_mc = mc;
  m->_stream = mc->make_command_stream();
  m->_lib = mc->load_library("rtmw");
  if (!m->_lib.valid()) { return fail("the rtmw kernels did not load"); }
  struct Want {
    ComputeFunction* fn;
    const char* name;
  };
  const Want want[] = {
      {&m->_fn_warp, "rtmw_warp"},       {&m->_fn_conv, "rtmw_conv"},
      {&m->_fn_dw, "rtmw_dw"},           {&m->_fn_mean, "rtmw_chan_mean"},
      {&m->_fn_fc, "rtmw_chan_fc"},      {&m->_fn_scale, "rtmw_chan_scale"},
      {&m->_fn_pool, "rtmw_maxpool"},    {&m->_fn_copy, "rtmw_copy"},
      {&m->_fn_shuf, "rtmw_shuffle"},    {&m->_fn_mlp, "rtmw_head_mlp"},
      {&m->_fn_norm, "rtmw_scalenorm"},  {&m->_fn_mm, "rtmw_mm"},
      {&m->_fn_qk, "rtmw_gau_qk"},       {&m->_fn_dec, "rtmw_decode"},
  };
  for (const Want& w : want) {
    *w.fn = m->_lib.function(w.name);
    if (!w.fn->valid()) {
      return fail(fmt("kernel '{}' did not load", w.name)());
    }
  }
  // The convolutions and head GEMMs on the matrix cores where the GPU
  // has them.
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_RTMW_NO_NAX") == nullptr) {
    m->_lib_nax = mc->load_library("rtmw_nax");
    if (m->_lib_nax.valid()) {
      m->_fn_conv_nax = m->_lib_nax.function("rtmw_conv_nax");
      m->_fn_mm_nax = m->_lib_nax.function("rtmw_mm_nax");
    }
    m->_nax = m->_fn_conv_nax.valid() && m->_fn_mm_nax.valid();
    if (!m->_nax) {
      return fail("the rtmw matrix-core kernels did not load");
    }
  }
  if (!m->load_weights_(err)) { return nullptr; }
  m->_flip = mc->make_shared_buffer(flip_index.size() * sizeof(int));
  if (m->_flip.empty()) { return fail("out of memory"); }
  std::memcpy(m->_flip.contents(), flip_index.data(),
              flip_index.size() * sizeof(int));
  m->_held += dev_bytes_(m->_flip.byte_size());
  return m;
}

MetalRtmw::~MetalRtmw() = default;

bool
MetalRtmw::load_weights_(std::string* err)
{
  WeightSet& w = *_ws;
  for (const auto& [n, s] : _cfg.conv) {
    Conv cv;
    cv.shape = s;
    if (!fold_(w, _mc, n, s, &cv.w, &cv.b)) {
      if (err != nullptr) {
        *err = fmt("rtmw: the conv '{}' did not load", n)();
      }
      return false;
    }
    _held += dev_bytes_(cv.w.byte_size()) + dev_bytes_(cv.b.byte_size());
    _conv[n] = std::move(cv);
  }
  bool ok = true;
  auto f = [&](const std::string& n) {
    SharedBuffer b = f32_entry_(w, _mc, n);
    if (b.empty()) {
      if (ok && err != nullptr) {
        *err = fmt("rtmw: the tensor '{}' did not load", n)();
      }
      ok = false;
      return b;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  for (const std::string& l : _cfg.attention) {
    Attn a;
    a.w = f(l + ".attention.fc.weight");
    a.b = f(l + ".attention.fc.bias");
    _attn[l] = std::move(a);
  }
  _mlp1 = f("head.mlp.1.weight");
  _mlp2 = f("head.mlp2.1.weight");
  _uv = f("head.gau.uv.weight");
  _o = f("head.gau.o.weight");
  _gamma = f("head.gau.gamma");
  _beta = f("head.gau.beta");
  _rs = f("head.gau.res_scale.scale");
  _clsx = f("head.cls_x.weight");
  _clsy = f("head.cls_y.weight");
  if (!ok) { return false; }
  bool sok = true;
  _cfg.g_mlp = scalar_(w, _mc, "head.mlp.0.g", &sok);
  _cfg.g_mlp2 = scalar_(w, _mc, "head.mlp2.0.g", &sok);
  _cfg.g_gau = scalar_(w, _mc, "head.gau.ln.g", &sok);
  if (!sok) {
    if (err != nullptr) { *err = "rtmw: a ScaleNorm's g did not load"; }
    return false;
  }
  return true;
}

// ---- the forward ------------------------------------------------------------

bool
MetalRtmw::ensure_(SharedBuffer* b, std::uint64_t bytes, std::string* err)
{
  if (!b->empty() && b->byte_size() >= bytes) { return true; }
  *b = SharedBuffer{};
  *b = _mc->make_shared_buffer((std::size_t)dev_bytes_(bytes));
  if (b->empty()) {
    if (err != nullptr) { *err = "rtmw: out of GPU memory"; }
    return false;
  }
  return true;
}

void
MetalRtmw::release_scratch()
{
  _arena = SharedBuffer{};
  _pic = SharedBuffer{};
}

bool
MetalRtmw::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) { *err = fmt("rtmw: {} failed: {}", what, ge)(); }
    return false;
  }
  return true;
}

bool
MetalRtmw::estimate(const std::uint8_t* rgb, int w, int h, std::size_t row,
                    const std::vector<Person>& persons,
                    std::vector<float>* out, std::string* err, Probe* probe)
{
  out->clear();
  if (persons.empty()) { return true; }
  if (w <= 0 || h <= 0 || row < (std::size_t)w) {
    if (err != nullptr) { *err = "rtmw: a bad picture"; }
    return false;
  }
  // The picture, compacted.
  const std::uint64_t plane = (std::uint64_t)w * h;
  if (!ensure_(&_pic, 3u * plane, err)) { return false; }
  auto* pd = static_cast<std::uint8_t*>(_pic.contents());
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < h; ++y) {
      std::memcpy(pd + c * plane + (std::uint64_t)y * w,
                  rgb + ((std::size_t)c * h + y) * row, (std::size_t)w);
    }
  }
  _pic_w = w;
  _pic_h = h;
  const int K = _cfg.keypoints;
  const int B = probe != nullptr ? 1 : _cfg.batch;
  for (std::size_t p0 = 0; p0 < persons.size(); p0 += (std::size_t)B) {
    const int n = (int)std::min<std::size_t>((std::size_t)B,
                                             persons.size() - p0);
    Graph plan(_cfg, nullptr, nullptr, n, probe != nullptr);
    plan.run();
    if (!ensure_(&_arena, plan.peak, err)) { return false; }
    auto* a = static_cast<std::uint8_t*>(_arena.contents());
    auto* mv = reinterpret_cast<float*>(a + plan.minv_off);
    auto* cs = reinterpret_cast<float*>(a + plan.cs_off);
    for (int i = 0; i < n; ++i) {
      const Person& pr = persons[p0 + (std::size_t)i];
      std::memcpy(mv + 6 * i, pr.minv, sizeof(pr.minv));
      cs[4 * i + 0] = pr.center[0];
      cs[4 * i + 1] = pr.center[1];
      cs[4 * i + 2] = pr.scale[0];
      cs[4 * i + 3] = pr.scale[1];
    }
    _flops.begin();
    Graph g(_cfg, this, nullptr, n, probe != nullptr);
    {
      ComputeEncoder enc = _stream.begin_compute();
      g.enc = &enc;
      g.run();
    }
    if (!commit_("a forward", err)) { return false; }
    if (Graph::profiling_()) {
      auto& pr = Graph::prof_();
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (const auto& [k, e] : pr) {
        v.push_back({e.first, k});
        tot += e.first;
      }
      std::sort(v.rbegin(), v.rend());
      std::fprintf(stderr, "[rtmw] profile, %d a forward: %.2f ms\n", n,
                   1e3 * tot);
      for (std::size_t i = 0; i < v.size() && i < 24; ++i) {
        std::fprintf(stderr, "[rtmw]   %7.3f ms x%-3d %s\n",
                     1e3 * v[i].first, pr[v[i].second].second,
                     v[i].second.c_str());
      }
      pr.clear();
    }
    const auto* o = reinterpret_cast<const float*>(a + g.out_off);
    out->insert(out->end(), o, o + (std::size_t)n * K * 3);
    if (probe == nullptr) { continue; }
    // Person 0's tensors, channel-major.
    for (const auto& [name, t] : g.probe_t) {
      std::vector<float>& v = probe->t[name];
      v.resize((std::size_t)t.C * t.H * t.W);
      const auto* s = reinterpret_cast<const std::uint16_t*>(a + t.off);
      for (int y = 0; y < t.H; ++y) {
        for (int x = 0; x < t.W; ++x) {
          for (int ch = 0; ch < t.C; ++ch) {
            v[((std::size_t)ch * t.H + y) * t.W + x] = relayvsr::from_f16(
                s[((std::size_t)y * t.W + x) * t.cs + t.co + ch]);
          }
        }
      }
      probe->shape[name] = {t.C, t.H, t.W};
    }
    for (const auto& [name, f] : g.probe_f) {
      const auto* s = reinterpret_cast<const float*>(a + f[0]);
      probe->t[name].assign(s, s + f[1] * f[2]);
      probe->shape[name] = {(int)f[1], (int)f[2]};
    }
    const int sx = _cfg.simcc_x, sy = _cfg.simcc_y;
    const auto* av = reinterpret_cast<const float*>(a + g.avg_off);
    std::vector<float>& ax = probe->t["avg_x"];
    std::vector<float>& ay = probe->t["avg_y"];
    ax.resize((std::size_t)K * sx);
    ay.resize((std::size_t)K * sy);
    for (int k = 0; k < K; ++k) {
      std::memcpy(&ax[(std::size_t)k * sx], av + (std::size_t)k * (sx + sy),
                  (std::size_t)sx * 4u);
      std::memcpy(&ay[(std::size_t)k * sy],
                  av + (std::size_t)k * (sx + sy) + sx, (std::size_t)sy * 4u);
    }
    probe->shape["avg_x"] = {K, sx};
    probe->shape["avg_y"] = {K, sy};
    const auto* cr = a + g.crop_off;
    probe->crop.assign(cr, cr + (std::size_t)3 * _cfg.in_w * _cfg.in_h);
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
