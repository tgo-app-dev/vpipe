#include "generative-models/trellis2/trellis2-pipeline.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/pil-resize.h"
#include "generative-models/pixal3d/metal-pixal3d-condition.h"
#include "generative-models/shared/torch-randn.h"
#include "generative-models/trellis2/metal-dinov3.h"
#include "generative-models/trellis2/metal-trellis2-decoder.h"
#include "generative-models/trellis2/metal-trellis2-dit.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using namespace trellis2;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

FlexData
get_(const FlexData& o, std::string_view k)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return FlexData(); }
  return o.as_object().at(k);
}

std::vector<float>
floats_(const FlexData& a)
{
  std::vector<float> v;
  if (!a.is_array()) { return v; }
  for (const auto& e : a.as_array()) { v.push_back((float)e.as_real(0)); }
  return v;
}

constexpr const char* kSsFlow = "ss_flow_img_dit_1_3B_64_bf16";
constexpr const char* kShape512 = "slat_flow_img2shape_dit_1_3B_512_bf16";
constexpr const char* kShape1024 = "slat_flow_img2shape_dit_1_3B_1024_bf16";
constexpr const char* kTex512 = "slat_flow_imgshape2tex_dit_1_3B_512_bf16";
constexpr const char* kTex1024 = "slat_flow_imgshape2tex_dit_1_3B_1024_bf16";
constexpr const char* kShapeDec = "shape_dec_next_dc_f16c32_fp16";
constexpr const char* kTexDec = "tex_dec_next_dc_f16c32_fp16";
constexpr const char* kSsDec = "ss_dec_conv3d_16l8_fp16";
constexpr const char* kDino = "dinov3-vitl16-pretrain-lvd1689m";
constexpr const char* kNaf = "naf_release.pth";

std::string
ckpt_(const std::string& root, const char* name)
{
  return (fs::path(root) / "ckpts" / (std::string(name) + ".safetensors"))
      .string();
}

// Python's round(): halves to even.
long
pyround_(double v)
{
  return (long)std::nearbyint(v);
}

}  // namespace

bool
Trellis2::is_pixal3d(const std::string& root)
{
  std::error_code ec;
  return fs::exists(fs::path(root) / "pipeline_mv.json", ec);
}

const char*
Trellis2::name_(int which, bool cascade) const
{
  // Pixal3D's are TRELLIS.2's names with _mv; it has no texture at 512.
  static const char* const kT2[] = {kSsFlow, kShape512, kShape1024,
                                    kTex1024, kTex512};
  static const char* const kMv[] = {
      "ss_flow_img_dit_1_3B_64_bf16_mv",
      "slat_flow_img2shape_dit_1_3B_512_bf16_mv",
      "slat_flow_img2shape_dit_1_3B_1024_bf16_mv",
      "slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv",
      "slat_flow_imgshape2tex_dit_1_3B_1024_bf16_mv"};
  const int k = which == 3 && !cascade ? 4 : which;
  return _paths.pixal3d ? kMv[k] : kT2[k];
}

bool
Trellis2::resolve(const std::string& root, const std::string& ss_dec,
                  const std::string& dino, Paths* out, std::string* err,
                  const std::string& naf)
{
  Paths p;
  p.root = root;
  p.pixal3d = is_pixal3d(root);
  if (!p.pixal3d && !fs::exists(fs::path(root) / "pipeline.json")) {
    return fail_(err, fmt("trellis2: no pipeline.json in {}", root)());
  }
  // The models tree: <models>/microsoft/TRELLIS.2-4B.
  const fs::path models = fs::path(root).lexically_normal().parent_path()
                              .parent_path();
  if (!ss_dec.empty()) {
    p.ss_dec = fs::is_directory(ss_dec) ? ckpt_(ss_dec, kSsDec) : ss_dec;
  } else if (p.pixal3d && fs::exists(ckpt_(root, kSsDec))) {
    p.ss_dec = ckpt_(root, kSsDec);   // Pixal3D ships its own
  } else {
    p.ss_dec = ckpt_((models / "microsoft" / "TRELLIS-image-large").string(),
                     kSsDec);
  }
  if (p.pixal3d) {
    p.naf = !naf.empty() ? naf : (models / "valeoai" / "NAF").string();
    if (fs::is_directory(p.naf)) { p.naf = (fs::path(p.naf) / kNaf).string(); }
    if (!fs::exists(p.naf)) {
      return fail_(err, fmt("pixal3d: NAF's weights {} are not there "
                            "(valeoai/NAF's {}; name them with naf)", p.naf,
                            kNaf)());
    }
  }
  p.dino = !dino.empty() ? dino
                         : (models / "facebook" / kDino).string();
  if (!fs::exists(p.ss_dec)) {
    return fail_(err, fmt("trellis2: the sparse-structure decoder {} is "
                          "not there (microsoft/TRELLIS-image-large's "
                          "ckpts/{}; name it with ss_decoder)", p.ss_dec,
                          kSsDec)());
  }
  if (!fs::exists(fs::path(p.dino) / "config.json")) {
    return fail_(err, fmt("trellis2: the image encoder {} is not there "
                          "(facebook/{}, gated on Hugging Face; name it "
                          "with image_encoder)", p.dino, kDino)());
  }
  Trellis2 probe;
  probe._paths = p;
  for (const char* n : {probe.name_(0, true), probe.name_(1, true),
                        probe.name_(2, true), probe.name_(3, true), kShapeDec,
                        kTexDec}) {
    if (!fs::exists(ckpt_(root, n))) {
      return fail_(err, fmt("trellis2: {} lacks ckpts/{}.safetensors", root,
                            n)());
    }
  }
  *out = p;
  return true;
}

bool
Trellis2::read_pipeline(const std::string& root, Options* o,
                        std::vector<float>* sm, std::vector<float>* ss,
                        std::vector<float>* tm, std::vector<float>* ts,
                        std::string* err)
{
  const char* file = is_pixal3d(root) ? "pipeline_mv.json" : "pipeline.json";
  std::ifstream f(fs::path(root) / file);
  if (!f) { return fail_(err, fmt("trellis2: no {}", file)()); }
  std::stringstream s;
  s << f.rdbuf();
  const FlexData a = get_(FlexData::from_json(s.str()), "args");
  const std::string dp(get_(a, "default_pipeline_type").as_string(""));
  if (!dp.empty()) { o->pipeline = dp; }
  auto stage = [&](const char* k, Stage* st) {
    const FlexData sm2 = get_(a, k);
    const FlexData p = get_(sm2, "params");
    st->steps = (int)get_(p, "steps").as_int(12);
    st->guide.strength = (float)get_(p, "guidance_strength").as_real(1.0);
    st->guide.rescale = (float)get_(p, "guidance_rescale").as_real(0.0);
    const std::vector<float> iv = floats_(get_(p, "guidance_interval"));
    if (iv.size() == 2) {
      st->guide.lo = iv[0];
      st->guide.hi = iv[1];
    }
    st->rescale_t = get_(p, "rescale_t").as_real(1.0);
    st->guide.sigma_min =
        (float)get_(get_(sm2, "args"), "sigma_min").as_real(1e-5);
    return get_(sm2, "name").as_string("") ==
           "FlowEulerGuidanceIntervalSampler";
  };
  if (!stage("sparse_structure_sampler", &o->ss) ||
      !stage("shape_slat_sampler", &o->shape) ||
      !stage("tex_slat_sampler", &o->tex)) {
    return fail_(err, "trellis2: pipeline.json names a sampler this port "
                      "does not run");
  }
  *sm = floats_(get_(get_(a, "shape_slat_normalization"), "mean"));
  *ss = floats_(get_(get_(a, "shape_slat_normalization"), "std"));
  *tm = floats_(get_(get_(a, "tex_slat_normalization"), "mean"));
  *ts = floats_(get_(get_(a, "tex_slat_normalization"), "std"));
  if (sm->size() != 32 || ss->size() != 32 || tm->size() != 32 ||
      ts->size() != 32) {
    return fail_(err, "trellis2: pipeline.json's normalizations are not "
                      "32 wide");
  }
  return true;
}

Trellis2::~Trellis2() = default;

std::unique_ptr<Trellis2>
Trellis2::open(const Paths& paths, metal_compute::MetalCompute* mc,
               const SessionContextIntf* session, std::string* err)
{
  std::unique_ptr<Trellis2> t(new Trellis2());
  t->_paths = paths;
  t->_mc = mc;
  t->_session = session;
  if (!read_pipeline(paths.root, &t->_defaults, &t->_sm, &t->_ss, &t->_tm,
                     &t->_ts, err)) {
    return nullptr;
  }
  return t;
}

const Trellis2::Options&
Trellis2::defaults() const
{
  return _defaults;
}

std::unique_ptr<MetalTrellis2Dit>
Trellis2::dit_(const std::string& name, const Options& o, std::string* err)
{
  const std::string file = ckpt_(_paths.root, name.c_str());
  MetalTrellis2Dit::Config cfg;
  if (!MetalTrellis2Dit::config_from_file(file, &cfg, err)) { return {}; }
  cfg.sage = o.sage;
  cfg.i8_tier = o.i8_tier;
  cfg.autotune = o.autotune;
  return MetalTrellis2Dit::load(open_weight_set(file, _session), _mc, cfg,
                                err);
}

std::unique_ptr<MetalTrellis2Decoder>
Trellis2::dec_(const std::string& file, std::string* err)
{
  MetalTrellis2Decoder::Config cfg;
  if (!MetalTrellis2Decoder::config_from_file(file, &cfg, err)) { return {}; }
  return MetalTrellis2Decoder::load(open_weight_set(file, _session), _mc, cfg,
                                    err);
}

bool
Trellis2::preprocess(const std::uint8_t* rgba, int h, int w,
                     std::vector<std::uint8_t>* rgb, int* side,
                     std::string* err)
{
  const std::size_t hw = (std::size_t)h * w;
  bool any = false;
  for (std::size_t i = 0; i < hw && !any; ++i) {
    any = rgba[3 * hw + i] != 255;
  }
  if (!any) {
    return fail_(err, "trellis2: the picture has no transparency -- the "
                      "object must be cut out (an alpha channel or a mask); "
                      "background removal is not part of this port");
  }
  // Larger than 1024: Lanczos to int(w * s) x int(h * s), as PIL does.
  std::vector<std::uint8_t> small;
  const std::uint8_t* src = rgba;
  const double scale = std::min(1.0, 1024.0 / std::max(w, h));
  if (scale < 1.0) {
    const int nw = (int)(w * scale), nh = (int)(h * scale);
    // Pillow resizes RGBA through RGBa: premultiplied (MULDIV255), then
    // back (255 x / a, floored; alpha 0 or 255 copied).
    std::vector<std::uint8_t> pm(rgba, rgba + 4 * hw);
    for (std::size_t i = 0; i < hw; ++i) {
      const unsigned a = pm[3 * hw + i];
      for (int c = 0; c < 3; ++c) {
        const unsigned t = pm[(std::size_t)c * hw + i] * a + 128;
        pm[(std::size_t)c * hw + i] = (std::uint8_t)((t + (t >> 8)) >> 8);
      }
    }
    small.resize((std::size_t)4 * nw * nh);
    pil_resize_u8(pm.data(), 4, h, w, small.data(), nh, nw,
                  PilFilter::kLanczos);
    const std::size_t sn = (std::size_t)nw * nh;
    for (std::size_t i = 0; i < sn; ++i) {
      const unsigned a = small[3 * sn + i];
      if (a == 0 || a == 255) { continue; }
      for (int c = 0; c < 3; ++c) {
        std::uint8_t& v = small[(std::size_t)c * sn + i];
        v = (std::uint8_t)std::min(255u, 255u * v / a);
      }
    }
    src = small.data();
    w = nw;
    h = nh;
  }
  const std::size_t n = (std::size_t)h * w;
  int x0 = w, y0 = h, x1 = -1, y1 = -1;
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      // alpha > 0.8 * 255 (204.0): 205 and up
      if (src[3 * n + (std::size_t)y * w + x] > 204) {
        x0 = std::min(x0, x); x1 = std::max(x1, x);
        y0 = std::min(y0, y); y1 = std::max(y1, y);
      }
    }
  }
  if (x1 < 0) {
    return fail_(err, "trellis2: no pixel of the picture is opaque enough "
                      "(alpha over 80%)");
  }
  const double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0;
  const int size = std::max(x1 - x0, y1 - y0);
  const long bx0 = pyround_(cx - size / 2), by0 = pyround_(cy - size / 2);
  const long bx1 = pyround_(cx + size / 2), by1 = pyround_(cy + size / 2);
  const int sw = (int)(bx1 - bx0), sh = (int)(by1 - by0);
  if (sw <= 0 || sh != sw) {
    return fail_(err, "trellis2: the object is a single pixel");
  }
  // PIL's crop (zeros outside), then rgb * alpha as the reference rounds
  // it: float32 (x / 255) * (a / 255) * 255, truncated.
  rgb->assign((std::size_t)3 * sw * sh, 0);
  for (int y = 0; y < sh; ++y) {
    const long sy = by0 + y;
    if (sy < 0 || sy >= h) { continue; }
    for (int x = 0; x < sw; ++x) {
      const long sx = bx0 + x;
      if (sx < 0 || sx >= w) { continue; }
      const std::size_t at = (std::size_t)sy * w + sx;
      const float a = (float)src[3 * n + at] / 255.0f;
      for (int c = 0; c < 3; ++c) {
        const float v = (float)src[(std::size_t)c * n + at] / 255.0f;
        (*rgb)[((std::size_t)c * sh + y) * sw + x] =
            (std::uint8_t)(v * a * 255.0f);
      }
    }
  }
  *side = sw;   // the box is square: both ends round alike
  return true;
}

std::vector<float>
Trellis2::dino_pixels(const std::vector<std::uint8_t>& rgb, int side,
                      int size)
{
  std::vector<std::uint8_t> r((std::size_t)3 * size * size);
  pil_resize_u8(rgb.data(), 3, side, side, r.data(), size, size,
                PilFilter::kLanczos);
  static const float kMean[3] = {0.485f, 0.456f, 0.406f};
  static const float kStd[3] = {0.229f, 0.224f, 0.225f};
  std::vector<float> px(r.size());
  const std::size_t n = (std::size_t)size * size;
  for (int c = 0; c < 3; ++c) {
    for (std::size_t i = 0; i < n; ++i) {
      px[(std::size_t)c * n + i] =
          ((float)r[(std::size_t)c * n + i] / 255.0f - kMean[c]) / kStd[c];
    }
  }
  return px;
}

bool
Trellis2::flow_(MetalTrellis2Dit& m, const Stage& st,
                const std::vector<std::int32_t>& xyz, std::vector<float>* x,
                const std::vector<float>* concat, int in_ch,
                const std::function<bool()>& stop, double p0, double p1,
                const char* what,
                const std::function<void(double, const char*)>& progress,
                std::string* err)
{
  const std::size_t n = xyz.size() / 3;
  const int oc = m.config().out_ch;
  const std::vector<double> t = schedule(st.steps, st.rescale_t);
  std::vector<float> in, vp, vn;
  for (int i = 0; i < st.steps; ++i) {
    if (stop && stop()) {
      if (err != nullptr) { err->clear(); }
      return false;
    }
    const double ti = t[(std::size_t)i], tp = t[(std::size_t)i + 1];
    const std::vector<float>* xin = x;
    if (concat != nullptr) {
      // [noise | the shape latent] a row.
      const int cc = in_ch - oc;
      in.resize(n * (std::size_t)in_ch);
      for (std::size_t r = 0; r < n; ++r) {
        std::copy(x->begin() + r * oc, x->begin() + (r + 1) * oc,
                  in.begin() + r * in_ch);
        std::copy(concat->begin() + r * cc, concat->begin() + (r + 1) * cc,
                  in.begin() + r * in_ch + oc);
      }
      xin = &in;
    }
    if (!m.forward(*xin, xyz, ti, false, &vp, err)) { return false; }
    if (st.guide.active(ti)) {
      if (!m.forward(*xin, xyz, ti, true, &vn, err)) { return false; }
      // A sparse latent's std is the population's (SparseTensor.std).
      guide(st.guide, ti, x->data(), vp.data(), vn.data(), vp.size(),
            m.config().res > 16);
    }
    euler_step(x->data(), vp.data(), ti, tp, x->size());
    if (progress) {
      progress(p0 + (p1 - p0) * (i + 1) / st.steps, what);
    }
  }
  _flops += m.flops_counted();
  return true;
}

bool
Trellis2::run(const std::uint8_t* rgba, int h, int w, const Options& o,
              Result* out, std::string* err,
              const std::function<void(double, const char*)>& progress,
              const std::function<bool()>& stop)
{
  if (_paths.pixal3d) {
    return fail_(err, "pixal3d: this model takes posed views, not one "
                      "picture");
  }
  const bool cascade = o.pipeline == "1024_cascade";
  if (!cascade && o.pipeline != "512") {
    return fail_(err, fmt("trellis2: pipeline '{}' is not one this port "
                          "runs (1024_cascade, 512)", o.pipeline)());
  }
  std::vector<std::uint8_t> rgb;
  int side = 0;
  if (!preprocess(rgba, h, w, &rgb, &side, err)) { return false; }
  std::vector<float> c512, c1024;
  auto encode = [&](std::string* e) {
    MetalDinov3::Config dc;
    if (!MetalDinov3::config_from_dir(_paths.dino, &dc, e)) { return false; }
    auto enc = MetalDinov3::load(open_weight_set(_paths.dino, _session), _mc,
                                 dc, e);
    if (enc == nullptr) { return false; }
    if (!enc->features(dino_pixels(rgb, side, 512), 512, &c512, e)) {
      return false;
    }
    if (cascade &&
        !enc->features(dino_pixels(rgb, side, 1024), 1024, &c1024, e)) {
      return false;
    }
    _flops += enc->flops_counted();
    return true;
  };
  auto cond = [&](MetalTrellis2Dit& m, int which,
                  const std::vector<std::int32_t>&, int, std::string* e) {
    const std::vector<float>& c = which >= 2 && cascade ? c1024 : c512;
    return m.set_cond(c, (int)(c.size() / 1024), e);
  };
  return run_(encode, cond, o, out, err, progress, stop);
}

bool
Trellis2::run_views(std::vector<MetalPixal3dCondition::View> views,
                    float mesh_scale, const Options& o, Result* out,
                    std::string* err,
                    const std::function<void(double, const char*)>& progress,
                    const std::function<bool()>& stop)
{
  if (!_paths.pixal3d) {
    return fail_(err, "trellis2: this model takes one picture, not posed "
                      "views (Pixal3D's do)");
  }
  if (o.pipeline != "1024_cascade" && o.pipeline != "1536_cascade") {
    return fail_(err, fmt("pixal3d: pipeline '{}' is not one Pixal3D runs "
                          "(1024_cascade, 1536_cascade)", o.pipeline)());
  }
  auto pc = MetalPixal3dCondition::load(open_weight_set(_paths.naf, _session),
                                        _mc, err);
  if (pc == nullptr) { return false; }
  if (!pc->set_views(std::move(views), mesh_scale, err)) { return false; }
  double pc_seen = 0;
  auto encode = [&](std::string* e) {
    MetalDinov3::Config dc;
    if (!MetalDinov3::config_from_dir(_paths.dino, &dc, e)) { return false; }
    auto enc = MetalDinov3::load(open_weight_set(_paths.dino, _session), _mc,
                                 dc, e);
    if (enc == nullptr) { return false; }
    if (!pc->encode(*enc, 512, e) || !pc->encode(*enc, 1024, e)) {
      return false;
    }
    _flops += enc->flops_counted();
    return true;
  };
  // DinoV3ProjMultiViewFeatureExtractor's four: the structure at 512 on
  // its 16^3 grid without NAF; the shape at 512 on 32^3, NAF to 512; the
  // shape at the cascade's resolution at 1024, NAF to 512; the texture
  // there, NAF to 1024.
  auto cond = [&](MetalTrellis2Dit& m, int which,
                  const std::vector<std::int32_t>& xyz, int grid,
                  std::string* e) {
    static const int kSize[] = {512, 512, 1024, 1024};
    static const int kNaf[] = {0, 512, 512, 1024};
    std::vector<float> g, pj;
    if (!pc->condition(kSize[which], grid, kNaf[which], xyz, &g, &pj, e)) {
      return false;
    }
    _flops += pc->flops_counted() - pc_seen;
    pc_seen = pc->flops_counted();
    return m.set_cond(g, 5, e) &&
           m.set_proj(pj, (int)(xyz.size() / 3), e);
  };
  return run_(encode, cond, o, out, err, progress, stop);
}

bool
Trellis2::run_(const std::function<bool(std::string*)>& encode,
               const CondFn& cond, const Options& o, Result* out,
               std::string* err,
               const std::function<void(double, const char*)>& progress,
               const std::function<bool()>& stop)
{
  _flops = 0;
  const bool cascade = o.pipeline != "512";
  auto say = [&](double f, const char* what) {
    if (progress) { progress(f, what); }
  };
  // PROGRESS: each phase's share of the bar is its share of the time,
  // measured on the M4 Pro (the boar and the tank, ~16-18k tokens at 1024:
  // encode 3%, structure 7%, shape at 512 6%, at 1024 46%, texture 29%,
  // decode 9%); a 512 run's two flows are alike. Steps report inside.
  enum P { pEnc, pStruct, pShape512, pShape1024, pTexture, pDecode, pN };
  double wt[pN] = {3, 7, cascade ? 6.0 : 20.0, cascade ? 46.0 : 0.0,
                   o.texture ? (cascade ? 29.0 : 20.0) : 0.0,
                   o.texture ? (cascade ? 9.0 : 5.0) : (cascade ? 5.0 : 3.0)};
  double band[pN + 1] = {0};
  for (int k = 0; k < pN; ++k) { band[k + 1] = band[k] + wt[k]; }
  for (int k = 0; k <= pN; ++k) { band[k] /= band[pN]; }
  out->phases.clear();
  using clk = std::chrono::steady_clock;
  clk::time_point ph_t0 = clk::now();
  double ph_f0 = 0;
  const char* ph_name = nullptr;
  auto phase = [&](const char* name) {
    const auto now = clk::now();
    if (ph_name != nullptr) {
      out->phases.push_back(
          {ph_name, std::chrono::duration<double>(now - ph_t0).count(),
           _flops - ph_f0});
    }
    ph_name = name;
    ph_t0 = now;
    ph_f0 = _flops;
  };
  auto stopped = [&]() {
    if (stop && stop()) {
      if (err != nullptr) { err->clear(); }
      return true;
    }
    return false;
  };
  // ---- the condition -----------------------------------------------------
  phase("encode");
  say(band[pEnc], _paths.pixal3d ? "encoding the views"
                                 : "encoding the picture");
  if (!encode(err)) { return false; }
  if (stopped()) { return false; }
  phase("structure");
  TorchCpuRandn rng(o.seed);
  auto count = [&](const MetalTrellis2Dit& m) {
    out->i8_gemms += m.i8_gemms();
    out->sage_qk += m.sage_calls(1);
    out->sage_pv8 += m.sage_calls(2);
  };
  // ---- the sparse structure ----------------------------------------------
  std::vector<std::int32_t> coords;
  {
    auto ss = dit_(name_(0, cascade), o, err);
    if (ss == nullptr) { return false; }
    const int R = ss->config().res, C = ss->config().in_ch;
    const std::size_t V = (std::size_t)R * R * R;
    std::vector<float> nz = rng.randn(V * C);   // [C, R, R, R]
    std::vector<float> x(V * C);
    for (std::size_t v = 0; v < V; ++v) {
      for (int c = 0; c < C; ++c) { x[v * C + c] = nz[c * V + v]; }
    }
    const std::vector<std::int32_t> grid = dense_grid(R);
    if (!cond(*ss, 0, grid, R, err)) { return false; }
    say(band[pStruct], "sampling the structure");
    if (!flow_(*ss, o.ss, grid, &x, nullptr, C, stop,
               band[pStruct],
               band[pStruct] + 0.9 * (band[pStruct + 1] - band[pStruct]),
               "sampling the structure", progress, err)) {
      return false;
    }
    count(*ss);
    ss.reset();
    auto dec = dec_(_paths.ss_dec, err);
    if (dec == nullptr) { return false; }
    std::vector<float> z(V * C), logits;
    for (std::size_t v = 0; v < V; ++v) {
      for (int c = 0; c < C; ++c) { z[c * V + v] = x[v * C + c]; }
    }
    if (!dec->decode_ss(z, &logits, err)) { return false; }
    _flops += dec->flops_counted();
    out->nax_convs += dec->nax_convs();
    // 64^3 pooled to the shape model's 32^3.
    coords = occupied(logits.data(), 64, 2);
  }
  if (coords.empty()) {
    return fail_(err, "trellis2: the sparse structure came out empty");
  }
  phase("shape512");
  say(band[pShape512], cascade ? "sampling the shape at 512"
                               : "sampling the shape");
  // ---- the shape latent --------------------------------------------------
  auto shape_stage = [&](int which, int grid,
                         const std::vector<std::int32_t>& xyz, double p0,
                         double p1, const char* what, std::vector<float>* lat) {
    auto m = dit_(name_(which, cascade), o, err);
    if (m == nullptr) { return false; }
    *lat = rng.randn(xyz.size() / 3 * (std::size_t)m->config().in_ch);
    if (!cond(*m, which, xyz, grid, err)) { return false; }
    if (!flow_(*m, o.shape, xyz, lat, nullptr, m->config().in_ch, stop, p0,
               p1, what, progress, err)) {
      return false;
    }
    count(*m);
    for (std::size_t r = 0; r < lat->size() / 32; ++r) {
      for (int c = 0; c < 32; ++c) {
        float& v = (*lat)[r * 32 + c];
        v = v * _ss[(std::size_t)c] + _sm[(std::size_t)c];
      }
    }
    return true;
  };
  std::vector<float> shape;
  // (In the cascade the 512 stage's last tenth is its decoder's upsample.)
  const double s512_hi =
      cascade ? band[pShape512] + 0.85 * (band[pShape512 + 1] -
                                          band[pShape512])
              : band[pShape512 + 1];
  if (!shape_stage(1, 32, coords, band[pShape512], s512_hi,
                   cascade ? "sampling the shape at 512"
                           : "sampling the shape",
                   &shape)) {
    return false;
  }
  auto sdec = dec_(ckpt_(_paths.root, kShapeDec), err);
  if (sdec == nullptr) { return false; }
  int res = 512;
  std::string hr_what;
  double sdec_seen = 0;   // the shape decoder's FLOPs already added
  if (cascade) {
    say(s512_hi, "upsampling the shape's structure");
    MetalTrellis2Decoder::Result up;
    if (!sdec->decode(coords, shape, nullptr, 4, &up, err)) { return false; }
    sdec_seen = sdec->flops_counted();
    _flops += sdec_seen;
    if (stopped()) { return false; }
    // TRELLIS.2: quantized to the 1024 stage's 64^3 grid, (c + 0.5) /
    // 512 * 64 in f32, truncated, unique in lexicographic order (torch's
    // unique). (Its reference steps the grid down past max_tokens only
    // for its 1536 cascade: at 1024 its loop breaks on the first pass.)
    // Pixal3D: to resolution / 16, (c + 0.5) / 512 * (grid - 1) in f32
    // rounded half to even, the resolution stepped down by 128 while the
    // structure holds max_tokens or more (never under 1024).
    int hr = o.pipeline == "1536_cascade" ? 1536 : 1024;
    std::vector<std::int32_t> q;
    for (;;) {
      q = cascade_coords(up.xyz, hr, _paths.pixal3d);
      if (!_paths.pixal3d || (int)(q.size() / 3) < o.max_tokens ||
          hr == 1024) {
        break;
      }
      hr -= 128;
    }
    res = hr;
    coords.swap(q);
    phase("shape1024");
    hr_what = fmt("sampling the shape at {}", hr)();
    say(band[pShape1024], hr_what.c_str());
    if (!shape_stage(2, hr / 16, coords, band[pShape1024],
                     band[pShape1024 + 1], hr_what.c_str(), &shape)) {
      return false;
    }
  }
  out->tokens = coords.size() / 3;
  if (o.structure) { o.structure(out->tokens); }
  // ---- the texture latent ------------------------------------------------
  std::vector<float> tex;
  if (o.texture) {
    phase("texture");
    say(band[pTexture], "sampling the texture");
    auto m = dit_(name_(3, cascade), o, err);
    if (m == nullptr) { return false; }
    const int oc = m->config().out_ch;
    std::vector<float> norm(shape.size());
    for (std::size_t r = 0; r < shape.size() / 32; ++r) {
      for (int c = 0; c < 32; ++c) {
        norm[r * 32 + c] = (shape[r * 32 + c] - _sm[(std::size_t)c]) /
                           _ss[(std::size_t)c];
      }
    }
    tex = rng.randn(coords.size() / 3 * (std::size_t)oc);
    if (!cond(*m, 3, coords, res / 16, err)) { return false; }
    if (!flow_(*m, o.tex, coords, &tex, &norm, m->config().in_ch, stop,
               band[pTexture], band[pTexture + 1], "sampling the texture",
               progress, err)) {
      return false;
    }
    count(*m);
    for (std::size_t r = 0; r < tex.size() / 32; ++r) {
      for (int c = 0; c < 32; ++c) {
        float& v = tex[r * 32 + c];
        v = v * _ts[(std::size_t)c] + _tm[(std::size_t)c];
      }
    }
  }
  // ---- decode ------------------------------------------------------------
  if (stopped()) { return false; }
  phase("decode");
  const double dmid =
      o.texture ? 0.5 * (band[pDecode] + band[pDecode + 1]) : band[pN];
  say(band[pDecode], "decoding the shape");
  MetalTrellis2Decoder::Result sr;
  if (!sdec->decode(coords, shape, nullptr, 0, &sr, err)) { return false; }
  _flops += sdec->flops_counted() - sdec_seen;
  out->nax_convs += sdec->nax_convs();
  sdec.reset();
  const int grid = res;
  out->mesh = dual_grid_mesh(sr.xyz, sr.feats.data(), grid);
  out->resolution = grid;
  out->attrs.clear();
  if (o.texture) {
    say(dmid, "decoding the texture");
    auto tdec = dec_(ckpt_(_paths.root, kTexDec), err);
    if (tdec == nullptr) { return false; }
    MetalTrellis2Decoder::Result tr;
    if (!tdec->decode(coords, tex, &sr.subs, 0, &tr, err)) { return false; }
    _flops += tdec->flops_counted();
    out->nax_convs += tdec->nax_convs();
    if (tr.xyz != sr.xyz) {
      return fail_(err, "trellis2: the texture voxels are not the shape's");
    }
    out->attrs.resize(tr.feats.size());
    for (std::size_t i = 0; i < tr.feats.size(); ++i) {
      out->attrs[i] = std::clamp(tr.feats[i] * 0.5f + 0.5f, 0.0f, 1.0f);
    }
  }
  // Vertices no face uses go, their attributes with them.
  std::vector<std::uint32_t> kept;
  compact(&out->mesh, &kept);
  if (!out->attrs.empty()) {
    if (o.keep_volume) {
      out->voxel_xyz = sr.xyz;
      out->voxel_attrs = out->attrs;
    }
    std::vector<float> a(kept.size() * 6);
    for (std::size_t i = 0; i < kept.size(); ++i) {
      std::copy(out->attrs.begin() + kept[i] * 6,
                out->attrs.begin() + kept[i] * 6 + 6, a.begin() + i * 6);
    }
    out->attrs.swap(a);
  }
  out->flops = _flops;
  phase(nullptr);
  say(1.0, "done");
  return true;
}

std::vector<std::int32_t>
Trellis2::cascade_coords(const std::vector<std::int32_t>& xyz512, int hr,
                         bool pixal3d)
{
  std::vector<std::array<std::int32_t, 3>> v(xyz512.size() / 3);
  for (std::size_t i = 0; i < v.size(); ++i) {
    for (int d = 0; d < 3; ++d) {
      const float c = ((float)xyz512[i * 3 + d] + 0.5f) / 512.0f;
      v[i][(std::size_t)d] =
          pixal3d ? (std::int32_t)std::nearbyint(c * (float)(hr / 16 - 1))
                  : (std::int32_t)(c * (float)(hr / 16));
    }
  }
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  std::vector<std::int32_t> q;
  q.reserve(v.size() * 3);
  for (const auto& c : v) { q.insert(q.end(), c.begin(), c.end()); }
  return q;
}

std::uint64_t
Trellis2::run_bytes(std::size_t tokens, bool texture, int i8_tier,
                    bool autotune, int sage, int views)
{
  if (tokens == 0) { tokens = kPlanTokens; }
  // A decoder's weights (f16, the conv taps).
  constexpr std::uint64_t kDec = 950ull << 20;
  // The last level's voxels: four subdivisions of the last stage's tokens,
  // ~340x measured (the boar: 15,896 -> 5,396,846); booked at 400x. A
  // voxel holds ~1 KB in the decode (its features, the norm's copy, the
  // skip and its neighbour map, the level before's 8x conv output), the
  // mesh and its attributes on the host after.
  const std::uint64_t vox = (std::uint64_t)tokens * 400;
  const std::uint64_t decode = (texture ? 2 : 1) * kDec + vox * 1100 +
                               vox * (12 + 24 + 28 + 24);
  // The flows: one model (as its tier holds it), the shape decoder beside
  // it, the condition's keys at 4101 tokens a block, a forward at the
  // tokens with the int8 context's and Sage's scratch.
  MetalTrellis2Dit::Config c;
  c.i8_tier = i8_tier;
  c.autotune = autotune;
  c.sage = sage;
  if (views <= 0) {
    const std::uint64_t flow =
        MetalTrellis2Dit::weight_bytes(c) + kDec +
        MetalTrellis2Dit::cond_bytes(c, 4101) +
        MetalTrellis2Dit::scratch_bytes(c, tokens, 4101);
    return std::max(decode, flow) + (256ull << 20);
  }
  // Pixal3D: the condition is the five global tokens, and each token's
  // feature (2048 wide) beside it; the condition made just before the
  // flow (NAF's maps at 1024, the views' tokens kept, the features handed
  // back) on top of the flow model and the shape decoder.
  c.proj_in = 2048;
  const std::uint64_t flow =
      MetalTrellis2Dit::weight_bytes(c) + kDec +
      MetalTrellis2Dit::cond_bytes(c, 5) +
      MetalTrellis2Dit::scratch_bytes(c, tokens, 5) +
      MetalPixal3dCondition::weight_bytes() +
      MetalPixal3dCondition::scratch_bytes(1024, 1024, tokens) +
      MetalPixal3dCondition::host_bytes(views, tokens);
  return std::max(decode, flow) + (256ull << 20);
}

}  // namespace genai
}  // namespace vpipe
