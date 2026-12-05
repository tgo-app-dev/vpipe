#include "generative-models/quantize/model-quantizer.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "common/fs-scan.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/ui-delegate-intf.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/quantize/affine-quantizer.h"
#include "generative-models/quantize/quant-source.h"
#include "generative-models/quantize/safetensors-writer.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "generative-models/shared/comfy-checkpoint.h"
#include "generative-models/shared/comfy-output-config.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vpipe::genai {

namespace {

// Which source dtypes this quantizer can take. FP32 belongs here: a
// checkpoint that ships full precision (the Wan A14B experts) is the case
// that most NEEDS quantizing, and leaving it out did not refuse the pass
// -- it silently passed every weight through, producing a checkpoint that
// advertised 4-bit and contained none.
inline bool
is_fp_dtype_(const std::string& dt)
{
  return dt == "BF16" || dt == "F16" || dt == "F32";
}

// FP32 -> BF16. BF16 rather than F16 because it keeps FP32's exponent
// range (nothing can overflow on the way in) and its 8-bit mantissa is
// already far finer than the 4- or 8-bit step being quantized to.
inline metal_compute::SharedBuffer
narrow_f32_bf16_(metal_compute::MetalCompute* mc,
                 const metal_compute::SharedBuffer& in, std::size_t n)
{
  metal_compute::SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return out; }
  const auto* s = static_cast<const float*>(in.contents());
  auto* d = static_cast<std::uint16_t*>(out.contents());
  for (std::size_t i = 0; i < n; ++i) {
    std::uint32_t u;
    std::memcpy(&u, &s[i], 4);
    d[i] = (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
  return out;
}

// bf16 [N, K] -> affine w8 group-64 with BF16 scales and biases, the codes
// fit to the rounded pair: the kernel a bf16 model's in-memory w8 build
// runs (affine_quant_rows_w8g64, bf16 library), so a pack written this way
// holds exactly what that model would have built. False on any failure.
bool
quant_rows_bf16_(metal_compute::MetalCompute* mc,
                 const metal_compute::SharedBuffer& in, int N, int K,
                 metal_compute::SharedBuffer& w, metal_compute::SharedBuffer& s,
                 metal_compute::SharedBuffer& b)
{
  if (mc == nullptr || K % 64 != 0 || N <= 0) { return false; }
  metal_compute::ComputeLibrary lib = mc->load_library("affine_dequant_bf16");
  metal_compute::ComputeFunction fn = lib.function("affine_quant_rows_w8g64");
  if (!fn.valid()) { return false; }
  w = mc->make_shared_buffer((std::size_t)N * K);
  s = mc->make_shared_buffer((std::size_t)N * (K / 64) * 2);
  b = mc->make_shared_buffer((std::size_t)N * (K / 64) * 2);
  if (w.empty() || s.empty() || b.empty()) { return false; }
  metal_compute::CommandStream st = mc->make_command_stream();
  {
    metal_compute::ComputeEncoder enc = st.begin_compute();
    const int one = 1, zero = 0;
    enc.set_function(fn);
    enc.set_buffer(0, in);
    enc.set_buffer(1, w);
    enc.set_buffer(2, s);
    enc.set_buffer(3, b);
    enc.set_constant(4, K);
    enc.set_constant(5, N);
    enc.set_constant(6, one);
    enc.set_constant(7, zero);
    enc.dispatch({(unsigned)(K / 64), (unsigned)N, 1}, {32, 8, 1});
  }
  return st.commit().wait_ok();
}

}  // namespace


using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;

std::vector<std::string>
ModelQuantizer::default_quant_linears()
{
  return {"q_proj", "k_proj", "v_proj", "o_proj",
          "gate_proj", "up_proj", "down_proj",
          // Qwen3.5 gated-DeltaNet linears (hybrid layers).
          "in_proj_qkv", "in_proj_a", "in_proj_b", "in_proj_z", "out_proj"};
}

namespace {

// Leaf segment just before a trailing ".weight" (e.g.
// "...self_attn.q_proj.weight" -> "q_proj"). Empty if not a ".weight".
std::string
weight_leaf_(const std::string& name)
{
  static const std::string kSuf = ".weight";
  if (name.size() <= kSuf.size() ||
      name.compare(name.size() - kSuf.size(), kSuf.size(), kSuf) != 0) {
    return {};
  }
  const std::string pfx = name.substr(0, name.size() - kSuf.size());
  const auto dot = pfx.rfind('.');
  return dot == std::string::npos ? pfx : pfx.substr(dot + 1);
}

bool
read_file_(const std::string& path, std::string* out)
{
  std::ifstream in(path, std::ios::binary);
  if (!in) { return false; }
  std::ostringstream ss;
  ss << in.rdbuf();
  *out = ss.str();
  return true;
}

// Written beside it and renamed over it, never truncated in place: an
// output folder laid by hard links (a pipeline's other parts linked from
// its source, a pass rerun into the same output) shares its files'
// inodes with the source, and writing through one rewrites the source.
bool
write_file_(const std::string& path, const std::string& data)
{
  namespace fs = std::filesystem;
  const std::string tmp = path + ".vpipe-tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) { return false; }
    out.write(data.data(), (std::streamsize)data.size());
    if (!out.good()) {
      out.close();
      std::error_code ec;
      fs::remove(tmp, ec);
      return false;
    }
  }
  std::error_code ec;
  fs::rename(tmp, path, ec);
  if (ec) {
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

inline float bf16_to_f32_(std::uint16_t b)
{
  std::uint32_t u = (std::uint32_t)b << 16;
  float f; std::memcpy(&f, &u, 4); return f;
}
inline std::uint16_t f32_to_bf16_(float f)
{
  std::uint32_t x; std::memcpy(&x, &f, 4);
  const std::uint32_t r = x + 0x7fffu + ((x >> 16) & 1u);
  return (std::uint16_t)(r >> 16);
}

// AWQ per-input-channel scale search. Over an alpha grid, builds the protect
// scale s_c = act_c^alpha (normalized to unit mean, clamped) and measures the
// activation-weighted reconstruction error of group-affine-quantizing the
// matrices that share this input (W -> W*diag(s) for inv=false [qkv/gate-up,
// folded into the upstream norm], or W -> W*diag(1/s) for inv=true [down,
// folded into up rows]); picks the alpha minimizing total error. Host f32,
// row-subsampled (stride) for speed. Fills best_s [K].
void
awq_search(const float* act, int K,
           const std::vector<std::pair<const float*, int>>& mats, int bits,
           int group, bool inv, int row_stride, std::vector<float>& best_s)
{
  static const float grid[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};
  const int qmax = (1 << bits) - 1;
  std::vector<float> s((std::size_t)K);
  best_s.assign((std::size_t)K, 1.0f);
  double best = 1e300;
  for (float alpha : grid) {
    double m = 0.0;
    for (int c = 0; c < K; ++c) {
      s[(std::size_t)c] = std::pow(std::max(act[c], 1e-8f), alpha);
      m += s[(std::size_t)c];
    }
    m = (m > 0.0) ? m / K : 1.0;
    for (int c = 0; c < K; ++c) {
      float v = (float)(s[(std::size_t)c] / m);
      s[(std::size_t)c] = std::min(std::max(v, 0.1f), 10.0f);
    }
    double err = 0.0;
    for (const auto& mw : mats) {
      const float* W = mw.first;
      const int N = mw.second;
      for (int n = 0; n < N; n += row_stride) {
        const float* r = W + (std::size_t)n * K;
        for (int g0 = 0; g0 < K; g0 += group) {
          float mn = 1e30f, mx = -1e30f;
          for (int c = g0; c < g0 + group; ++c) {
            const float wp = r[c] * (inv ? 1.0f / s[(std::size_t)c]
                                         : s[(std::size_t)c]);
            mn = std::min(mn, wp); mx = std::max(mx, wp);
          }
          const float sc = (mx - mn) / (float)qmax;
          const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
          for (int c = g0; c < g0 + group; ++c) {
            const float sscl = s[(std::size_t)c];
            const float wp = r[c] * (inv ? 1.0f / sscl : sscl);
            int q = (int)std::lround((wp - mn) * isc);
            q = std::min(std::max(q, 0), qmax);
            const float dq = (float)q * sc + mn;
            const float eff = dq * (inv ? sscl : 1.0f / sscl);
            const float e = (r[c] - eff) * act[c];
            err += (double)e * e;
          }
        }
      }
    }
    if (err < best) { best = err; best_s = s; }
  }
}

// AWQ per-group weight clip (paired with awq_search's scale). For each group,
// pick the clip ratio in `grid` that minimizes the activation-weighted
// group-affine reconstruction error, then shrink the group's values toward the
// group midpoint by that ratio IN PLACE (v -> mid + (v-mid)*c, which saturates
// outliers) -- exactly the kernel's clip form, so the clamped weights quantize
// correctly at clip=1. act = per-input-channel magnitude [K]. Every group is
// searched + applied (no subsample); independent per group.
void
awq_clip_search(float* W, int N, int K, int bits, int group, const float* act)
{
  static const float grid[] = {1.0f, 0.9f, 0.8f, 0.7f, 0.6f};
  const int qmax = (1 << bits) - 1;
  for (int n = 0; n < N; ++n) {
    float* r = W + (std::size_t)n * K;
    for (int g0 = 0; g0 < K; g0 += group) {
      float mn = 1e30f, mx = -1e30f;
      for (int c = g0; c < g0 + group; ++c) {
        mn = std::min(mn, r[c]); mx = std::max(mx, r[c]);
      }
      const float mid = 0.5f * (mn + mx);
      double best = 1e300; float best_c = 1.0f;
      for (float cl : grid) {
        const float lo = mid + (mn - mid) * cl;
        const float hi = mid + (mx - mid) * cl;
        const float sc = (hi - lo) / (float)qmax;
        const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
        double err = 0.0;
        for (int c = g0; c < g0 + group; ++c) {
          const float wc = std::min(std::max(r[c], lo), hi);
          int q = (int)std::lround((wc - lo) * isc);
          q = std::min(std::max(q, 0), qmax);
          const float dq = (float)q * sc + lo;
          const float e = (r[c] - dq) * act[c];
          err += (double)e * e;
        }
        if (err < best) { best = err; best_c = cl; }
      }
      if (best_c < 1.0f) {
        const float lo = mid + (mn - mid) * best_c;
        const float hi = mid + (mx - mid) * best_c;
        for (int c = g0; c < g0 + group; ++c) {
          r[c] = std::min(std::max(r[c], lo), hi);
        }
      }
    }
  }
}

// Relative group-affine reconstruction error of W[N,K] at `bits`/`group`:
// sqrt(sum_sq(w - dequant(quant(w))) / sum_sq(w)) over rows subsampled by
// `row_stride`. Plain asymmetric min/max (no AWQ scale) -- a sensitivity
// proxy for the mixed-precision bit assignment.
float
recon_err_(const float* W, int N, int K, int bits, int group, int row_stride)
{
  const int qmax = (1 << bits) - 1;
  double se = 0.0, sw = 0.0;
  for (int n = 0; n < N; n += row_stride) {
    const float* r = W + (std::size_t)n * K;
    for (int g0 = 0; g0 < K; g0 += group) {
      float mn = 1e30f, mx = -1e30f;
      for (int c = g0; c < g0 + group; ++c) {
        mn = std::min(mn, r[c]); mx = std::max(mx, r[c]);
      }
      const float sc = (mx - mn) / (float)qmax;
      const float isc = sc > 0.0f ? 1.0f / sc : 0.0f;
      for (int c = g0; c < g0 + group; ++c) {
        int q = (int)std::lround((r[c] - mn) * isc);
        q = std::min(std::max(q, 0), qmax);
        const float dq = (float)q * sc + mn;
        const float e = r[c] - dq;
        se += (double)e * e; sw += (double)r[c] * r[c];
      }
    }
  }
  return sw > 0.0 ? (float)std::sqrt(se / sw) : 0.0f;
}

// Load a [n_layers, channels] f32 calibration array.
std::vector<float>
load_calib_(const std::string& dir, const std::string& tap, int nL, int ch)
{
  std::ifstream in((std::filesystem::path(dir) / ("calib_" + tap + ".f32"))
                       .string(), std::ios::binary);
  std::vector<float> v;
  if (!in) { return v; }
  v.resize((std::size_t)nL * ch);
  in.read(reinterpret_cast<char*>(v.data()),
          (std::streamsize)v.size() * 4);
  if (!in) { v.clear(); }
  return v;
}

// Write the output's config.json: the source's own, the one a translated
// layout synthesized (a native Krea-2 file has none), or the one a
// Comfy-Org single-file component carries in its `__metadata__`.
// `quantized` adds the top-level `quantization` block the loaders read to
// decide the checkpoint is affine; a dense pass must not have one, and is
// marked `_vpipe_dense` instead.
bool
write_output_config_(const std::string& in_dir, const std::string& out_dir,
                     const QuantSource& src, const QuantizeOptions& opt,
                     bool quantized, std::string* err)
{
  namespace fs = std::filesystem;
  auto fail = [&](const std::string& m) { if (err) { *err = m; }
                                          return false; };
  FlexData cfg;
  std::error_code fe;
  if (src.config() != nullptr) {
    cfg = *src.config();
  } else if (fs::is_regular_file(fs::path(in_dir), fe) && !fe) {
    // A Comfy-Org single-file source: there is no config.json to copy,
    // the config lives in the safetensors `__metadata__`. Lift it out
    // and write it as one, so the output is an ordinary directory
    // checkpoint that every loader here already reads.
    //
    // `qkv_per_head` is the part that MUST survive: Comfy-Org's
    // MiniMax-H3 conversion reorders the fused qkv projection, this
    // pass copies that order through verbatim, and the tensor names
    // and shapes are the same either way -- so an output that does not
    // SAY which order it is in gets read as the released one and
    // computes nonsense. Recording it is what keeps a quantized
    // Comfy-Org DiT loadable at all.
    if (!comfy_output_config(in_dir, cfg, err)) { return false; }
  } else if (opt.config_optional &&
             !fs::exists(fs::path(in_dir) / "config.json", fe)) {
    // A component whose shapes live in its tensors (MAGI-2-preview's DiTs):
    // the output's config is the quantization block alone.
    cfg = FlexData::make_object();
  } else {
    std::string cfg_txt;
    const std::string cfg_in = (fs::path(in_dir) / "config.json").string();
    if (!read_file_(cfg_in, &cfg_txt)) {
      return fail("model-quantize: cannot read config.json");
    }
    try { cfg = FlexData::from_json(cfg_txt); }
    catch (...) { return fail("model-quantize: bad config.json"); }
    if (!cfg.is_object()) {
      return fail("model-quantize: config not object");
    }
  }
  if (quantized) {
    FlexData qb = FlexData::make_object();
    {
      auto o = qb.as_object();
      o.insert_or_assign("group_size", FlexData::make_int(opt.group));
      o.insert_or_assign("bits", FlexData::make_int(opt.bits));
    }
    cfg.as_object().insert_or_assign("quantization", std::move(qb));
  } else {
    // The dense pass's own mark, so skip_existing can tell its output
    // from the source it came from -- never `quantization`, which a
    // loader reads as an affine pack.
    cfg.as_object().insert_or_assign("_vpipe_dense", FlexData::make_bool(true));
  }
  if (!opt.component_tag.empty()) {
    cfg.as_object().insert_or_assign(
        "_vpipe_component", FlexData::make_string(opt.component_tag));
  }
  if (!write_file_((fs::path(out_dir) / "config.json").string(),
                   cfg.to_json(true))) {
    return fail("model-quantize: cannot write config.json");
  }
  return true;
}

// A weight file by its extension (what a sidecar folder must not hold).
bool
weight_file_(const std::filesystem::path& p)
{
  const std::string x = p.extension().string();
  return x == ".safetensors" || x == ".bin" || x == ".pth" || x == ".pt" ||
         x == ".gguf" || x == ".ckpt" || x == ".npz";
}

// Copy sidecar files (tokenizer, processor, etc.) -- everything that is
// not a weight file or config.json (already rewritten) -- and the
// sidecar FOLDERS, those holding no weight file at any depth (Qwen4's
// tokenizer-compat/, where its tokenizer.json lives). A single-file
// source has no sidecars, and iterating it as a directory would fail.
void
copy_sidecars_(const std::string& in_dir, const std::string& out_dir)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_directory(fs::path(in_dir), ec)) { return; }
  for (const auto& de : fs::directory_iterator(in_dir, ec)) {
    if (de.is_directory() && !is_appledouble(de.path())) {
      std::error_code we;
      bool weights = false;
      for (const auto& f : fs::recursive_directory_iterator(de.path(), we)) {
        if (f.is_regular_file() && weight_file_(f.path())) {
          weights = true;
          break;
        }
      }
      const fs::path dst = fs::path(out_dir) / de.path().filename();
      if (weights || we || fs::equivalent(de.path(), dst, we)) { continue; }
      fs::remove_all(dst, we);
      fs::copy(de.path(), dst, fs::copy_options::recursive, we);
      continue;
    }
    if (!de.is_regular_file() || is_appledouble(de.path())) { continue; }
    const std::string fn = de.path().filename().string();
    if (fn == "config.json" || fn.find(".safetensors") != std::string::npos) {
      continue;
    }
    // Removed first: copy_file over an existing file writes into it, and
    // one hard-linked to its source would be overwritten there too.
    const fs::path dst = fs::path(out_dir) / fn;
    if (fs::equivalent(de.path(), dst, ec)) { continue; }   // in place
    fs::remove(dst, ec);
    fs::copy_file(de.path(), dst, fs::copy_options::overwrite_existing, ec);
  }
}

}  // namespace

bool
ModelQuantizer::run(const std::string& in_dir, const std::string& out_dir,
                    const QuantizeOptions& opt, std::string* err,
                    const std::function<bool()>& stop) const
{
  namespace fs = std::filesystem;
  auto fail = [&](const std::string& m) { if (err) { *err = m; }
                                          return false; };

  if (_mc == nullptr) { return fail("model-quantize: null MetalCompute"); }
  const bool dense = opt.bits == 16;
  if (!dense && ((opt.bits != 4 && opt.bits != 8) ||
                 (opt.group != 32 && opt.group != 64))) {
    return fail("model-quantize: bits must be 4|8 (or 16), group 32|64");
  }
  if (dense && (opt.mixed || opt.smoothquant || opt.dit_awq)) {
    return fail("model-quantize: bits=16 quantizes nothing, so mixed / awq "
                "do not apply");
  }
  if (opt.mixed && (opt.bits != 4 || opt.high_bits != 8 || opt.group != 64)) {
    // The mixed-affine decode kernels are w4g64 + w8g64 only.
    return fail("model-quantize: mixed requires bits=4 high_bits=8 group=64");
  }
  const SessionContextIntf* S = _mc->session();
  // ONE report across every phase; the phase name rides as the detail
  // text, so a fold -> quantize transition reuses the same row.
  vpipe::UiProgress bar;
  if (S) { bar = S->open_progress("quantize"); }
  AffineQuantizer q(_mc);
  // How every quantized tensor's scales are written (QuantizeOptions::
  // run_dtype), and in which dtype.
  using Scales = AffineQuantizer::Scales;
  const Scales sc = opt.run_dtype == QuantizeOptions::RunDtype::kBf16
                        ? Scales::kFitBf16
                    : opt.run_dtype == QuantizeOptions::RunDtype::kF16
                        ? Scales::kFitF16
                        : Scales::kF16;
  const char* sdt = AffineQuantizer::scale_dtype(sc);
  if (!q.valid()) {
    return fail("model-quantize: affine quant kernels unavailable");
  }
  // Through QuantSource, not MetalLlamaWeights directly: it decodes FP8
  // tensors to BF16 and presents a native-layout checkpoint under the
  // names below, so none of this function has to know about either.
  std::string open_err;
  auto src = QuantSource::open(in_dir, &open_err);
  if (!src.has_value()) { return fail(open_err); }
  if (S != nullptr && (src->n_fp8() > 0 || !src->layout().empty())) {
    S->info(fmt(
        "model-quantize: source {}{}{}{}", in_dir,
        src->layout().empty() ? std::string()
                              : " is a " + src->layout() + " checkpoint",
        src->n_fp8() > 0
            ? (src->n_scaled() > 0
                   ? fmt("; {} FP8 tensors read as BF16, {} of them scaled",
                         src->n_fp8(), src->n_scaled())()
                   : fmt("; {} FP8 tensors read as BF16 (exact)",
                         src->n_fp8())())
            : std::string(),
        src->n_ignored() > 0
            ? fmt("; {} tensors outside the DiT ignored",
                  src->n_ignored())()
            : std::string()));
  }

  std::error_code ec;
  fs::create_directories(out_dir, ec);
  // Purge stale shards from a previous run. The shard COUNT depends on the
  // output size, so re-quantizing into an existing dir with a different count
  // (e.g. bf16->w8 then ->w4, or an interrupted retry) leaves orphaned
  // model-*-of-*.safetensors behind: the fresh index.json references only the
  // new set, but the old shards still inflate the directory (a w4 DiT that
  // reads ~21 GB can sit in a 46 GB dir). Remove any existing model*.safetensors
  // + index before writing -- unless out_dir IS the source (never delete the
  // model we are reading through the mmap).
  //
  // And the SOURCE's own weights by name: an output reused by a chained
  // pass holds the component as the pass before linked (or copied) it --
  // a diffusers DiT's diffusion_pytorch_model-*.safetensors, which the
  // `model` prefix misses -- and they would sit beside the new shards.
  {
    std::error_code se;
    const bool same_as_src = fs::equivalent(in_dir, out_dir, se);
    if (!same_as_src) {
      std::set<std::string> src_names;
      if (fs::is_directory(fs::path(in_dir), se)) {
        for (const auto& de : fs::directory_iterator(in_dir, se)) {
          const std::string fn = de.path().filename().string();
          if (fn.find(".safetensors") != std::string::npos) {
            src_names.insert(fn);
          }
        }
      }
      for (const auto& de : fs::directory_iterator(out_dir, se)) {
        const std::string fn = de.path().filename().string();
        if (fn.find(".safetensors") == std::string::npos) { continue; }
        if (fn.rfind("model", 0) == 0 || src_names.count(fn) != 0) {
          fs::remove(de.path(), se);
        }
      }
    }
  }

  // ---- bits = 16: DENSE. Quantize nothing -------------------------------
  // Every tensor is written as the source view presents it: an FP8 one as
  // the BF16 it decodes to exactly, everything else byte for byte. What
  // this is for is the FP8 checkpoint that has to become an ordinary one
  // -- a dequantization, not a rounding -- and the native-layout file
  // that has to become a diffusers-named directory; a source that is
  // neither comes out as a copy.
  //
  // An AFFINE-quantized source is refused: its codes would pass through
  // as codes, and an output called dense that is still 4-bit is worse
  // than no output.
  if (dense) {
    std::vector<std::string> dn = src->tensor_names();
    std::sort(dn.begin(), dn.end());
    for (const auto& name : dn) {
      const std::string kSc = ".scales";
      if (name.size() > kSc.size() &&
          name.compare(name.size() - kSc.size(), kSc.size(), kSc) == 0) {
        const auto* w = src->info(name.substr(0, name.size() - kSc.size()) +
                                  ".weight");
        if (w != nullptr && w->dtype == "U32") {
          return fail("model-quantize: bits=16 writes a dense checkpoint, "
                      "and '" + in_dir + "' is already affine-quantized ('" +
                      name + "') -- dequantizing affine codes back is not "
                      "supported");
        }
      }
    }
    if (S) {
      S->log_normal(fmt("model-quantize: {} tensors -> dense ({} -> {})",
                        dn.size(), in_dir, out_dir));
    }
    SafetensorsWriter dwr(out_dir, opt.shard_max_bytes);
    std::size_t done = 0;
    for (const auto& name : dn) {
      if (stop()) { return fail("model-quantize: stopped"); }
      const auto* ti = src->info(name);
      SharedBuffer in = src->load(name, _mc);
      if (ti == nullptr || in.empty()) {
        return fail("model-quantize: load failed: " + name);
      }
      if (!dwr.add(name, ti->dtype, ti->shape, in.contents(), ti->nbytes)) {
        return fail("model-quantize: write failed: " + name);
      }
      ++done;
      bar.update((std::uint64_t)done, (std::uint64_t)dn.size(), "dense");
    }
    bar.finish();
    if (!dwr.close()) { return fail("model-quantize: finalize shards failed"); }
    if (!write_output_config_(in_dir, out_dir, *src, opt, false, err)) {
      return false;
    }
    copy_sidecars_(in_dir, out_dir);
    if (S) {
      S->info(fmt("model-quantize: {} -> {} (dense): {} tensors, {} decoded "
                  "from FP8", in_dir, out_dir, dn.size(), src->n_fp8()));
    }
    return true;
  }

  // The leaves to quantize: exact names, and prefixes (an entry ending in
  // `*`).
  struct LeafSet {
    std::unordered_set<std::string> exact;
    std::vector<std::string> prefixes;
    void insert(const std::string& s) {
      if (!s.empty() && s.back() == '*') {
        prefixes.push_back(s.substr(0, s.size() - 1));
      } else {
        exact.insert(s);
      }
    }
    bool has(const std::string& leaf) const {
      if (exact.count(leaf) > 0) { return true; }
      for (const auto& p : prefixes) {
        if (leaf.size() > p.size() && leaf.compare(0, p.size(), p) == 0) {
          return true;
        }
      }
      return false;
    }
  } quant_set;
  for (const auto& s :
       (opt.quant_linears.empty() ? default_quant_linears()
                                  : opt.quant_linears)) {
    quant_set.insert(s);
  }
  // MLX-convention: quantize the embedding table + (untied) lm_head so a
  // standard LM reloads through the affine path. The plain pass handles them
  // (not per-layer, so the SmoothQuant/mixed passes skip them).
  if (opt.quant_embeddings) {
    quant_set.insert("embed_tokens");
    quant_set.insert("lm_head");
  }

  // Deterministic tensor order.
  std::vector<std::string> names = src->tensor_names();
  std::sort(names.begin(), names.end());
  if (S) {
    S->log_normal(fmt(
        "model-quantize: {} tensors -> {}-bit g{}, scales {} ({} -> {})",
        names.size(), opt.bits, opt.group,
        sc == Scales::kFitBf16  ? "BF16 fit for a bf16 run"
        : sc == Scales::kFitF16 ? "F16 fit for an f16 run"
        : opt.bf16_scales       ? "F16 (BF16 where the w8 build applies)"
                                : "F16",
        in_dir, out_dir));
  }

  SafetensorsWriter wr(out_dir, opt.shard_max_bytes);
  int n_quant = 0, n_pass = 0;
  // Targeted linears skipped because K % group != 0 (see the warning below).
  int n_group_skip = 0, group_skip_k = 0;
  std::size_t group_skip_bytes = 0;
  std::unordered_set<std::string> handled;   // names done by the SQ pass

  // ---- helpers (host f32) shared by the SmoothQuant pass ------------------
  auto load_f32 = [&](const std::string& nm, int& N, int& K)
      -> std::vector<float> {
    std::vector<float> out;
    const auto* ti = src->info(nm);
    SharedBuffer raw = src->load(nm, _mc);
    if (ti == nullptr || raw.empty()) { return out; }
    N = (int)ti->shape[0];
    K = ti->shape.size() > 1 ? (int)ti->shape[1] : 1;
    const std::size_t n = (std::size_t)N * K;
    out.resize(n);
    if (ti->dtype == "BF16") {
      const auto* s = static_cast<const std::uint16_t*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { out[i] = bf16_to_f32_(s[i]); }
    } else if (ti->dtype == "F16") {
      const auto* s = static_cast<const _Float16*>(raw.contents());
      for (std::size_t i = 0; i < n; ++i) { out[i] = (float)s[i]; }
    } else if (ti->dtype == "F32") {
      std::memcpy(out.data(), raw.contents(), n * sizeof(float));
    } else {
      out.clear();
    }
    return out;
  };
  auto scale_cols = [](std::vector<float>& W, int N, int K,
                       const std::vector<float>& s, bool inv) {
    for (int n = 0; n < N; ++n) {
      float* r = W.data() + (std::size_t)n * K;
      for (int c = 0; c < K; ++c) {
        r[c] *= inv ? (1.0f / s[(std::size_t)c]) : s[(std::size_t)c];
      }
    }
  };
  auto scale_rows = [](std::vector<float>& W, int N, int K,
                       const std::vector<float>& s) {
    for (int n = 0; n < N; ++n) {
      float* r = W.data() + (std::size_t)n * K;
      const float sn = s[(std::size_t)n];
      for (int c = 0; c < K; ++c) { r[c] *= sn; }
    }
  };
  auto quant_write = [&](const std::string& pfx, const std::vector<float>& W,
                         int N, int K, int bits) -> bool {
    SharedBuffer in = _mc->make_shared_buffer((std::size_t)N * K * 2);
    if (in.empty()) { return false; }
    auto* d = static_cast<_Float16*>(in.contents());
    for (std::size_t i = 0; i < W.size(); ++i) { d[i] = (_Float16)W[i]; }
    SharedBuffer w, s, b;
    if (!q.quantize_linear(in, false, N, K, bits, opt.group, opt.clip,
                           w, s, b, sc)) {
      return false;
    }
    const std::int64_t wcols = (std::int64_t)K * bits / 32;
    const std::int64_t gcols = (std::int64_t)K / opt.group;
    return wr.add(pfx + ".weight", "U32", {N, wcols}, w.contents(),
                  w.byte_size()) &&
           wr.add(pfx + ".scales", sdt, {N, gcols}, s.contents(),
                  s.byte_size()) &&
           wr.add(pfx + ".biases", sdt, {N, gcols}, b.contents(),
                  b.byte_size());
  };
  auto norm_write = [&](const std::string& nm, const std::vector<float>& v)
      -> bool {
    SharedBuffer buf = _mc->make_shared_buffer(v.size() * 2);
    if (buf.empty()) { return false; }
    auto* d = static_cast<std::uint16_t*>(buf.contents());
    for (std::size_t i = 0; i < v.size(); ++i) { d[i] = f32_to_bf16_(v[i]); }
    return wr.add(nm, "BF16", {(std::int64_t)v.size()}, buf.contents(),
                  buf.byte_size());
  };
  // Zero-centered RMSNorm (raw-HF Qwen3.5/3.6): which norm weights need the
  // +1 fold so vpipe's plain-`weight` kernel reproduces the model's
  // (1 + weight). Excludes the gated GDN norm (linear_attn.norm, ones-init).
  auto norm_plus_one = [&](const std::string& name) -> bool {
    if (!opt.norm_offset) { return false; }
    auto ends = [&](const std::string& suf) {
      return name.size() >= suf.size() &&
             name.compare(name.size() - suf.size(), suf.size(), suf) == 0;
    };
    if (ends("linear_attn.norm.weight")) { return false; }   // gated, as-is
    // A vision tower's LayerNorms (a VL checkpoint's `visual.`) are not
    // zero-centred.
    if (name.find("visual.") != std::string::npos) { return false; }
    // MTP-head norms are stored RAW (zero-centered) and get the +1 at load
    // (the MTP loader mirrors the OptiQ sibling convention), so don't fold
    // them here -- folding would double the +1.
    if (name.rfind("mtp.", 0) == 0 ||
        name.find(".mtp.") != std::string::npos) { return false; }
    return ends("input_layernorm.weight") ||
           ends("post_attention_layernorm.weight") ||
           ends("q_norm.weight") || ends("k_norm.weight") ||
           ends(".norm.weight");                              // final model norm
  };

  // ---- mixed-precision bit map (unsloth-style sensitivity quant) ----------
  // Default: every quantized tensor takes opt.bits. When opt.mixed, a pre-pass
  // ranks quantizable linears by how much promotion to high_bits HELPS (the
  // base->high reconstruction-error drop) and promotes the top mixed_frac.
  std::unordered_map<std::string, int> bit_map;
  auto tbits = [&](const std::string& name) -> int {
    auto it = bit_map.find(name);
    if (it != bit_map.end()) { return it->second; }
    // Leaf-level high-bits override (e.g. the QIE modulation at w8, body w4).
    if (!opt.high_bit_leaves.empty()) {
      const std::string leaf = weight_leaf_(name);
      for (const auto& hl : opt.high_bit_leaves) {
        if (leaf == hl) { return opt.high_bits; }
      }
    }
    return opt.bits;
  };
  if (opt.mixed && opt.dit_family == "flux2") {
    // FLUX.2 spans TWO block prefixes (transformer_blocks + single_transformer_
    // blocks), so rank each block UNIT ("<prefix>.<L>") by aggregate promotion
    // gain across both and promote the top mixed_frac fraction of all blocks.
    auto unit_of = [](const std::string& name) -> std::string {
      for (const char* pre : {"single_transformer_blocks.",
                              "transformer_blocks."}) {
        const std::string p = pre;
        if (name.rfind(p, 0) == 0 && name.size() > p.size() &&
            name[p.size()] >= '0' && name[p.size()] <= '9') {
          const std::size_t dot = name.find('.', p.size());
          if (dot != std::string::npos) { return name.substr(0, dot); }
        }
      }
      return {};
    };
    std::unordered_map<std::string, double> ugain;
    std::unordered_map<std::string, std::vector<std::string>> unames;
    for (const auto& name : names) {
      const auto* ti = src->info(name);
      if (ti == nullptr) { continue; }
      const std::string leaf = weight_leaf_(name);
      const bool fp = is_fp_dtype_(ti->dtype);
      bool ex_hit = false;
      for (const auto& ex : opt.quant_exclude) {
        if (!ex.empty() && name.find(ex) != std::string::npos) {
          ex_hit = true; break;
        }
      }
      if (ex_hit || leaf.empty() || !quant_set.has(leaf) ||
          ti->shape.size() != 2 || !fp || ti->shape[1] % opt.group != 0) {
        continue;
      }
      const std::string unit = unit_of(name);
      if (unit.empty()) { continue; }
      int N, K;
      auto W = load_f32(name, N, K);
      if (W.empty()) { return fail("mixed: load failed: " + name); }
      const int RS = 8;
      const float e_lo = recon_err_(W.data(), N, K, opt.bits, opt.group, RS);
      const float e_hi = recon_err_(W.data(), N, K, opt.high_bits, opt.group, RS);
      ugain[unit] += std::max(e_lo - e_hi, 0.0f);
      unames[unit].push_back(name);
    }
    std::vector<std::string> order;
    for (const auto& kv : ugain) { order.push_back(kv.first); }
    std::sort(order.begin(), order.end(), [&](const std::string& a,
                                              const std::string& b) {
      return ugain[a] > ugain[b];
    });
    const std::size_t n_hi =
        (std::size_t)std::llround(opt.mixed_frac * (double)order.size());
    int n_hi_t = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
      const int b = i < n_hi ? opt.high_bits : opt.bits;
      for (const auto& nm : unames[order[i]]) {
        bit_map[nm] = b;
        if (b == opt.high_bits) { ++n_hi_t; }
      }
    }
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "model-quantize: FLUX.2 mixed bit map: {}/{} blocks ({} linears) @ "
          "{}-bit, rest @ {}-bit", n_hi, order.size(), n_hi_t, opt.high_bits,
          opt.bits));
    }
  } else if (opt.mixed) {
    // Bit width is assigned per-LAYER (every quantizable linear in a layer
    // shares one width), NOT per-tensor: the runtime's mixed decode/prefill
    // path corrupts a layer whose projections carry DIFFERENT widths (the
    // fused q|k|v and gate|up groups assume a uniform width), and per-layer
    // assignment is also what unsloth / llama.cpp dynamic quant do. We rank
    // layers by aggregate sensitivity = sum over the layer's linears of how
    // much promotion base->high helps (the recon-error drop), then promote
    // the most-sensitive mixed_frac fraction of layers to high_bits.
    if (opt.n_layers <= 0) { return fail("mixed: n_layers required"); }
    std::vector<double> layer_gain((std::size_t)opt.n_layers, 0.0);
    std::vector<std::vector<std::string>> layer_names((std::size_t)opt.n_layers);
    for (const auto& name : names) {
      const auto* ti = src->info(name);
      if (ti == nullptr) { continue; }
      const std::string leaf = weight_leaf_(name);
      const bool fp = is_fp_dtype_(ti->dtype);
      if (leaf.empty() || !quant_set.has(leaf) ||
          ti->shape.size() != 2 || !fp ||
          ti->shape[1] % opt.group != 0 ||
          name.rfind(opt.layer_prefix, 0) != 0 ||
          (!opt.quant_scope.empty() &&
           name.find(opt.quant_scope) == std::string::npos)) {
        continue;
      }
      const int L = std::atoi(name.c_str() + opt.layer_prefix.size());
      if (L < 0 || L >= opt.n_layers) { continue; }
      int N, K;
      auto W = load_f32(name, N, K);
      if (W.empty()) { return fail("mixed: load failed: " + name); }
      const int RS = 8;   // row-subsample stride for the sensitivity estimate
      const float e_lo = recon_err_(W.data(), N, K, opt.bits, opt.group, RS);
      const float e_hi = recon_err_(W.data(), N, K, opt.high_bits, opt.group,
                                    RS);
      layer_gain[(std::size_t)L] += std::max(e_lo - e_hi, 0.0f);
      layer_names[(std::size_t)L].push_back(name);
    }
    // A prefix that matches no tensor ranks NOTHING: every gain is 0, no
    // layer is promoted, and the pack comes out uniform under a log line
    // that calls it mixed. Refuse rather than write that.
    std::size_t ranked = 0;
    for (const auto& v : layer_names) { ranked += v.size(); }
    if (ranked == 0) {
      return fail("mixed: no quantizable linear under layer_prefix '" +
                  opt.layer_prefix + "'");
    }
    std::vector<int> order((std::size_t)opt.n_layers);
    for (int L = 0; L < opt.n_layers; ++L) { order[(std::size_t)L] = L; }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
      return layer_gain[(std::size_t)a] > layer_gain[(std::size_t)b];
    });
    const std::size_t n_hi_l =
        (std::size_t)std::llround(opt.mixed_frac * (double)opt.n_layers);
    int n_hi_t = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
      const int b = i < n_hi_l ? opt.high_bits : opt.bits;
      for (const auto& nm : layer_names[(std::size_t)order[i]]) {
        bit_map[nm] = b;
        if (b == opt.high_bits) { ++n_hi_t; }
      }
    }
    if (_mc->session() != nullptr) {
      _mc->session()->info(fmt(
          "model-quantize: mixed bit map: {}/{} layers ({} linears) @ {}-bit, "
          "rest @ {}-bit", n_hi_l, opt.n_layers, n_hi_t, opt.high_bits,
          opt.bits));
    }
  }

  // True iff `name` ends with `suf`.
  auto ends_with = [](const std::string& name, const std::string& suf) {
    return name.size() >= suf.size() &&
           name.compare(name.size() - suf.size(), suf.size(), suf) == 0;
  };
  // Layer index parsed from a `<layer_prefix>N....` name (-1 if not a layer).
  auto layer_of = [&](const std::string& name) -> int {
    if (name.rfind(opt.layer_prefix, 0) != 0) { return -1; }
    const char* p = name.c_str() + opt.layer_prefix.size();
    if (*p < '0' || *p > '9') { return -1; }
    return std::atoi(p);
  };

  // ---- Krea-2 DiT activation-aware clipping calib (dit_awq) ----------------
  // Load the per-input-channel abs-max stats (flat [n_layers*dim]) and map a
  // block-Linear name -> its activation row; awq_clip_search then clips each
  // block Linear's weight before quantizing (the fold-free half of AWQ).
  const bool dit_flux2_fam = (opt.dit_family == "flux2");
  const bool dit_qie_fam = (opt.dit_family == "qwen-image-edit");
  const bool dit_boogu_fam = (opt.dit_family == "boogu-image");
  std::vector<float> dit_cq, dit_co, dit_cg, dit_cd;
  int dit_dq = 0, dit_dd = 0;
  std::unordered_map<std::string, std::vector<float>> dit_fx;   // flux2/qie group
  auto calib_load = [&](const std::string& fn) {
    std::vector<float> v;
    std::ifstream f(opt.calib_dir + "/" + fn, std::ios::binary);
    if (!f) { return v; }
    f.seekg(0, std::ios::end);
    const std::streamoff nb = f.tellg();
    f.seekg(0, std::ios::beg);
    v.resize((std::size_t)nb / 4);
    f.read(reinterpret_cast<char*>(v.data()), nb);
    return v;
  };
  if (opt.dit_awq && !dit_flux2_fam && !dit_qie_fam && !dit_boogu_fam) {
    dit_cq = calib_load("calib_qkv.f32");
    dit_co = calib_load("calib_o.f32");
    dit_cg = calib_load("calib_gateup.f32");
    dit_cd = calib_load("calib_down.f32");
    if (opt.n_layers > 0) {
      dit_dq = dit_cq.empty() ? 0 : (int)(dit_cq.size() / opt.n_layers);
      dit_dd = dit_cd.empty() ? 0 : (int)(dit_cd.size() / opt.n_layers);
    }
  } else if (opt.dit_awq && dit_flux2_fam) {
    static const char* kG[] = {
        "dbl_norm1_img", "dbl_norm1_txt", "dbl_attn_img", "dbl_attn_txt",
        "dbl_norm2_img", "dbl_ffact_img", "dbl_norm2_txt", "dbl_ffact_txt",
        "sgl_norm", "sgl_cat", "emb_x", "emb_ctx", "emb_proj"};
    for (const char* g : kG) { dit_fx[g] = calib_load(std::string(g) + ".f32"); }
  } else if (opt.dit_awq && dit_qie_fam) {
    static const char* kG[] = {"img_qkv", "txt_qkv", "img_o", "txt_o",
                               "img_fc1", "txt_fc1", "img_fc2", "txt_fc2"};
    for (const char* g : kG) { dit_fx[g] = calib_load(std::string(g) + ".f32"); }
  } else if (opt.dit_awq && dit_boogu_fam) {
    static const char* kG[] = {
        "ctx_attn", "ctx_ffn", "ctx_ffact",
        "noise_attn", "noise_ffn", "noise_ffact",
        "ref_attn", "ref_ffn", "ref_ffact",
        "dbl_jattn_img", "dbl_jattn_txt", "dbl_sattn_img", "dbl_jout",
        "dbl_ffn_img", "dbl_ffn_txt", "dbl_ffact_img", "dbl_ffact_txt",
        "sgl_attn", "sgl_ffn", "sgl_ffact",
        "emb_x", "emb_ref", "emb_ctx", "emb_proj"};
    for (const char* g : kG) { dit_fx[g] = calib_load(std::string(g) + ".f32"); }
  }

  // FLUX.2 clip-only AWQ: map a weight -> its per-input-channel abs-max row
  // (the per-group files from collect_flux2_calibration), keyed by the FLUX
  // topology (double/single blocks + embedders).
  auto flux2_act = [&](const std::string& name, int K) -> const float* {
    if (!ends_with(name, ".weight")) { return nullptr; }
    const std::string base = name.substr(0, name.size() - 7);
    auto row = [&](const char* g, int L) -> const float* {
      auto it = dit_fx.find(g);
      if (it == dit_fx.end() || it->second.empty()) { return nullptr; }
      const std::vector<float>& c = it->second;
      if (K <= 0 || c.size() % (std::size_t)K != 0 ||
          (std::size_t)(L + 1) * K > c.size()) {
        return nullptr;
      }
      return c.data() + (std::size_t)L * K;
    };
    if (base == "x_embedder") { return row("emb_x", 0); }
    if (base == "context_embedder") { return row("emb_ctx", 0); }
    if (base == "proj_out") { return row("emb_proj", 0); }
    static const std::string kDbl = "transformer_blocks.";
    static const std::string kSgl = "single_transformer_blocks.";
    if (base.rfind(kDbl, 0) == 0) {
      const int L = std::atoi(base.c_str() + kDbl.size());
      if (ends_with(base, ".attn.to_q") || ends_with(base, ".attn.to_k") ||
          ends_with(base, ".attn.to_v")) { return row("dbl_norm1_img", L); }
      if (ends_with(base, ".attn.add_q_proj") ||
          ends_with(base, ".attn.add_k_proj") ||
          ends_with(base, ".attn.add_v_proj")) { return row("dbl_norm1_txt", L); }
      if (ends_with(base, ".attn.to_out.0")) { return row("dbl_attn_img", L); }
      if (ends_with(base, ".attn.to_add_out")) { return row("dbl_attn_txt", L); }
      if (ends_with(base, ".ff.linear_in")) { return row("dbl_norm2_img", L); }
      if (ends_with(base, ".ff.linear_out")) { return row("dbl_ffact_img", L); }
      if (ends_with(base, ".ff_context.linear_in")) { return row("dbl_norm2_txt", L); }
      if (ends_with(base, ".ff_context.linear_out")) { return row("dbl_ffact_txt", L); }
      return nullptr;
    }
    if (base.rfind(kSgl, 0) == 0) {
      const int L = std::atoi(base.c_str() + kSgl.size());
      if (ends_with(base, ".attn.to_qkv_mlp_proj")) { return row("sgl_norm", L); }
      if (ends_with(base, ".attn.to_out")) { return row("sgl_cat", L); }
    }
    return nullptr;
  };
  // Qwen-Image-Edit clip-only AWQ: dual-stream leaf -> its calib group (the
  // per-input-channel abs-max from collect_qwen_image_calibration). K infers the
  // layer slice. No smoothing fold (the FFN's GELU is non-linear, so scaling
  // fc1-out / fc2-in is not fp-equivalent).
  auto qie_act = [&](const std::string& name, int K) -> const float* {
    if (!ends_with(name, ".weight")) { return nullptr; }
    const std::string base = name.substr(0, name.size() - 7);
    static const std::string kBlk = "transformer_blocks.";
    if (base.rfind(kBlk, 0) != 0) { return nullptr; }
    const int L = std::atoi(base.c_str() + kBlk.size());
    auto row = [&](const char* g) -> const float* {
      auto it = dit_fx.find(g);
      if (it == dit_fx.end() || it->second.empty() || K <= 0) { return nullptr; }
      const std::vector<float>& c = it->second;
      if (c.size() % (std::size_t)K != 0 ||
          (std::size_t)(L + 1) * K > c.size()) {
        return nullptr;
      }
      return c.data() + (std::size_t)L * K;
    };
    if (ends_with(base, ".attn.to_q") || ends_with(base, ".attn.to_k") ||
        ends_with(base, ".attn.to_v")) { return row("img_qkv"); }
    if (ends_with(base, ".attn.add_q_proj") ||
        ends_with(base, ".attn.add_k_proj") ||
        ends_with(base, ".attn.add_v_proj")) { return row("txt_qkv"); }
    if (ends_with(base, ".attn.to_out.0")) { return row("img_o"); }
    if (ends_with(base, ".attn.to_add_out")) { return row("txt_o"); }
    if (ends_with(base, ".img_mlp.net.0.proj")) { return row("img_fc1"); }
    if (ends_with(base, ".img_mlp.net.2")) { return row("img_fc2"); }
    if (ends_with(base, ".txt_mlp.net.0.proj")) { return row("txt_fc1"); }
    if (ends_with(base, ".txt_mlp.net.2")) { return row("txt_fc2"); }
    return nullptr;
  };
  // Boogu-Image clip-only AWQ: NextDiT leaf -> its calib group (the
  // per-input-channel abs-max from collect_boogu_calibration). Five block kinds
  // over three refiner stacks + the dual/single streams, so the block prefix
  // picks the group family and the leaf picks the member. The embedders are
  // mapped too even though the stage excludes them from quantization -- so an
  // explicit calib_dir + a widened leaf set still lines up.
  auto boogu_act = [&](const std::string& name, int K) -> const float* {
    if (!ends_with(name, ".weight")) { return nullptr; }
    const std::string base = name.substr(0, name.size() - 7);
    auto row = [&](const char* g, int L) -> const float* {
      auto it = dit_fx.find(g);
      if (it == dit_fx.end() || it->second.empty() || K <= 0) { return nullptr; }
      const std::vector<float>& c = it->second;
      if (c.size() % (std::size_t)K != 0 ||
          (std::size_t)(L + 1) * K > c.size()) {
        return nullptr;
      }
      return c.data() + (std::size_t)L * K;
    };
    if (base == "x_embedder") { return row("emb_x", 0); }
    if (base == "ref_image_patch_embedder") { return row("emb_ref", 0); }
    if (base == "time_caption_embed.caption_embedder.1") {
      return row("emb_ctx", 0);
    }
    if (base == "norm_out.linear_2") { return row("emb_proj", 0); }
    // The plain-block stacks all share the BooguImageTransformerBlock shape:
    // attn.to_{q,k,v} read norm1's output, attn.to_out.0 reads the attention
    // result, feed_forward.linear_{1,3} read ffn_norm1's output and linear_2
    // reads the SwiGLU activation.
    struct Stack { const char* pre; const char* attn; const char* ffn;
                   const char* ffact; };
    static const Stack kStacks[] = {
        {"context_refiner.",   "ctx_attn",   "ctx_ffn",   "ctx_ffact"},
        {"noise_refiner.",     "noise_attn", "noise_ffn", "noise_ffact"},
        {"ref_image_refiner.", "ref_attn",   "ref_ffn",   "ref_ffact"},
        {"single_stream_layers.", "sgl_attn", "sgl_ffn",  "sgl_ffact"}};
    for (const Stack& st : kStacks) {
      const std::string pre(st.pre);
      if (base.rfind(pre, 0) != 0) { continue; }
      const int L = std::atoi(base.c_str() + pre.size());
      if (ends_with(base, ".attn.to_q") || ends_with(base, ".attn.to_k") ||
          ends_with(base, ".attn.to_v")) { return row(st.attn, L); }
      if (ends_with(base, ".attn.to_out.0")) { return row(st.attn, L); }
      if (ends_with(base, ".feed_forward.linear_1") ||
          ends_with(base, ".feed_forward.linear_3")) { return row(st.ffn, L); }
      if (ends_with(base, ".feed_forward.linear_2")) { return row(st.ffact, L); }
      return nullptr;
    }
    static const std::string kDbl = "double_stream_layers.";
    if (base.rfind(kDbl, 0) == 0) {
      const int L = std::atoi(base.c_str() + kDbl.size());
      if (ends_with(base, ".processor.img_to_q") ||
          ends_with(base, ".processor.img_to_k") ||
          ends_with(base, ".processor.img_to_v")) {
        return row("dbl_jattn_img", L);
      }
      if (ends_with(base, ".processor.instruct_to_q") ||
          ends_with(base, ".processor.instruct_to_k") ||
          ends_with(base, ".processor.instruct_to_v")) {
        return row("dbl_jattn_txt", L);
      }
      // img_out/instruct_out read the joint attention result; the shared
      // to_out.0 reads their concatenation, which is the same group.
      if (ends_with(base, ".processor.img_out")) { return row("dbl_jattn_img", L); }
      if (ends_with(base, ".processor.instruct_out")) {
        return row("dbl_jattn_txt", L);
      }
      if (ends_with(base, ".img_instruct_attn.to_out.0")) {
        return row("dbl_jout", L);
      }
      if (ends_with(base, ".img_self_attn.to_q") ||
          ends_with(base, ".img_self_attn.to_k") ||
          ends_with(base, ".img_self_attn.to_v") ||
          ends_with(base, ".img_self_attn.to_out.0")) {
        return row("dbl_sattn_img", L);
      }
      if (ends_with(base, ".img_feed_forward.linear_1") ||
          ends_with(base, ".img_feed_forward.linear_3")) {
        return row("dbl_ffn_img", L);
      }
      if (ends_with(base, ".img_feed_forward.linear_2")) {
        return row("dbl_ffact_img", L);
      }
      if (ends_with(base, ".instruct_feed_forward.linear_1") ||
          ends_with(base, ".instruct_feed_forward.linear_3")) {
        return row("dbl_ffn_txt", L);
      }
      if (ends_with(base, ".instruct_feed_forward.linear_2")) {
        return row("dbl_ffact_txt", L);
      }
    }
    return nullptr;
  };
  auto dit_act = [&](const std::string& name, int K) -> const float* {
    if (!opt.dit_awq) { return nullptr; }
    if (dit_flux2_fam) { return flux2_act(name, K); }
    if (dit_qie_fam) { return qie_act(name, K); }
    if (dit_boogu_fam) { return boogu_act(name, K); }
    static const std::string kBlk = "transformer_blocks.";
    if (name.rfind(kBlk, 0) != 0) { return nullptr; }
    const int L = std::atoi(name.c_str() + kBlk.size());
    if (L < 0 || L >= opt.n_layers) { return nullptr; }
    auto row = [&](const std::vector<float>& c, int dim) -> const float* {
      if (dim != K || c.empty() ||
          (std::size_t)(L + 1) * dim > c.size()) {
        return nullptr;
      }
      return c.data() + (std::size_t)L * dim;
    };
    if (ends_with(name, ".attn.to_q.weight") ||
        ends_with(name, ".attn.to_k.weight") ||
        ends_with(name, ".attn.to_v.weight") ||
        ends_with(name, ".attn.to_gate.weight")) {
      return row(dit_cq, dit_dq);
    }
    if (ends_with(name, ".attn.to_out.0.weight")) { return row(dit_co, dit_dq); }
    if (ends_with(name, ".ff.gate.weight") ||
        ends_with(name, ".ff.up.weight")) {
      return row(dit_cg, dit_dq);
    }
    if (ends_with(name, ".ff.down.weight")) { return row(dit_cd, dit_dd); }
    return nullptr;
  };

  // ---- MoE per-expert AWQ fold state (raw-HF Qwen3.5/3.6 MoE) -------------
  // The experts, router (mlp.gate), shared expert, and shared-expert gate ALL
  // read one shared input -- the post_attention_layernorm output -- so a
  // single per-input-channel scale s[H] folds fp-equivalently (1/s into the
  // norm, s into every consumer's input columns). The per-expert down input
  // (silu(gate_e)*up_e) takes its own scale s_e[I] (fold into up_e rows +
  // 1/s_e into down_e cols). s[H] is computed in the SmoothQuant pass (where
  // post_attention_layernorm is folded + written); s_e[I] is computed in the
  // main loop's down_proj branch (where the down weights are loaded). Both
  // are stashed here and reused so Y stays fp-exact across the split.
  std::unordered_map<int, std::vector<float>> moe_s_in;     // L -> s[H]
  std::unordered_map<int, std::vector<float>> moe_s_down;   // L -> [E*I]
  // Per-expert calib (small: gateup [nL,E*H] ~2 MB/layer, down [nL,E*I]
  // ~0.5 MB/layer at E=256,H=2048,I=512). Loaded once, indexed per layer in
  // both passes; the shared input magnitude reuses the dense calib_gateup.
  std::vector<float> moe_cgu, moe_ceg, moe_ced;
  int moe_E = 0, moe_I = 0, moe_H = 0;
  if (opt.smoothquant && opt.n_layers > 0) {
    for (const auto& name : names) {
      if (!ends_with(name, ".mlp.experts.gate_up_proj")) { continue; }
      const auto* ti = src->info(name);
      if (ti != nullptr && ti->shape.size() == 3) {
        moe_E = (int)ti->shape[0];
        moe_I = (int)ti->shape[1] / 2;
        moe_H = (int)ti->shape[2];
      }
      break;
    }
    if (moe_E > 0 && !opt.calib_dir.empty()) {
      moe_cgu = load_calib_(opt.calib_dir, "gateup", opt.n_layers, moe_H);
      moe_ceg = load_calib_(opt.calib_dir, "expert_gateup", opt.n_layers,
                            moe_E * moe_H);
      moe_ced = load_calib_(opt.calib_dir, "expert_down", opt.n_layers,
                            moe_E * moe_I);
      if (moe_cgu.empty() || moe_ceg.empty() || moe_ced.empty()) {
        return fail("smoothquant: MoE per-expert calib (gateup / "
                    "expert_gateup / expert_down) missing in " +
                    opt.calib_dir);
      }
    }
  }

  // ---- SmoothQuant layer-aware fold pass ----------------------------------
  if (opt.smoothquant) {
    if (opt.n_layers <= 0) { return fail("smoothquant: n_layers required"); }
    const int nL = opt.n_layers;
    // H from layer-0's input_layernorm (present on every layer, full-attn /
    // GDN / MoE). FFN from the first DENSE-MLP layer's down_proj [H,FFN]; it
    // stays 0 when the whole stack is MoE (no mlp.gate_proj) -- the standard-
    // MLP fold + its gateup/down calibration are then skipped per layer.
    const std::string p0 = opt.layer_prefix + "0.";
    const auto* iln0 = src->info(p0 + "input_layernorm.weight");
    if (iln0 == nullptr || iln0->shape.empty()) {
      return fail("smoothquant: layer-0 input_layernorm missing");
    }
    const int H = (int)iln0->shape[0];
    int FFN = 0;
    for (int L = 0; L < nL && FFN == 0; ++L) {
      const auto* idn = src->info(opt.layer_prefix + std::to_string(L) +
                                  ".mlp.down_proj.weight");
      if (idn != nullptr && idn->shape.size() == 2) {
        FFN = (int)idn->shape[1];
      }
    }
    // o_proj input dim (attn-output width) for the o_proj clip, from the first
    // full-attention layer; GDN layers have no o_proj.
    int QD = 0;
    for (int L = 0; L < nL && QD == 0; ++L) {
      const auto* io = src->info(opt.layer_prefix + std::to_string(L) +
                                 ".self_attn.o_proj.weight");
      if (io != nullptr && io->shape.size() == 2) { QD = (int)io->shape[1]; }
    }
    const auto cq = load_calib_(opt.calib_dir, "qkv", nL, H);
    // gateup/down calib only feed the dense-MLP fold; skipped for a pure-MoE
    // stack (FFN==0), whose experts are plain-quantized in the main pass.
    const auto cg = FFN > 0 ? load_calib_(opt.calib_dir, "gateup", nL, H)
                            : std::vector<float>{};
    const auto cd = FFN > 0 ? load_calib_(opt.calib_dir, "down", nL, FFN)
                            : std::vector<float>{};
    if (cq.empty() || (FFN > 0 && (cg.empty() || cd.empty()))) {
      return fail("smoothquant: calib stats missing in " + opt.calib_dir);
    }
    // o_proj clip needs its own input (attn-output) calib. It is OPTIONAL: the
    // fold loop's o_proj clip is guarded by !co.empty(), so when calib_o.f32 is
    // absent the o_proj is simply quantized unclipped (qkv/gate/up/down still
    // clip). The on-device auto-calibration does not tap the o_proj input, so
    // don't hard-fail on it -- only an offline calib_dir carries calib_o.f32.
    const auto co = (opt.awq_clip && QD > 0)
                        ? load_calib_(opt.calib_dir, "o", nL, QD)
                        : std::vector<float>{};
    if (opt.awq_clip && QD > 0 && co.empty() && S) {
      S->log_normal(fmt(
          "model-quantize: awq_clip has no calib_o.f32 in {} -- o_proj is "
          "quantized unclipped (supply a calib_dir with calib_o.f32 to clip "
          "the attention output too)", opt.calib_dir));
    }
    const int RS = 8;   // row-subsample stride for the AWQ error estimate

    // One quantized linear awaiting write: name + (folded) f32 weights + dims.
    struct Mat { std::string name; std::vector<float> W; int N = 0, K = 0; };

    if (S) {
      S->log_normal(fmt(
          "model-quantize: AWQ/SmoothQuant fold over {} layers", nL));
    }
    for (int L = 0; L < nL; ++L) {
      if (stop()) { return fail("model-quantize: stopped by request"); }
      if (S) { S->log_verbose(fmt("  fold layer {}/{}", L + 1, nL)); }
      bar.update((std::uint64_t)L, (std::uint64_t)nL, "fold");
      const std::string p = opt.layer_prefix + std::to_string(L) + ".";
      auto qb = [&](const std::string& leaf) { return tbits(p + leaf + ".weight"); };

      // MoE layer? Its MLP is the 3D expert stack (no mlp.gate_proj), so the
      // standard-MLP AWQ fold is skipped and the experts/shared/router are
      // plain-quantized in the main pass. The attention fold below still runs
      // (full-attn or GDN in-projection group), so awq=true does not crash on
      // a MoE checkpoint.
      const bool is_moe_layer =
          src->info(p + "mlp.experts.gate_up_proj") != nullptr;

      // ---- MLP (dense layers only; identical for full-attn and GDN) ----
      int Ng = 0, Kg = 0, Nu = 0, Ku = 0, Nd = 0, Kd = 0, Hi, Hp;
      std::vector<float> Wg, Wu, Wd, sg, sd;
      auto inln = load_f32(p + "input_layernorm.weight", Hi, Hp);
      auto postln = load_f32(p + "post_attention_layernorm.weight", Hp, Hi);
      if (inln.empty() || postln.empty()) {
        return fail("smoothquant: norm load failed at layer " +
                    std::to_string(L));
      }
      if (!is_moe_layer) {
        Wg = load_f32(p + "mlp.gate_proj.weight", Ng, Kg);
        Wu = load_f32(p + "mlp.up_proj.weight", Nu, Ku);
        Wd = load_f32(p + "mlp.down_proj.weight", Nd, Kd);
        if (Wg.empty() || Wu.empty() || Wd.empty()) {
          return fail("smoothquant: MLP load failed at layer " +
                      std::to_string(L));
        }
      }
      // Zero-centered RMSNorm fold (raw-HF Qwen3.5/3.6): the deployed norm is
      // (1 + weight), so fold the +1 BEFORE the AWQ scale folds below (which
      // divide the norm by the per-channel scale) and the final norm_write.
      if (opt.norm_offset) {
        for (float& x : inln) { x += 1.0f; }
        for (float& x : postln) { x += 1.0f; }
      }
      if (!is_moe_layer) {
        // s_gateup (shared input = post_attention_layernorm output).
        awq_search(&cg[(std::size_t)L * H], H,
                   {{Wg.data(), Ng}, {Wu.data(), Nu}},
                   opt.bits, opt.group, false, RS, sg);
        for (int c = 0; c < H; ++c) { postln[c] /= sg[c]; }
        scale_cols(Wg, Ng, H, sg, false); scale_cols(Wu, Nu, H, sg, false);
        // s_down (input = silu(gate)*up): fold into up rows, down cols.
        awq_search(&cd[(std::size_t)L * FFN], FFN, {{Wd.data(), Nd}},
                   opt.bits, opt.group, true, RS, sd);
        scale_rows(Wu, Nu, Ku, sd);          // up out-channel c *= sd[c]
        scale_cols(Wd, Nd, FFN, sd, true);   // down in-channel c *= 1/sd[c]
      }
      // MoE shared gate/up input fold: experts SHARE the post_attention_
      // layernorm output, so derive ONE per-input-channel scale s[H] from
      // calib_gateup[L] and fold 1/s into post_attention_layernorm here; the
      // main loop folds s into the input columns of the router, every expert
      // gate/up, the shared expert gate/up, and the shared-expert gate (all
      // identical-input consumers -> Y unchanged). The alpha is picked from a
      // representative aggregate of those identical-input weights (router +
      // shared expert gate/up; cheap, no big expert load) -- the fold itself
      // is fp-exact regardless of the set. moe_s_in[L] feeds the main loop.
      if (is_moe_layer && !moe_cgu.empty()) {
        std::vector<std::vector<float>> hold;   // own the f32 representatives
        hold.reserve(3 + 16);   // router/shared + up to 16 sampled experts;
                                // reserved so rmats data() pointers stay valid
        std::vector<std::pair<const float*, int>> rmats;
        auto add_rep = [&](const char* leaf) {
          int Nr, Kr;
          auto W = load_f32(p + leaf + ".weight", Nr, Kr);
          if (!W.empty() && Kr == H) {
            hold.push_back(std::move(W));
            rmats.emplace_back(hold.back().data(), Nr);
          }
        };
        add_rep("mlp.gate");
        add_rep("mlp.shared_expert.gate_proj");
        add_rep("mlp.shared_expert.up_proj");
        // The fold is APPLIED to all 256 experts' gate/up, so optimize the
        // alpha over the EXPERTS (which dominate), not just the router/shared
        // proxy. Sample a spread of experts from the fused [E,2I,H] slab
        // (rows [0:I]=gate, [I:2I]=up) into f32 and add to the search set.
        if (moe_E > 0 && moe_I > 0) {
          SharedBuffer gu = src->load(p + "mlp.experts.gate_up_proj", _mc);
          if (!gu.empty()) {
            const auto* g16 = static_cast<const std::uint16_t*>(gu.contents());
            const std::size_t twoI = (std::size_t)2 * moe_I;
            const int n_s = std::min(moe_E, 16);
            const int step = std::max(1, moe_E / n_s);
            for (int e = 0; e < moe_E; e += step) {
              std::vector<float> W((std::size_t)twoI * H);  // expert e gate|up
              const std::size_t base = (std::size_t)e * twoI * H;
              for (std::size_t i = 0; i < W.size(); ++i) {
                W[i] = bf16_to_f32_(g16[base + i]);
              }
              hold.push_back(std::move(W));
              rmats.emplace_back(hold.back().data(), (int)twoI);
            }
          }
        }
        if (!rmats.empty()) {
          std::vector<float> sin;
          awq_search(&moe_cgu[(std::size_t)L * H], H, rmats, opt.bits,
                     opt.group, false, RS, sin);
          for (int c = 0; c < H; ++c) { postln[c] /= sin[c]; }
          moe_s_in[L] = std::move(sin);
        }
      }

      // ---- attention: full-attn (q/k/v/o) OR gated-DeltaNet (in_proj_*) ----
      // The "in-projection group" shares the input_layernorm output (K==H);
      // a single AWQ scale s folds 1/s into input_layernorm and s into every
      // group member's columns (fp-equivalent: the attn/GDN core reads an
      // unchanged W@x). The output projection (o_proj / out_proj) reads a
      // post-core activation with no foldable preceding linear, so -- like the
      // full-attn o_proj has always been -- it is quantized but NOT scale-
      // folded (it still takes the optional per-group clip).
      const bool is_gdn =
          src->info(p + "linear_attn.in_proj_qkv.weight") != nullptr;
      std::vector<Mat> ingroup;   // share input_layernorm output (K==H)
      Mat outproj;                // o_proj / out_proj (quantized, no fold)
      auto load_into = [&](std::vector<Mat>& dst, const std::string& leaf)
          -> bool {
        Mat mat; mat.name = leaf;
        mat.W = load_f32(p + leaf + ".weight", mat.N, mat.K);
        if (mat.W.empty()) { return false; }
        dst.push_back(std::move(mat));
        return true;
      };
      bool lok = true;
      if (is_gdn) {
        for (const char* leaf : {"linear_attn.in_proj_qkv",
             "linear_attn.in_proj_a", "linear_attn.in_proj_b",
             "linear_attn.in_proj_z"}) {
          lok = lok && load_into(ingroup, leaf);
        }
        outproj.name = "linear_attn.out_proj";
        outproj.W = load_f32(p + "linear_attn.out_proj.weight",
                             outproj.N, outproj.K);
        lok = lok && !outproj.W.empty();
      } else {
        for (const char* leaf : {"self_attn.q_proj", "self_attn.k_proj",
             "self_attn.v_proj"}) {
          lok = lok && load_into(ingroup, leaf);
        }
        outproj.name = "self_attn.o_proj";
        outproj.W = load_f32(p + "self_attn.o_proj.weight",
                             outproj.N, outproj.K);
        lok = lok && !outproj.W.empty();
      }
      if (!lok) {
        return fail("smoothquant: attn load failed at layer " +
                    std::to_string(L));
      }
      // s_in over the input_layernorm-output channels (the "qkv" calib slot,
      // collected for every layer regardless of attention type).
      std::vector<std::pair<const float*, int>> imats;
      for (const auto& mm : ingroup) {
        if (mm.K != H) {
          return fail("smoothquant: in-proj K!=H at layer " +
                      std::to_string(L) + " (" + mm.name + ")");
        }
        imats.emplace_back(mm.W.data(), mm.N);
      }
      std::vector<float> si;
      awq_search(&cq[(std::size_t)L * H], H, imats, opt.bits, opt.group, false,
                 RS, si);
      for (int c = 0; c < H; ++c) { inln[c] /= si[c]; }
      for (auto& mm : ingroup) { scale_cols(mm.W, mm.N, H, si, false); }

      // ---- optional AWQ per-group clip (on the folded weights) ----
      if (opt.awq_clip) {
        std::vector<float> ain((std::size_t)H);
        for (int c = 0; c < H; ++c) {
          ain[(std::size_t)c] = cq[(std::size_t)L * H + c] / si[c];
        }
        for (auto& mm : ingroup) {
          awq_clip_search(mm.W.data(), mm.N, H, qb(mm.name), opt.group,
                          ain.data());
        }
        // o_proj clip uses its own attn-output calib (full-attn only).
        if (!is_gdn && QD > 0 && !co.empty()) {
          awq_clip_search(outproj.W.data(), outproj.N, outproj.K,
                          qb(outproj.name), opt.group,
                          &co[(std::size_t)L * QD]);
        }
        if (!is_moe_layer) {
          std::vector<float> agu((std::size_t)H);
          for (int c = 0; c < H; ++c) {
            agu[(std::size_t)c] = cg[(std::size_t)L * H + c] / sg[c];
          }
          std::vector<float> ad((std::size_t)FFN);
          for (int c = 0; c < FFN; ++c) {
            ad[(std::size_t)c] = cd[(std::size_t)L * FFN + c] * sd[c];
          }
          awq_clip_search(Wg.data(), Ng, H, qb("mlp.gate_proj"), opt.group,
                          agu.data());
          awq_clip_search(Wu.data(), Nu, H, qb("mlp.up_proj"), opt.group,
                          agu.data());
          awq_clip_search(Wd.data(), Nd, FFN, qb("mlp.down_proj"), opt.group,
                          ad.data());
        }
      }

      // ---- write ----
      bool ok = true;
      for (const auto& mm : ingroup) {
        ok = ok && quant_write(p + mm.name, mm.W, mm.N, mm.K, qb(mm.name));
      }
      ok = ok &&
          quant_write(p + outproj.name, outproj.W, outproj.N, outproj.K,
                      qb(outproj.name)) &&
          norm_write(p + "input_layernorm.weight", inln) &&
          norm_write(p + "post_attention_layernorm.weight", postln);
      // Dense MLP (skipped on MoE layers -- experts plain-quantized later).
      if (ok && !is_moe_layer) {
        ok = quant_write(p + "mlp.gate_proj", Wg, Ng, Kg,
                         qb("mlp.gate_proj")) &&
             quant_write(p + "mlp.up_proj", Wu, Nu, Ku, qb("mlp.up_proj")) &&
             quant_write(p + "mlp.down_proj", Wd, Nd, Kd, qb("mlp.down_proj"));
      }
      if (!ok) {
        return fail("smoothquant: write failed at layer " + std::to_string(L));
      }
      handled.insert(p + "input_layernorm.weight");
      handled.insert(p + "post_attention_layernorm.weight");
      handled.insert(p + outproj.name + ".weight");
      for (const auto& mm : ingroup) { handled.insert(p + mm.name + ".weight"); }
      if (!is_moe_layer) {
        for (const char* sfx : {"mlp.gate_proj.weight", "mlp.up_proj.weight",
                                "mlp.down_proj.weight"}) {
          handled.insert(p + sfx);
        }
      }
      // ingroup + out (+ gate/up/down on dense layers).
      n_quant += (int)ingroup.size() + 1 + (is_moe_layer ? 0 : 3);
    }
  }

  // Quantize a 2D fp linear [N,K] (bf16/f16 source buffer) at `bits`, with an
  // OPTIONAL per-input-channel column scale `col_scale[K]` (the MoE shared
  // gate/up input fold: W[:,c] *= col_scale[c], fp-equivalent to the 1/scale
  // folded into post_attention_layernorm). Writes the affine triple under pfx.
  auto quant_2d_buf = [&](const std::string& pfx, const SharedBuffer& in_raw,
                          const std::string& dtype_raw, int N, int K, int bits,
                          const float* col_scale) -> bool {
    // An FP32 source (the Wan experts, and any other checkpoint that ships
    // full precision) is narrowed to BF16 first, so every branch below sees
    // one of the two widths it already handles. BF16 and not F16 on
    // purpose: it keeps FP32's exponent range, so nothing can overflow on
    // the way in, and its 8-bit mantissa is far finer than the 4- or 8-bit
    // step this is about to quantize to -- the narrowing is invisible in
    // the result.
    const SharedBuffer nbuf =
        dtype_raw == "F32" ? narrow_f32_bf16_(_mc, in_raw, (std::size_t)N * K)
                           : SharedBuffer{};
    if (dtype_raw == "F32" && nbuf.empty()) { return false; }
    const SharedBuffer& in = dtype_raw == "F32" ? nbuf : in_raw;
    const std::string dtype = dtype_raw == "F32" ? std::string("BF16")
                                                 : dtype_raw;
    SharedBuffer w, s, b;
    bool ok;
    const bool bf16_fit =
        sc == Scales::kFitBf16 ||
        (sc == Scales::kF16 && opt.bf16_scales);
    if (bf16_fit && bits == 8 && opt.group == 64 && dtype == "BF16" &&
        col_scale == nullptr) {
      // The in-memory w8 build's own kernel (bf16 library): bf16 scales,
      // codes fit to them -- the arithmetic of affine_quant_fit_*'s, rows
      // in place. See QuantizeOptions::bf16_scales / run_dtype.
      if (!quant_rows_bf16_(_mc, in, N, K, w, s, b)) { return false; }
      const std::int64_t wcols = (std::int64_t)K / 4;
      const std::int64_t gcols = (std::int64_t)K / 64;
      return wr.add(pfx + ".weight", "U32", {N, wcols}, w.contents(),
                    w.byte_size()) &&
             wr.add(pfx + ".scales", "BF16", {N, gcols}, s.contents(),
                    s.byte_size()) &&
             wr.add(pfx + ".biases", "BF16", {N, gcols}, b.contents(),
                    b.byte_size());
    }
    if (col_scale != nullptr) {
      SharedBuffer f = _mc->make_shared_buffer((std::size_t)N * K * 2);
      if (f.empty()) { return false; }
      auto* d = static_cast<_Float16*>(f.contents());
      if (dtype == "BF16") {
        const auto* sp = static_cast<const std::uint16_t*>(in.contents());
        for (int n = 0; n < N; ++n) {
          for (int c = 0; c < K; ++c) {
            d[(std::size_t)n * K + c] =
                (_Float16)(bf16_to_f32_(sp[(std::size_t)n * K + c]) *
                           col_scale[c]);
          }
        }
      } else {
        const auto* sp = static_cast<const _Float16*>(in.contents());
        for (int n = 0; n < N; ++n) {
          for (int c = 0; c < K; ++c) {
            d[(std::size_t)n * K + c] =
                (_Float16)((float)sp[(std::size_t)n * K + c] * col_scale[c]);
          }
        }
      }
      ok = q.quantize_linear(f, false, N, K, bits, opt.group, opt.clip,
                             w, s, b, sc);
    } else {
      ok = q.quantize_linear(in, dtype == "BF16", N, K, bits, opt.group,
                             opt.clip, w, s, b, sc);
    }
    if (!ok) { return false; }
    const std::int64_t wcols = (std::int64_t)K * bits / 32;
    const std::int64_t gcols = (std::int64_t)K / opt.group;
    return wr.add(pfx + ".weight", "U32", {N, wcols}, w.contents(),
                  w.byte_size()) &&
           wr.add(pfx + ".scales", sdt, {N, gcols}, s.contents(),
                  s.byte_size()) &&
           wr.add(pfx + ".biases", sdt, {N, gcols}, b.contents(),
                  b.byte_size());
  };

  // DiT AWQ: load the weight to f32, activation-aware clip its groups
  // (awq_clip_search with the per-input-channel `act`), then quantize at clip=1.
  auto clip_quant = [&](const std::string& pfx, const SharedBuffer& in,
                        const std::string& dtype, int N, int K, int bits,
                        const float* act) -> bool {
    std::vector<float> W((std::size_t)N * K);
    if (dtype == "F32") {
      std::memcpy(W.data(), in.contents(), W.size() * sizeof(float));
    } else if (dtype == "BF16") {
      const auto* sp = static_cast<const std::uint16_t*>(in.contents());
      for (std::size_t i = 0; i < W.size(); ++i) { W[i] = bf16_to_f32_(sp[i]); }
    } else {
      const auto* sp = static_cast<const _Float16*>(in.contents());
      for (std::size_t i = 0; i < W.size(); ++i) { W[i] = (float)sp[i]; }
    }
    awq_clip_search(W.data(), N, K, bits, opt.group, act);
    SharedBuffer f = _mc->make_shared_buffer((std::size_t)N * K * 2);
    if (f.empty()) { return false; }
    auto* d = static_cast<_Float16*>(f.contents());
    for (std::size_t i = 0; i < W.size(); ++i) { d[i] = (_Float16)W[i]; }
    return quant_2d_buf(pfx, f, "F16", N, K, bits, nullptr);
  };

  // ---- DiT FFN AWQ scale fold (dit_awq) -----------------------------------
  // The ONE exact smoothing fold available in the DiT: the ff.down input (the
  // SwiGLU output silu(gate(x))*up(x)) has NO adaLN modulation, so -- like the
  // LM's down<-up fold -- the AWQ scale sd folds fp-equivalently into ff.up rows
  // (up out-channel c *= sd[c]) and ff.down cols (down in-channel c *= 1/sd[c]);
  // ff.gate is untouched. Per block: search sd from calib_down, fold, then clip
  // (full AWQ = smooth+clip) and quantize; mark handled so the plain loop skips
  // them (ff.gate + qkv/o still clip-only there, the adaLN fold being obstructed).
  if (opt.dit_awq && !dit_cd.empty() && opt.n_layers > 0) {
    auto to_buf = [&](const std::vector<float>& W) {
      SharedBuffer f = _mc->make_shared_buffer(W.size() * 2);
      if (!f.empty()) {
        auto* d = static_cast<_Float16*>(f.contents());
        for (std::size_t i = 0; i < W.size(); ++i) { d[i] = (_Float16)W[i]; }
      }
      return f;
    };
    int folded = 0;
    for (int L = 0; L < opt.n_layers; ++L) {
      if (stop()) {
        bar.finish();
        return fail("model-quantize: stopped by request");
      }
      bar.update((std::uint64_t)L + 1, (std::uint64_t)opt.n_layers,
                 "dit-fold");
      if (S != nullptr) {
        S->log_debug(fmt("DiT fold: block {}/{} (ff.down <- ff.up)", L + 1,
                         opt.n_layers));
      }
      const std::string pu = "transformer_blocks." + std::to_string(L) + ".ff.up";
      const std::string pd = "transformer_blocks." + std::to_string(L) + ".ff.down";
      int Nu = 0, Ku = 0, Nd = 0, Kd = 0;
      std::vector<float> Wu = load_f32(pu + ".weight", Nu, Ku);
      std::vector<float> Wd = load_f32(pd + ".weight", Nd, Kd);
      if (Wu.empty() || Wd.empty()) { continue; }
      if (Kd != dit_dd || (std::size_t)(L + 1) * dit_dd > dit_cd.size()) {
        continue;
      }
      const float* act = dit_cd.data() + (std::size_t)L * dit_dd;  // [FF]
      const int bu = tbits(pu + ".weight"), bd = tbits(pd + ".weight");
      std::vector<float> sd;
      std::vector<std::pair<const float*, int>> mats = {{Wd.data(), Nd}};
      // The alpha search self-disables (sd->1) when smoothing doesn't reduce
      // the activation-weighted error -- e.g. the DiT's SwiGLU output has
      // extreme single-channel outliers (~500x) that clipping handles but
      // group-affine smoothing (clamped [0.1,10]) can't, so it picks identity
      // and the fold reduces to the clip result. It still helps models whose
      // down path has the milder multi-channel salience AWQ smoothing exploits.
      awq_search(act, Kd, mats, bd, opt.group, /*inv=*/true, 8, sd);
      scale_rows(Wu, Nu, Ku, sd);          // up out-channel c *= sd[c]
      scale_cols(Wd, Nd, Kd, sd, true);    // down in-channel c *= 1/sd[c]
      // AWQ clip (smooth+clip) with the per-input-channel calib.
      if (dit_dq == Ku && (std::size_t)(L + 1) * dit_dq <= dit_cg.size()) {
        awq_clip_search(Wu.data(), Nu, Ku, bu, opt.group,
                        dit_cg.data() + (std::size_t)L * dit_dq);
      }
      awq_clip_search(Wd.data(), Nd, Kd, bd, opt.group, act);
      if (!quant_2d_buf(pu, to_buf(Wu), "F16", Nu, Ku, bu, nullptr) ||
          !quant_2d_buf(pd, to_buf(Wd), "F16", Nd, Kd, bd, nullptr)) {
        return fail("model-quantize: DiT FFN fold failed at L=" +
                    std::to_string(L));
      }
      handled.insert(pu + ".weight");
      handled.insert(pd + ".weight");
      ++folded;
    }
    if (S != nullptr) {
      S->log_normal(fmt("model-quantize: DiT FFN AWQ scale fold on {} blocks "
                        "(ff.down <- ff.up)", folded));
    }
  }

  // ---- FLUX.2 AWQ smoothing fold (dit_awq, flux2) -------------------------
  // The unmodulated paths in the FLUX DiT: the SwiGLU output feeding
  // ff.linear_out (double stream, img + txt) and the mlp columns of to_out
  // (single stream) have NO adaLN modulation between them and their producer,
  // so an AWQ scale sd folds fp-equivalently -- producer UP-half rows *= sd,
  // consumer cols *= 1/sd. The fused gate|up means "up" is the SECOND half of
  // linear_in / the mlp-up slice of to_qkv_mlp_proj. Then clip (smooth+clip) and
  // quantize; mark handled so the plain loop skips them. The attention Linears
  // (to_q/k/v/out, add_*, single qkv) keep clip-only there (adaLN-obstructed).
  if (opt.dit_awq && dit_flux2_fam) {
    auto fx = [&](const char* g, int L, int dim) -> const float* {
      auto it = dit_fx.find(g);
      if (it == dit_fx.end() ||
          (std::size_t)(L + 1) * dim > it->second.size()) {
        return nullptr;
      }
      return it->second.data() + (std::size_t)L * dim;
    };
    // One double-stream FF (img or txt): linear_in [2*inner, hidden] (fused
    // gate|up) -> SwiGLU -> linear_out [hidden, inner].
    auto fold_dbl = [&](int L, const std::string& ip, const std::string& op,
                        const char* ffg, const char* n2g) -> int {
      int Ni = 0, Ki = 0, No = 0, Ko = 0;
      std::vector<float> Wi = load_f32(ip + ".weight", Ni, Ki);
      std::vector<float> Wo = load_f32(op + ".weight", No, Ko);
      if (Wi.empty() || Wo.empty()) { return 0; }
      const int inner = Ni / 2;
      if (Ko != inner) { return 0; }
      const int bi = tbits(ip + ".weight"), bo = tbits(op + ".weight");
      const float* act = fx(ffg, L, inner);   // swiglu-output abs-max [inner]
      if (act != nullptr) {
        std::vector<float> sd;
        std::vector<std::pair<const float*, int>> mats = {{Wo.data(), No}};
        awq_search(act, inner, mats, bo, opt.group, /*inv=*/true, 8, sd);
        std::vector<float> rs((std::size_t)Ni, 1.0f);    // up rows only
        for (int c = 0; c < inner; ++c) {
          rs[(std::size_t)(inner + c)] = sd[(std::size_t)c];
        }
        scale_rows(Wi, Ni, Ki, rs);
        scale_cols(Wo, No, Ko, sd, true);
      }
      const float* cin = fx(n2g, L, Ki);         // linear_in input (norm2)
      if (cin != nullptr) {
        awq_clip_search(Wi.data(), Ni, Ki, bi, opt.group, cin);
      }
      if (act != nullptr) {
        awq_clip_search(Wo.data(), No, Ko, bo, opt.group, act);
      }
      if (!quant_write(ip, Wi, Ni, Ki, bi) ||
          !quant_write(op, Wo, No, Ko, bo)) {
        return -1;
      }
      handled.insert(ip + ".weight");
      handled.insert(op + ".weight");
      return 1;
    };
    int nd = 0;
    for (int L = 0;; ++L) {
      if (stop()) { return fail("model-quantize: stopped by request"); }
      const std::string p = "transformer_blocks." + std::to_string(L) + ".";
      int tN = 0, tK = 0;
      if (load_f32(p + "ff.linear_in.weight", tN, tK).empty()) { break; }
      const int a = fold_dbl(L, p + "ff.linear_in", p + "ff.linear_out",
                             "dbl_ffact_img", "dbl_norm2_img");
      const int b = fold_dbl(L, p + "ff_context.linear_in",
                             p + "ff_context.linear_out", "dbl_ffact_txt",
                             "dbl_norm2_txt");
      if (a < 0 || b < 0) {
        return fail("model-quantize: flux2 fold (double)");
      }
      ++nd;
    }
    // Single stream: to_qkv_mlp_proj [3*hidden + 2*smlp, hidden]; the mlp-up
    // slice feeds to_out [hidden, hidden+smlp] cols [hidden:].
    int ns = 0;
    for (int L = 0;; ++L) {
      if (stop()) { return fail("model-quantize: stopped by request"); }
      const std::string p =
          "single_transformer_blocks." + std::to_string(L) + ".";
      int Nq = 0, Kq = 0, No = 0, Ko = 0;
      std::vector<float> Wq = load_f32(p + "attn.to_qkv_mlp_proj.weight", Nq, Kq);
      std::vector<float> Wo = load_f32(p + "attn.to_out.weight", No, Ko);
      if (Wq.empty() || Wo.empty()) { break; }
      const int hidden = Kq;
      const int smlp = (Nq - 3 * hidden) / 2;
      if (smlp <= 0 || Ko != hidden + smlp) { continue; }
      const int bq = tbits(p + "attn.to_qkv_mlp_proj.weight");
      const int bo = tbits(p + "attn.to_out.weight");
      const float* cat = fx("sgl_cat", L, hidden + smlp);   // to_out input
      if (cat != nullptr) {
        const float* act = cat + hidden;                    // mlp portion [smlp]
        std::vector<float> sub((std::size_t)No * smlp);     // to_out mlp cols
        for (int n = 0; n < No; ++n) {
          for (int c = 0; c < smlp; ++c) {
            sub[(std::size_t)n * smlp + c] = Wo[(std::size_t)n * Ko + hidden + c];
          }
        }
        std::vector<float> sd;
        awq_search(act, smlp, {{sub.data(), No}}, bo, opt.group, true, 8, sd);
        std::vector<float> rs((std::size_t)Nq, 1.0f);       // mlp-up rows only
        for (int c = 0; c < smlp; ++c) {
          rs[(std::size_t)(3 * hidden + smlp + c)] = sd[(std::size_t)c];
        }
        scale_rows(Wq, Nq, Kq, rs);
        std::vector<float> cs((std::size_t)Ko, 1.0f);       // to_out mlp cols
        for (int c = 0; c < smlp; ++c) { cs[(std::size_t)(hidden + c)] = sd[(std::size_t)c]; }
        scale_cols(Wo, No, Ko, cs, true);
      }
      const float* cq = fx("sgl_norm", L, hidden);
      if (cq != nullptr) { awq_clip_search(Wq.data(), Nq, Kq, bq, opt.group, cq); }
      if (cat != nullptr) { awq_clip_search(Wo.data(), No, Ko, bo, opt.group, cat); }
      if (!quant_write(p + "attn.to_qkv_mlp_proj", Wq, Nq, Kq, bq) ||
          !quant_write(p + "attn.to_out", Wo, No, Ko, bo)) {
        return fail("model-quantize: flux2 fold (single)");
      }
      handled.insert(p + "attn.to_qkv_mlp_proj.weight");
      handled.insert(p + "attn.to_out.weight");
      ++ns;
    }
    if (S != nullptr) {
      S->log_normal(fmt("model-quantize: FLUX.2 AWQ smoothing fold on {} double "
                        "+ {} single blocks (SwiGLU out <- linear_in up)",
                        nd, ns));
    }
  }

  // ---- MoE 3D expert bridge (raw-HF Qwen3.5/3.6 MoE) ----------------------
  // The HF checkpoint stores experts as fused 3D slabs; vpipe's MoE loader
  // wants per-projection switch_mlp.* affine triples. Quantize each expert's
  // [rows, K] slab (group-affine, opt.bits) and assemble them contiguously
  // into one 3D tensor [E, rows, ...] -- exactly the layout interleave_moe
  // reads straight through. `src3d` is bf16; per expert e the slab starts at
  // element (e*estride + roff) and is `rows` rows of K columns.
  auto quant_experts = [&](const std::string& pfx, const std::uint16_t* src3d,
                           int E, int rows, int K, std::size_t estride,
                           std::size_t roff, int bits) -> bool {
    const std::int64_t wcols = (std::int64_t)K * bits / 32;
    const std::int64_t gcols = (std::int64_t)K / opt.group;
    const std::size_t we = (std::size_t)rows * (std::size_t)wcols * 4;
    const std::size_t ge = (std::size_t)rows * (std::size_t)gcols * 2;
    SharedBuffer W = _mc->make_shared_buffer((std::size_t)E * we);
    SharedBuffer S = _mc->make_shared_buffer((std::size_t)E * ge);
    SharedBuffer B = _mc->make_shared_buffer((std::size_t)E * ge);
    SharedBuffer slab = _mc->make_shared_buffer((std::size_t)rows * K * 2);
    if (W.empty() || S.empty() || B.empty() || slab.empty()) { return false; }
    auto* sd = static_cast<std::uint16_t*>(slab.contents());
    for (int e = 0; e < E; ++e) {
      std::memcpy(sd, src3d + (std::size_t)e * estride + roff,
                  (std::size_t)rows * K * 2);
      SharedBuffer w, s, b;
      if (!q.quantize_linear(slab, /*src_bf16=*/true, rows, K, bits, opt.group,
                             opt.clip, w, s, b, sc)) {
        return false;
      }
      std::memcpy((char*)W.contents() + (std::size_t)e * we,
                  w.contents(), we);
      std::memcpy((char*)S.contents() + (std::size_t)e * ge,
                  s.contents(), ge);
      std::memcpy((char*)B.contents() + (std::size_t)e * ge,
                  b.contents(), ge);
    }
    return wr.add(pfx + ".weight", "U32", {E, rows, wcols}, W.contents(),
                  W.byte_size()) &&
           wr.add(pfx + ".scales", sdt, {E, rows, gcols}, S.contents(),
                  S.byte_size()) &&
           wr.add(pfx + ".biases", sdt, {E, rows, gcols}, B.contents(),
                  B.byte_size());
  };
  // As quant_experts, but each expert's f32 [rows,K] slab is produced by a
  // `fold` callback (applies the per-expert AWQ folds/clip in host f32) before
  // quantizing. One expert's f32 is held at a time (~rows*K*4 bytes); the bf16
  // source stays mmapped/loaded by the caller. fp-equivalent: the folds cancel
  // against the matching norm/up-row fold, so the MoE output is unchanged.
  auto quant_experts_fold =
      [&](const std::string& pfx, const std::uint16_t* src3d, int E, int rows,
          int K, std::size_t estride, std::size_t roff, int bits,
          const std::function<void(int, const std::uint16_t*, float*)>& fold)
      -> bool {
    const std::int64_t wcols = (std::int64_t)K * bits / 32;
    const std::int64_t gcols = (std::int64_t)K / opt.group;
    const std::size_t we = (std::size_t)rows * (std::size_t)wcols * 4;
    const std::size_t ge = (std::size_t)rows * (std::size_t)gcols * 2;
    SharedBuffer W = _mc->make_shared_buffer((std::size_t)E * we);
    SharedBuffer S = _mc->make_shared_buffer((std::size_t)E * ge);
    SharedBuffer B = _mc->make_shared_buffer((std::size_t)E * ge);
    SharedBuffer slab = _mc->make_shared_buffer((std::size_t)rows * K * 2);
    if (W.empty() || S.empty() || B.empty() || slab.empty()) { return false; }
    auto* sd = static_cast<_Float16*>(slab.contents());
    std::vector<float> tmp((std::size_t)rows * K);
    for (int e = 0; e < E; ++e) {
      fold(e, src3d + (std::size_t)e * estride + roff, tmp.data());
      for (std::size_t i = 0; i < tmp.size(); ++i) { sd[i] = (_Float16)tmp[i]; }
      SharedBuffer w, s, b;
      if (!q.quantize_linear(slab, /*src_bf16=*/false, rows, K, bits,
                             opt.group, opt.clip, w, s, b, sc)) {
        return false;
      }
      std::memcpy((char*)W.contents() + (std::size_t)e * we,
                  w.contents(), we);
      std::memcpy((char*)S.contents() + (std::size_t)e * ge,
                  s.contents(), ge);
      std::memcpy((char*)B.contents() + (std::size_t)e * ge,
                  b.contents(), ge);
    }
    return wr.add(pfx + ".weight", "U32", {E, rows, wcols}, W.contents(),
                  W.byte_size()) &&
           wr.add(pfx + ".scales", sdt, {E, rows, gcols}, S.contents(),
                  S.byte_size()) &&
           wr.add(pfx + ".biases", sdt, {E, rows, gcols}, B.contents(),
                  B.byte_size());
  };
  // Quantize a 2D fp linear [N,K] at a forced bit width (router mlp.gate +
  // shared_expert_gate are w8 by the MoE convention, independent of opt.bits),
  // with an optional MoE shared gate/up input col fold (col_scale[K]).
  auto quant_2d_at = [&](const std::string& name, int bits,
                         const float* col_scale) -> bool {
    const auto* ti = src->info(name);
    if (ti == nullptr || ti->shape.size() != 2) { return false; }
    const int N = (int)ti->shape[0], K = (int)ti->shape[1];
    if (K % opt.group != 0) { return false; }
    SharedBuffer in = src->load(name, _mc);
    if (in.empty()) { return false; }
    const std::string pfx = name.substr(0, name.size() - 7);   // ".weight"
    return quant_2d_buf(pfx, in, ti->dtype, N, K, bits, col_scale);
  };

  int idx = 0;
  for (const auto& name : names) {
    if (stop()) { return fail("model-quantize: stopped by request"); }
    ++idx;
    bar.update((std::uint64_t)idx, names.size(), "quantize");
    if (handled.count(name) > 0) { continue; }
    const auto* ti = src->info(name);
    if (ti == nullptr) { continue; }

    // MTP head: the in-shard affine MTP loader decodes it as 4-bit g64, so
    // only emit the mtp.* tensors at that setting; otherwise drop them (the
    // head is then simply absent -> has_mtp() false -> pdecode fallback)
    // rather than writing a head the loader would mis-decode. At 4-bit g64
    // they flow through the generic path below: linears quantize by leaf
    // match, fc passes through, and the norms stay RAW (excluded from the
    // +1 fold) so the loader's load-time +1 is correct.
    if ((name.rfind("mtp.", 0) == 0 ||
         name.find(".mtp.") != std::string::npos) &&
        !opt.mtp_any_bits && (opt.bits != 4 || opt.group != 64)) {
      continue;
    }

    // ---- MoE expert slabs (3D) -> switch_mlp.* affine triples -----------
    if (ends_with(name, ".mlp.experts.gate_up_proj")) {
      if (ti->shape.size() != 3 || ti->dtype != "BF16") {
        return fail("model-quantize: bad experts.gate_up_proj: " + name);
      }
      const int E = (int)ti->shape[0], twoI = (int)ti->shape[1];
      const int H = (int)ti->shape[2], I = twoI / 2;
      if ((twoI & 1) || (H % opt.group) != 0) {
        return fail("model-quantize: bad gate_up dims: " + name);
      }
      SharedBuffer in = src->load(name, _mc);
      if (in.empty()) {
        return fail("model-quantize: load failed: " + name);
      }
      const auto* sp = static_cast<const std::uint16_t*>(in.contents());
      // base = "...mlp" (strip ".experts.gate_up_proj").
      const std::string base =
          name.substr(0, name.size() - 21);
      const std::size_t estride = (std::size_t)twoI * H;
      // HF concatenates gate (rows [0:I]) then up (rows [I:2I]) per slab.
      const int L = layer_of(name);
      const bool fold = L >= 0 && moe_s_in.count(L) > 0;
      if (fold) {
        // Shared gate/up input fold s[H] (cols) + per-expert gate/up clip
        // (calib_expert_gateup, act/s) + per-expert down fold s_e[I] on the
        // up OUTPUT rows (paired with the 1/s_e in down cols below).
        const std::vector<float>& sIn = moe_s_in[L];          // [H]
        const std::vector<float>& sDn = moe_s_down[L];        // [E*I]
        const float* ceg = moe_ceg.data() +
                           (std::size_t)L * moe_E * moe_H;     // [E*H]
        auto clip_gu = [&](int e, float* dst) {
          if (!opt.awq_clip) { return; }
          const float* eg = ceg + (std::size_t)e * H;
          bool zero = true;
          for (int c = 0; c < H; ++c) { if (eg[c] != 0.0f) { zero = false;
                                                              break; } }
          if (zero) { return; }
          std::vector<float> a((std::size_t)H);
          for (int c = 0; c < H; ++c) { a[(std::size_t)c] = eg[c] / sIn[c]; }
          awq_clip_search(dst, I, H, opt.bits, opt.group, a.data());
        };
        auto fold_gate = [&](int e, const std::uint16_t* se, float* dst) {
          for (int n = 0; n < I; ++n) {
            for (int c = 0; c < H; ++c) {
              dst[(std::size_t)n * H + c] =
                  bf16_to_f32_(se[(std::size_t)n * H + c]) * sIn[c];
            }
          }
          clip_gu(e, dst);
        };
        auto fold_up = [&](int e, const std::uint16_t* se, float* dst) {
          const float* sr = sDn.data() + (std::size_t)e * I;   // [I]
          for (int n = 0; n < I; ++n) {
            const float rn = sr[n];
            for (int c = 0; c < H; ++c) {
              dst[(std::size_t)n * H + c] =
                  bf16_to_f32_(se[(std::size_t)n * H + c]) * sIn[c] * rn;
            }
          }
          clip_gu(e, dst);
        };
        if (!quant_experts_fold(base + ".switch_mlp.gate_proj", sp, E, I, H,
                                estride, 0, opt.bits, fold_gate) ||
            !quant_experts_fold(base + ".switch_mlp.up_proj", sp, E, I, H,
                                estride, (std::size_t)I * H, opt.bits,
                                fold_up)) {
          return fail("model-quantize: expert gate/up fold failed: " + name);
        }
      } else if (!quant_experts(base + ".switch_mlp.gate_proj", sp, E, I, H,
                                estride, 0, opt.bits) ||
                 !quant_experts(base + ".switch_mlp.up_proj", sp, E, I, H,
                                estride, (std::size_t)I * H, opt.bits)) {
        return fail("model-quantize: expert gate/up quant failed: " + name);
      }
      n_quant += 2;
      continue;
    }
    if (ends_with(name, ".mlp.experts.down_proj")) {
      if (ti->shape.size() != 3 || ti->dtype != "BF16") {
        return fail("model-quantize: bad experts.down_proj: " + name);
      }
      const int E = (int)ti->shape[0], H = (int)ti->shape[1];
      const int I = (int)ti->shape[2];
      if ((I % opt.group) != 0) {
        return fail("model-quantize: bad down dims: " + name);
      }
      SharedBuffer in = src->load(name, _mc);
      if (in.empty()) {
        return fail("model-quantize: load failed: " + name);
      }
      const auto* sp = static_cast<const std::uint16_t*>(in.contents());
      // base = "...mlp" (strip ".experts.down_proj" = 18 chars).
      const std::string base = name.substr(0, name.size() - 18);
      const int L = layer_of(name);
      const bool fold = L >= 0 && moe_s_in.count(L) > 0;
      if (fold) {
        // Per-expert down input fold: derive s_e[I] from calib_expert_down
        // (the silu(gate_e)*up_e magnitude; AWQ inv form) and fold 1/s_e into
        // the down INPUT columns here -- the matching s_e on the up OUTPUT
        // rows is applied in the gate_up branch (processed AFTER down in the
        // sorted name order). Zero-stat (unrouted) experts -> s_e = 1 (skip).
        const float* ced = moe_ced.data() +
                           (std::size_t)L * moe_E * moe_I;     // [E*I]
        std::vector<float> sdn((std::size_t)E * I, 1.0f);
        std::vector<float> de((std::size_t)H * I);             // one [H,I]
        const int RS = 8;
        for (int e = 0; e < E; ++e) {
          const float* ce = ced + (std::size_t)e * I;
          bool zero = true;
          for (int c = 0; c < I; ++c) { if (ce[c] != 0.0f) { zero = false;
                                                              break; } }
          if (zero) { continue; }
          const std::uint16_t* se = sp + (std::size_t)e * H * I;
          for (std::size_t i = 0; i < de.size(); ++i) {
            de[i] = bf16_to_f32_(se[i]);
          }
          std::vector<float> s_e;
          awq_search(ce, I, {{de.data(), H}}, opt.bits, opt.group, true, RS,
                     s_e);
          for (int c = 0; c < I; ++c) { sdn[(std::size_t)e * I + c] = s_e[c]; }
        }
        moe_s_down[L] = std::move(sdn);
        const std::vector<float>& sDn = moe_s_down[L];
        auto fold_down = [&](int e, const std::uint16_t* se, float* dst) {
          const float* s_e = sDn.data() + (std::size_t)e * I;  // [I]
          for (int n = 0; n < H; ++n) {
            for (int c = 0; c < I; ++c) {
              dst[(std::size_t)n * I + c] =
                  bf16_to_f32_(se[(std::size_t)n * I + c]) / s_e[c];
            }
          }
        };
        if (!quant_experts_fold(base + ".switch_mlp.down_proj", sp, E, H, I,
                                (std::size_t)H * I, 0, opt.bits, fold_down)) {
          return fail("model-quantize: expert down fold failed: " + name);
        }
      } else if (!quant_experts(base + ".switch_mlp.down_proj", sp, E, H, I,
                                (std::size_t)H * I, 0, opt.bits)) {
        return fail("model-quantize: expert down quant failed: " + name);
      }
      if (S) { S->log_debug(fmt("  experts {}", name)); }
      ++n_quant;
      continue;
    }
    // ---- Gemma-4 MoE expert slabs (3D) -> per-projection affine triples ----
    // Gemma names the fused slabs `<layer>.experts.gate_up_proj` [E,2I,H]
    // (gate rows [0:I], up rows [I:2I]) and `<layer>.experts.down_proj`
    // [E,H,I], WITHOUT the Qwen `.mlp.` segment (so those branches above skip
    // them). Quantize per-expert group-affine at opt.bits and write gemma-
    // natural `<layer>.experts.{gate,up,down}_proj.{weight,scales,biases}`
    // triples the MetalGemmaModel MoE loader reads. Placed AFTER the Qwen
    // branches so a Qwen `.mlp.experts.*` name is consumed there first.
    if (ends_with(name, ".experts.gate_up_proj")) {
      if (ti->shape.size() != 3 || ti->dtype != "BF16") {
        return fail("model-quantize: bad experts.gate_up_proj: " + name);
      }
      const int E = (int)ti->shape[0], twoI = (int)ti->shape[1];
      const int H = (int)ti->shape[2], I = twoI / 2;
      if ((twoI & 1) || (H % opt.group) != 0) {
        return fail("model-quantize: bad gate_up dims: " + name);
      }
      SharedBuffer in = src->load(name, _mc);
      if (in.empty()) {
        return fail("model-quantize: load failed: " + name);
      }
      const auto* sp = static_cast<const std::uint16_t*>(in.contents());
      const std::string base = name.substr(0, name.size() - 21);
      const std::size_t estride = (std::size_t)twoI * H;
      if (!quant_experts(base + ".experts.gate_proj", sp, E, I, H, estride, 0,
                         opt.bits) ||
          !quant_experts(base + ".experts.up_proj", sp, E, I, H, estride,
                         (std::size_t)I * H, opt.bits)) {
        return fail("model-quantize: gemma expert gate/up quant: " + name);
      }
      if (S) { S->log_debug(fmt("  experts {}", name)); }
      n_quant += 2;
      continue;
    }
    if (ends_with(name, ".experts.down_proj")) {
      if (ti->shape.size() != 3 || ti->dtype != "BF16") {
        return fail("model-quantize: bad experts.down_proj: " + name);
      }
      const int E = (int)ti->shape[0], H = (int)ti->shape[1];
      const int I = (int)ti->shape[2];
      if ((I % opt.group) != 0) {
        return fail("model-quantize: bad down dims: " + name);
      }
      SharedBuffer in = src->load(name, _mc);
      if (in.empty()) {
        return fail("model-quantize: load failed: " + name);
      }
      const auto* sp = static_cast<const std::uint16_t*>(in.contents());
      const std::string base = name.substr(0, name.size() - 18);
      if (!quant_experts(base + ".experts.down_proj", sp, E, H, I,
                         (std::size_t)H * I, 0, opt.bits)) {
        return fail("model-quantize: gemma expert down quant: " + name);
      }
      if (S) { S->log_debug(fmt("  experts {}", name)); }
      ++n_quant;
      continue;
    }
    // Router + shared-expert gate -> w8 (the MoE w8 convention), regardless of
    // opt.bits, so the loader's qtri reads them as 8-bit affine. Both read the
    // shared post_attention_layernorm output, so they take the same s[H] input
    // col fold as the experts (fp-equivalent; K==H guard).
    if ((ends_with(name, ".mlp.gate.weight") && !opt.router_dense) ||
        ends_with(name, ".mlp.shared_expert_gate.weight")) {
      const int L = layer_of(name);
      const float* cs = (L >= 0 && moe_s_in.count(L) > 0 &&
                         ti->shape.size() == 2 && (int)ti->shape[1] == moe_H)
                            ? moe_s_in[L].data()
                            : nullptr;
      if (!quant_2d_at(name, 8, cs)) {
        return fail("model-quantize: w8 router/gate quant failed: " + name);
      }
      if (S) { S->log_debug(fmt("  router {}", name)); }
      ++n_quant;
      continue;
    }

    // Zero-centered RMSNorm fold: rewrite weight -> 1 + weight (bf16).
    if (norm_plus_one(name)) {
      int Nn, Kn;
      std::vector<float> v = load_f32(name, Nn, Kn);
      if (v.empty()) { return fail("model-quantize: norm load failed: " + name); }
      for (float& x : v) { x += 1.0f; }
      if (!norm_write(name, v)) {
        return fail("model-quantize: norm write failed: " + name);
      }
      ++n_pass;
      continue;
    }

    // A STACK (opt.quant_stacks): quantized along its last axis under its
    // own name.
    // (BF16 / F16 sources: the quantizer's two input forms.)
    if (!opt.quant_stacks.empty() && ti->shape.size() >= 2 &&
        (ti->dtype == "BF16" || ti->dtype == "F16")) {
      const std::size_t dot = name.rfind('.');
      const std::string sleaf =
          dot == std::string::npos ? name : name.substr(dot + 1);
      bool listed = false;
      for (const auto& l : opt.quant_stacks) {
        if (l == sleaf) { listed = true; break; }
      }
      bool sx = false;
      for (const auto& ex : opt.quant_exclude) {
        if (!ex.empty() && name.find(ex) != std::string::npos) {
          sx = true;
          break;
        }
      }
      const bool sscope = opt.quant_scope.empty() ||
                          name.find(opt.quant_scope) != std::string::npos;
      const std::int64_t last = ti->shape.back();
      if (listed && sscope && !sx && last % opt.group != 0) {
        ++n_group_skip;
        if (group_skip_k == 0) { group_skip_k = (int)last; }
        group_skip_bytes += (std::size_t)ti->nbytes;
      } else if (listed && sscope && !sx) {
        std::int64_t rows = 1;
        for (std::size_t i = 0; i + 1 < ti->shape.size(); ++i) {
          rows *= ti->shape[i];
        }
        SharedBuffer in = src->load(name, _mc);
        if (in.empty()) {
          return fail("model-quantize: load failed: " + name);
        }
        const int tb = tbits(name);
        SharedBuffer w, s, b;
        if (!q.quantize_linear(in, ti->dtype == "BF16", (int)rows,
                               (int)last, tb, opt.group, opt.clip, w, s, b,
                               sc)) {
          return fail("model-quantize: stack quant failed: " + name);
        }
        std::vector<std::int64_t> ws = ti->shape, gs = ti->shape;
        ws.back() = last * tb / 32;
        gs.back() = last / opt.group;
        if (!wr.add(name, "U32", ws, w.contents(), w.byte_size()) ||
            !wr.add(name + ".scales", sdt, gs, s.contents(),
                    s.byte_size()) ||
            !wr.add(name + ".biases", sdt, gs, b.contents(),
                    b.byte_size())) {
          return fail("model-quantize: write (stack) failed: " + name);
        }
        if (S) {
          S->log_debug(fmt("  quant stack {} [{} x {}] {}-bit", name, rows,
                           last, tb));
        }
        ++n_quant;
        continue;
      }
    }

    const std::string leaf = weight_leaf_(name);
    const bool is_2d = ti->shape.size() == 2;
    const bool fp = is_fp_dtype_(ti->dtype);
    // Submodule scope: only in-scope tensors are eligible (empty => all).
    const bool in_scope = opt.quant_scope.empty() ||
                          name.find(opt.quant_scope) != std::string::npos;
    bool excluded = false;
    for (const auto& ex : opt.quant_exclude) {
      if (!ex.empty() && name.find(ex) != std::string::npos) {
        excluded = true; break;
      }
    }
    const bool shape_ok = is_2d && fp && (ti->shape[1] % opt.group == 0);
    // Wholesale rule: every 2D fp linear except norms + embeddings.
    // Their leaves are non-standard in a vision/audio tower, so the leaf
    // set cannot gate them; the 2D test is what keeps a patch-embedding
    // convolution (5D) and a positional table (an "embed" leaf) out.
    auto wholesale = [&]() {
      return !excluded && shape_ok &&
             leaf.find("norm") == std::string::npos &&
             leaf.find("embed") == std::string::npos;
    };
    bool quant;
    if (opt.quant_all_in_scope && !opt.quant_scope.empty()) {
      quant = in_scope && wholesale();
    } else {
      quant = in_scope && !excluded && !leaf.empty() &&
              quant_set.has(leaf) && shape_ok;
    }
    // Extra wholesale submodules, ORed on top: a multimodal encoder
    // quantizes its language backbone by leaf and its towers wholesale
    // in the same pass.
    bool extra_scope = false;
    for (const auto& s2 : opt.quant_extra_scopes) {
      if (!s2.empty() && name.find(s2) != std::string::npos) {
        extra_scope = true;
        break;
      }
    }
    if (!quant && extra_scope && wholesale()) { quant = true; }

    // A TARGETED linear whose K is not a multiple of the group size is
    // not quantizable at this group and falls through to passthrough.
    // Silence here is a trap: a model whose width is not a multiple of
    // 64 (Boogu's hidden is 3360 = 52.5 groups; Qwen3-VL's vision MLP is
    // 4304 = 67.25) yields a checkpoint that is partly or almost
    // entirely bf16, at nearly the source size, with nothing in the log.
    // Counted for EVERY selection rule, not just the leaf set -- a
    // wholesale scope is exactly where a caller has no per-tensor
    // expectation to notice it against.
    if (is_2d && fp && !shape_ok && !excluded) {
      const bool wanted =
          extra_scope
              ? true
              : (opt.quant_all_in_scope && !opt.quant_scope.empty()
                     ? in_scope
                     : (in_scope && !leaf.empty() &&
                        quant_set.has(leaf)));
      if (wanted && leaf.find("norm") == std::string::npos &&
          leaf.find("embed") == std::string::npos) {
        ++n_group_skip;
        if (group_skip_k == 0) { group_skip_k = (int)ti->shape[1]; }
        group_skip_bytes += (std::size_t)ti->shape[0] * ti->shape[1] * 2;
      }
    }

    SharedBuffer in = src->load(name, _mc);
    if (in.empty()) { return fail("model-quantize: load failed: " + name); }

    if (!quant) {
      if (!wr.add(name, ti->dtype, ti->shape, in.contents(), in.byte_size())) {
        return fail("model-quantize: write (passthrough) failed: " + name);
      }
      if (S) { S->log_debug(fmt("  pass {}", name)); }
      ++n_pass;
      continue;
    }

    const int N = (int)ti->shape[0], K = (int)ti->shape[1];
    const int tb = tbits(name);
    // MoE shared-expert gate/up read the shared post_attention_layernorm
    // output -> same s[H] input col fold as the experts (down NOT folded; its
    // input is the post-activation, not the shared norm output).
    const float* gcs = nullptr;
    if (!moe_s_in.empty() &&
        (ends_with(name, ".mlp.shared_expert.gate_proj.weight") ||
         ends_with(name, ".mlp.shared_expert.up_proj.weight"))) {
      const int L = layer_of(name);
      if (L >= 0 && moe_s_in.count(L) > 0 && K == moe_H) {
        gcs = moe_s_in[L].data();
      }
    }
    const std::string pfx = name.substr(0, name.size() - 7);  // ".weight"
    if (S) {
      S->log_debug(fmt("  quant {} [{}x{}] {}-bit", name, N, K, tb));
    }
    const float* cact = dit_act(name, K);
    const bool clip_ok = cact != nullptr
        ? clip_quant(pfx, in, ti->dtype, N, K, tb, cact)
        : quant_2d_buf(pfx, in, ti->dtype, N, K, tb, gcs);
    if (!clip_ok) {
      return fail("model-quantize: write (quant) failed: " + name);
    }
    ++n_quant;
  }
  bar.finish();   // close the report before the summary

  if (!wr.close()) { return fail("model-quantize: finalize shards failed"); }

  // Rewrite config.json with the top-level quantization block (the loader
  // reads outer.quantization.{bits,group_size}); copy everything else.
  if (!write_output_config_(in_dir, out_dir, *src, opt, true, err)) {
    return false;
  }
  copy_sidecars_(in_dir, out_dir);

  if (_mc->session() != nullptr) {
    _mc->session()->info(fmt(
        "model-quantize: {} -> {} ({}-bit g{}): {} quantized, {} passthrough",
        in_dir, out_dir, opt.bits, opt.group, n_quant, n_pass));
    // Loud, because the failure is otherwise invisible: the run "succeeds" and
    // writes a checkpoint the size of the source that reports itself as
    // quantized. Name a group size that WOULD divide the offending width.
    if (n_group_skip > 0) {
      int alt = 0;
      for (int g : {64, 32}) {
        if (g < opt.group && group_skip_k % g == 0) { alt = g; break; }
      }
      const std::string hint =
          alt > 0 ? (" -- re-run with group_size " + std::to_string(alt))
                  : std::string(" -- no smaller supported group divides it");
      _mc->session()->warn(fmt(
          "model-quantize: {} targeted linears ({} MB) were left bf16 because "
          "their input width (e.g. {}) is not a multiple of group_size {}{}",
          n_group_skip, group_skip_bytes >> 20, group_skip_k, opt.group,
          hint));
    }
  }
  return true;
}

}  // namespace vpipe::genai
