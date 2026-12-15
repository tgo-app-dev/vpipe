#include "generative-models/ace-music/metal-ace-music-decoder.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/shared/stft.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

// The cross-fade below is the reference's float32 arithmetic, product by
// product: no fused multiply-adds.
#pragma clang fp contract(off)

namespace vpipe::genai {

using metal_compute::CommandStream;
using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;
using Residency = WeightSet::Residency;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

const MetalLlamaWeights::TensorInfo*
shape_(const MetalLlamaWeights& w, const std::string& name,
       std::initializer_list<int64_t> want, std::string* err)
{
  const MetalLlamaWeights::TensorInfo* i = w.info(name);
  if (i == nullptr) {
    fail_(err, "decoder weights: no tensor " + name);
    return nullptr;
  }
  if (i->dtype != "F32") {
    fail_(err, "decoder weights: " + name + " is " + i->dtype +
                   ", not F32");
    return nullptr;
  }
  if (want.size() != 0) {
    std::vector<int64_t> w2(want);
    if (i->shape != w2) {
      fail_(err, "decoder weights: " + name + " has an unexpected shape");
      return nullptr;
    }
  }
  return i;
}

std::size_t
conv_bytes_(int cout, int k, int cin)
{
  return (std::size_t)cout * k * cin * 2 + (std::size_t)cout * 2;
}

std::size_t
snake_bytes_(int n)
{
  return (std::size_t)n * 4 * 2;
}

// Stride of a transposed conv off its kernel: 3 -> 1, 2s -> s.
int
stride_of_(int64_t k)
{
  return k == 3 ? 1 : (int)(k / 2);
}

}  // namespace

int
MetalAceMusicDecoder::Config::time_up() const
{
  int t = 1;
  for (const Block& b : blocks) { t *= b.st; }
  return t;
}

int
MetalAceMusicDecoder::Config::out_bins() const
{
  int f = pre_bins;
  for (const Block& b : blocks) { f *= b.sf; }
  return f;
}

bool
MetalAceMusicDecoder::is_decoder_dir(const std::string& dir)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  if (!fs::is_regular_file(fs::path(dir) / "weights.safetensors", ec)) {
    return false;
  }
  std::ifstream in(fs::path(dir) / "config.json");
  if (!in) { return false; }
  try {
    const FlexData fd = FlexData::from_json(in);
    if (!fd.is_object()) { return false; }
    const auto o = fd.as_object();
    return o.contains("fft_size") && o.contains("hop_size") &&
           o.contains("samples_per_latent") && o.contains("chunk_frames");
  } catch (const std::exception&) {
    return false;
  }
}

std::string
MetalAceMusicDecoder::decoder_dir(const std::string& root)
{
  if (root.empty()) { return {}; }
  const std::string sub =
      (std::filesystem::path(root) / "decoder").string();
  if (is_decoder_dir(sub)) { return sub; }
  if (is_decoder_dir(root)) { return root; }
  return {};
}

bool
MetalAceMusicDecoder::config_from_dir(const std::string& dir, Config* out,
                                      std::string* err)
{
  Config c;
  {
    std::ifstream in(std::filesystem::path(dir) / "config.json");
    if (!in) { return fail_(err, "no config.json in " + dir); }
    FlexData fd;
    try {
      fd = FlexData::from_json(in);
    } catch (const std::exception& e) {
      return fail_(err, std::string("config.json: ") + e.what());
    }
    if (!fd.is_object()) { return fail_(err, "config.json: not an object"); }
    const auto o = fd.as_object();
    auto geti = [&](const char* k, int v) {
      return o.contains(k) ? (int)o.at(k).as_int(v) : v;
    };
    c.latent_channels    = geti("latent_channels", c.latent_channels);
    c.fft_size           = geti("fft_size", c.fft_size);
    c.hop_size           = geti("hop_size", c.hop_size);
    c.samples_per_latent = geti("samples_per_latent",
                                c.samples_per_latent);
    c.chunk_frames       = geti("chunk_frames", c.chunk_frames);
    c.chunk_overlap      = geti("chunk_overlap", c.chunk_overlap);
  }
  if (c.chunk_overlap < 0 || c.chunk_overlap % 2 != 0 ||
      c.chunk_overlap >= c.chunk_frames) {
    return fail_(err, "config.json: chunk_overlap must be even and under "
                      "chunk_frames");
  }
  const auto wo = MetalLlamaWeights::open_model(dir);
  if (!wo.has_value()) {
    return fail_(err, "cannot open the decoder's weights in " + dir);
  }
  const MetalLlamaWeights& w = *wo;
  const int Z = c.latent_channels;
  const auto* b1 = shape_(w, "bottleneck_block.conv1.weight", {}, err);
  if (b1 == nullptr) { return false; }
  if (b1->shape.size() != 2 || b1->shape[1] != Z) {
    return fail_(err, "bottleneck conv1 does not read the latent");
  }
  c.bottleneck = (int)b1->shape[0];
  const int B = c.bottleneck;
  if (!shape_(w, "bottleneck_block.conv2.weight", {B, B}, err) ||
      !shape_(w, "bottleneck_block.shortcut.weight", {B, Z}, err) ||
      !shape_(w, "bottleneck_block.act.alpha", {Z}, err) ||
      !shape_(w, "bottleneck_block.act2.alpha", {B}, err)) {
    return false;
  }
  const auto* pa = shape_(w, "pre_split_block.act.alpha", {}, err);
  if (pa == nullptr) { return false; }
  c.pre_bins = (int)pa->shape.at(0);
  if (c.pre_bins <= 0 || B % c.pre_bins != 0) {
    return fail_(err, "the bottleneck does not split into the pre-split "
                      "block's bins");
  }
  c.pre_cin = B / c.pre_bins;
  const auto* pc = shape_(w, "pre_split_block.conv1.weight", {}, err);
  if (pc == nullptr) { return false; }
  c.pre_cout = (int)pc->shape.at(0);
  if (pc->shape != std::vector<int64_t>{c.pre_cout, 3, 3, c.pre_cin} ||
      c.pre_cout % 2 != 0 ||
      !shape_(w, "pre_split_block.projection.weight",
              {c.pre_cout, c.pre_cin}, err) ||
      !shape_(w, "pre_split_block.transposed_conv.weight",
              {c.pre_cout, 3, 3, c.pre_cout}, err)) {
    return fail_(err, err != nullptr && !err->empty()
                          ? *err : "pre_split_block's shapes");
  }
  int cin = c.pre_cout / 2, bins = c.pre_bins;
  c.blocks.clear();
  for (int i = 0;; ++i) {
    const std::string p = "decoder_stream." + std::to_string(i);
    if (w.info(p + ".conv1.weight") == nullptr) { break; }
    const auto* cw = shape_(w, p + ".conv1.weight", {}, err);
    const auto* tw = shape_(w, p + ".transposed_conv.weight", {}, err);
    const auto* aw = shape_(w, p + ".act.alpha", {bins}, err);
    if (cw == nullptr || tw == nullptr || aw == nullptr) { return false; }
    Block b;
    b.cin = cin;
    b.cout = (int)cw->shape.at(0);
    b.bins = bins;
    if (cw->shape != std::vector<int64_t>{b.cout, 3, 3, cin} ||
        tw->shape.size() != 4 || tw->shape[0] != b.cout ||
        tw->shape[3] != b.cout ||
        !shape_(w, p + ".projection.weight", {b.cout, cin}, err)) {
      return fail_(err, "decoder_stream." + std::to_string(i) +
                            "'s shapes");
    }
    b.st = stride_of_(tw->shape[1]);
    b.sf = stride_of_(tw->shape[2]);
    if ((tw->shape[1] != 3 && tw->shape[1] != 2 * b.st) ||
        (tw->shape[2] != 3 && tw->shape[2] != 2 * b.sf) ||
        b.cout % 32 != 0 || cin % 32 != 0) {
      return fail_(err, "decoder_stream." + std::to_string(i) +
                            ": a transposed conv this port cannot phase");
    }
    c.blocks.push_back(b);
    cin = b.cout;
    bins *= b.sf;
  }
  if (c.blocks.empty()) { return fail_(err, "no decoder_stream blocks"); }
  c.out_cin = cin;
  if (!shape_(w, "output_conv.weight", {2, 7, 7, cin}, err) ||
      !shape_(w, "output_conv.bias", {2}, err)) {
    return false;
  }
  if (cin % 4 != 0 || c.out_bins() != c.fft_size / 2 ||
      c.time_up() * c.hop_size != c.samples_per_latent) {
    return fail_(err, "the network's spectrum does not fit the inverse "
                      "STFT's geometry");
  }
  *out = c;
  return true;
}

std::size_t
MetalAceMusicDecoder::held_bytes(const MetalLlamaWeights& /*src*/,
                                 const Config& c)
{
  const int Z = c.latent_channels, B = c.bottleneck;
  std::size_t n = snake_bytes_(Z) + snake_bytes_(B);
  n += conv_bytes_(B, 1, Z) + conv_bytes_(B, 1, B) + conv_bytes_(B, 1, Z);
  n += snake_bytes_(c.pre_bins);
  n += conv_bytes_(c.pre_cout, 9, c.pre_cin);         // conv1
  n += conv_bytes_(c.pre_cout, 1, c.pre_cin);         // projection
  n += conv_bytes_(c.pre_cout, 9, c.pre_cout);        // its phase conv
  for (const Block& b : c.blocks) {
    n += snake_bytes_(b.bins);
    n += conv_bytes_(b.cout, 9, b.cin);
    n += conv_bytes_(b.cout, 1, b.cin);
    n += conv_bytes_(b.st * b.sf * b.cout, 9, b.cout);
  }
  n += (std::size_t)2 * 49 * c.out_cin * 4 + 2 * 4;
  return n;
}

std::vector<std::size_t>
MetalAceMusicDecoder::scratch_layout_(const Config& c, int T)
{
  const std::size_t h = 2;
  const std::size_t Z = c.latent_channels, B = c.bottleneck;
  std::vector<std::size_t> v(11, 0);
  v[0] = T * Z * h;                                    // _lat
  v[1] = T * Z * h;                                    // _bA
  v[2] = T * B * h;                                    // _bY
  v[3] = T * B * h;                                    // _bZ
  v[4] = (std::size_t)T * c.pre_bins * c.pre_cout * h; // _pB
  // One side's chain: the block's input sits in R[cur]; its shortcut in
  // _rs, its conv1 in _rb, its phase conv back over R[cur] (the input is
  // dead by then), and the phases either in place (st == 1) or scattered
  // into the other R.
  std::size_t R[2] = {0, 0}, rs = 0, rb = 0;
  std::size_t t = T, f = c.pre_bins;
  int cur = 0;
  R[0] = t * f * (c.pre_cout / 2) * h;
  rs = std::max(rs, t * f * (c.pre_cout / 2) * h);
  for (const Block& b : c.blocks) {
    const std::size_t rows = t * f;
    R[cur] = std::max(R[cur], rows * b.cin * h);
    rs = std::max(rs, rows * b.cout * h);
    rb = std::max(rb, rows * b.cout * h);
    const std::size_t P = (std::size_t)b.st * b.sf;
    R[cur] = std::max(R[cur], rows * P * b.cout * h);
    if (b.st != 1) {
      cur = 1 - cur;
      R[cur] = std::max(R[cur], rows * P * b.cout * h);
    }
    t *= b.st;
    f *= b.sf;
  }
  v[5] = R[0];
  v[6] = R[1];
  v[7] = rs;
  v[8] = rb;
  const std::size_t spec = t * (f + 1) * 2 * sizeof(float);
  v[9] = spec;
  v[10] = spec;
  return v;
}

std::size_t
MetalAceMusicDecoder::decode_scratch_bytes(const Config& c, int frames)
{
  if (frames <= 0) { return 0; }
  const int T = std::min(frames, c.chunk_frames);
  // As allocated: a buffer is page-rounded on the device.
  constexpr std::size_t kPage = 16384;
  std::size_t n = 0;
  for (std::size_t b : scratch_layout_(c, T)) {
    n += (std::max<std::size_t>(b, 16) + kPage - 1) / kPage * kPage;
  }
  return n;
}

std::size_t
MetalAceMusicDecoder::decode_host_bytes(const Config& c, int frames)
{
  if (frames <= 0) { return 0; }
  const std::size_t T = std::min(frames, c.chunk_frames);
  // Both sides' inverse STFT of a chunk, before its centre is kept.
  return 2 * T * c.samples_per_latent * sizeof(float);
}

std::vector<MetalAceMusicDecoder::Chunk>
MetalAceMusicDecoder::chunk_plan(const Config& c, int frames,
                                 std::int64_t start_sample)
{
  std::vector<Chunk> out;
  const std::int64_t spl = c.samples_per_latent;
  if (frames <= 0 || start_sample >= (std::int64_t)frames * spl) {
    return out;
  }
  const int last = std::max(0, frames - c.chunk_frames);
  std::vector<int> starts;
  for (int s = 0; s < last; s += c.chunk_frames - c.chunk_overlap) {
    starts.push_back(s);
  }
  starts.push_back(last);
  std::int64_t position = start_sample;
  for (int start : starts) {
    const int end = std::min(frames, start + c.chunk_frames);
    const int stable_end =
        start == last ? end : end - c.chunk_overlap / 2;
    if ((std::int64_t)stable_end * spl <= position) { continue; }
    Chunk k;
    k.start = start;
    k.end = end;
    k.keep0 = position - (std::int64_t)start * spl;
    k.keep1 = (std::int64_t)(stable_end - start) * spl;
    out.push_back(k);
    position = (std::int64_t)stable_end * spl;
  }
  return out;
}

std::unique_ptr<MetalAceMusicDecoder>
MetalAceMusicDecoder::load(std::shared_ptr<WeightSet> ws,
                           metal_compute::MetalCompute* mc,
                           const Config& cfg, std::string* err)
{
  if (!ws || mc == nullptr) {
    fail_(err, "no weights or no metal-compute");
    return nullptr;
  }
  std::unique_ptr<MetalAceMusicDecoder> d(new MetalAceMusicDecoder());
  d->_mc = mc;
  d->_cfg = cfg;
  d->_ws = std::move(ws);
  if (!d->init_(err)) { return nullptr; }
  return d;
}

MetalAceMusicDecoder::~MetalAceMusicDecoder() = default;

bool
MetalAceMusicDecoder::init_(std::string* err)
{
  _lib_gemm = _mc->load_library("dense_gemm");
  _lib_elt = _mc->load_library("llm_elementwise");
  _lib_ace = _mc->load_library("ace_music");
  const std::pair<metal_compute::ComputeLibrary*,
                  std::pair<const char*, metal_compute::ComputeFunction*>>
      need[] = {
          {&_lib_gemm, {"dense_gemm_t_bm64_f16", &_fn_gemm32}},
          {&_lib_gemm, {"dense_gemm_t_bm64bn64_f16", &_fn_gemm64}},
          {&_lib_gemm, {"conv3x3_gemm_s1_bn128_f16", &_fn_conv}},
          {&_lib_gemm, {"conv3x3_gemm_s1_bn64_f16", &_fn_conv64}},
          {&_lib_gemm, {"conv3x3_gemm_s1_bn64_add_f16", &_fn_conv_add}},
          {&_lib_elt, {"residual_add_f16", &_fn_add}},
          {&_lib_ace, {"ace_snake_f16", &_fn_snake}},
          {&_lib_ace, {"ace_up_add_f16", &_fn_up_add}},
          {&_lib_ace, {"ace_out_conv_f16", &_fn_out}},
      };
  for (const auto& [lib, nf] : need) {
    *nf.second = lib->function(nf.first);
    if (!nf.second->valid()) {
      return fail_(err, fmt("kernel {} did not load", nf.first)());
    }
  }

  WeightSet& ws = *_ws;
  metal_compute::MetalCompute* mc = _mc;
  bool ok = true;
  std::string why;
  auto src_ = [&](const std::string& name) {
    SharedBuffer s = ws.read(name, mc, Residency::Copied);
    if (s.empty() && ok) {
      ok = false;
      why = "could not read " + name;
    }
    return s;
  };
  // A tensor as f16, its rows optionally reordered: row r of the result
  // is row perm(r) of the stored [rows, cols].
  auto f16_ = [&](const std::string& name, const std::string& tag,
                  const std::function<int64_t(int64_t)>& perm) {
    const auto* i = ws.src().info(name);
    if (i == nullptr) {
      ok = false;
      why = "no tensor " + name;
      return SharedBuffer();
    }
    const int64_t rows = i->shape.at(0);
    int64_t cols = 1;
    for (std::size_t k = 1; k < i->shape.size(); ++k) {
      cols *= i->shape[k];
    }
    return ws.derived("ace-music/f16" + tag + "/" + name, [&]() {
      SharedBuffer s = src_(name);
      if (s.empty()) { return SharedBuffer(); }
      SharedBuffer o = mc->make_shared_buffer((std::size_t)(rows * cols) * 2);
      const float* in = (const float*)s.contents();
      _Float16* dst = (_Float16*)o.contents();
      for (int64_t r = 0; r < rows; ++r) {
        const float* row = in + (perm ? perm(r) : r) * cols;
        for (int64_t k = 0; k < cols; ++k) {
          dst[r * cols + k] = (_Float16)row[k];
        }
      }
      return o;
    });
  };
  auto f32_ = [&](const std::string& name) {
    return ws.derived("ace-music/f32/" + name, [&]() {
      SharedBuffer s = src_(name);
      if (s.empty()) { return SharedBuffer(); }
      SharedBuffer o = mc->make_shared_buffer(s.byte_size());
      std::memcpy(o.contents(), s.contents(), s.byte_size());
      return o;
    });
  };
  auto snake_ = [&](const std::string& p, int n) {
    Snake s;
    s.a = f32_(p + ".alpha");
    s.ib = f32_(p + ".inverse_beta");
    s.n = n;
    return s;
  };
  auto conv_ = [&](const std::string& p, int cin, int cout,
                   const std::function<int64_t(int64_t)>& perm) {
    Conv c;
    c.w = f16_(p + ".weight", "", perm);
    c.b = f16_(p + ".bias", "", perm);
    c.cin = cin;
    c.cout = cout;
    return c;
  };
  // A transposed conv as its phase conv: [st sf cout, 3, 3, cout], phase
  // (rt, rf) at rows (rt sf + rf) cout, tap (et, ef) the stored kernel's
  // (rt + pt - st et, rf + pf - sf ef) -- the rewrite the golden dumper
  // checks against conv_transpose2d. The bias repeats per phase.
  auto phase_ = [&](const std::string& p, int cout, int st, int sf) {
    Conv c;
    const std::string wn = p + ".transposed_conv.weight";
    const std::string bn = p + ".transposed_conv.bias";
    const auto* i = ws.src().info(wn);
    if (i == nullptr || i->shape.size() != 4) {
      ok = false;
      why = "no tensor " + wn;
      return c;
    }
    const int kt = (int)i->shape[1], kf = (int)i->shape[2];
    const int P = st * sf;
    c.w = ws.derived("ace-music/phase/" + wn, [&]() {
      SharedBuffer s = src_(wn);
      if (s.empty()) { return SharedBuffer(); }
      const std::size_t row = (std::size_t)9 * cout;
      SharedBuffer o = mc->make_shared_buffer((std::size_t)P * cout * row
                                              * 2);
      _Float16* dst = (_Float16*)o.contents();
      std::memset(dst, 0, o.byte_size());
      const float* in = (const float*)s.contents();
      const int pt = (kt - st) / 2, pf = (kf - sf) / 2;
      for (int rt = 0; rt < st; ++rt) {
        for (int rf = 0; rf < sf; ++rf) {
          const int ph = rt * sf + rf;
          for (int et = -1; et <= 1; ++et) {
            const int kkt = rt + pt - st * et;
            if (kkt < 0 || kkt >= kt) { continue; }
            for (int ef = -1; ef <= 1; ++ef) {
              const int kkf = rf + pf - sf * ef;
              if (kkf < 0 || kkf >= kf) { continue; }
              const int tap = (et + 1) * 3 + (ef + 1);
              for (int o2 = 0; o2 < cout; ++o2) {
                const float* sr =
                    in + (((std::size_t)o2 * kt + kkt) * kf + kkf) * cout;
                _Float16* dr = dst + ((std::size_t)ph * cout + o2) * row +
                               (std::size_t)tap * cout;
                for (int k = 0; k < cout; ++k) { dr[k] = (_Float16)sr[k]; }
              }
            }
          }
        }
      }
      return o;
    });
    c.b = ws.derived("ace-music/phase/" + bn, [&]() {
      SharedBuffer s = src_(bn);
      if (s.empty()) { return SharedBuffer(); }
      SharedBuffer o = mc->make_shared_buffer((std::size_t)P * cout * 2);
      const float* in = (const float*)s.contents();
      _Float16* dst = (_Float16*)o.contents();
      for (int q = 0; q < P; ++q) {
        for (int k = 0; k < cout; ++k) {
          dst[q * cout + k] = (_Float16)in[k];
        }
      }
      return o;
    });
    c.cin = cout;
    c.cout = P * cout;
    return c;
  };

  const Config& c = _cfg;
  const int Z = c.latent_channels, B = c.bottleneck, nb = c.pre_bins;
  const int pc = c.pre_cin;
  // The bottleneck's output channel c * bins + f, read as bin f of grid
  // channel c, goes to row f * pre_cin + c: a [T, B] product read as the
  // grid [T * bins, pre_cin], channel-last.
  auto grid = [nb, pc](int64_t r) {
    return (r % pc) * nb + r / pc;
  };
  _b_act = snake_("bottleneck_block.act", Z);
  _b_act2 = snake_("bottleneck_block.act2", B);
  _b_conv1 = conv_("bottleneck_block.conv1", Z, B, {});
  _b_conv2.w = f16_("bottleneck_block.conv2.weight", "-grid", grid);
  _b_conv2.b = f16_("bottleneck_block.conv2.bias", "-grid", grid);
  _b_conv2.cin = B;
  _b_conv2.cout = B;
  _b_short.w = f16_("bottleneck_block.shortcut.weight", "-grid", grid);
  _b_short.b = f16_("bottleneck_block.shortcut.bias", "-grid", grid);
  _b_short.cin = Z;
  _b_short.cout = B;
  _pre.act = snake_("pre_split_block.act", nb);
  _pre.conv1 = conv_("pre_split_block.conv1", pc, c.pre_cout, {});
  _pre.proj = conv_("pre_split_block.projection", pc, c.pre_cout, {});
  _pre.phase = phase_("pre_split_block", c.pre_cout, 1, 1);
  _pre.bins = nb;
  _blocks.clear();
  for (std::size_t i = 0; i < c.blocks.size(); ++i) {
    const Block& b = c.blocks[i];
    const std::string p = "decoder_stream." + std::to_string(i);
    UpBlock u;
    u.act = snake_(p + ".act", b.bins);
    u.conv1 = conv_(p + ".conv1", b.cin, b.cout, {});
    u.proj = conv_(p + ".projection", b.cin, b.cout, {});
    u.phase = phase_(p, b.cout, b.st, b.sf);
    u.st = b.st;
    u.sf = b.sf;
    u.bins = b.bins;
    _blocks.push_back(std::move(u));
  }
  _out_w = f32_("output_conv.weight");
  _out_b = f32_("output_conv.bias");
  if (!ok) { return fail_(err, why); }

  std::size_t n = 0;
  auto addb = [&n](const SharedBuffer& b) { n += b.byte_size(); };
  auto adds = [&](const Snake& s) { addb(s.a); addb(s.ib); };
  auto addc = [&](const Conv& k) { addb(k.w); addb(k.b); };
  adds(_b_act); adds(_b_act2);
  addc(_b_conv1); addc(_b_conv2); addc(_b_short);
  adds(_pre.act); addc(_pre.conv1); addc(_pre.proj); addc(_pre.phase);
  for (const UpBlock& u : _blocks) {
    adds(u.act); addc(u.conv1); addc(u.proj); addc(u.phase);
  }
  addb(_out_w); addb(_out_b);
  _weight_bytes = n;
  return true;
}

std::size_t
MetalAceMusicDecoder::scratch_bytes() const
{
  std::size_t n = 0;
  for (const SharedBuffer* b : {&_lat, &_bA, &_bY, &_bZ, &_pB, &_r0, &_r1,
                                &_rs, &_rb, &_spec[0], &_spec[1]}) {
    n += b->byte_size();
  }
  return n;
}

void
MetalAceMusicDecoder::release_scratch()
{
  for (SharedBuffer* b : {&_lat, &_bA, &_bY, &_bZ, &_pB, &_r0, &_r1,
                          &_rs, &_rb, &_spec[0], &_spec[1]}) {
    *b = SharedBuffer();
  }
  _scratch_T = 0;
}

bool
MetalAceMusicDecoder::ensure_scratch_(int T)
{
  if (T <= _scratch_T) { return true; }
  release_scratch();
  const std::vector<std::size_t> v = scratch_layout_(_cfg, T);
  SharedBuffer* bufs[11] = {&_lat, &_bA, &_bY, &_bZ, &_pB, &_r0, &_r1,
                            &_rs, &_rb, &_spec[0], &_spec[1]};
  for (int i = 0; i < 11; ++i) {
    *bufs[i] = _mc->make_shared_buffer(std::max<std::size_t>(v[i], 16));
    if (bufs[i]->empty()) {
      release_scratch();
      return false;
    }
  }
  _scratch_T = T;
  return true;
}

void
MetalAceMusicDecoder::gemm_(ComputeEncoder& enc, const SharedBuffer& x,
                            const SharedBuffer& w, std::size_t w_off,
                            const SharedBuffer& b, std::size_t b_off,
                            const SharedBuffer& y, int M, int N, int K)
{
  const int bn = N >= 64 ? 64 : 32;
  enc.set_function(bn == 64 ? _fn_gemm64 : _fn_gemm32);
  enc.set_buffer(0, x);
  enc.set_buffer(1, w, w_off);
  enc.set_buffer(2, b, b_off);
  enc.set_buffer(3, y);
  enc.set_constant(4, K);
  enc.set_constant(5, N);
  enc.set_constant(6, M);
  enc.set_constant(7, 1);
  enc.dispatch({(unsigned)((N + bn - 1) / bn) * 32u,
                (unsigned)((M + 63) / 64) * 2u, 2},
               {32, 2, 2});
  _flops.gemm(M, N, K);
}

void
MetalAceMusicDecoder::conv3_(ComputeEncoder& enc, const SharedBuffer& in,
                             const SharedBuffer& w, std::size_t w_off,
                             const SharedBuffer& b, std::size_t b_off,
                             const SharedBuffer& out, int H, int W, int cin,
                             int cout, const SharedBuffer* res)
{
  const int bn = res != nullptr ? 64 : cout % 128 == 0 ? 128 : 64;
  enc.set_function(res != nullptr ? _fn_conv_add
                   : bn == 128    ? _fn_conv
                                  : _fn_conv64);
  enc.set_buffer(0, in);
  enc.set_buffer(1, w, w_off);
  enc.set_buffer(2, b, b_off);
  enc.set_buffer(3, out);
  enc.set_constant(4, H);
  enc.set_constant(5, W);
  enc.set_constant(6, cin);
  enc.set_constant(7, cout);
  enc.set_constant(8, H);
  enc.set_constant(9, W);
  enc.set_constant(10, 1);
  enc.set_buffer(11, res != nullptr ? *res : in);
  const unsigned m = (unsigned)((H * W + 63) / 64);
  enc.dispatch({(unsigned)((cout + bn - 1) / bn) * 32u, m * 2u, 2},
               {32, 2, 2});
  _flops.gemm((long long)H * W, cout, 9LL * cin);
}

void
MetalAceMusicDecoder::snake_(ComputeEncoder& enc, const Snake& s,
                             const SharedBuffer& in, const SharedBuffer& out,
                             std::size_t rows, int C, int bins)
{
  const unsigned n4 = (unsigned)(rows * C / 4);
  enc.set_function(_fn_snake);
  enc.set_buffer(0, in);
  enc.set_buffer(1, out);
  enc.set_buffer(2, s.a);
  enc.set_buffer(3, s.ib);
  enc.set_constant(4, n4);
  enc.set_constant(5, (unsigned)C);
  enc.set_constant(6, (unsigned)bins);
  enc.dispatch({n4, 1, 1}, {256, 1, 1});
}

void
MetalAceMusicDecoder::up_add_(ComputeEncoder& enc, const SharedBuffer& p,
                              const SharedBuffer& s, const SharedBuffer& out,
                              int T, int F, int C, int st, int sf)
{
  const unsigned n4 =
      (unsigned)((std::size_t)T * F * st * sf * C / 4);
  enc.set_function(_fn_up_add);
  enc.set_buffer(0, p);
  enc.set_buffer(1, s);
  enc.set_buffer(2, out);
  enc.set_constant(3, n4);
  enc.set_constant(4, (unsigned)F);
  enc.set_constant(5, (unsigned)C);
  enc.set_constant(6, (unsigned)st);
  enc.set_constant(7, (unsigned)sf);
  enc.dispatch({n4, 1, 1}, {256, 1, 1});
}

bool
MetalAceMusicDecoder::run_chunk_(const float* z, int frames, int f0, int f1,
                                 std::string* err)
{
  const Config& c = _cfg;
  const int T = f1 - f0;
  if (T <= 0 || T > c.chunk_frames || f0 < 0 || f1 > frames) {
    return fail_(err, "a chunk outside the latent");
  }
  if (!ensure_scratch_(std::min(frames, c.chunk_frames))) {
    return fail_(err, "could not allocate the decode's scratch");
  }
  const int Z = c.latent_channels, B = c.bottleneck, nb = c.pre_bins;
  const int pc = c.pre_cin, po = c.pre_cout, half = po / 2;
  // The latent chunk, channel-last f16.
  {
    _Float16* lat = (_Float16*)_lat.contents();
    for (int t = 0; t < T; ++t) {
      for (int ch = 0; ch < Z; ++ch) {
        lat[(std::size_t)t * Z + ch] =
            (_Float16)z[(std::size_t)ch * frames + f0 + t];
      }
    }
  }
  _flops.begin();
  CommandStream s = _mc->make_command_stream();
  {
    ComputeEncoder enc = s.begin_compute();
    // The bottleneck: [T, Z] -> [T, B], its output rows already in grid
    // order, so _bZ is the pre-split grid [T * nb, pc].
    snake_(enc, _b_act, _lat, _bA, T, Z, 0);
    gemm_(enc, _bA, _b_conv1.w, 0, _b_conv1.b, 0, _bY, T, B, Z);
    snake_(enc, _b_act2, _bY, _bY, T, B, 0);
    gemm_(enc, _bY, _b_conv2.w, 0, _b_conv2.b, 0, _bZ, T, B, B);
    gemm_(enc, _lat, _b_short.w, 0, _b_short.b, 0, _bY, T, B, Z);
    {
      const int n = T * B;
      enc.set_function(_fn_add);
      enc.set_buffer(0, _bZ);
      enc.set_buffer(1, _bY);
      enc.set_buffer(2, _bZ);
      enc.set_constant(3, n);
      enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
    }
    // The pre-split block: its conv1 once for both halves.
    snake_(enc, _pre.act, _bZ, _bY, (std::size_t)T * nb, pc, nb);
    conv3_(enc, _bY, _pre.conv1.w, 0, _pre.conv1.b, 0, _pB, T, nb, pc, po,
           nullptr);
    snake_(enc, _pre.act, _pB, _pB, (std::size_t)T * nb, po, nb);
    for (int side = 0; side < 2; ++side) {
      // This half's projection and transposed conv (stride 1: one phase,
      // the shortcut added in the conv's epilogue).
      gemm_(enc, _bZ, _pre.proj.w, (std::size_t)side * half * pc * 2,
            _pre.proj.b, (std::size_t)side * half * 2, _rs, T * nb, half,
            pc);
      conv3_(enc, _pB, _pre.phase.w, (std::size_t)side * half * 9 * po * 2,
             _pre.phase.b, (std::size_t)side * half * 2, _r0, T, nb, po,
             half, &_rs);
      SharedBuffer* R[2] = {&_r0, &_r1};
      int cur = 0, t = T, f = nb;
      for (std::size_t i = 0; i < _blocks.size(); ++i) {
        const UpBlock& u = _blocks[i];
        const Block& b = c.blocks[i];
        const std::size_t rows = (std::size_t)t * f;
        gemm_(enc, *R[cur], u.proj.w, 0, u.proj.b, 0, _rs, (int)rows,
              b.cout, b.cin);
        snake_(enc, u.act, *R[cur], *R[cur], rows, b.cin, f);
        conv3_(enc, *R[cur], u.conv1.w, 0, u.conv1.b, 0, _rb, t, f, b.cin,
               b.cout, nullptr);
        snake_(enc, u.act, _rb, _rb, rows, b.cout, f);
        conv3_(enc, _rb, u.phase.w, 0, u.phase.b, 0, *R[cur], t, f, b.cout,
               u.phase.cout, nullptr);
        const int dst = u.st == 1 ? cur : 1 - cur;
        up_add_(enc, *R[cur], _rs, *R[dst], t, f, b.cout, u.st, u.sf);
        cur = dst;
        t *= u.st;
        f *= u.sf;
      }
      enc.set_function(_fn_out);
      enc.set_buffer(0, *R[cur]);
      enc.set_buffer(1, _out_w);
      enc.set_buffer(2, _out_b);
      enc.set_buffer(3, _spec[side]);
      enc.set_constant(4, t);
      enc.set_constant(5, f);
      enc.set_constant(6, c.out_cin);
      enc.dispatch({(unsigned)(f + 1), (unsigned)t, 1}, {64, 4, 1});
      _flops.gemm((long long)t * f, 2, 49LL * c.out_cin);
    }
  }
  _flops.flush(s);
  std::string gerr;
  if (!s.commit().wait_ok(&gerr)) {
    return fail_(err, "the decoder's GPU work failed: " + gerr);
  }
  ++_chunks;
  return true;
}

bool
MetalAceMusicDecoder::decode_spectra(const float* z, int frames, int f0,
                                     int f1, std::vector<float>* left,
                                     std::vector<float>* right,
                                     std::string* err)
{
  if (!run_chunk_(z, frames, f0, f1, err)) { return false; }
  const int Tt = (f1 - f0) * _cfg.time_up(), Fb = _cfg.out_bins();
  for (int side = 0; side < 2; ++side) {
    std::vector<float>* o = side == 0 ? left : right;
    if (o == nullptr) { continue; }
    o->resize((std::size_t)Tt * Fb * 2);
    const float* sp = (const float*)_spec[side].contents();
    for (int t = 0; t < Tt; ++t) {
      std::memcpy(o->data() + (std::size_t)t * Fb * 2,
                  sp + (std::size_t)t * (Fb + 1) * 2,
                  (std::size_t)Fb * 2 * sizeof(float));
    }
  }
  return true;
}

bool
MetalAceMusicDecoder::decode(const float* z, int frames,
                             std::int64_t start_sample,
                             std::vector<float>* pcm,
                             const ProgressFn& progress, std::string* err)
{
  const Config& c = _cfg;
  const std::int64_t spl = c.samples_per_latent;
  const std::int64_t total = (std::int64_t)frames * spl;
  if (z == nullptr || frames <= 0 || start_sample < 0 ||
      start_sample > total) {
    return fail_(err, "a latent of no frames, or a start past its end");
  }
  const std::int64_t n = total - start_sample;
  pcm->assign((std::size_t)n * 2, 0.0f);
  const std::vector<Chunk> plan = chunk_plan(c, frames, start_sample);
  stft::Params sp;
  sp.n_fft = c.fft_size;
  sp.hop = c.hop_size;
  sp.center = true;
  const stft::Stft st(sp);
  if (!st.valid()) { return fail_(err, "an invalid inverse STFT"); }
  stft::Layout lay;
  lay.f_stride = 2;
  lay.t_stride = (std::ptrdiff_t)(c.out_bins() + 1) * 2;
  std::int64_t pos = 0;
  std::vector<float> wav[2];
  for (std::size_t k = 0; k < plan.size(); ++k) {
    const Chunk& ch = plan[k];
    if (!run_chunk_(z, frames, ch.start, ch.end, err)) { return false; }
    const int Tt = (ch.end - ch.start) * c.time_up();
    const std::int64_t len = (std::int64_t)(ch.end - ch.start) * spl;
    bool ok[2] = {false, false};
    auto inv = [&](int side) {
      wav[side].resize((std::size_t)len);
      ok[side] = st.inverse((const float*)_spec[side].contents(), lay, Tt,
                            len, wav[side].data());
    };
    std::thread other(inv, 1);
    inv(0);
    other.join();
    if (!ok[0] || !ok[1]) { return fail_(err, "the inverse STFT failed"); }
    const std::int64_t m = ch.keep1 - ch.keep0;
    for (int side = 0; side < 2; ++side) {
      std::memcpy(pcm->data() + (std::size_t)side * n + pos,
                  wav[side].data() + ch.keep0, (std::size_t)m * 4);
    }
    pos += m;
    if (progress && !progress((int)k + 1, (int)plan.size())) {
      return fail_(err, "stopped");
    }
  }
  if (pos != n) { return fail_(err, "the chunks did not cover the latent"); }
  return true;
}

bool
AcePcmTimeline::accept(const Window& w, const float* pcm, std::int64_t n,
                       std::int64_t pcm_start, int codec_tail,
                       std::int64_t* begin, std::vector<float>* out,
                       std::string* err)
{
  const std::int64_t spl = 1920;
  const std::int64_t expect =
      (std::int64_t)(w.end - w.start) * spl - codec_tail - pcm_start;
  if (n != expect || pcm_start < 0) {
    return fail_(err, fmt("a window's PCM is {} samples, not {}", n,
                          expect)());
  }
  const std::int64_t stable =
      (std::int64_t)(w.final ? w.end : std::max(0, w.end - kContext)) * spl;
  const std::int64_t offset =
      committed - (std::int64_t)w.start * spl - pcm_start;
  if (offset < 0 || offset > n) {
    return fail_(err, "a window that does not reach what is committed");
  }
  const std::int64_t m = n - offset;
  std::vector<float> cont[2];
  for (int c = 0; c < 2; ++c) {
    cont[c].assign(pcm + c * n + offset, pcm + c * n + n);
  }
  const std::int64_t fade =
      std::min<std::int64_t>((std::int64_t)pending[0].size(), m);
  if (fade > 0) {
    // np.linspace(0, 1, fade, dtype=float32): float64 steps, the last
    // exactly 1, cast.
    const double step = fade > 1 ? 1.0 / (double)(fade - 1) : 0.0;
    for (std::int64_t i = 0; i < fade; ++i) {
      const float wv = i == fade - 1 && fade > 1
                           ? 1.0f : (float)((double)i * step);
      const float a = 1.0f - wv;
      for (int c = 0; c < 2; ++c) {
        const float x = a * pending[c][(std::size_t)i];
        const float y = wv * cont[c][(std::size_t)i];
        cont[c][(std::size_t)i] = x + y;
      }
    }
  }
  const std::int64_t count =
      std::min(m, std::max<std::int64_t>(0, stable - committed));
  *begin = committed;
  committed += count;
  out->resize((std::size_t)count * 2);
  for (int c = 0; c < 2; ++c) {
    std::memcpy(out->data() + c * count, cont[c].data(),
                (std::size_t)count * 4);
    pending[c].assign(cont[c].begin() + count, cont[c].end());
  }
  return true;
}

void
AcePcmTimeline::finish(std::int64_t* begin, std::vector<float>* out)
{
  const std::size_t n = pending[0].size();
  *begin = committed;
  committed += (std::int64_t)n;
  out->resize(n * 2);
  for (int c = 0; c < 2; ++c) {
    std::memcpy(out->data() + c * n, pending[c].data(), n * 4);
    pending[c].clear();
  }
}

}  // namespace vpipe::genai
