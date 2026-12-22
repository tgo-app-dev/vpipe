#include "generative-models/trellis2/metal-trellis2-decoder.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/trellis2/trellis2-voxels.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::SharedBuffer;
namespace fs = std::filesystem;
using namespace trellis2;

namespace {

bool
fail_(std::string* err, std::string m)
{
  if (err != nullptr) { *err = std::move(m); }
  return false;
}

std::vector<int>
ints_(const FlexData& a)
{
  std::vector<int> v;
  if (!a.is_array()) { return v; }
  for (const auto& e : a.as_array()) { v.push_back((int)e.as_int(0)); }
  return v;
}

FlexData
get_(const FlexData& o, std::string_view k)
{
  if (!o.is_object() || !o.as_object().contains(k)) { return FlexData(); }
  return o.as_object().at(k);
}

}  // namespace

bool
MetalTrellis2Decoder::config_from_file(const std::string& file, Config* out,
                                       std::string* err)
{
  fs::path j = fs::path(file).replace_extension(".json");
  std::ifstream f(j);
  if (!f) {
    return fail_(err,
                 fmt("trellis2: no {} beside {}", j.string(), file)());
  }
  std::stringstream ss;
  ss << f.rdbuf();
  const FlexData d = FlexData::from_json(ss.str());
  if (!d.is_object()) {
    return fail_(err, fmt("trellis2: {} is not a JSON object", j.string())());
  }
  const std::string name(get_(d, "name").as_string(""));
  const FlexData a = get_(d, "args");
  Config c;
  if (name == "SparseStructureDecoder") {
    c.kind = Kind::kSs;
    c.channels = ints_(get_(a, "channels"));
    c.latent = (int)get_(a, "latent_channels").as_int(0);
    c.out_ch = (int)get_(a, "out_channels").as_int(0);
    c.blocks = {(int)get_(a, "num_res_blocks").as_int(0),
                (int)get_(a, "num_res_blocks_middle").as_int(0)};
    if (c.channels != std::vector<int>{512, 128, 32} || c.latent != 8 ||
        c.out_ch != 1 || c.blocks != std::vector<int>{2, 2} ||
        get_(a, "norm_type").as_string("layer") != "layer") {
      return fail_(err, fmt("trellis2: {} is a sparse-structure decoder "
                            "this port does not run", j.string())());
    }
  } else if (name == "FlexiDualGridVaeDecoder" ||
             name == "SparseUnetVaeDecoder") {
    const bool shape = name == "FlexiDualGridVaeDecoder";
    c.kind = shape ? Kind::kShape : Kind::kTex;
    c.channels = ints_(get_(a, "model_channels"));
    c.blocks = ints_(get_(a, "num_blocks"));
    c.latent = (int)get_(a, "latent_channels").as_int(0);
    c.out_ch = shape ? 7 : (int)get_(a, "out_channels").as_int(0);
    bool ok = c.channels.size() == c.blocks.size() && c.channels.size() >= 2;
    const FlexData bt = get_(a, "block_type");
    for (const auto& t : bt.as_array()) {
      ok = ok && t.as_string("") == "SparseConvNeXtBlock3d";
    }
    const FlexData ut = get_(a, "up_block_type");
    for (const auto& t : ut.as_array()) {
      ok = ok && t.as_string("") == "SparseResBlockC2S3d";
    }
    ok = ok && (shape || !get_(a, "pred_subdiv").as_bool(true));
    if (!ok) {
      return fail_(err, fmt("trellis2: {} names blocks this port does not "
                            "run", j.string())());
    }
  } else {
    return fail_(err, fmt("trellis2: {} is a '{}', not a decoder", j.string(),
                          name)());
  }
  *out = c;
  return true;
}

MetalTrellis2Decoder::~MetalTrellis2Decoder() = default;

SharedBuffer
MetalTrellis2Decoder::buf_(std::size_t bytes)
{
  return _mc->make_shared_buffer(std::max<std::size_t>(bytes, 16));
}

SharedBuffer
MetalTrellis2Decoder::upload_i32_(const std::vector<std::int32_t>& v)
{
  SharedBuffer b = buf_(v.size() * 4);
  if (!v.empty()) { std::memcpy(b.contents(), v.data(), v.size() * 4); }
  return b;
}

std::unique_ptr<MetalTrellis2Decoder>
MetalTrellis2Decoder::load(std::shared_ptr<WeightSet> ws,
                           metal_compute::MetalCompute* mc, const Config& cfg,
                           std::string* err)
{
  std::unique_ptr<MetalTrellis2Decoder> m(new MetalTrellis2Decoder());
  m->_cfg = cfg;
  m->_ws = ws;
  m->_mc = mc;
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_lib = mc->load_library("trellis2");
  const std::pair<metal_compute::ComputeFunction*, const char*> fns[] = {
      {&m->_fn_conv, "t2_spconv"},       {&m->_fn_c2s, "t2_c2s"},
      {&m->_fn_ln, "t2_ln"},             {&m->_fn_res, "t2_residual"},
      {&m->_fn_act, "t2_act"},           {&m->_fn_lin_in, "t2_linear_in"},
      {&m->_fn_out, "t2_ln_linear_out"}};
  for (const auto& [fn, name] : fns) {
    *fn = m->_lib.function(name);
    if (!fn->valid()) {
      fail_(err, fmt("trellis2: kernel '{}' did not load", name)());
      return nullptr;
    }
  }
  // The convolutions on the matrix cores where the GPU has them.
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_TRELLIS2_NO_NAX_CONV") == nullptr) {
    m->_lib_nax = mc->load_library("trellis2_nax");
    m->_fn_conv_nax = m->_lib_nax.function("t2_spconv_nax");
    m->_nax = m->_fn_conv_nax.valid();
  }
  WeightSet& w = *ws;
  const std::string key = cfg.kind == Kind::kSs ? "trellis2-ssdec/"
                                                : "trellis2-dec/";
  bool ok = true;
  auto f32 = [&](const std::string& n) {
    std::vector<float> v;
    if (!relayvsr::read_f32(w, mc, n, &v)) {
      ok = false;
      fail_(err, fmt("trellis2: tensor '{}' missing", n)());
    }
    return relayvsr::upload_f32(mc, v);
  };
  auto elt = [&](const std::string& n) {
    SharedBuffer b = relayvsr::tensor_elt(w, mc, n, false, key);
    if (b.empty()) {
      ok = false;
      fail_(err, fmt("trellis2: tensor '{}' missing", n)());
    }
    return b;
  };
  auto shape_of = [&](const std::string& n) {
    const auto* info = w.src().info(n);
    return info != nullptr ? info->shape : std::vector<std::int64_t>{};
  };
  // A sparse conv's weight, [Co, 3, 3, 3, Ci] as the checkpoint has it.
  auto sconv = [&](const std::string& p) {
    Conv c;
    const auto s = shape_of(p + ".weight");
    if (s.size() != 5) {
      ok = false;
      fail_(err, fmt("trellis2: '{}.weight' is not a 3-D conv", p)());
      return c;
    }
    c.co = (int)s[0];
    c.ci = (int)s[4];
    c.w = elt(p + ".weight");
    c.b = f32(p + ".bias");
    return c;
  };
  // A dense conv's, [Co, Ci, 3, 3, 3] -> tap-major [Co, 27, Ci] f16; with
  // `shuffle` its output channels moved from pixel_shuffle_3d's order
  // (c * 8 + i 4 + j 2 + k) to channel-to-space's ((i + 2 j + 4 k) C + c).
  auto dconv = [&](const std::string& p, bool shuffle) {
    Conv c;
    relayvsr::RawTensor t;
    std::vector<float> bias;
    if (!relayvsr::read_raw(w, mc, p + ".weight", &t) || t.shape.size() != 5 ||
        !relayvsr::read_f32(w, mc, p + ".bias", &bias)) {
      ok = false;
      fail_(err, fmt("trellis2: '{}' missing or not a 3-D conv", p)());
      return c;
    }
    c.co = (int)t.shape[0];
    c.ci = (int)t.shape[1];
    const int cs = shuffle ? c.co / 8 : c.co;
    c.w = mc->make_shared_buffer((std::size_t)c.co * 27 * c.ci * 2);
    auto* d = (std::uint16_t*)c.w.contents();
    std::vector<float> b2(bias.size());
    for (int o = 0; o < c.co; ++o) {
      int dst = o;
      if (shuffle) {
        const int ch = o / 8, s = o % 8;
        const int i = s >> 2, j = s >> 1 & 1, k = s & 1;
        dst = (i + 2 * j + 4 * k) * cs + ch;
      }
      b2[(std::size_t)dst] = bias[(std::size_t)o];
      for (int ci = 0; ci < c.ci; ++ci) {
        for (int tp = 0; tp < 27; ++tp) {
          d[((std::size_t)dst * 27 + tp) * c.ci + ci] = relayvsr::to_f16(
              t.at(((std::size_t)o * c.ci + ci) * 27 + tp));
        }
      }
    }
    c.b = relayvsr::upload_f32(mc, b2);
    return c;
  };
  auto norm = [&](const std::string& p) {
    Norm nm;
    nm.w = f32(p + ".weight");
    nm.b = f32(p + ".bias");
    return nm;
  };
  auto lin = [&](const std::string& p) {
    Lin l;
    const auto s = shape_of(p + ".weight");
    if (s.size() != 2) {
      ok = false;
      fail_(err, fmt("trellis2: '{}.weight' missing", p)());
      return l;
    }
    l.n = (int)s[0];
    l.k = (int)s[1];
    l.w = elt(p + ".weight");
    l.b = elt(p + ".bias");
    return l;
  };
  if (cfg.kind == Kind::kSs) {
    m->_in_conv = dconv("input_layer", false);
    std::vector<Block> seq;
    for (int i = 0; i < cfg.blocks[1]; ++i) {
      const std::string p = fmt("middle_block.{}.", i)();
      Block b;
      b.res = true;
      b.norm = norm(p + "norm1");
      b.conv = dconv(p + "conv1", false);
      b.norm2 = norm(p + "norm2");
      b.conv2 = dconv(p + "conv2", false);
      seq.push_back(std::move(b));
    }
    for (int i = 0; w.has(fmt("blocks.{}.conv.weight", i)()) ||
                    w.has(fmt("blocks.{}.conv1.weight", i)());
         ++i) {
      const std::string p = fmt("blocks.{}.", i)();
      Block b;
      if (w.has(p + "conv.weight")) {
        b.up = true;
        b.conv = dconv(p + "conv", true);
      } else {
        b.res = true;
        b.norm = norm(p + "norm1");
        b.conv = dconv(p + "conv1", false);
        b.norm2 = norm(p + "norm2");
        b.conv2 = dconv(p + "conv2", false);
      }
      seq.push_back(std::move(b));
    }
    m->_levels.push_back(std::move(seq));
    m->_out_norm = norm("out_layer.0");
    m->_out_conv = dconv("out_layer.2", false);
  } else {
    std::vector<float> lw, lb;
    ok = ok && relayvsr::read_f32(w, mc, "from_latent.weight", &lw) &&
         relayvsr::read_f32(w, mc, "from_latent.bias", &lb);
    m->_lat_w = relayvsr::upload_f32(mc, lw);
    m->_lat_b = relayvsr::upload_f32(mc, lb);
    m->_out_w = f32("output_layer.weight");
    m->_out_b = f32("output_layer.bias");
    const int L = (int)cfg.channels.size();
    for (int i = 0; i < L && ok; ++i) {
      std::vector<Block> lv;
      for (int j = 0; j < cfg.blocks[(std::size_t)i]; ++j) {
        const std::string p = fmt("blocks.{}.{}.", i, j)();
        Block b;
        b.conv = sconv(p + "conv");
        b.norm = norm(p + "norm");
        b.mlp0 = lin(p + "mlp.0");
        b.mlp2 = lin(p + "mlp.2");
        lv.push_back(std::move(b));
      }
      if (i + 1 < L) {
        const std::string p =
            fmt("blocks.{}.{}.", i, cfg.blocks[(std::size_t)i])();
        Block b;
        b.up = true;
        b.norm = norm(p + "norm1");
        b.conv = sconv(p + "conv1");
        b.conv2 = sconv(p + "conv2");
        if (cfg.kind == Kind::kShape) { b.subdiv = lin(p + "to_subdiv"); }
        lv.push_back(std::move(b));
      }
      m->_levels.push_back(std::move(lv));
    }
  }
  if (!ok) { return nullptr; }
  m->_zero_f32 = mc->make_shared_buffer(8192 * 4);
  std::memset(m->_zero_f32.contents(), 0, 8192 * 4);
  m->_stream = mc->make_command_stream();
  return m;
}

void
MetalTrellis2Decoder::conv_(ComputeEncoder& enc, const Conv& c,
                            const SharedBuffer& x, const SharedBuffer& nb,
                            int n, const SharedBuffer& y,
                            const SharedBuffer* res)
{
  struct P {
    int N, Ci, Co, taps, has_res;
  } p{n, c.ci, c.co, 27, res != nullptr ? 1 : 0};
  enc.set_function(_nax ? _fn_conv_nax : _fn_conv);
  enc.set_buffer(0, x);
  enc.set_buffer(1, nb);
  enc.set_buffer(2, c.w);
  enc.set_buffer(3, c.b);
  enc.set_buffer(4, y);
  enc.set_buffer(5, res != nullptr ? *res : y);
  enc.set_constant_bytes(6, &p, sizeof p);
  // 64 x 64 tiles either way: 8 simdgroups on the simdgroup kernel, 4 on
  // the matrix cores'.
  const unsigned tpg = _nax ? 128 : 256;
  enc.dispatch({(unsigned)((c.co + 63) / 64) * tpg,
                (unsigned)((n + 63) / 64), 1},
               {tpg, 1, 1});
  if (_nax) { ++_nax_convs; }
  _flops.gemm(n, c.co, 27LL * c.ci);
}

void
MetalTrellis2Decoder::ln_(ComputeEncoder& enc, const SharedBuffer& x,
                          const Norm* nm, const SharedBuffer& y, int n, int d,
                          float eps, bool silu)
{
  enc.set_function(_fn_ln);
  enc.set_buffer(0, x);
  enc.set_buffer(1, nm != nullptr ? nm->w : _zero_f32);
  enc.set_buffer(2, nm != nullptr ? nm->b : _zero_f32);
  enc.set_buffer(3, y);
  enc.set_constant(4, d);
  enc.set_constant(5, eps);
  enc.set_constant(6, nm != nullptr ? 1 : 0);
  enc.set_constant(7, silu ? 1 : 0);
  enc.dispatch({256, (unsigned)n, 1}, {256, 1, 1});
}

bool
MetalTrellis2Decoder::decode(const std::vector<std::int32_t>& xyz0,
                             const std::vector<float>& lat,
                             const std::vector<std::vector<std::uint8_t>>*
                                 guide,
                             int upsample_only, Result* out,
                             std::string* err)
{
  if (_cfg.kind == Kind::kSs) {
    return fail_(err, "trellis2: decode() on the sparse-structure decoder");
  }
  const int L = (int)_cfg.channels.size();
  const int stop = std::clamp(upsample_only, 0, L - 1);
  std::vector<std::int32_t> xyz = xyz0;
  int n = (int)(xyz.size() / 3);
  if ((int)lat.size() != n * _cfg.latent) {
    return fail_(err, "trellis2: the latent's size is not its voxels'");
  }
  if (_cfg.kind == Kind::kTex &&
      (guide == nullptr || (int)guide->size() < L - 1)) {
    return fail_(err, "trellis2: the texture decoder needs the shape's "
                      "subdivisions");
  }
  out->subs.clear();
  out->feats.clear();
  _flops.begin();
  auto commit = [&](const char* what) {
    _flops.flush(_stream);
    std::string ge;
    if (!_stream.commit().wait_ok(&ge)) {
      return fail_(err, fmt("trellis2: {} failed: {}", what, ge)());
    }
    return true;
  };
  SharedBuffer nb = upload_i32_(neighbor_map(xyz));
  int C = _cfg.channels[0];
  SharedBuffer h = buf_((std::size_t)n * C * 2);
  {
    SharedBuffer lb = relayvsr::upload_f32(_mc, lat);
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_lin_in);
    enc.set_buffer(0, lb); enc.set_buffer(1, _lat_w);
    enc.set_buffer(2, _lat_b); enc.set_buffer(3, h);
    enc.set_constant(4, _cfg.latent); enc.set_constant(5, C);
    enc.set_constant(6, n);
    enc.dispatch({(unsigned)C, (unsigned)n, 1}, {64, 1, 1});
    _flops.gemm(n, C, _cfg.latent);
    enc.end();
  }
  const relayvsr::Ops& op = *_ops;
  for (int i = 0; i < L; ++i) {
    const std::vector<Block>& lv = _levels[(std::size_t)i];
    const int nconv = _cfg.blocks[(std::size_t)i];
    {
      SharedBuffer y = buf_((std::size_t)n * C * 2);
      SharedBuffer t = nconv > 0 ? buf_((std::size_t)n * 4 * C * 2)
                                 : SharedBuffer{};
      ComputeEncoder enc = _stream.begin_compute();
      for (int j = 0; j < nconv; ++j) {
        const Block& b = lv[(std::size_t)j];
        conv_(enc, b.conv, h, nb, n, y, nullptr);
        ln_(enc, y, &b.norm, y, n, C, 1e-6f, false);
        op.gemm(enc, y, 0, b.mlp0.w, &b.mlp0.b, t, 0, n, b.mlp0.n, C);
        enc.set_function(_fn_act);
        enc.set_buffer(0, t);
        enc.set_constant(1, (unsigned)((std::size_t)n * b.mlp0.n));
        enc.set_constant(2, 1);
        enc.dispatch({(unsigned)((std::size_t)n * b.mlp0.n), 1, 1},
                     {256, 1, 1});
        op.gemm(enc, t, 0, b.mlp2.w, &b.mlp2.b, y, 0, n, C, b.mlp0.n);
        _flops.gemm(n, b.mlp0.n, C);
        _flops.gemm(n, C, b.mlp0.n);
        enc.set_function(_fn_res);
        enc.set_buffer(0, h); enc.set_buffer(1, _zero_f32);
        enc.set_buffer(2, y); enc.set_constant(3, C);
        enc.set_constant(4, (unsigned)((std::size_t)n * C));
        enc.set_constant(5, 0);
        enc.dispatch({(unsigned)((std::size_t)n * C), 1, 1}, {256, 1, 1});
      }
      enc.end();
    }
    if (i == L - 1) { break; }
    // Channel to space.
    const Block& b = lv.back();
    const int Co = _cfg.channels[(std::size_t)i + 1];
    std::vector<std::uint8_t> mask;
    if (guide != nullptr && (int)guide->size() > i) {
      mask = (*guide)[(std::size_t)i];
      if ((int)mask.size() != n * 8) {
        return fail_(err, fmt("trellis2: subdivision {} has {} cells for "
                              "{} voxels", i, mask.size() / 8, n)());
      }
    } else {
      SharedBuffer s = buf_((std::size_t)n * 8 * 2);
      ComputeEncoder enc = _stream.begin_compute();
      op.gemm(enc, h, 0, b.subdiv.w, &b.subdiv.b, s, 0, n, 8, C);
      _flops.gemm(n, 8, C);
      enc.end();
      if (!commit("a subdivision")) { return false; }
      mask.resize((std::size_t)n * 8);
      const auto* sv = (const std::uint16_t*)s.contents();
      for (std::size_t k = 0; k < mask.size(); ++k) {
        mask[k] = relayvsr::from_f16(sv[k]) > 0.0f ? 1 : 0;
      }
    }
    out->subs.push_back(mask);
    const Children ch = children(xyz, mask);
    const int m = (int)(ch.xyz.size() / 3);
    SharedBuffer y = buf_((std::size_t)n * C * 2);
    SharedBuffer y8 = buf_((std::size_t)n * 8 * Co * 2);
    SharedBuffer h2 = buf_((std::size_t)m * Co * 2);
    SharedBuffer sk = buf_((std::size_t)m * Co * 2);
    SharedBuffer idx = upload_i32_(ch.idx), sub = upload_i32_(ch.sub);
    {
      ComputeEncoder enc = _stream.begin_compute();
      ln_(enc, h, &b.norm, y, n, C, 1e-6f, true);
      conv_(enc, b.conv, y, nb, n, y8, nullptr);
      enc.set_function(_fn_c2s);
      enc.set_buffer(0, y8); enc.set_buffer(1, h);
      enc.set_buffer(2, idx); enc.set_buffer(3, sub);
      enc.set_buffer(4, h2); enc.set_buffer(5, sk);
      enc.set_constant(6, Co); enc.set_constant(7, C);
      enc.set_constant(8, m);
      enc.dispatch({(unsigned)Co, (unsigned)m, 1}, {64, 1, 1});
      enc.end();
    }
    _flops.flush(_stream);
    metal_compute::CommandStream::Fence f = _stream.commit();
    // The next level's map, on the host, under the GPU's conv1.
    xyz = ch.xyz;
    std::vector<std::int32_t> nbv = neighbor_map(xyz);
    std::string ge;
    if (!f.wait_ok(&ge)) {
      return fail_(err, fmt("trellis2: a level failed: {}", ge)());
    }
    nb = upload_i32_(nbv);
    n = m;
    C = Co;
    if (stop > 0 && i + 1 == stop) {
      out->xyz = xyz;
      return true;
    }
    h = buf_((std::size_t)n * C * 2);
    {
      ComputeEncoder enc = _stream.begin_compute();
      ln_(enc, h2, nullptr, h2, n, C, 1e-6f, true);
      conv_(enc, b.conv2, h2, nb, n, h, &sk);
      enc.end();
    }
  }
  SharedBuffer o = buf_((std::size_t)n * _cfg.out_ch * 4);
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_out);
    enc.set_buffer(0, h); enc.set_buffer(1, _out_w);
    enc.set_buffer(2, _out_b); enc.set_buffer(3, o);
    enc.set_constant(4, C); enc.set_constant(5, _cfg.out_ch);
    enc.set_constant(6, n);
    enc.dispatch({(unsigned)n * 32u, 1, 1}, {256, 1, 1});
    _flops.gemm(n, _cfg.out_ch, C);
    enc.end();
  }
  if (!commit("the decode")) { return false; }
  out->xyz = xyz;
  out->feats.assign((const float*)o.contents(),
                    (const float*)o.contents() + (std::size_t)n * _cfg.out_ch);
  return true;
}

bool
MetalTrellis2Decoder::decode_ss(const std::vector<float>& z,
                                std::vector<float>* logits, std::string* err)
{
  if (_cfg.kind != Kind::kSs) {
    return fail_(err, "trellis2: decode_ss() on a latent decoder");
  }
  if (z.size() != 8u * 16 * 16 * 16) {
    return fail_(err, "trellis2: the sparse-structure latent is not "
                      "[8, 16, 16, 16]");
  }
  _flops.begin();
  std::vector<std::int32_t> xyz = dense_grid(16);
  int n = 4096;
  // Channel-first to the voxels' rows, f16 (the input conv's weights are
  // held f16; the reference runs that conv in f32).
  SharedBuffer x = buf_((std::size_t)n * 8 * 2);
  {
    auto* d = (std::uint16_t*)x.contents();
    for (int v = 0; v < n; ++v) {
      for (int c = 0; c < 8; ++c) {
        d[v * 8 + c] = relayvsr::to_f16(z[(std::size_t)c * n + v]);
      }
    }
  }
  SharedBuffer nb = upload_i32_(neighbor_map(xyz));
  int C = _in_conv.co;
  SharedBuffer h = buf_((std::size_t)n * C * 2);
  std::vector<SharedBuffer> keep;   // live until the buffer completes
  ComputeEncoder enc = _stream.begin_compute();
  conv_(enc, _in_conv, x, nb, n, h, nullptr);
  for (const Block& b : _levels[0]) {
    if (b.res) {
      SharedBuffer y = buf_((std::size_t)n * C * 2);
      SharedBuffer h2 = buf_((std::size_t)n * C * 2);
      ln_(enc, h, &b.norm, y, n, C, 1e-5f, true);
      conv_(enc, b.conv, y, nb, n, h2, nullptr);
      ln_(enc, h2, &b.norm2, h2, n, C, 1e-5f, true);
      SharedBuffer h3 = buf_((std::size_t)n * C * 2);
      conv_(enc, b.conv2, h2, nb, n, h3, &h);
      keep.push_back(std::move(y));
      keep.push_back(std::move(h2));
      keep.push_back(std::move(h));
      h = std::move(h3);
      continue;
    }
    // Upsample: conv to 8 C', then every voxel's eight children.
    const int Co = b.conv.co / 8;
    SharedBuffer y8 = buf_((std::size_t)n * b.conv.co * 2);
    conv_(enc, b.conv, h, nb, n, y8, nullptr);
    const Children ch = all_children(xyz);
    const int m = (int)(ch.xyz.size() / 3);
    SharedBuffer idx = upload_i32_(ch.idx), sub = upload_i32_(ch.sub);
    SharedBuffer h2 = buf_((std::size_t)m * Co * 2);
    enc.set_function(_fn_c2s);
    enc.set_buffer(0, y8); enc.set_buffer(1, y8);
    enc.set_buffer(2, idx); enc.set_buffer(3, sub);
    enc.set_buffer(4, h2); enc.set_buffer(5, h2);
    enc.set_constant(6, Co); enc.set_constant(7, 0);
    enc.set_constant(8, m);
    enc.dispatch({(unsigned)Co, (unsigned)m, 1}, {64, 1, 1});
    xyz = ch.xyz;
    keep.push_back(std::move(y8));
    keep.push_back(std::move(idx));
    keep.push_back(std::move(sub));
    keep.push_back(std::move(h));
    keep.push_back(std::move(nb));
    nb = upload_i32_(neighbor_map(xyz));
    h = std::move(h2);
    n = m;
    C = Co;
  }
  SharedBuffer y = buf_((std::size_t)n * C * 2);
  SharedBuffer o = buf_((std::size_t)n * 2);
  ln_(enc, h, &_out_norm, y, n, C, 1e-5f, true);
  conv_(enc, _out_conv, y, nb, n, o, nullptr);
  enc.end();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    return fail_(err, fmt("trellis2: the sparse-structure decode failed: "
                          "{}", ge)());
  }
  const int R = 64;
  logits->assign((std::size_t)R * R * R, 0.0f);
  const auto* ov = (const std::uint16_t*)o.contents();
  for (int v = 0; v < n; ++v) {
    const std::size_t at = ((std::size_t)xyz[3 * v] * R + xyz[3 * v + 1]) * R +
                           xyz[3 * v + 2];
    (*logits)[at] = relayvsr::from_f16(ov[v]);
  }
  return true;
}

std::uint64_t
MetalTrellis2Decoder::held_bytes() const
{
  std::uint64_t s = 0;
  auto conv = [&](const Conv& c) { s += c.w.byte_size() + c.b.byte_size(); };
  auto nrm = [&](const Norm& m) { s += m.w.byte_size() + m.b.byte_size(); };
  auto lin = [&](const Lin& l) { s += l.w.byte_size() + l.b.byte_size(); };
  for (const auto& lv : _levels) {
    for (const auto& b : lv) {
      conv(b.conv); conv(b.conv2); nrm(b.norm); nrm(b.norm2);
      lin(b.mlp0); lin(b.mlp2); lin(b.subdiv);
    }
  }
  conv(_in_conv); conv(_out_conv); nrm(_out_norm);
  s += _lat_w.byte_size() + _lat_b.byte_size() + _out_w.byte_size() +
       _out_b.byte_size() + _zero_f32.byte_size();
  return s;
}

std::uint64_t
MetalTrellis2Decoder::scratch_bytes(const Config& cfg, std::uint64_t voxels)
{
  if (cfg.kind == Kind::kSs) {
    // 64^3 voxels at 32 channels (and the levels before), x a few.
    return 64ull * 64 * 64 * (32 * 2 * 6 + 27 * 4) + (32ull << 20);
  }
  // The last level dominates: its h, the norm's copy, conv1's 8 C output
  // of the level before, the skip, the map; the level before at 1/4.
  const std::uint64_t c = (std::uint64_t)cfg.channels.back();
  const std::uint64_t cp = (std::uint64_t)cfg.channels[cfg.channels.size()
                                                         - 2];
  return voxels * (c * 2 * 4 + 27 * 4 + 8 + (std::uint64_t)cfg.out_ch * 4) +
         voxels / 4 * (cp * 2 * 2 + 8 * c * 2 + 27 * 4) + (16ull << 20);
}

}  // namespace genai
}  // namespace vpipe
