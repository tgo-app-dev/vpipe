#include "generative-models/personvit/metal-personvit.h"

#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/torch-zip.h"
#include "generative-models/weight-set.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>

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

constexpr const char* kKey = "personvit/";
constexpr int kT = MetalPersonVit::kTokens;
constexpr int kP = MetalPersonVit::kPatches;
constexpr int kCrop = 3 * MetalPersonVit::kInH * MetalPersonVit::kInW;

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

// A buffer as the device allocates it: whole 16 KB pages.
std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return (b + 16383u) / 16384u * 16384u;
}

// vit_pytorch.py's factories: the heads are not in the checkpoint.
int
heads_for_(int dim)
{
  switch (dim) {
    case 192: return 3;    // vit_tiny
    case 384: return 6;    // vit_small
    case 768: return 12;   // vit_base
    default:  return 0;
  }
}

using Index = std::vector<torch_zip::Tensor>;

bool
read_index_(const std::string& file, Index* out, std::string* err)
{
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err != nullptr) {
      *err = fmt("personvit: cannot open '{}'", file)();
    }
    return false;
  }
  struct stat st {};
  bool ok = ::fstat(fd, &st) == 0 && torch_zip::looks_like_zip(fd);
  std::string e;
  if (ok) {
    ok = torch_zip::read_index(fd, (std::uint64_t)st.st_size, out, &e);
  }
  ::close(fd);
  if (!ok && err != nullptr) {
    *err = fmt("personvit: '{}' is not a torch checkpoint{}", file,
               e.empty() ? std::string() : ": " + e)();
  }
  return ok;
}

const torch_zip::Tensor*
find_(const Index& h, const std::string& name)
{
  for (const auto& t : h) {
    if (t.name == name) { return &t; }
  }
  return nullptr;
}

std::uint64_t
numel_(const torch_zip::Tensor& t)
{
  std::uint64_t n = 1;
  for (auto d : t.shape) { n *= (std::uint64_t)d; }
  return n;
}

// A block projection's kind, by name: 1 q|k|v, 2 the attention's output,
// 3 fc1, 4 fc2 (0 none).
int
proj_kind_(const std::string& k)
{
  if (k.rfind("base.blocks.", 0) != 0) { return 0; }
  auto ends = [&](const char* s) {
    const std::size_t l = std::strlen(s);
    return k.size() >= l && k.compare(k.size() - l, l, s) == 0;
  };
  if (ends(".attn.qkv.weight")) { return 1; }
  if (ends(".attn.proj.weight")) { return 2; }
  if (ends(".mlp.fc1.weight")) { return 3; }
  if (ends(".mlp.fc2.weight")) { return 4; }
  return 0;
}

// What a load reads: the backbone but its classifier head (base.fc), and
// nothing of the ID classifier; the BNNeck is read to the host.
bool
read_by_load_(const std::string& k)
{
  return k.rfind("base.", 0) == 0 && k.rfind("base.fc.", 0) != 0;
}

// The parts of a forward's working set for B images of `crops` crops.
struct Plan {
  std::uint64_t src = 0, x = 0, n = 0, qkv = 0, y = 0, hid = 0, feat = 0;
  static std::uint64_t pg(std::uint64_t b) { return b ? dev_bytes_(b) : 0; }
  std::uint64_t total() const
  {
    return pg(src) + pg(x) + pg(n) + pg(qkv) + pg(y) + pg(hid) + pg(feat);
  }
};

Plan
plan_(const MetalPersonVit::Config& cfg, int crops)
{
  const std::uint64_t B =
      (std::uint64_t)crops * (std::uint64_t)(cfg.flip_test ? 2 : 1);
  const std::uint64_t D = (std::uint64_t)cfg.dim;
  Plan p;
  p.src = (std::uint64_t)crops * kCrop;
  p.x = B * kT * D * 4u;
  p.n = B * kT * D * 2u;
  p.qkv = B * kT * 3u * D * 2u;
  p.y = B * kT * D * 2u;
  // the patch rows [B, 128, 768], then the MLP's hidden rows
  p.hid = std::max<std::uint64_t>(B * kP * 768u,
                                  B * kT * (std::uint64_t)cfg.ffn) * 2u;
  p.feat = (std::uint64_t)crops * D * 4u;
  return p;
}

}  // namespace

// ---- configuration --------------------------------------------------------

std::string
MetalPersonVit::arch_name(int dim)
{
  switch (dim) {
    case 192: return "ViT-Ti/16";
    case 384: return "ViT-S/16";
    case 768: return "ViT-B/16";
    default:  return fmt("ViT-{}", dim)();
  }
}

std::string
MetalPersonVit::checkpoint_file(const std::string& path, std::string* err)
{
  std::error_code ec;
  const fs::path p(path);
  if (fs::is_regular_file(p, ec)) { return path; }
  if (!fs::is_directory(p, ec)) {
    if (err != nullptr) {
      *err = fmt("personvit: no checkpoint at '{}'", path)();
    }
    return {};
  }
  const std::vector<fs::path> all = files_with_extension(p, ".pth");
  if (all.size() == 1) { return all[0].string(); }
  if (err != nullptr) {
    if (all.empty()) {
      // The repository's root: one folder a dataset and size.
      std::string subs;
      for (auto it = fs::directory_iterator(p, ec);
           !ec && it != fs::directory_iterator(); it.increment(ec)) {
        if (it->is_directory(ec) &&
            !files_with_extension(it->path(), ".pth").empty()) {
          subs += (subs.empty() ? "" : ", ") +
                  it->path().filename().string();
        }
      }
      *err = subs.empty()
                 ? fmt("personvit: no .pth checkpoint under '{}'", path)()
                 : fmt("personvit: '{}' holds several models ({}); name "
                       "one's folder", path, subs)();
    } else {
      std::string names;
      for (const auto& f : all) {
        names += (names.empty() ? "" : ", ") + f.filename().string();
      }
      *err = fmt("personvit: '{}' holds several checkpoints ({}); name "
                 "the file", path, names)();
    }
  }
  return {};
}

bool
MetalPersonVit::config_from_file(const std::string& file, Config* out,
                                 std::string* err)
{
  Index h;
  if (!read_index_(file, &h, err)) { return false; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "personvit: " + m; }
    return false;
  };
  const auto* pos = find_(h, "base.pos_embed");
  const auto* cls = find_(h, "base.cls_token");
  const auto* pe = find_(h, "base.patch_embed.proj.weight");
  const auto* fc1 = find_(h, "base.blocks.0.mlp.fc1.weight");
  const auto* qkv = find_(h, "base.blocks.0.attn.qkv.weight");
  if (pos == nullptr || cls == nullptr || pe == nullptr || fc1 == nullptr ||
      qkv == nullptr) {
    return fail(fmt("'{}' is not a PersonViT / TransReID ViT checkpoint "
                    "(base.pos_embed, base.cls_token, base.blocks.*)",
                    file)());
  }
  if (find_(h, "base.patch_embed.conv.0.weight") != nullptr) {
    return fail("a stem-conv backbone (MODEL.STEM_CONV) is not supported");
  }
  if (find_(h, "base.sie_embed") != nullptr) {
    return fail("a backbone with side information (SIE: camera / view "
                "embeddings) is not supported");
  }
  if (find_(h, "b1.0.norm1.weight") != nullptr) {
    return fail("a JPM backbone (MODEL.JPM: local branches) is not "
                "supported");
  }
  Config c;
  c.dim = (int)pos->shape.back();
  if (pos->shape.size() != 3 || pos->shape[1] != kT) {
    return fail(fmt("a position embedding of {} tokens is not the 16 x 8 "
                    "grid + cls of a 256 x 128 crop", pos->shape.size() == 3
                                                          ? pos->shape[1]
                                                          : 0)());
  }
  if (pe->shape != std::vector<std::int64_t>{c.dim, 3, 16, 16}) {
    return fail("an unexpected patch embedding (not 16 x 16, stride 16)");
  }
  while (find_(h, fmt("base.blocks.{}.norm1.weight", c.depth)()) !=
         nullptr) {
    ++c.depth;
  }
  c.heads = heads_for_(c.dim);
  c.ffn = (int)fc1->shape[0];
  if (c.depth == 0 || c.heads == 0) {
    return fail(fmt("a backbone of width {} is none of vit_pytorch.py's "
                    "(192, 384, 768)", c.dim)());
  }
  if (qkv->shape != std::vector<std::int64_t>{3 * c.dim, c.dim} ||
      find_(h, "base.blocks.0.attn.qkv.bias") == nullptr ||
      find_(h, "base.norm.weight") == nullptr) {
    return fail("an unexpected block (q|k|v with its bias, a final norm)");
  }
  c.has_bnneck = find_(h, "bottleneck.running_mean") != nullptr &&
                 find_(h, "bottleneck.running_var") != nullptr &&
                 find_(h, "bottleneck.weight") != nullptr;
  for (const auto& t : h) {
    if (read_by_load_(t.name) && t.dtype != "F32" && t.dtype != "F16" &&
        t.dtype != "BF16") {
      return fail(fmt("tensor '{}' is {}", t.name, t.dtype)());
    }
  }
  *out = c;
  return true;
}

// ---- memory ---------------------------------------------------------------

std::uint64_t
MetalPersonVit::weight_bytes(const std::string& file, int i8_tier,
                             std::string* err)
{
  Config c;
  if (!config_from_file(file, &c, err)) { return 0; }
  Index h;
  if (!read_index_(file, &h, err)) { return 0; }
  const int D = c.dim;
  std::uint64_t b = 0;
  auto proj = [&](int N, int K) {
    return relayvsr::held_group(K, i8_tier) != 0
               ? dev_bytes_(relayvsr::proj_bytes(N, K, i8_tier))
               : dev_bytes_((std::uint64_t)N * K * 2u);
  };
  for (const auto& t : h) {
    const std::string& k = t.name;
    if (!read_by_load_(k)) { continue; }
    switch (proj_kind_(k)) {
      case 1: b += proj(3 * D, D); continue;
      case 2: b += proj(D, D); continue;
      case 3: b += proj(c.ffn, D); continue;
      case 4: b += proj(D, c.ffn); continue;
      default: break;
    }
    const bool f32 = k == "base.pos_embed" || k == "base.cls_token" ||
                     k.find(".norm1.") != std::string::npos ||
                     k.find(".norm2.") != std::string::npos ||
                     k.rfind("base.norm.", 0) == 0;
    b += dev_bytes_(numel_(t) * (f32 ? 4u : 2u));
  }
  return b;
}

std::uint64_t
MetalPersonVit::load_transient_bytes(const std::string& file, int i8_tier,
                                     std::string* err)
{
  Index h;
  if (!read_index_(file, &h, err)) { return 0; }
  std::uint64_t most = 0;
  for (const auto& t : h) {
    if (!read_by_load_(t.name) && t.name.rfind("bottleneck.", 0) != 0) {
      continue;
    }
    // one tensor read as stored, and an element-type copy a held layout
    // converts from
    std::uint64_t b = dev_bytes_(t.nbytes);
    if (proj_kind_(t.name) != 0 &&
        relayvsr::held_group((int)t.shape[1], i8_tier) != 0) {
      b += dev_bytes_(numel_(t) * 2u);
    }
    most = std::max(most, b);
  }
  return most;
}

std::uint64_t
MetalPersonVit::scratch_bytes(const Config& cfg, int persons)
{
  const int crops = std::max(1, std::min(persons, std::max(cfg.batch, 1)));
  const int B = crops * (cfg.flip_test ? 2 : 1);
  std::uint64_t b = plan_(cfg, crops).total();
  if (cfg.i8_tier >= 0) {
    const int D = cfg.dim;
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, B * kT,
        {{3 * D, D}, {D, D}, {cfg.ffn, D}, {D, cfg.ffn}});
  }
  return b;
}

// ---- the model's parts ----------------------------------------------------

struct MetalPersonVit::Block {
  SharedBuffer n1w, n1b, n2w, n2b;   // f32
  relayvsr::Proj qkv, proj, fc1, fc2;
};

struct MetalPersonVit::Scratch {
  int crops = 0;
  SharedBuffer src, x, n, qkv, y, hid, feat;
  std::uint64_t bytes() const
  {
    std::uint64_t b = 0;
    for (const SharedBuffer* s : {&src, &x, &n, &qkv, &y, &hid, &feat}) {
      b += s->byte_size();
    }
    return b;
  }
};

MetalPersonVit::~MetalPersonVit() = default;

bool
MetalPersonVit::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

int
MetalPersonVit::i8_tier() const noexcept
{
  return _ops ? _ops->i8_tier() : -1;
}

long
MetalPersonVit::i8_gemms() const noexcept
{
  return _ops ? _ops->i8_gemms() : 0;
}

long
MetalPersonVit::dense_gemms() const noexcept
{
  return _ops ? _ops->dense_gemms() : 0;
}

std::uint64_t
MetalPersonVit::scratch_held() const
{
  return _s ? _s->bytes() : 0;
}

void
MetalPersonVit::release_scratch()
{
  _s.reset();
  if (_ops) { _ops->release_i8(); }
}

// ---- loading --------------------------------------------------------------

std::unique_ptr<MetalPersonVit>
MetalPersonVit::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                     const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalPersonVit> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("personvit: no weights"); }
  if (cfg.dim <= 0 || cfg.heads <= 0 || cfg.depth <= 0) {
    return fail("personvit: no configuration");
  }
  if (cfg.head_dim() != 64 && cfg.head_dim() != 128) {
    return fail(fmt("personvit: a head dim of {} is not one the attention "
                    "kernels take (64, 128)", cfg.head_dim())());
  }
  auto m = std::unique_ptr<MetalPersonVit>(new MetalPersonVit());
  m->_cfg = cfg;
  m->_cfg.batch = std::max(1, cfg.batch);
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_stream = mc->make_command_stream();
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  if (cfg.i8_tier >= 0) { m->_ops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("personvit");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_PERSONVIT_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_attn.valid()) {
    return fail("personvit: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const char* name;
  };
  const Want want[] = {
      {&m->_fn_patch, "pv_patch_rows"}, {&m->_fn_embed, "pv_embed"},
      {&m->_fn_ln, "pv_ln"},            {&m->_fn_add, "pv_add"},
      {&m->_fn_gelu, "pv_gelu"},        {&m->_fn_out, "pv_feature"},
  };
  for (const Want& wt : want) {
    *wt.fn = m->_lib.function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("personvit: kernel '{}' did not load", wt.name)());
    }
  }
  for (int i = 0; i < 4; ++i) {
    if (m->attention_fn_((i & 2) != 0, (i & 1) != 0) == nullptr) {
      return fail("personvit: the attention kernel did not load");
    }
  }
  if (!m->load_weights_(err)) { return nullptr; }
  return m;
}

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

}  // namespace

bool
MetalPersonVit::load_weights_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto missing = [&](const std::string& what) {
    if (ok && err != nullptr) {
      *err = fmt("personvit: tensor '{}' is missing or not its shape",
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
  const int D = _cfg.dim, Fh = _cfg.ffn;
  _pe_w = t("base.patch_embed.proj.weight");
  _pe_b = t("base.patch_embed.proj.bias");
  _cls = f("base.cls_token");
  _pos = f("base.pos_embed");
  _blocks.clear();
  for (int i = 0; i < _cfg.depth && ok; ++i) {
    auto b = std::make_unique<Block>();
    const std::string p = fmt("base.blocks.{}.", i)();
    b->n1w = f(p + "norm1.weight");
    b->n1b = f(p + "norm1.bias");
    b->n2w = f(p + "norm2.weight");
    b->n2b = f(p + "norm2.bias");
    b->qkv = _ops->load_proj(w, p + "attn.qkv.weight", p + "attn.qkv.bias",
                             3 * D, D, kKey);
    b->proj = _ops->load_proj(w, p + "attn.proj.weight",
                              p + "attn.proj.bias", D, D, kKey);
    b->fc1 = _ops->load_proj(w, p + "mlp.fc1.weight", p + "mlp.fc1.bias",
                             Fh, D, kKey);
    b->fc2 = _ops->load_proj(w, p + "mlp.fc2.weight", p + "mlp.fc2.bias", D,
                             Fh, kKey);
    held(b->qkv, p + "attn.qkv.weight");
    held(b->proj, p + "attn.proj.weight");
    held(b->fc1, p + "mlp.fc1.weight");
    held(b->fc2, p + "mlp.fc2.weight");
    _blocks.push_back(std::move(b));
  }
  _ln_w = f("base.norm.weight");
  _ln_b = f("base.norm.bias");
  if (!ok) { return false; }
  // The BNNeck folded into an affine on the host (consumed: not held on
  // the device). eps is BatchNorm1d's default.
  _bn_scale.assign((std::size_t)D, 1.0f);
  _bn_shift.assign((std::size_t)D, 0.0f);
  if (_cfg.has_bnneck) {
    std::vector<float> mean, var, g, beta;
    std::vector<std::int64_t> sh;
    if (!relayvsr::read_f32(w, mc, "bottleneck.running_mean", &mean, &sh) ||
        !relayvsr::read_f32(w, mc, "bottleneck.running_var", &var, &sh) ||
        !relayvsr::read_f32(w, mc, "bottleneck.weight", &g, &sh) ||
        mean.size() != (std::size_t)D || var.size() != (std::size_t)D ||
        g.size() != (std::size_t)D) {
      missing("bottleneck.*");
      return false;
    }
    if (!relayvsr::read_f32(w, mc, "bottleneck.bias", &beta, &sh) ||
        beta.size() != (std::size_t)D) {
      beta.assign((std::size_t)D, 0.0f);
    }
    for (int c = 0; c < D; ++c) {
      const float s = g[(std::size_t)c] /
                      std::sqrt(var[(std::size_t)c] + 1e-5f);
      _bn_scale[(std::size_t)c] = s;
      _bn_shift[(std::size_t)c] =
          beta[(std::size_t)c] - mean[(std::size_t)c] * s;
    }
  }
  return true;
}

void
MetalPersonVit::finish(float* feat, Feature f, bool normalize) const
{
  const int D = _cfg.dim;
  if (f == Feature::kBnNeck && _cfg.has_bnneck) {
    for (int c = 0; c < D; ++c) {
      feat[c] = feat[c] * _bn_scale[(std::size_t)c] +
                _bn_shift[(std::size_t)c];
    }
  }
  if (normalize) {
    double s = 0.0;
    for (int c = 0; c < D; ++c) { s += (double)feat[c] * feat[c]; }
    // torch.nn.functional.normalize's eps 1e-12
    const float inv = (float)(1.0 / std::max(std::sqrt(s), 1e-12));
    for (int c = 0; c < D; ++c) { feat[c] *= inv; }
  }
}

// ---- the working set ------------------------------------------------------

bool
MetalPersonVit::ensure_scratch_(int crops, std::string* err)
{
  if (_s && _s->crops >= crops) { return true; }
  _s.reset();
  const Plan p = plan_(_cfg, crops);
  auto s = std::make_unique<Scratch>();
  s->crops = crops;
  bool ok = true;
  auto mk = [&](SharedBuffer* b, std::uint64_t bytes) {
    if (bytes == 0 || !ok) { return; }
    *b = _mc->make_shared_buffer((std::size_t)bytes);
    if (b->empty()) { ok = false; }
  };
  mk(&s->src, p.src);
  mk(&s->x, p.x);
  mk(&s->n, p.n);
  mk(&s->qkv, p.qkv);
  mk(&s->y, p.y);
  mk(&s->hid, p.hid);
  mk(&s->feat, p.feat);
  if (!ok) {
    if (err != nullptr) {
      *err = "personvit: the working set did not allocate";
    }
    return false;
  }
  _s = std::move(s);
  return true;
}

bool
MetalPersonVit::reserve_accel_(int images, std::string* err)
{
  _ops->tune_pending();
  if (_ops->i8_tier() < 0) { return true; }
  const int D = _cfg.dim, Fh = _cfg.ffn;
  const int M = images * kT;
  const int tier = _ops->i8_tier();
  int ka = 0, wn = 0, wk = 0;
  std::int64_t wmax = 0;
  for (const auto& [n, k] : std::vector<std::pair<int, int>>{
           {3 * D, D}, {D, D}, {Fh, D}, {D, Fh}}) {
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
      *err = "personvit: the int8 GEMMs' scratch did not allocate";
    }
    return false;
  }
  return true;
}

// ---- the backbone ---------------------------------------------------------

const ComputeFunction*
MetalPersonVit::attention_fn_(bool aq, bool ak)
{
  const int i = (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false);
    const bool w = _cfg.head_dim() == 128;
    const char* name = _nax ? (w ? "attn_steel_nax_h_bd128"
                                 : "attn_steel_nax_h_bd64")
                            : (w ? "attn_steel_h_bd128" : "attn_steel_h_bd64");
    _fn_attn[i] = _lib_attn.function(name, fc);
    _have_attn[i] = _fn_attn[i].valid();
    if (!_have_attn[i]) { return nullptr; }
  }
  return &_fn_attn[i];
}

void
MetalPersonVit::attend_(ComputeEncoder& enc, int B)
{
  Scratch& s = *_s;
  const int H = _cfg.heads, hd = _cfg.head_dim(), D = _cfg.dim;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16, L = kT;
  const std::int64_t row = 3 * (std::int64_t)D;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = hd;
  p.qL = L;
  p.kL = L;
  p.gqa_factor = 1;
  p.scale = 1.0f / std::sqrt((float)hd);
  p.NQ = (L + bq - 1) / bq;
  p.NK = (L + bk - 1) / bk;
  p.NQ_aligned = L / bq;
  p.NK_aligned = L / bk;
  p.qL_rem = L - p.NQ_aligned * bq;
  p.kL_rem = L - p.NK_aligned * bk;
  for (auto* st : {p.Q_strides, p.K_strides, p.V_strides}) {
    st[0] = (std::int64_t)L * row;
    st[1] = hd;
    st[2] = row;
  }
  p.O_strides[0] = (std::int64_t)L * D;
  p.O_strides[1] = hd;
  p.O_strides[2] = D;
  _flops.attention((long long)B * H, (long long)L * L, hd);
  const ComputeFunction* fn = attention_fn_(L % bq == 0, L % bk == 0);
  if (fn == nullptr) { return; }
  enc.set_function(*fn);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, s.qkv, (std::size_t)D * 2u);
  enc.set_buffer(2, s.qkv, (std::size_t)D * 4u);
  enc.set_buffer(3, s.n, 0);
  enc.set_constant_bytes(4, &p, sizeof(p));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)B},
               {32, 4, 1});
}

namespace {

void
ln_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
    const SharedBuffer& w, const SharedBuffer& b, const SharedBuffer& out,
    int D, float eps, int rows)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, out, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, eps);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

void
add_(ComputeEncoder& enc, const ComputeFunction& fn, const SharedBuffer& x,
     const SharedBuffer& y, std::size_t n)
{
  enc.set_function(fn);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, y, 0);
  enc.set_constant(2, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

}  // namespace

void
MetalPersonVit::block_(ComputeEncoder& enc, const Block& b, int B)
{
  const int D = _cfg.dim, Fh = _cfg.ffn;
  const int rows = B * kT;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  ln_(enc, _fn_ln, s.x, b.n1w, b.n1b, s.n, D, _cfg.eps, rows);
  op.proj(enc, s.n, 0, b.qkv, s.qkv, 0, rows);
  attend_(enc, B);   // into s.n
  op.proj(enc, s.n, 0, b.proj, s.y, 0, rows);
  add_(enc, _fn_add, s.x, s.y, (std::size_t)rows * D);
  ln_(enc, _fn_ln, s.x, b.n2w, b.n2b, s.n, D, _cfg.eps, rows);
  op.proj(enc, s.n, 0, b.fc1, s.hid, 0, rows);
  const unsigned n = (unsigned)rows * (unsigned)Fh;
  enc.set_function(_fn_gelu);
  enc.set_buffer(0, s.hid, 0);
  enc.set_constant(1, n);
  enc.dispatch({n, 1, 1}, {256, 1, 1});
  op.proj(enc, s.hid, 0, b.fc2, s.y, 0, rows);
  add_(enc, _fn_add, s.x, s.y, (std::size_t)rows * D);
}

void
MetalPersonVit::encode_(ComputeEncoder& enc, int B, int flips,
                        int stop_after)
{
  Scratch& s = *_s;
  const int D = _cfg.dim;
  enc.set_function(_fn_patch);
  enc.set_buffer(0, s.src, 0);
  enc.set_buffer(1, s.hid, 0);
  enc.set_constant(2, flips > 1 ? 1 : 0);
  enc.dispatch({768, (unsigned)kP, (unsigned)B}, {256, 1, 1});
  _ops->gemm(enc, s.hid, 0, _pe_w, &_pe_b, s.y, 0, B * kP, D, 768);
  enc.set_function(_fn_embed);
  enc.set_buffer(0, s.y, 0);
  enc.set_buffer(1, _cls, 0);
  enc.set_buffer(2, _pos, 0);
  enc.set_buffer(3, s.x, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, B);
  enc.dispatch({(unsigned)D, (unsigned)kT, (unsigned)B}, {64, 4, 1});
  for (int i = 0; i < _cfg.depth; ++i) {
    block_(enc, *_blocks[(std::size_t)i], B);
    if (i == stop_after) { return; }
  }
  // The final LayerNorm of each cls row, flip-averaged: the features.
  enc.set_function(_fn_out);
  enc.set_buffer(0, s.x, 0);
  enc.set_buffer(1, _ln_w, 0);
  enc.set_buffer(2, _ln_b, 0);
  enc.set_buffer(3, s.feat, 0);
  enc.set_constant(4, D);
  enc.set_constant(5, _cfg.eps);
  enc.set_constant(6, flips > 1 ? 1 : 0);
  enc.dispatch({256, (unsigned)(B / flips), 1}, {256, 1, 1});
}

bool
MetalPersonVit::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) {
      *err = fmt("personvit: {} failed: {}", what, ge)();
    }
    return false;
  }
  return true;
}

// ---- the forward ----------------------------------------------------------

bool
MetalPersonVit::features(const std::vector<const std::uint8_t*>& crops,
                         std::vector<float>* out, std::string* err)
{
  if (crops.empty()) { return true; }
  const int flips = _cfg.flip_test ? 2 : 1;
  const int D = _cfg.dim;
  if (!ensure_scratch_(std::min<int>((int)crops.size(), _cfg.batch), err)) {
    return false;
  }
  for (std::size_t c0 = 0; c0 < crops.size(); c0 += (std::size_t)_cfg.batch) {
    const int n = (int)std::min<std::size_t>((std::size_t)_cfg.batch,
                                             crops.size() - c0);
    const int B = n * flips;
    if (!reserve_accel_(B, err)) { return false; }
    for (int i = 0; i < n; ++i) {
      std::memcpy(static_cast<std::uint8_t*>(_s->src.contents()) +
                      (std::size_t)i * kCrop,
                  crops[c0 + (std::size_t)i], kCrop);
    }
    _flops.begin();
    {
      ComputeEncoder enc = _stream.begin_compute();
      encode_(enc, B, flips, -1);
    }
    if (!commit_("a forward", err)) { return false; }
    const auto* f = static_cast<const float*>(_s->feat.contents());
    out->insert(out->end(), f, f + (std::size_t)n * D);
  }
  return true;
}

bool
MetalPersonVit::probe_layer0(const std::uint8_t* crop,
                             std::vector<float>* out, std::string* err)
{
  if (!ensure_scratch_(1, err) || !reserve_accel_(1, err)) { return false; }
  std::memcpy(_s->src.contents(), crop, (std::size_t)kCrop);
  _flops.begin();
  {
    ComputeEncoder enc = _stream.begin_compute();
    encode_(enc, 1, 1, 0);
  }
  if (!commit_("a probe", err)) { return false; }
  const auto* x = static_cast<const float*>(_s->x.contents());
  out->assign(x, x + (std::size_t)kT * _cfg.dim);
  return true;
}

}  // namespace genai
}  // namespace vpipe
