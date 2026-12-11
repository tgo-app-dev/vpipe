#include "generative-models/sapiens/metal-sapiens-pose.h"

#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/pose/pose-skeleton.h"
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

constexpr const char* kKey = "sapiens-pose/";
constexpr int kT = MetalSapiensPose::kGridH * MetalSapiensPose::kGridW;
constexpr int kC = MetalSapiensPose::kDeconv;
constexpr int kN1 = 4 * kT;        // pixels after the first deconv
constexpr int kN2 = 16 * kT;       // ... after the second (= 256 x 192)
constexpr int kChunks = (kN2 + 255) / 256;

// SageAttention's int8 from this many query rows (the prologue's cost
// under it outweighs the saving). VPIPE_SAPIENS_SAGE_MIN_ROWS moves it.
int
sage_min_rows_()
{
  if (const char* e = std::getenv("VPIPE_SAPIENS_SAGE_MIN_ROWS")) {
    return std::max(1, std::atoi(e));
  }
  return 2048;
}

constexpr int kNaxBq = 64, kNaxBk = 32;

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

// mmpretrain's arch table: the heads are not in the checkpoint.
int
heads_for_(int dim)
{
  switch (dim) {
    case 1024: return 16;   // 0.3b
    case 1280: return 16;   // 0.6b
    case 1536: return 24;   // 1b
    case 1920: return 32;   // 2b
    default:   return dim % 64 == 0 ? dim / 64 : 0;
  }
}

using Index = std::vector<torch_zip::Tensor>;

bool
read_index_(const std::string& file, Index* out, std::string* err)
{
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) {
    if (err != nullptr) {
      *err = fmt("sapiens-pose: cannot open '{}'", file)();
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
    *err = fmt("sapiens-pose: '{}' is not a torch checkpoint{}", file,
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

// The parts of a forward's working set for B images.
struct Plan {
  std::uint64_t src = 0, x = 0, n = 0, qkv = 0, y = 0, hid = 0, d0 = 0,
                d1 = 0, c = 0, part = 0, stats = 0, heat = 0;
  static std::uint64_t pg(std::uint64_t b) { return b ? dev_bytes_(b) : 0; }
  std::uint64_t total() const
  {
    return pg(src) + pg(x) + pg(n) + pg(qkv) + pg(y) + pg(hid) + pg(d0) +
           pg(d1) + pg(c) + pg(part) + pg(stats) + pg(heat);
  }
};

Plan
plan_(const MetalSapiensPose::Config& cfg, int crops)
{
  const int flips = cfg.flip_test ? 2 : 1;
  const std::uint64_t B = (std::uint64_t)crops * (std::uint64_t)flips;
  const std::uint64_t D = (std::uint64_t)cfg.dim;
  const std::uint64_t Hp =
      (std::uint64_t)cfg.heads * (std::uint64_t)cfg.head_pad();
  const std::uint64_t K = (std::uint64_t)cfg.keypoints;
  Plan p;
  p.src = (std::uint64_t)crops * 3u * MetalSapiensPose::kInH *
          MetalSapiensPose::kInW;
  p.x = B * kT * D * 4u;
  p.n = B * kT * std::max(D, Hp) * 2u;
  p.qkv = B * kT * 3u * Hp * 2u;
  p.y = B * kT * D * 2u;
  // the patch rows, then the MLP's hidden rows
  p.hid = B * kT * std::max<std::uint64_t>(cfg.ffn, 768u) * 2u;
  p.d0 = B * kN1 * (std::uint64_t)kC * 2u;
  p.d1 = B * kN2 * (std::uint64_t)kC * 2u;
  p.c = B * kN2 * std::max<std::uint64_t>(kC, K) * 2u;
  p.part = B * kChunks * (std::uint64_t)kC * 4u;
  p.stats = B * (std::uint64_t)kC * 2u * 4u;
  p.heat = (std::uint64_t)crops * K * kN2 * 4u;
  return p;
}

}  // namespace

// ---- configuration --------------------------------------------------------

bool
SapiensPoseParams::from_flex(const FlexData& fd, SapiensPoseParams* out,
                             std::string* err)
{
  SapiensPoseParams p;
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
  if (o.contains("keypoints")) {
    const std::string k(o.at("keypoints").as_string(""));
    if (!k.empty() && pose::skeleton_named(k) == nullptr) {
      return fail(fmt("keypoints '{}' is not one of goliath|"
                      "coco_wholebody|coco", k)());
    }
    p.keypoints = k;
  }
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
  *out = std::move(p);
  return true;
}

const char*
MetalSapiensPose::skeleton_of(int keypoints) noexcept
{
  const pose::Skeleton* s = pose::skeleton_for(keypoints);
  return s != nullptr ? s->name : "";
}

std::string
MetalSapiensPose::checkpoint_file(const std::string& path,
                                  const std::string& keypoints,
                                  std::string* err)
{
  std::error_code ec;
  const fs::path p(path);
  if (fs::is_regular_file(p, ec)) { return path; }
  if (!fs::is_directory(p, ec)) {
    if (err != nullptr) {
      *err = fmt("sapiens-pose: no checkpoint at '{}'", path)();
    }
    return {};
  }
  std::vector<fs::path> all = files_with_extension(p, ".pth");
  if (all.empty()) {
    // A repository's own layout (sapiens_host/pose/checkpoints/...).
    for (auto it = fs::recursive_directory_iterator(p, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
      const fs::path& f = it->path();
      if (it->is_regular_file(ec) && f.extension() == ".pth" &&
          !is_appledouble(f)) {
        all.push_back(f);
      }
    }
    std::sort(all.begin(), all.end());
  }
  // Skip the lite release's torchscript exports.
  std::erase_if(all, [](const fs::path& f) {
    return f.filename().string().find("torchscript") != std::string::npos;
  });
  auto named = [&](const fs::path& f) {
    const std::string n = f.filename().string();
    const bool whole = n.find("coco_wholebody") != std::string::npos;
    if (keypoints == "goliath") {
      return n.find("goliath") != std::string::npos;
    }
    if (keypoints == "coco_wholebody") { return whole; }
    if (keypoints == "coco") {
      return !whole && n.find("coco") != std::string::npos;
    }
    return false;
  };
  std::vector<fs::path> pick;
  if (all.size() == 1 && keypoints.empty()) {
    pick = all;
  } else {
    for (const auto& f : all) {
      if (named(f)) { pick.push_back(f); }
    }
  }
  if (pick.size() == 1) { return pick[0].string(); }
  if (err != nullptr) {
    std::string names;
    for (const auto& f : all) {
      names += (names.empty() ? "" : ", ") + f.filename().string();
    }
    if (all.empty()) {
      *err = fmt("sapiens-pose: no .pth checkpoint under '{}'", path)();
    } else if (keypoints.empty()) {
      *err = fmt("sapiens-pose: '{}' holds several checkpoints ({}); "
                 "name the skeleton (goliath, coco_wholebody, coco)",
                 path, names)();
    } else {
      *err = fmt("sapiens-pose: no '{}' checkpoint among {} in '{}'",
                 keypoints, names, path)();
    }
  }
  return {};
}

bool
MetalSapiensPose::config_from_file(const std::string& file, Config* out,
                                   std::string* err)
{
  Index h;
  if (!read_index_(file, &h, err)) { return false; }
  auto fail = [&](const std::string& m) {
    if (err != nullptr) { *err = "sapiens-pose: " + m; }
    return false;
  };
  const auto* pos = find_(h, "backbone.pos_embed");
  const auto* pe = find_(h, "backbone.patch_embed.projection.weight");
  const auto* fc1 = find_(h, "backbone.layers.0.ffn.layers.0.0.weight");
  const auto* fin = find_(h, "head.final_layer.weight");
  const auto* dc0 = find_(h, "head.deconv_layers.0.weight");
  const auto* dc1 = find_(h, "head.deconv_layers.3.weight");
  if (pos == nullptr || pe == nullptr || fc1 == nullptr || fin == nullptr ||
      dc0 == nullptr || dc1 == nullptr) {
    return fail(fmt("'{}' is not a Sapiens pose checkpoint (a backbone "
                    "and a heatmap head)", file)());
  }
  Config c;
  c.dim = (int)pos->shape.back();
  if (pos->shape.size() != 3 || pos->shape[1] != kT) {
    return fail("a position embedding not of the 64 x 48 grid (a "
                "1024 x 768 crop) is not supported");
  }
  if (pe->shape != std::vector<std::int64_t>{c.dim, 3, 16, 16}) {
    return fail("an unexpected patch embedding");
  }
  while (find_(h, fmt("backbone.layers.{}.ln1.weight", c.depth)()) !=
         nullptr) {
    ++c.depth;
  }
  c.heads = heads_for_(c.dim);
  c.ffn = (int)fc1->shape[0];
  c.keypoints = (int)fin->shape[0];
  if (c.depth == 0 || c.heads == 0 || c.head_dim() > 128) {
    return fail(fmt("a backbone of width {} is not a Sapiens one", c.dim)());
  }
  if (dc0->shape != std::vector<std::int64_t>{c.dim, kC, 4, 4} ||
      dc1->shape != std::vector<std::int64_t>{kC, kC, 4, 4} ||
      fin->shape.size() != 4 || fin->shape[1] != kC) {
    return fail("an unexpected heatmap head (two 768-wide deconvs)");
  }
  for (const auto& t : h) {
    if (t.dtype != "F32" && t.dtype != "F16" && t.dtype != "BF16" &&
        t.name.rfind("backbone.", 0) == 0) {
      return fail(fmt("tensor '{}' is {}", t.name, t.dtype)());
    }
  }
  *out = c;
  return true;
}

// ---- memory ---------------------------------------------------------------

namespace {

// A block projection's kind, by name: 1 q|k|v, 2 the attention's output,
// 3 fc1, 4 fc2 (0 none).
int
proj_kind_(const std::string& k)
{
  if (k.rfind("backbone.layers.", 0) != 0) { return 0; }
  auto ends = [&](const char* s) {
    const std::size_t l = std::strlen(s);
    return k.size() >= l && k.compare(k.size() - l, l, s) == 0;
  };
  if (ends(".attn.qkv.weight")) { return 1; }
  if (ends(".attn.proj.weight")) { return 2; }
  if (ends(".ffn.layers.0.0.weight")) { return 3; }
  if (ends(".ffn.layers.1.weight")) { return 4; }
  return 0;
}

}  // namespace

std::uint64_t
MetalSapiensPose::weight_bytes(const std::string& file, int i8_tier,
                               std::string* err)
{
  Config c;
  if (!config_from_file(file, &c, err)) { return 0; }
  Index h;
  if (!read_index_(file, &h, err)) { return 0; }
  const int D = c.dim, hd = c.head_dim(), hp = c.head_pad();
  const int Hp = c.heads * hp;
  std::uint64_t b = 0;
  auto proj = [&](int N, int K) {
    return relayvsr::held_group(K, i8_tier) != 0
               ? dev_bytes_(relayvsr::proj_bytes(N, K, i8_tier))
               : dev_bytes_((std::uint64_t)N * K * 2u);
  };
  for (const auto& t : h) {
    const std::string& k = t.name;
    const std::uint64_t n = numel_(t);
    if (k.rfind("backbone.", 0) != 0 && k.rfind("head.", 0) != 0) {
      continue;   // nothing else is read
    }
    switch (proj_kind_(k)) {
      case 1: b += proj(3 * Hp, D); continue;
      case 2: b += proj(D, Hp); continue;
      case 3: b += proj(c.ffn, D); continue;
      case 4: b += proj(D, c.ffn); continue;
      default: break;
    }
    const bool small_f32 =
        k == "backbone.pos_embed" ||
        (k.find(".ln1.") != std::string::npos ||
         k.find(".ln2.") != std::string::npos);
    if (k.find(".attn.qkv.bias") != std::string::npos && hp != hd) {
      b += dev_bytes_((std::uint64_t)3 * Hp * 2u);
    } else if (k.rfind("head.deconv_layers.", 0) == 0) {
      // the four parities' 3x3 weights: [4 Cout, 9 Cin]
      b += dev_bytes_((std::uint64_t)4 * t.shape[1] * 9 * t.shape[0] * 2u);
    } else {
      b += dev_bytes_(n * (small_f32 ? 4u : 2u));
    }
  }
  b += dev_bytes_((std::uint64_t)c.keypoints * 4u);   // the flip index
  return b;
}

std::uint64_t
MetalSapiensPose::load_transient_bytes(const std::string& file, int i8_tier,
                                       std::string* err)
{
  Index h;
  if (!read_index_(file, &h, err)) { return 0; }
  Config c;
  if (!config_from_file(file, &c, err)) { return 0; }
  std::uint64_t most = 0;
  const bool pad = c.head_pad() != c.head_dim();
  for (const auto& t : h) {
    // one tensor read uncached as stored, and what is built beside it
    // (an element-type weight a held layout converts, a padded weight)
    std::uint64_t b = dev_bytes_(t.nbytes);
    const int pk = proj_kind_(t.name);
    if (pk != 0) {
      const int K = (int)t.shape[1];
      const bool padded = pad && (pk == 1 || pk == 2);
      if (relayvsr::held_group(padded && pk == 2 ? c.heads * c.head_pad()
                                                 : K,
                               i8_tier) != 0 ||
          padded) {
        b += dev_bytes_(numel_(t) * 2u * (padded ? 2u : 1u));
      }
    }
    most = std::max(most, b);
  }
  return most;
}

std::uint64_t
MetalSapiensPose::scratch_bytes(const Config& cfg, int persons)
{
  const int crops = std::max(1, std::min(persons, std::max(cfg.batch, 1)));
  const int B = crops * (cfg.flip_test ? 2 : 1);
  std::uint64_t b = plan_(cfg, crops).total();
  if (cfg.i8_tier >= 0) {
    const int D = cfg.dim, Hp = cfg.heads * cfg.head_pad();
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, B * kT,
        {{3 * Hp, D}, {D, Hp}, {cfg.ffn, D}, {D, cfg.ffn}});
  }
  if (cfg.sage_mode() > 0 && kT >= sage_min_rows_()) {
    b += MetalSageAttention::scratch_bytes(cfg.heads, cfg.heads, kT, kT,
                                           cfg.head_pad(), kNaxBq, kNaxBk,
                                           cfg.sage_mode() == 2) +
         10u * 16384u;
  }
  return b;
}

// ---- the model's parts ----------------------------------------------------

struct MetalSapiensPose::Block {
  SharedBuffer n1w, n1b, n2w, n2b;   // f32
  relayvsr::Proj qkv, proj, fc1, fc2;
};

struct MetalSapiensPose::Scratch {
  int crops = 0;
  SharedBuffer src, x, n, qkv, y, hid, d0, d1, c, part, stats, heat;
  std::uint64_t bytes() const
  {
    std::uint64_t b = 0;
    for (const SharedBuffer* s : {&src, &x, &n, &qkv, &y, &hid, &d0, &d1,
                                  &c, &part, &stats, &heat}) {
      b += s->byte_size();
    }
    return b;
  }
};

MetalSapiensPose::~MetalSapiensPose() = default;

bool
MetalSapiensPose::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

int
MetalSapiensPose::i8_tier() const noexcept
{
  return _ops ? _ops->i8_tier() : -1;
}

long
MetalSapiensPose::i8_gemms() const noexcept
{
  return _ops ? _ops->i8_gemms() : 0;
}

long
MetalSapiensPose::dense_gemms() const noexcept
{
  return _ops ? _ops->dense_gemms() : 0;
}

std::uint64_t
MetalSapiensPose::scratch_held() const
{
  std::uint64_t b = _s ? _s->bytes() : 0;
  if (_sage) { b += _sage->private_held(); }
  return b;
}

void
MetalSapiensPose::release_scratch()
{
  _s.reset();
  if (_ops) { _ops->release_i8(); }
  if (_sage) {
    bool fatal = false;
    _sage = MetalSageAttention::load_for_model(_mc, false, _sage_cfg,
                                               "sapiens-pose", &fatal);
  }
}

// ---- loading --------------------------------------------------------------

std::unique_ptr<MetalSapiensPose>
MetalSapiensPose::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                       const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalSapiensPose> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("sapiens-pose: no weights"); }
  if (cfg.dim <= 0 || cfg.heads <= 0 || cfg.keypoints <= 0) {
    return fail("sapiens-pose: no configuration");
  }
  const pose::Skeleton* sk = pose::skeleton_for(cfg.keypoints);
  if (cfg.flip_test && sk == nullptr) {
    return fail(fmt("sapiens-pose: {} keypoints name no skeleton the flip "
                    "test knows", cfg.keypoints)());
  }
  auto m = std::unique_ptr<MetalSapiensPose>(new MetalSapiensPose());
  m->_cfg = cfg;
  m->_cfg.batch = std::max(1, cfg.batch);
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_stream = mc->make_command_stream();
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  if (cfg.i8_tier >= 0) { m->_ops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("sapiens");
  m->_lib_gemm = mc->load_library("dense_gemm");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SAPIENS_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_gemm.valid() || !m->_lib_attn.valid()) {
    return fail("sapiens-pose: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const metal_compute::ComputeLibrary* lib;
    const char* name;
  };
  const auto* L = &m->_lib;
  const auto* G = &m->_lib_gemm;
  const Want want[] = {
      {&m->_fn_patch, L, "sp_patch_rows"},
      {&m->_fn_embed, L, "sp_embed"},
      {&m->_fn_ln, L, "sp_ln"},
      {&m->_fn_add, L, "sp_add"},
      {&m->_fn_gelu, L, "sp_gelu"},
      {&m->_fn_in_part, L, "sp_in_partial"},
      {&m->_fn_in_reduce, L, "sp_in_reduce"},
      {&m->_fn_in_apply, L, "sp_in_apply"},
      {&m->_fn_heat, L, "sp_heatmaps"},
      {&m->_fn_unshuf, L, "sp_unshuffle"},
      {&m->_cv_s1, G, "conv3x3_gemm_s1_bn128_f16"},
      {&m->_cv_sh2, G, "conv3x3_gemm_shuf2_bn128_f16"},
  };
  for (const Want& wt : want) {
    *wt.fn = wt.lib->function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("sapiens-pose: kernel '{}' did not load", wt.name)());
    }
  }
  if (cfg.sage_attn && m->_nax) {
    m->_sage_cfg.enabled = true;
    m->_sage_cfg.pv8 = cfg.sage_pv8;
    m->_sage_cfg.pv8_all_rows = true;
    bool fatal = false;
    m->_sage = MetalSageAttention::load_for_model(mc, false, m->_sage_cfg,
                                                  "sapiens-pose", &fatal);
    if (fatal) {
      return fail("sapiens-pose: SageAttention's kernels did not load");
    }
  }
  const int modes = !m->_sage ? 1 : m->_sage->pv8_for(m->_sage_cfg) ? 3 : 2;
  for (int i = 0; i < 4 * modes; ++i) {
    if (m->attention_fn_((i & 2) != 0, (i & 1) != 0, i / 4) == nullptr) {
      return fail("sapiens-pose: the attention kernel did not load");
    }
  }
  if (!m->load_weights_(err)) { return nullptr; }
  if (sk != nullptr) {
    std::vector<int> f = pose::flip_index(*sk);
    m->_flip = mc->make_shared_buffer(f.size() * sizeof(int));
    if (m->_flip.empty()) { return fail("sapiens-pose: out of memory"); }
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
    std::vector<std::int64_t> shape;
    if (!relayvsr::read_f32(ws, mc, name, &v, &shape)) {
      return SharedBuffer{};
    }
    return relayvsr::upload_f32(mc, v);
  });
}

// The position embedding [1, T, D], f32, read without a host copy.
SharedBuffer
pos_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "f32/" + name, [&]() {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, name, &r)) { return SharedBuffer{}; }
    SharedBuffer b = mc->make_shared_buffer(r.n * 4u);
    if (b.empty()) { return b; }
    auto* o = static_cast<float*>(b.contents());
    for (std::size_t i = 0; i < r.n; ++i) { o[i] = r.at(i); }
    return b;
  });
}

// A ConvTranspose2d(k4, s2, p1) weight [Cin, Cout, 4, 4] as a 3x3 conv's
// [4 Cout, 9 Cin] over the INPUT grid: output pixel (2 m + py, 2 n + px)
// is row (py 2 + px) Cout + o of pixel (m, n), the window tap (ky, kx)
// reading kernel tap (3 + py - 2 ky, 3 + px - 2 kx) where it lies in the
// kernel (zero else).
SharedBuffer
parity_entry_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "parity/" + name, [&]() {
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
            std::uint16_t* d = o + (std::size_t)(row * 9 * ci +
                                                 (ky * 3 + kx) * ci);
            for (std::int64_t c = 0; c < ci; ++c) {
              d[c] = relayvsr::to_f16(
                  r.at((std::size_t)(((c * co + oc) * 4 + ty) * 4 + tx)));
            }
          }
        }
      }
    }
    return b;
  });
}

// q|k|v's weight [3 D, D] (or its bias [3 D]) with each head's rows put at
// a stride of hp, the rest zero.
SharedBuffer
pad_qkv_(WeightSet& ws, MetalCompute* mc, const std::string& name, int H,
         int hd, int hp)
{
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r)) { return SharedBuffer{}; }
  const std::size_t K = r.shape.size() == 2 ? (std::size_t)r.shape[1] : 1;
  const std::size_t rows = (std::size_t)(3 * H * hp);
  SharedBuffer b = mc->make_shared_buffer(rows * K * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  std::memset(o, 0, rows * K * 2u);
  for (int w = 0; w < 3; ++w) {
    for (int h = 0; h < H; ++h) {
      for (int j = 0; j < hd; ++j) {
        const std::size_t src = (std::size_t)((w * H + h) * hd + j) * K;
        const std::size_t dst = (std::size_t)((w * H + h) * hp + j) * K;
        for (std::size_t k = 0; k < K; ++k) {
          o[dst + k] = relayvsr::to_f16(r.at(src + k));
        }
      }
    }
  }
  return b;
}

// The attention output's projection [D, D] with each head's columns put at
// a stride of hp: [D, H hp].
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
MetalSapiensPose::load_weights_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto missing = [&](const std::string& what) {
    if (ok && err != nullptr) {
      *err = fmt("sapiens-pose: tensor '{}' is missing or not its shape",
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
  const int D = _cfg.dim, H = _cfg.heads, hd = _cfg.head_dim();
  const int hp = _cfg.head_pad(), Hp = H * hp, Fh = _cfg.ffn;
  const bool pad = hp != hd;
  _pe_w = t("backbone.patch_embed.projection.weight");
  _pe_b = t("backbone.patch_embed.projection.bias");
  _pos = keep(pos_entry_(w, mc, "backbone.pos_embed"), "backbone.pos_embed");
  _blocks.clear();
  for (int i = 0; i < _cfg.depth && ok; ++i) {
    auto b = std::make_unique<Block>();
    const std::string p = fmt("backbone.layers.{}.", i)();
    b->n1w = f(p + "ln1.weight");
    b->n1b = f(p + "ln1.bias");
    b->n2w = f(p + "ln2.weight");
    b->n2b = f(p + "ln2.bias");
    if (!pad) {
      b->qkv = _ops->load_proj(w, p + "attn.qkv.weight", p + "attn.qkv.bias",
                               3 * D, D, kKey);
      b->proj = _ops->load_proj(w, p + "attn.proj.weight",
                                p + "attn.proj.bias", D, D, kKey);
    } else {
      // A head dim the attention kernels do not take, padded with zero
      // lanes to the next one they do.
      const std::string kq = std::string(kKey) + "pad/" + p + "qkv";
      SharedBuffer qb = w.derived(kq + ".bias", [&]() {
        return pad_qkv_(w, mc, p + "attn.qkv.bias", H, hd, hp);
      });
      b->qkv = _ops->make_proj(
          w, kq + ".weight/", 3 * Hp, D,
          [&]() { return pad_qkv_(w, mc, p + "attn.qkv.weight", H, hd, hp); },
          [&]() {
            return w.derived(kq + ".weight", [&]() {
              return pad_qkv_(w, mc, p + "attn.qkv.weight", H, hd, hp);
            });
          },
          std::move(qb));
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
    held(b->qkv, p + "attn.qkv.weight");
    held(b->proj, p + "attn.proj.weight");
    b->fc1 = _ops->load_proj(w, p + "ffn.layers.0.0.weight",
                             p + "ffn.layers.0.0.bias", Fh, D, kKey);
    b->fc2 = _ops->load_proj(w, p + "ffn.layers.1.weight",
                             p + "ffn.layers.1.bias", D, Fh, kKey);
    held(b->fc1, p + "ffn.layers.0.0.weight");
    held(b->fc2, p + "ffn.layers.1.weight");
    _blocks.push_back(std::move(b));
  }
  _ln_w = f("backbone.ln1.weight");
  _ln_b = f("backbone.ln1.bias");
  _dc_w[0] = keep(parity_entry_(w, mc, "head.deconv_layers.0.weight"),
                  "head.deconv_layers.0.weight");
  _dc_w[1] = keep(parity_entry_(w, mc, "head.deconv_layers.3.weight"),
                  "head.deconv_layers.3.weight");
  _cv_w[0] = t("head.conv_layers.0.weight");
  _cv_b[0] = t("head.conv_layers.0.bias");
  _cv_w[1] = t("head.conv_layers.3.weight");
  _cv_b[1] = t("head.conv_layers.3.bias");
  _fin_w = t("head.final_layer.weight");
  _fin_b = t("head.final_layer.bias");
  return ok;
}

// ---- the working set ------------------------------------------------------

bool
MetalSapiensPose::ensure_scratch_(int crops, std::string* err)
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
  mk(&s->d0, p.d0);
  mk(&s->d1, p.d1);
  mk(&s->c, p.c);
  mk(&s->part, p.part);
  mk(&s->stats, p.stats);
  mk(&s->heat, p.heat);
  if (!ok) {
    if (err != nullptr) {
      *err = "sapiens-pose: the working set did not allocate";
    }
    return false;
  }
  _s = std::move(s);
  return true;
}

bool
MetalSapiensPose::reserve_accel_(int images, std::string* err)
{
  _ops->tune_pending();
  const int D = _cfg.dim, Hp = _cfg.heads * _cfg.head_pad(), Fh = _cfg.ffn;
  const int M = images * kT;
  if (_ops->i8_tier() >= 0) {
    const int tier = _ops->i8_tier();
    int ka = 0, wn = 0, wk = 0;
    std::int64_t wmax = 0;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {3 * Hp, D}, {D, Hp}, {Fh, D}, {D, Fh}}) {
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
        *err = "sapiens-pose: the int8 GEMMs' scratch did not allocate";
      }
      return false;
    }
  }
  if (_sage && kT >= sage_min_rows_()) {
    std::string serr;
    const bool pv8 = _sage->pv8_for(_sage_cfg);
    _sage->reserve_pv8(pv8);
    if (!_sage->reserve(_cfg.heads, _cfg.heads, kT, kT, _cfg.head_pad(),
                        kNaxBq, kNaxBk, pv8, &serr)) {
      if (err != nullptr) {
        *err = "sapiens-pose: SageAttention's scratch did not allocate: " +
               serr;
      }
      return false;
    }
  }
  return true;
}

// ---- the backbone ---------------------------------------------------------

const ComputeFunction*
MetalSapiensPose::attention_fn_(bool aq, bool ak, int i8)
{
  const int i = 4 * i8 + (aq ? 2 : 0) + (ak ? 1 : 0);
  if (!_have_attn[i]) {
    FunctionConstants fc;
    fc.set_bool(200, aq).set_bool(201, ak).set_bool(300, false)
        .set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, i8 >= 1);
    MetalSageAttention::pv8_constants(fc, i8 >= 2);
    const bool w = _cfg.head_pad() == 128;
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
MetalSapiensPose::attend_(ComputeEncoder& enc, int B)
{
  Scratch& s = *_s;
  const int H = _cfg.heads, hp = _cfg.head_pad(), Hp = H * hp;
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16, L = kT;
  const std::int64_t row = 3 * (std::int64_t)Hp;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = hp;
  p.qL = L;
  p.kL = L;
  p.gqa_factor = 1;
  p.scale = 1.0f / std::sqrt((float)_cfg.head_dim());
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
  _flops.attention((long long)B * H, (long long)L * L, _cfg.head_dim());
  const bool aq = L % bq == 0, ak = L % bk == 0;
  if (_sage && _nax && L >= sage_min_rows_()) {
    // Sage quantizes ONE batch's operands: a picture at a time.
    const bool want_pv8 = _sage->pv8_for(_sage_cfg);
    const ComputeFunction* fn8 = attention_fn_(aq, ak, want_pv8 ? 2 : 1);
    int done = 0;
    for (int f = 0; f < B && fn8 != nullptr; ++f) {
      const std::size_t qe = (std::size_t)f * L * row;
      const MetalSageAttention::Operand qo{&s.qkv, qe, (int)row, hp};
      const MetalSageAttention::Operand ko{&s.qkv, qe + Hp, (int)row, hp};
      const MetalSageAttention::Operand vo{&s.qkv, qe + 2 * Hp, (int)row,
                                           hp};
      std::string serr;
      if (!_sage->prepare(enc, qo, ko, H, H, L, L, hp, bq, bk, _sage_cfg,
                          &serr, &vo) ||
          _sage->pv8_ready() != want_pv8) {
        break;
      }
      SteelAttnParams r = p;
      r.B = 1;
      enc.set_function(*fn8);
      enc.set_buffer(0, s.qkv, qe * 2u);
      enc.set_buffer(1, s.qkv, (qe + Hp) * 2u);
      enc.set_buffer(2, s.qkv, (qe + 2 * Hp) * 2u);
      enc.set_buffer(3, s.n, (std::size_t)f * L * Hp * 2u);
      enc.set_constant_bytes(4, &r, sizeof(r));
      _sage->bind(enc);
      enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u},
                   {32, 4, 1});
      ++_sage_calls;
      if (want_pv8) { ++_sage_pv8_calls; }
      done = f + 1;
    }
    if (done == B) { return; }
    // The pictures from `done` on, densely.
    const ComputeFunction* fn = attention_fn_(aq, ak);
    if (fn == nullptr) { return; }
    const std::size_t qe = (std::size_t)done * L * row;
    SteelAttnParams r = p;
    r.B = B - done;
    enc.set_function(*fn);
    enc.set_buffer(0, s.qkv, qe * 2u);
    enc.set_buffer(1, s.qkv, (qe + Hp) * 2u);
    enc.set_buffer(2, s.qkv, (qe + 2 * Hp) * 2u);
    enc.set_buffer(3, s.n, (std::size_t)done * L * Hp * 2u);
    enc.set_constant_bytes(4, &r, sizeof(r));
    enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)r.B},
                 {32, 4, 1});
    return;
  }
  const ComputeFunction* fn = attention_fn_(aq, ak);
  if (fn == nullptr) { return; }
  enc.set_function(*fn);
  enc.set_buffer(0, s.qkv, 0);
  enc.set_buffer(1, s.qkv, (std::size_t)Hp * 2u);
  enc.set_buffer(2, s.qkv, (std::size_t)Hp * 4u);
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
MetalSapiensPose::block_(ComputeEncoder& enc, const Block& b, int B)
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
MetalSapiensPose::encode_(ComputeEncoder& enc, int B, int flips,
                          int stop_after)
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
  enc.set_buffer(1, _pos, 0);
  enc.set_buffer(2, s.x, 0);
  enc.set_constant(3, D);
  enc.set_constant(4, kT);
  enc.set_constant(5, B);
  enc.dispatch({(unsigned)D, (unsigned)kT, (unsigned)B}, {64, 4, 1});
  for (int i = 0; i < _cfg.depth; ++i) {
    block_(enc, *_blocks[(std::size_t)i], B);
    if (i == stop_after) { return; }
  }
  // The final LayerNorm, into s.n: the head's input [B, T, D].
  ln_(enc, _fn_ln, s.x, _ln_w, _ln_b, s.n, D, _cfg.eps, B * kT);
}

// ---- the head -------------------------------------------------------------

void
MetalSapiensPose::conv_(ComputeEncoder& enc, const ComputeFunction& fn,
                        int bn, const SharedBuffer& in, std::size_t in_off,
                        const SharedBuffer& w, const SharedBuffer& out,
                        std::size_t out_off, int H, int W, int Cin, int Cout,
                        int OH, int OW)
{
  enc.set_function(fn);
  enc.set_buffer(0, in, in_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, w, 0);
  enc.set_buffer(3, out, out_off);
  enc.set_constant(4, H);
  enc.set_constant(5, W);
  enc.set_constant(6, Cin);
  enc.set_constant(7, Cout);
  enc.set_constant(8, OH);
  enc.set_constant(9, OW);
  enc.set_constant(10, 0);
  enc.set_buffer(11, in, in_off);
  const unsigned m = (unsigned)((OH * OW + 63) / 64);
  enc.dispatch({(unsigned)((Cout + bn - 1) / bn) * 32u, m * 2u, 2},
               {32, 2, 2});
}

void
MetalSapiensPose::instance_norm_silu_(ComputeEncoder& enc,
                                      const SharedBuffer& x, int B, int N)
{
  Scratch& s = *_s;
  const int chunks = (N + 255) / 256;
  for (int pass = 0; pass < 2; ++pass) {
    enc.set_function(_fn_in_part);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, s.part, 0);
    enc.set_buffer(2, s.stats, 0);
    enc.set_constant(3, N);
    enc.set_constant(4, kC);
    enc.set_constant(5, pass);
    enc.dispatch({(unsigned)kC, 4u * (unsigned)chunks, (unsigned)B},
                 {64, 4, 1});
    enc.set_function(_fn_in_reduce);
    enc.set_buffer(0, s.part, 0);
    enc.set_buffer(1, s.stats, 0);
    enc.set_constant(2, N);
    enc.set_constant(3, kC);
    enc.set_constant(4, pass);
    enc.dispatch({(unsigned)kC, (unsigned)B, 1}, {64, 1, 1});
  }
  const unsigned n = (unsigned)((std::uint64_t)B * N * kC);
  enc.set_function(_fn_in_apply);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, s.stats, 0);
  enc.set_constant(2, N);
  enc.set_constant(3, kC);
  enc.set_constant(4, n);
  enc.dispatch({n, 1, 1}, {256, 1, 1});
}

void
MetalSapiensPose::head_(ComputeEncoder& enc, int B, int stop_after)
{
  // The deconvs as 3x3 convs of four output parities, each picture alone
  // (the zero padding is a picture's): the first over the backbone's 64 x
  // 48 map into [T, 4 x 768] -- 128 x 96 pixels in the parity layout --
  // the second reading that in place (SHUF 2) into [128 x 96, 4 x 768],
  // the 256 x 192 map in ITS parity layout. The 1x1 convs and the norms
  // take pixels in any order.
  Scratch& s = *_s;
  const int D = _cfg.dim, K = _cfg.keypoints;
  for (int b = 0; b < B; ++b) {
    conv_(enc, _cv_s1, 128, s.n, (std::size_t)b * kT * D * 2u, _dc_w[0],
          s.d0, (std::size_t)b * kN1 * kC * 2u, kGridH, kGridW, D, 4 * kC,
          kGridH, kGridW);
  }
  _flops.gemm((long long)B * kN1, kC, 4LL * D);
  instance_norm_silu_(enc, s.d0, B, kN1);
  for (int b = 0; b < B; ++b) {
    conv_(enc, _cv_sh2, 128, s.d0, (std::size_t)b * kN1 * kC * 2u, _dc_w[1],
          s.d1, (std::size_t)b * kN2 * kC * 2u, kGridH, kGridW, kC, 4 * kC,
          2 * kGridH, 2 * kGridW);
  }
  _flops.gemm((long long)B * kN2, kC, 4LL * kC);
  instance_norm_silu_(enc, s.d1, B, kN2);
  if (stop_after == 0) { return; }
  const int M = B * kN2;
  _ops->gemm(enc, s.d1, 0, _cv_w[0], &_cv_b[0], s.c, 0, M, kC, kC);
  instance_norm_silu_(enc, s.c, B, kN2);
  _ops->gemm(enc, s.c, 0, _cv_w[1], &_cv_b[1], s.d1, 0, M, kC, kC);
  instance_norm_silu_(enc, s.d1, B, kN2);
  _ops->gemm(enc, s.d1, 0, _fin_w, &_fin_b, s.c, 0, M, K, kC);
}

bool
MetalSapiensPose::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) {
      *err = fmt("sapiens-pose: {} failed: {}", what, ge)();
    }
    return false;
  }
  return true;
}

// ---- the forward ----------------------------------------------------------

bool
MetalSapiensPose::heatmaps(const std::vector<const std::uint8_t*>& crops,
                           std::vector<float>* out, std::string* err)
{
  if (crops.empty()) { return true; }
  const int flips = _cfg.flip_test ? 2 : 1;
  const int K = _cfg.keypoints;
  const std::size_t px = (std::size_t)3 * kInH * kInW;
  const std::size_t per = (std::size_t)K * kN2;
  if (!ensure_scratch_(std::min<int>((int)crops.size(), _cfg.batch), err)) {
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
      head_(enc, B, -1);
      enc.set_function(_fn_heat);
      enc.set_buffer(0, _s->c, 0);
      enc.set_buffer(1, _flip.empty() ? _s->c : _flip, 0);
      enc.set_buffer(2, _s->heat, 0);
      enc.set_constant(3, K);
      enc.set_constant(4, kHeatH);
      enc.set_constant(5, kHeatW);
      enc.set_constant(6, flips > 1 ? 1 : 0);
      enc.dispatch({(unsigned)kHeatW, (unsigned)kHeatH, (unsigned)(n * K)},
                   {32, 8, 1});
    }
    if (!commit_("a forward", err)) { return false; }
    const auto* h = static_cast<const float*>(_s->heat.contents());
    out->insert(out->end(), h, h + (std::size_t)n * per);
  }
  return true;
}

bool
MetalSapiensPose::probe(const std::uint8_t* crop, Probe* out,
                        std::string* err)
{
  const int D = _cfg.dim, K = _cfg.keypoints;
  if (!ensure_scratch_(1, err) || !reserve_accel_(1, err)) { return false; }
  std::memcpy(_s->src.contents(), crop, (std::size_t)3 * kInH * kInW);
  auto run = [&](auto&& body) {
    _flops.begin();
    {
      ComputeEncoder enc = _stream.begin_compute();
      body(enc);
    }
    return commit_("a probe", err);
  };
  // block 0
  if (!run([&](ComputeEncoder& e) { encode_(e, 1, 1, 0); })) { return false; }
  {
    const auto* x = static_cast<const float*>(_s->x.contents());
    out->layer0.assign(x, x + (std::size_t)kT * D);
  }
  // the backbone, then the head to its second deconv (in d1)
  if (!run([&](ComputeEncoder& e) {
        encode_(e, 1, 1, -1);
        head_(e, 1, 0);
      })) {
    return false;
  }
  {
    // the backbone's output [T, D] f16 -> [D, 64, 48]
    const auto* nn = static_cast<const std::uint16_t*>(_s->n.contents());
    out->backbone.resize((std::size_t)D * kT);
    for (int t = 0; t < kT; ++t) {
      for (int c = 0; c < D; ++c) {
        out->backbone[(std::size_t)c * kT + (std::size_t)t] =
            relayvsr::from_f16(nn[(std::size_t)t * D + (std::size_t)c]);
      }
    }
  }
  auto unshuffle = [&](const SharedBuffer& y, int C,
                       std::vector<float>* v) -> bool {
    if (!run([&](ComputeEncoder& e) {
          e.set_function(_fn_unshuf);
          e.set_buffer(0, y, 0);
          e.set_buffer(1, _s->heat, 0);
          e.set_constant(2, C);
          e.set_constant(3, kHeatH);
          e.set_constant(4, kHeatW);
          e.set_constant(5, 0);
          e.dispatch({(unsigned)kHeatW, (unsigned)kHeatH, (unsigned)C},
                     {32, 8, 1});
        })) {
      return false;
    }
    const auto* h = static_cast<const float*>(_s->heat.contents());
    v->assign(h, h + (std::size_t)C * kN2);
    return true;
  };
  // The heat buffer holds K planes; the deconv's 768 may need more.
  if ((std::size_t)kC * kN2 * 4u > _s->heat.byte_size()) {
    _s->heat = _mc->make_shared_buffer((std::size_t)kC * kN2 * 4u);
    if (_s->heat.empty()) {
      if (err != nullptr) { *err = "sapiens-pose: out of memory"; }
      return false;
    }
  }
  if (!unshuffle(_s->d1, kC, &out->deconv)) { return false; }
  // the whole forward, the heatmaps of the crop alone (no flip)
  if (!run([&](ComputeEncoder& e) {
        encode_(e, 1, 1, -1);
        head_(e, 1, -1);
      })) {
    return false;
  }
  return unshuffle(_s->c, K, &out->heat);
}

}  // namespace genai
}  // namespace vpipe
