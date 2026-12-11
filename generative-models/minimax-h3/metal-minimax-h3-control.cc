// MiniMax-H3's ControlNet (alibaba-pai's MiniMax-H3-Fun-Controlnet-Union):
// the loader and the condition's embedding. The forward's interleave --
// control block n just before main block places[n], its hint added after
// it -- is in forward() (metal-minimax-h3-transformer.cc).
//
// THE FILE. One safetensors: per control block n, a full H3 block in the
// diffusers spelling -- norm1 / norm2, attn.to_q / to_k / to_v (no bias),
// attn.to_out.0, attn.norm_q / norm_k (per head), ff.net.0.proj ([up;
// gate], the model's fc1 halves swapped), ff.net.2, adaln_proj.linear
// (with bias) -- plus after_proj (with bias); block 0 also before_proj.
// And control_proj_in, F32 [hidden, 196]: the condition's rows (24
// control latent channels, 1 mask channel, 24 masked-video channels,
// each 2 x 2 patched) to the hidden width, run in f32 as the reference
// runs it. Nothing says where the blocks go: the default spreads them
// over the 50 released blocks from 0, as both releases do.
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"

#include "common/fs-scan.h"
#include "common/memory-owner.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/weight-set.h"
#include "interfaces/session-context-intf.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

namespace {

using metal_compute::SharedBuffer;

// This class's derived-entry namespace in the ControlNet's own set.
constexpr const char* kCtlKey = "minimax-h3-control/bf16|";

std::uint16_t
bf16_of_(float f)
{
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float
f32_of_(std::uint16_t h)
{
  const std::uint32_t u = (std::uint32_t)h << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

std::string
cblk_(int n, const char* rest)
{
  return "control_blocks." + std::to_string(n) + "." + rest;
}

// A tensor read whole as bf16 (BF16 as stored; F32 / F16 rounded once).
// CONSUMED by the caller's assembly, hence read() and not tensor().
SharedBuffer
read_bf16_(WeightSet& ws, metal_compute::MetalCompute* mc,
           const std::string& nm)
{
  const auto* ti = ws.src().info(nm);
  if (ti == nullptr) { return {}; }
  std::size_t n = 1;
  for (auto d : ti->shape) { n *= (std::size_t)d; }
  SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
  if (raw.empty()) { return {}; }
  if (ti->dtype == "BF16") { return raw; }
  SharedBuffer out = mc->make_shared_buffer(n * 2);
  if (out.empty()) { return {}; }
  auto* d = static_cast<std::uint16_t*>(out.contents());
  if (ti->dtype == "F32") {
    const auto* s = static_cast<const float*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = bf16_of_(s[i]); }
  } else if (ti->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { d[i] = bf16_of_((float)s[i]); }
  } else {
    return {};
  }
  return out;
}

bool
read_f32_(WeightSet& ws, metal_compute::MetalCompute* mc,
          const std::string& nm, std::vector<float>& out)
{
  const auto* ti = ws.src().info(nm);
  if (ti == nullptr) { return false; }
  std::size_t n = 1;
  for (auto d : ti->shape) { n *= (std::size_t)d; }
  SharedBuffer raw = ws.read(nm, mc, WeightSet::Residency::Copied);
  if (raw.empty()) { return false; }
  out.resize(n);
  if (ti->dtype == "F32") {
    std::memcpy(out.data(), raw.contents(), n * 4);
  } else if (ti->dtype == "BF16") {
    const auto* s = static_cast<const std::uint16_t*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { out[i] = f32_of_(s[i]); }
  } else if (ti->dtype == "F16") {
    const auto* s = static_cast<const _Float16*>(raw.contents());
    for (std::size_t i = 0; i < n; ++i) { out[i] = (float)s[i]; }
  } else {
    return false;
  }
  return true;
}

bool
is_control_header_(const MetalLlamaWeights& w)
{
  return w.has("control_proj_in.weight") &&
         w.has("control_blocks.0.before_proj.weight") &&
         w.has("control_blocks.0.attn.to_q.weight");
}

std::size_t
elems_(const MetalLlamaWeights::TensorInfo& ti)
{
  std::size_t n = 1;
  for (auto d : ti.shape) { n *= (std::size_t)d; }
  return n;
}

}  // namespace

bool
MetalMiniMaxH3Transformer::is_control_file(const std::string& path)
{
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec) ||
      is_appledouble(path)) {
    return false;
  }
  auto w = MetalLlamaWeights::open(path);
  return w.has_value() && is_control_header_(*w);
}

std::string
MetalMiniMaxH3Transformer::control_file_of(const std::string& path)
{
  std::error_code ec;
  if (std::filesystem::is_regular_file(path, ec)) {
    return is_control_file(path) ? path : std::string();
  }
  if (!std::filesystem::is_directory(path, ec)) { return {}; }
  for (const auto& p : files_with_extension(path, ".safetensors")) {
    if (is_control_file(p.string())) { return p.string(); }
  }
  return {};
}

// What attach_control holds, off the header: every block as stored (bf16;
// q / k / v and fc1 assembled at the same size), the input projection
// on the host in f32 -- or, streamed, the projection, before_proj and
// ONE control block at a time (read at its use, dropped after the wait).
std::size_t
MetalMiniMaxH3Transformer::control_file_bytes(const std::string& path,
                                              bool stream, int blocks)
{
  const std::string file = control_file_of(path);
  if (file.empty()) { return 0; }
  auto w = MetalLlamaWeights::open(file);
  if (!w.has_value()) { return 0; }
  std::size_t trunk = 0, block0 = 0, used = 0;
  const std::string cb = "control_blocks.";
  for (const auto& nm : w->tensor_names()) {
    const auto* ti = w->info(nm);
    if (ti == nullptr) { continue; }
    const std::size_t n = elems_(*ti);
    if (nm.rfind("control_proj_in.", 0) == 0) {
      trunk += n * 4;
      continue;
    }
    if (nm.rfind(cb, 0) != 0) { continue; }
    const int k = std::atoi(nm.c_str() + cb.size());
    const std::size_t b = n * 2;
    if (nm.rfind("control_blocks.0.before_proj.", 0) == 0) {
      trunk += b;
      continue;
    }
    if (k == 0) { block0 += b; }
    if (blocks < 0 || k < blocks) { used += b; }
  }
  return stream ? trunk + block0 : trunk + used;
}

std::size_t
MetalMiniMaxH3Transformer::control_bytes() const
{
  if (!_ctl_on) { return 0; }
  auto lin = [](const Linear& l) {
    return l.w.byte_size() + l.b.byte_size();
  };
  std::size_t n = (_ctl_in_w.size() + _ctl_in_b.size()) * 4 +
                  lin(_ctl_before);
  for (const Block& b : _ctl_blocks) { n += block_bytes_(b); }
  for (const Linear& l : _ctl_after) { n += lin(l); }
  return n;
}

// The fused q|k|v in THIS model's grouping (Config::qkv_per_head: per
// head [q_h k_h v_h], else flat [q | k | v]) -- the forward's Q_OFF /
// K_OFF / QKV_HSTRIDE read it so. Each piece is read once.
MetalMiniMaxH3Transformer::Linear
MetalMiniMaxH3Transformer::control_qkv_(WeightSet& ws,
                                        const std::string& pfx, Retain r)
{
  const int I = _cfg.inner(), H = _cfg.hidden, HD = _cfg.head_dim;
  const bool per_head = _cfg.qkv_per_head;
  auto build = [&]() -> SharedBuffer {
    SharedBuffer q = read_bf16_(ws, _mc, pfx + "attn.to_q.weight");
    SharedBuffer k = read_bf16_(ws, _mc, pfx + "attn.to_k.weight");
    SharedBuffer v = read_bf16_(ws, _mc, pfx + "attn.to_v.weight");
    const std::size_t piece = (std::size_t)I * H * 2;
    if (q.byte_size() != piece || k.byte_size() != piece ||
        v.byte_size() != piece) {
      return {};
    }
    SharedBuffer d = _mc->make_shared_buffer(3 * piece);
    if (d.empty()) { return {}; }
    auto* dp = static_cast<std::uint8_t*>(d.contents());
    const std::uint8_t* src[3] = {
        static_cast<const std::uint8_t*>(q.contents()),
        static_cast<const std::uint8_t*>(k.contents()),
        static_cast<const std::uint8_t*>(v.contents())};
    if (!per_head) {
      for (int p = 0; p < 3; ++p) {
        std::memcpy(dp + (std::size_t)p * piece, src[p], piece);
      }
      return d;
    }
    const std::size_t hb = (std::size_t)HD * H * 2;   // a head's rows
    const int NH = I / HD;
    for (int h = 0; h < NH; ++h) {
      for (int p = 0; p < 3; ++p) {
        std::memcpy(dp + ((std::size_t)h * 3 + p) * hb,
                    src[p] + (std::size_t)h * hb, hb);
      }
    }
    return d;
  };
  Linear l;
  l.w = r == Retain::Streamed
            ? ws.stream_derived(build)
            : ws.derived(std::string(kCtlKey) + "qkv|" +
                             (per_head ? "head|" : "flat|") + pfx,
                         build);
  return l;
}

bool
MetalMiniMaxH3Transformer::load_control_block_(WeightSet& ws, int n,
                                               Block& b, Linear& after,
                                               Retain r)
{
  MemoryUseScope blocks_use(MemoryUse::kBlocks);
  const std::string pfx = cblk_(n, "");
  b = Block{};
  after = Linear{};
  b.n1 = weight_(ws, pfx + "norm1.weight", r);
  b.n2 = weight_(ws, pfx + "norm2.weight", r);
  b.qn = weight_(ws, pfx + "attn.norm_q.weight", r);
  b.kn = weight_(ws, pfx + "attn.norm_k.weight", r);
  b.qkv = control_qkv_(ws, pfx, r);
  b.out = linear_(ws, pfx + "attn.to_out.0", false, r);
  // ff.net.0.proj is [up ; gate] (the diffusers spelling); the model's
  // fc1 is [gate | up], gate first -- the halves swapped, read once.
  {
    const std::string nm = pfx + "ff.net.0.proj.weight";
    const auto* ti = ws.src().info(nm);
    const int FF = _cfg.ffn, H = _cfg.hidden;
    if (ti == nullptr || ti->shape.size() != 2 ||
        ti->shape[0] != 2 * FF || ti->shape[1] != H) {
      return false;
    }
    auto build = [&]() -> SharedBuffer {
      SharedBuffer s = read_bf16_(ws, _mc, nm);
      const std::size_t half = (std::size_t)FF * H * 2;
      if (s.byte_size() != 2 * half) { return {}; }
      SharedBuffer d = _mc->make_shared_buffer(2 * half);
      if (d.empty()) { return {}; }
      auto* dp = static_cast<std::uint8_t*>(d.contents());
      const auto* sp = static_cast<const std::uint8_t*>(s.contents());
      std::memcpy(dp, sp + half, half);
      std::memcpy(dp + half, sp, half);
      return d;
    };
    b.fc1.w = r == Retain::Streamed
                  ? ws.stream_derived(build)
                  : ws.derived(std::string(kCtlKey) + "fc1|" + pfx, build);
  }
  b.fc2 = linear_(ws, pfx + "ff.net.2", false, r);
  b.adaln = linear_(ws, pfx + "adaln_proj.linear", true, r);
  after = linear_(ws, pfx + "after_proj", true, r);
  return !b.n1.empty() && !b.n2.empty() && !b.qn.empty() && !b.kn.empty() &&
         !b.qkv.w.empty() && !b.out.w.empty() && !b.fc1.w.empty() &&
         !b.fc2.w.empty() && !b.adaln.w.empty() && !b.adaln.b.empty() &&
         !after.w.empty() && !after.b.empty();
}

bool
MetalMiniMaxH3Transformer::attach_control(const std::string& path,
                                          const ControlConfig& cc,
                                          bool stream, std::string* err)
{
  auto fail = [&](const std::string& what) {
    if (err != nullptr) { *err = what; }
    detach_control();
    return false;
  };
  detach_control();
  const Config& c = _cfg;
  if (c.tp.active()) {
    return fail("a ControlNet cannot run on a split DiT");
  }
  if (c.pruned() || c.flash) {
    return fail("a ControlNet's blocks read the released DiT's time "
                "embedding and block indices; this DiT is "
                + std::string(c.flash ? "HyperFlow H3 Flash" : "pruned"));
  }
  const std::string file = control_file_of(path);
  if (file.empty()) {
    return fail("no MiniMax-H3 ControlNet safetensors at " + path +
                " (control_proj_in and control_blocks.0.before_proj "
                "expected)");
  }
  std::shared_ptr<WeightSet> ws =
      open_weight_set(file, _mc != nullptr ? _mc->session() : nullptr);
  if (!ws) { return fail("cannot open " + file); }
  const MetalLlamaWeights& src = ws->src();

  // Shapes: the ControlNet must be this DiT's width.
  const int H = c.hidden, I = c.inner();
  auto shape_is = [&](const std::string& nm, std::int64_t r,
                      std::int64_t k) {
    const auto* ti = src.info(nm);
    return ti != nullptr && ti->shape.size() == 2 && ti->shape[0] == r &&
           ti->shape[1] == k;
  };
  int nb = 0;
  while (src.has(cblk_(nb, "attn.to_q.weight"))) { ++nb; }
  if (nb == 0) { return fail(file + " holds no control blocks"); }
  for (int n = 0; n < nb; ++n) {
    if (!shape_is(cblk_(n, "attn.to_q.weight"), I, H) ||
        !shape_is(cblk_(n, "attn.to_out.0.weight"), H, I) ||
        !shape_is(cblk_(n, "ff.net.2.weight"), H, c.ffn) ||
        !shape_is(cblk_(n, "adaln_proj.linear.weight"), c.adaln_out(),
                  c.time_dim) ||
        !shape_is(cblk_(n, "after_proj.weight"), H, H)) {
      return fail(fmt("control block {} is not this DiT's shape (hidden "
                      "{}, {} heads of {}, ffn {})",
                      n, H, c.n_heads, c.head_dim, c.ffn)());
    }
  }
  if (!shape_is("control_blocks.0.before_proj.weight", H, H)) {
    return fail("control block 0 has no before_proj of the hidden width");
  }
  const auto* pi = src.info("control_proj_in.weight");
  if (pi == nullptr || pi->shape.size() != 2 || pi->shape[0] != H ||
      pi->shape[1] <= 0 || !src.has("control_proj_in.bias")) {
    return fail("control_proj_in is not [hidden, columns] with a bias");
  }

  // Where the blocks go. Both releases spread theirs evenly over the 50
  // released blocks from 0 -- 2.0's ten at every fifth, the first
  // release's five at every tenth -- and nothing in the file says so, so
  // the stride is read off the block count (a DiT cut shorter -- a
  // test's -- keeps the places inside it). Named places use the FIRST
  // control blocks, one each, in order: control block n's input is block
  // n - 1's output, so a subset is a prefix.
  std::vector<int> places = cc.places;
  if (places.empty()) {
    constexpr int kReleasedBlocks = 50;
    const int stride = std::max(1, kReleasedBlocks / nb);
    for (int n = 0; n < nb && stride * n < c.n_layers; ++n) {
      places.push_back(stride * n);
    }
  }
  if (places.empty() || (int)places.size() > nb) {
    return fail(fmt("{} control places for {} control blocks",
                    places.size(), nb)());
  }
  for (std::size_t i = 0; i < places.size(); ++i) {
    if (places[i] < 0 || places[i] >= c.n_layers ||
        (i > 0 && places[i] <= places[i - 1])) {
      return fail(fmt("control places must rise inside the {} main "
                      "blocks",
                      c.n_layers)());
    }
  }
  const int nu = (int)places.size();   // the blocks this run uses

  // The condition's projection, on the host in f32 (as the reference
  // runs it: its output alone is cast to bf16).
  if (!read_f32_(*ws, _mc, "control_proj_in.weight", _ctl_in_w) ||
      !read_f32_(*ws, _mc, "control_proj_in.bias", _ctl_in_b) ||
      (int)_ctl_in_b.size() != H) {
    return fail("control_proj_in cannot be read");
  }
  _ctl_cols = (int)pi->shape[1];

  _ctl_before = linear_(*ws, "control_blocks.0.before_proj", true,
                        Retain::Cached);
  if (_ctl_before.w.empty() || _ctl_before.b.empty()) {
    return fail("control block 0's before_proj cannot be read");
  }
  if (!stream) {
    _ctl_blocks.resize((std::size_t)nu);
    _ctl_after.resize((std::size_t)nu);
    for (int n = 0; n < nu; ++n) {
      if (!load_control_block_(*ws, n, _ctl_blocks[(std::size_t)n],
                               _ctl_after[(std::size_t)n],
                               Retain::Cached)) {
        return fail(fmt("control block {} cannot be read", n)());
      }
    }
    // Kept, the blocks are wired as this model's own are (they are read
    // only by the GPU, the coldest memory in the process).
    if (_wire.on()) {
      for (Block& b : _ctl_blocks) { (void)wire_block_(b, true); }
      for (Linear& l : _ctl_after) {
        (void)_wire.wire_one(_mc, l.w, true);
        (void)_wire.wire_one(_mc, l.b, true);
      }
      (void)_wire.wire_one(_mc, _ctl_before.w, true);
    }
  } else {
    // A first read now, so a file that cannot serve fails here rather
    // than at the first forward.
    Block b;
    Linear a;
    if (!load_control_block_(*ws, 0, b, a, Retain::Streamed)) {
      return fail("control block 0 cannot be read");
    }
  }
  _ctl_ws     = std::move(ws);
  _ctl_places = std::move(places);
  _ctl_file_blocks = nb;
  _ctl_stream = stream;
  _ctl_audio  = cc.apply_audio;
  _ctl_on     = true;
  if (_mc->session() != nullptr) {
    std::string pl;
    for (int p : _ctl_places) {
      pl += (pl.empty() ? "" : ",") + std::to_string(p);
    }
    _mc->session()->log_debug(fmt(
        "MetalMiniMaxH3Transformer: ControlNet attached ({} blocks at {}, "
        "{} condition columns, {}, {} MB held)",
        nu, pl, _ctl_cols, stream ? "streamed" : "resident",
        control_bytes() >> 20));
  }
  return true;
}

void
MetalMiniMaxH3Transformer::detach_control()
{
  if (_wire.on()) {
    for (Block& b : _ctl_blocks) { (void)wire_block_(b, false); }
    for (Linear& l : _ctl_after) {
      (void)_wire.wire_one(_mc, l.w, false);
      (void)_wire.wire_one(_mc, l.b, false);
    }
    (void)_wire.wire_one(_mc, _ctl_before.w, false);
  }
  _ctl_blocks.clear();
  _ctl_after.clear();
  _ctl_before = Linear{};
  _ctl_in_w.clear();
  _ctl_in_w.shrink_to_fit();
  _ctl_in_b.clear();
  _ctl_in_b.shrink_to_fit();
  _ctl_x    = SharedBuffer{};
  _ctl_hint = SharedBuffer{};
  _ctl_ws.reset();
  _ctl_places.clear();
  _ctl_file_blocks = 0;
  _ctl_cols   = 0;
  _ctl_on     = false;
  _ctl_stream = false;
  _ctl_audio  = false;
}

// The control branch's input for a request: control_proj_in over the
// condition's rows ([n, cols] f32, the layout's video rows in order;
// columns past `cols` read as zero, as the reference pads them), in f32,
// rounded once to bf16 [n, hidden].
SharedBuffer
MetalMiniMaxH3Transformer::control_embedding(const float* rows, int n,
                                             int cols,
                                             std::string* err) const
{
  auto fail = [&](const std::string& what) -> SharedBuffer {
    if (err != nullptr) { *err = what; }
    return {};
  };
  if (!_ctl_on) { return fail("no ControlNet attached"); }
  if (n <= 0 || rows == nullptr) { return fail("no condition rows"); }
  if (cols <= 0 || cols > _ctl_cols) {
    return fail(fmt("a condition of {} columns; this ControlNet reads at "
                    "most {}",
                    cols, _ctl_cols)());
  }
  const int H = _cfg.hidden, K = _ctl_cols;
  std::vector<float> x;
  const float* xp = rows;
  if (cols != K) {
    x.assign((std::size_t)n * K, 0.0f);
    for (int r = 0; r < n; ++r) {
      std::memcpy(x.data() + (std::size_t)r * K,
                  rows + (std::size_t)r * cols, (std::size_t)cols * 4);
    }
    xp = x.data();
  }
  SharedBuffer out = _mc->make_shared_buffer((std::size_t)n * H * 2);
  if (out.empty()) { return fail("no memory for the condition's rows"); }
  auto* d = static_cast<std::uint16_t*>(out.contents());
  // A block of rows at a time: the f32 product of a 2K clip's every row
  // would be ~3 GB on the host (control_host_bytes).
  std::vector<float> y((std::size_t)std::min(n, kControlRowBlock) * H);
  for (int r0 = 0; r0 < n; r0 += kControlRowBlock) {
    const int m = std::min(kControlRowBlock, n - r0);
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, H, K, 1.0f,
                xp + (std::size_t)r0 * K, K, _ctl_in_w.data(), K, 0.0f,
                y.data(), H);
    for (int r = 0; r < m; ++r) {
      const float* yr = y.data() + (std::size_t)r * H;
      std::uint16_t* dr = d + (std::size_t)(r0 + r) * H;
      for (int j = 0; j < H; ++j) {
        dr[j] = bf16_of_(yr[j] + _ctl_in_b[j]);
      }
    }
  }
  return out;
}

}  // namespace genai
}  // namespace vpipe
