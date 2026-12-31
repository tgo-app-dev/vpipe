#include "generative-models/sam3/metal-sam3.h"
#include "generative-models/shared/ane-ffn.h"
#include "interfaces/session-context-intf.h"
#include "generative-models/sam3/metal-sam3-impl.h"

#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/sam3/sam3-tokenizer.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>

namespace vpipe {
namespace genai {

namespace fs = std::filesystem;
using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::RawTensor;

namespace sam3_impl {

constexpr int kNaxBq = 64, kNaxBk = 32;

// Sage from this many query rows (VPIPE_SAM3_SAGE_MIN_ROWS): the full
// sequence's 5184 take it, the 576-token windows stay f16.
int
sage_min_rows_()
{
  if (const char* e = std::getenv("VPIPE_SAM3_SAGE_MIN_ROWS")) {
    return std::max(1, std::atoi(e));
  }
  return 2048;
}

bool
is_global_(int i)
{
  return i == 7 || i == 15 || i == 23 || i == 31;
}

// ---- weights built from the checkpoint's tensors --------------------------

SharedBuffer
f32_(WeightSet& ws, MetalCompute* mc, const std::string& name)
{
  return ws.derived(std::string(kKey) + "f32/" + name, [&]() {
    std::vector<float> v;
    if (!relayvsr::read_f32(ws, mc, name, &v)) { return SharedBuffer{}; }
    return relayvsr::upload_f32(mc, v);
  });
}

// Any tensor of N K values as f16 [N, K] (a 1x1 conv's [N, K, 1, 1] too);
// with `pad_k` > K, the rows zero-padded to it.
SharedBuffer
dense_(WeightSet& ws, MetalCompute* mc, const std::string& name, int N,
       int K, int pad_k)
{
  const int KP = std::max(K, pad_k);
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r) ||
      r.n != (std::size_t)N * (std::size_t)K) {
    return SharedBuffer{};
  }
  SharedBuffer b = mc->make_shared_buffer((std::size_t)N * KP * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  std::memset(o, 0, (std::size_t)N * KP * 2u);
  for (int n = 0; n < N; ++n) {
    for (int k = 0; k < K; ++k) {
      o[(std::size_t)n * KP + k] =
          relayvsr::to_f16(r.at((std::size_t)n * K + k));
    }
  }
  return b;
}

// Several [n_i, K] tensors stacked as rows (q|k|v), f16; `bias` reads the
// biases ([n_i]) the same way.
SharedBuffer
stack_(WeightSet& ws, MetalCompute* mc, const std::vector<std::string>& ns,
       int n, int K, bool bias)
{
  const std::size_t rows = ns.size() * (std::size_t)n;
  const std::size_t cols = bias ? 1 : (std::size_t)K;
  SharedBuffer b = mc->make_shared_buffer(rows * cols * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  for (std::size_t i = 0; i < ns.size(); ++i) {
    RawTensor r;
    if (!relayvsr::read_raw(ws, mc, ns[i], &r) ||
        r.n != (std::size_t)n * cols) {
      return SharedBuffer{};
    }
    for (std::size_t e = 0; e < r.n; ++e) {
      o[i * (std::size_t)n * cols + e] = relayvsr::to_f16(r.at(e));
    }
  }
  return b;
}

// A [256, 256] attention projection with its 8 heads of 32 laid in 64-wide
// slots (zero lanes 32..63): `rows` true pads the output rows ([512,
// 256], q / k / v; `bias` its [512]), false the input columns ([256, 512],
// the output projection).
SharedBuffer
pad_heads_(WeightSet& ws, MetalCompute* mc, const std::string& name,
           bool rows, bool bias)
{
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r) ||
      r.n != (bias ? 256u : 256u * 256u)) {
    return SharedBuffer{};
  }
  const std::size_t n = bias ? 512 : 512 * 256;
  SharedBuffer b = mc->make_shared_buffer(n * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  std::memset(o, 0, n * 2u);
  auto slot = [](int c) { return (c / 32) * 64 + c % 32; };
  if (bias) {
    for (int c = 0; c < 256; ++c) {
      o[slot(c)] = relayvsr::to_f16(r.at((std::size_t)c));
    }
  } else if (rows) {
    for (int c = 0; c < 256; ++c) {
      for (int k = 0; k < 256; ++k) {
        o[(std::size_t)slot(c) * 256 + k] =
            relayvsr::to_f16(r.at((std::size_t)c * 256 + k));
      }
    }
  } else {
    for (int n2 = 0; n2 < 256; ++n2) {
      for (int c = 0; c < 256; ++c) {
        o[(std::size_t)n2 * 512 + slot(c)] =
            relayvsr::to_f16(r.at((std::size_t)n2 * 256 + c));
      }
    }
  }
  return b;
}

// A transposed conv's weight [Cin, Cout, 2, 2] as its GEMM's [4 Cout, Cin]
// (rows (a, b, co)).
SharedBuffer
deconv_(WeightSet& ws, MetalCompute* mc, const std::string& name, int Cin,
        int Cout)
{
  RawTensor r;
  if (!relayvsr::read_raw(ws, mc, name, &r) ||
      r.n != (std::size_t)Cin * Cout * 4) {
    return SharedBuffer{};
  }
  SharedBuffer b = mc->make_shared_buffer((std::size_t)4 * Cout * Cin * 2u);
  if (b.empty()) { return b; }
  auto* o = static_cast<std::uint16_t*>(b.contents());
  for (int ci = 0; ci < Cin; ++ci) {
    for (int co = 0; co < Cout; ++co) {
      for (int ab = 0; ab < 4; ++ab) {
        o[((std::size_t)ab * Cout + co) * Cin + ci] = relayvsr::to_f16(
            r.at(((std::size_t)ci * Cout + co) * 4 + ab));
      }
    }
  }
  return b;
}

// The rope's table, f32 as transformers computes it: 16 frequencies
// 1 / 10000^(4 j / 64); a cell's (x, y) times `scale`; the angles
// (x f_0 .. x f_15, y f_0 .. y f_15), each twice.
void
rope_table_(int side, float scale, std::vector<float>* cs,
            std::vector<float>* sn)
{
  float freq[16];
  for (int j = 0; j < 16; ++j) {
    freq[j] = 1.0f / std::pow(10000.0f, (float)(4 * j) / 64.0f);
  }
  const int n = side * side;
  cs->assign((std::size_t)n * 64, 0.0f);
  sn->assign((std::size_t)n * 64, 0.0f);
  for (int i = 0; i < n; ++i) {
    const float x = (float)(i % side) * scale;
    const float y = (float)(i / side) * scale;
    for (int j = 0; j < 32; ++j) {
      const float a = j < 16 ? x * freq[j] : y * freq[j - 16];
      for (int e = 0; e < 2; ++e) {
        (*cs)[(std::size_t)i * 64 + 2 * j + e] = std::cos(a);
        (*sn)[(std::size_t)i * 64 + 2 * j + e] = std::sin(a);
      }
    }
  }
}

// The 72 x 72 level's sine embedding (normalized), [5184, 256] row-major:
// channels 0..127 the row's, 128..255 the column's, interleaved sin / cos.
std::vector<float>
sine72_()
{
  const int G = MetalSam3::kGrid;
  const float two_pi = (float)(2.0 * M_PI);
  float dim_t[128];
  for (int k = 0; k < 128; ++k) {
    dim_t[k] = std::pow(10000.0f, (float)(2 * (k / 2)) / 128.0f);
  }
  std::vector<float> out((std::size_t)G * G * 256);
  for (int y = 0; y < G; ++y) {
    for (int x = 0; x < G; ++x) {
      const float ye = (float)(y + 1) / ((float)G + 1e-6f) * two_pi;
      const float xe = (float)(x + 1) / ((float)G + 1e-6f) * two_pi;
      float* o = &out[((std::size_t)y * G + x) * 256];
      for (int k = 0; k < 128; ++k) {
        const float vy = ye / dim_t[k], vx = xe / dim_t[k];
        o[k] = (k & 1) == 0 ? std::sin(vy) : std::cos(vy);
        o[128 + k] = (k & 1) == 0 ? std::sin(vx) : std::cos(vx);
      }
    }
  }
  return out;
}

// ---- the working set ------------------------------------------------------

struct Plan {
  // name -> bytes, in allocation order.
  std::vector<std::pair<const char*, std::uint64_t>> b;
  std::uint64_t total() const
  {
    std::uint64_t t = 0;
    for (const auto& [n, v] : b) { t += dev_bytes_(v); }
    return t;
  }
};

Plan
plan_(int masks, int h, int w)
{
  Plan p;
  auto add = [&](const char* n, std::uint64_t v) { p.b.emplace_back(n, v); };
  const std::uint64_t T = kTok, I = MetalSam3::kIn;
  const std::uint64_t tmp = std::max<std::uint64_t>(
      (std::uint64_t)kPix * 256 * 2, T * 2048 * 2);
  add("src", 3 * I * I);
  add("pv", 3 * I * I * 4);
  add("rows", T * kPatchK * 2);
  add("x", T * kD * 4);
  add("n", T * kD * 2);
  add("qkv", T * 3 * kD * 2);
  add("att", T * kD * 2);
  add("hid", T * kF * 2);
  add("y", T * kD * 2);
  add("vit", T * kD * 2);
  add("ta", tmp);
  add("tb", tmp);
  add("fpn0", (std::uint64_t)kPix * 256 * 2);
  add("fpn1", (std::uint64_t)kPix / 4 * 256 * 2);
  add("fpn2", T * 256 * 2);
  add("tx", 32 * kTD * 4);
  add("tn", 32 * kTD * 2);
  add("tqkv", 32 * 3 * kTD * 2);
  add("tatt", 32 * kTD * 2);
  add("thid", std::max<std::uint64_t>(32 * kTF,
                                      (std::uint64_t)kPR * kHF) * 2);
  add("ty", 32 * kTD * 2);
  add("text", 32 * kH * 2);
  add("ids", 32 * 4);
  add("ex", T * kH * 4);
  add("en", T * kH * 2);
  add("exp", T * kH * 2);
  add("eq", T * 512 * 2);
  add("ek", T * 512 * 2);
  add("ev", T * 512 * 2);
  add("eo", T * 512 * 2);
  add("ey", T * kH * 2);
  add("ck", kPR * kH * 2);
  add("cv", kPR * kH * 2);
  add("enc", T * kH * 2);
  add("kin", T * kH * 2);
  add("vk", T * kH * 2);
  add("vv", T * kH * 2);
  add("h", (kQ + 1) * kH * 4);
  add("h16", (kQ + 1) * kH * 2);
  add("hq", (kQ + 1) * kH * 2);
  add("qpos", (kQ + 1) * kH * 2);
  add("sine", kQ * 512 * 2);
  add("dq", (kQ + 1) * kH * 2);
  add("dk", (kQ + 1) * kH * 2);
  add("dv", (kQ + 1) * kH * 2);
  add("datt", (kQ + 1) * kH * 2);
  add("dhid", (kQ + 1) * kHF * 2);
  add("ref", kQ * 4 * 4);
  add("refh", 6 * kQ * 4 * 4);
  add("delta", kQ * 4 * 4);
  add("on", kQ * kH * 2);
  add("onh", 6 * kQ * kH * 4);
  add("rpbx", kQ * 72 * 8 * 4);
  add("rpby", kQ * 72 * 8 * 4);
  add("pres", 6 * 4);
  add("p32", 4 * kH * 4);
  add("pq", kQ * kH * 2);
  add("pt", kH * 4);
  add("logits", kQ * 4);
  add("mx", T * kH * 4);
  add("mlog", (std::uint64_t)kPix * kQ * 2);
  add("stats", 16 * 4);
  add("gnp", 8 * 128 * 4);
  add("picks", kQ * 4);
  add("out", (std::uint64_t)std::max(masks, 1) * std::max(h, 1) *
                 std::max(w, 1) * 4);
  // The prompt (the text's valid rows, then the box tokens) and the
  // geometry encoder's.
  constexpr std::uint64_t NB = MetalSam3::kMaxBoxes;
  add("prompt", kPR * kH * 2);
  add("gx", (NB + 1) * kH * 4);
  add("gn", (NB + 1) * kH * 2);
  add("gln", T * kH * 4);
  add("groi", NB * kH * 49 * 2);
  add("gbox", NB * 4 * 4);
  add("gxy", NB * 4 * 4);
  add("glab", NB * 4);
  add("gposin", NB * 258 * 4);
  add("gdir", NB * kH * 4);
  add("gpos", NB * kH * 4);
  add("gpool", NB * kH * 2);
  return p;
}

}  // namespace sam3_impl

using namespace sam3_impl;

// ---- the layers -----------------------------------------------------------

struct MetalSam3::Layer {
  SharedBuffer n1w, n1b, n2w, n2b;
  relayvsr::Proj qkv, o, fc1, fc2;
  bool global = false;
};
struct MetalSam3::TextLayer {
  SharedBuffer n1w, n1b, n2w, n2b;
  relayvsr::Proj qkv, o, fc1, fc2;
};
struct MetalSam3::EncLayer {
  SharedBuffer n1w, n1b, n2w, n2b, n3w, n3b;
  relayvsr::Proj q, k, v, o;        // 64-wide head slots
  relayvsr::Proj cq, ck, cv, co;
  relayvsr::Proj fc1, fc2;
};
struct MetalSam3::DecLayer {
  SharedBuffer ln_w[4], ln_b[4];    // self, text, vision, mlp
  relayvsr::Proj q[3], k[3], v[3], o[3];
  relayvsr::Proj fc1, fc2;
};


// ---- the checkpoint -------------------------------------------------------

bool
MetalSam3::is_checkpoint(const std::string& file)
{
  std::ifstream f(file, std::ios::binary);
  if (!f) { return false; }
  std::uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  if (!f || n == 0 || n > (64u << 20)) { return false; }
  std::string hdr(n, '\0');
  f.read(hdr.data(), (std::streamsize)n);
  if (!f) { return false; }
  return hdr.find("\"detector_model.vision_encoder.backbone.layers.31.") !=
             std::string::npos &&
         hdr.find("\"detector_model.detr_decoder.presence_token.weight\"") !=
             std::string::npos;
}

bool
MetalSam3::resolve(const std::string& path, Config* out, std::string* err)
{
  std::error_code ec;
  fs::path p(path);
  fs::path dir = fs::is_directory(p, ec) ? p : p.parent_path();
  fs::path file = fs::is_directory(p, ec) ? p / "model.safetensors" : p;
  if (!fs::exists(file, ec) || !is_checkpoint(file.string())) {
    if (err != nullptr) {
      *err = "sam3: " + file.string() + " is not SAM 3's checkpoint";
    }
    return false;
  }
  const fs::path tok = dir / "tokenizer.json";
  if (!fs::exists(tok, ec)) {
    if (err != nullptr) { *err = "sam3: no tokenizer.json beside it"; }
    return false;
  }
  out->file = file.string();
  out->tokenizer = tok.string();
  return true;
}

// ---- memory ---------------------------------------------------------------

std::uint64_t
MetalSam3::weight_bytes(const std::string& file, int i8_tier,
                        std::string* err)
{
  if (!is_checkpoint(file)) {
    if (err != nullptr) { *err = "sam3: not SAM 3's checkpoint"; }
    return 0;
  }
  // Each buffer the load keeps, as it keeps it (f16 GEMM weights, f32
  // biases are folded into Proj's f16 bias, f32 norms and tables).
  std::uint64_t b = 0;
  auto h16 = [&](std::uint64_t n) { b += dev_bytes_(n * 2); };
  auto f32 = [&](std::uint64_t n) { b += dev_bytes_(n * 4); };
  auto proj = [&](std::uint64_t n, std::uint64_t k) {
    h16(n * k);
    h16(n);
  };
  // A ViT projection: its tier's layout where the tier holds one at K.
  auto vproj = [&](int n, int k) {
    if (relayvsr::held_group(k, i8_tier) != 0) {
      b += dev_bytes_(relayvsr::proj_bytes(n, k, i8_tier));
    } else {
      h16((std::uint64_t)n * k);
    }
    h16((std::uint64_t)n);
  };
  // The ViT.
  h16((std::uint64_t)kD * kPatchK);
  f32(576 * kD);
  f32(kD);
  f32(kD);
  f32(576 * 64);
  f32(576 * 64);
  f32((std::uint64_t)kTok * 64);
  f32((std::uint64_t)kTok * 64);
  for (int i = 0; i < kLayers; ++i) {
    f32(kD);
    f32(kD);
    f32(kD);
    f32(kD);
    vproj(3 * kD, kD);
    vproj(kD, kD);
    vproj(kF, kD);
    vproj(kD, kF);
  }
  // The neck.
  const int cins[3] = {kD, kD, kD};
  (void)cins;
  // level 0: up 1024->512, 512->256; level 1: up 1024->512.
  h16(4 * 512 * kD);
  f32(512);
  h16(4 * 256 * 512);
  f32(256);
  proj(256, 256);
  h16(256 * 9 * 256);
  h16(256);
  h16(4 * 512 * kD);
  f32(512);
  proj(256, 512);
  h16(256 * 9 * 256);
  h16(256);
  proj(256, kD);
  h16(256 * 9 * 256);
  h16(256);
  h16((std::uint64_t)kTok * 256);   // the sine table
  // Text.
  h16((std::uint64_t)49408 * kTD);
  f32(32 * kTD);
  for (int i = 0; i < kTLayers; ++i) {
    f32(kTD);
    f32(kTD);
    f32(kTD);
    f32(kTD);
    proj(3 * kTD, kTD);
    proj(kTD, kTD);
    proj(kTF, kTD);
    proj(kTD, kTF);
  }
  f32(kTD);
  f32(kTD);
  proj(kH, kTD);
  // The DETR encoder.
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 6; ++j) { f32(kH); }
    proj(512, kH);
    proj(512, kH);
    proj(512, kH);
    proj(kH, 512);
    for (int j = 0; j < 4; ++j) { proj(kH, kH); }
    proj(kHF, kH);
    proj(kH, kHF);
  }
  // The decoder.
  for (int i = 0; i < 6; ++i) {
    for (int j = 0; j < 8; ++j) { f32(kH); }
    for (int j = 0; j < 12; ++j) { proj(kH, kH); }
    proj(kHF, kH);
    proj(kH, kHF);
  }
  f32(kQ * kH);
  f32(kQ * 4);
  f32(kH);
  for (int j = 0; j < 4; ++j) { f32(kH); }
  proj(kH, kH);
  proj(kH, kH);   // box head 1, 2
  f32(4 * kH);
  f32(4);
  f32(kH * kH);
  f32(kH);
  f32(kH * kH);
  f32(kH);        // presence head 1, 2 (f32)
  f32(kH);
  f32(1);
  proj(kH, 2 * kH);
  proj(kH, kH);   // ref point head
  f32(2824);
  f32(2824);      // the box-bias MLPs
  // Scoring.
  proj(kHF, kH);
  proj(kH, kHF);
  f32(kH);
  f32(kH);
  f32(kH * kH);
  f32(kH);        // text_proj (f32: one row)
  proj(kH, kH);   // query_proj
  // The mask decoder.
  for (int j = 0; j < 4; ++j) { proj(kH, kH); }
  f32(kH);
  f32(kH);
  proj(kH, kH);   // instance projection
  for (int j = 0; j < 3; ++j) { proj(kH, kH); }
  for (int j = 0; j < 2; ++j) {
    h16(256 * 9 * 256);
    h16(256);
    f32(kH);
    f32(kH);
  }
  // The geometry encoder (exemplar boxes).
  f32(kH * 4);
  f32(kH);        // direct projection
  f32(kH * 258);
  f32(kH);        // position projection
  f32(2 * kH);
  f32(kH);        // label and CLS embeddings
  for (int j = 0; j < 6; ++j) { f32(kH); }   // vision, prompt, output LN
  proj(kH, kH * 49);   // the 7 x 7 pool projection
  proj(kH, kH);        // final_proj
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 6; ++j) { f32(kH); }
    for (int j = 0; j < 8; ++j) { proj(kH, kH); }
    proj(kHF, kH);
    proj(kH, kHF);
  }
  return b;
}

std::uint64_t
MetalSam3::load_transient_bytes(const std::string& file, int i8_tier)
{
  (void)file;
  // The largest tensor read raw (f32: the token table, 49408 x 1024) and
  // the f16 copy built from it beside it; a held ViT projection's f16
  // weight beside its raw read and its layout is less.
  const std::uint64_t table = dev_bytes_((std::uint64_t)49408 * kTD * 4) +
                              dev_bytes_((std::uint64_t)49408 * kTD * 2);
  std::uint64_t vit = 0;
  if (relayvsr::held_group(kD, i8_tier) != 0 ||
      relayvsr::held_group(kF, i8_tier) != 0) {
    const std::uint64_t n = (std::uint64_t)3 * kD * kD;
    vit = dev_bytes_(n * 4) + dev_bytes_(n * 2) +
          dev_bytes_(relayvsr::proj_bytes(3 * kD, kD, i8_tier));
  }
  return std::max(table, vit);
}

std::uint64_t
MetalSam3::scratch_bytes(const Config& cfg, int masks, int h, int w)
{
  std::uint64_t b = plan_(masks, h, w).total();
  if (cfg.i8_tier >= 0) {
    b += relayvsr::Ops::i8_scratch_bytes(
        cfg.i8_tier, cfg.autotune, kTok,
        {{3 * kD, kD}, {kD, kD}, {kF, kD}, {kD, kF}});
  }
  if (cfg.sage_mode() > 0 && kTok >= sage_min_rows_()) {
    const bool pv8 = cfg.sage_mode() == 2;
    b += MetalSageAttention::scratch_bytes(16, 16, kTok, kTok, 64, kNaxBq,
                                           kNaxBk, pv8) +
         MetalSageAttention::scratch_bytes(8, 8, kTok, kTok, 64, kNaxBq,
                                           kNaxBk, pv8) +
         20u * 16384u;
  }
  return b;
}

std::uint64_t
MetalSam3::scratch_held() const
{
  std::uint64_t b = _s ? plan_(_s->masks, _s->h, _s->w).total() : 0;
  if (_sage_vit) { b += _sage_vit->private_held(); }
  if (_sage_enc) { b += _sage_enc->private_held(); }
  if (_trk) { b += trk_scratch_held_(); }
  return b;
}

void
MetalSam3::release_scratch()
{
  _s.reset();
  if (_vops) { _vops->release_i8(); }
  if (_sage_vit) { _sage_vit->release_scratch(); }
  if (_sage_enc) { _sage_enc->release_scratch(); }
  if (_trk) { trk_release_(); }
}

int
MetalSam3::i8_tier() const noexcept
{
  return _vops ? _vops->i8_tier() : -1;
}

long
MetalSam3::i8_gemms() const noexcept
{
  return _vops ? _vops->i8_gemms() : 0;
}

MetalSam3::~MetalSam3()
{
  ane_join_();
}

// ---- the Neural Engine ------------------------------------------------------

namespace {

int
sam3_ane_chunk()
{
  // 2048 (the ANE's rate saturates there) unless pinned: of 5184 rows the
  // balancer may then give the ANE 0, 2048 or 4096;
  // VPIPE_SAM3_ANE_CHUNK=1024 gives it more steps.
  return AneFeedForward::chunk_rows("VPIPE_SAM3_ANE_CHUNK");
}

// A projection as the ANE stages it: its fp16 weight (and bias, read by
// the GELU module, which takes them).
AneFfnSource
sam3_ane_src(const relayvsr::Proj& p)
{
  AneFfnSource s;
  s.w = &p.w;
  if (!p.b.empty()) { s.bias = &p.b; }
  return s;
}

}  // namespace

std::uint64_t
MetalSam3::ane_runtime_bytes(const Config& cfg)
{
  if (!cfg.ane_ffn) { return 0; }
  const int chunk = sam3_ane_chunk();
  std::uint64_t b = 0;
  // A held int8 layout the ANE cannot stage: the up and q/k/v
  // projections are kD deep, the down one kF.
  const bool held_d = relayvsr::held_group(kD, cfg.i8_tier) != 0;
  const bool held_f = relayvsr::held_group(kF, cfg.i8_tier) != 0;
  if (!held_d && !held_f) {
    b += AneFeedForward::gelu_runtime_bytes(kD, kF, chunk);
  }
  if (cfg.ane_qkv && !held_d) {
    b += AneFeedForward::matmul_runtime_bytes(kD, 3 * kD, kTok, chunk);
  }
  return b;
}

std::uint64_t
MetalSam3::ane_held_bytes() const
{
  std::uint64_t b = 0;
  if (_ane) {
    b += AneFeedForward::gelu_runtime_bytes(kD, kF, _ane->chunk());
  }
  if (_ane_qkv) {
    b += AneFeedForward::matmul_runtime_bytes(kD, 3 * kD, kTok,
                                              _ane_qkv->chunk());
  }
  return b;
}

// Built at the first ViT pass: a GELU module (exact GELU, fp16 rows, its
// biases) for the feed-forward, and with ane_qkv a matmul module 1024 ->
// 3072. Either may decline (CoreML, a share under one chunk); the layer
// then keeps the GPU for that sublayer.
bool
MetalSam3::ane_setup_()
{
  if (_ane_tried) { return _ane != nullptr || _ane_qkv != nullptr; }
  _ane_tried = true;
  if (_mc->session() == nullptr) { return false; }
  const bool prof = std::getenv("VPIPE_SAM3_ANE_PROFILE") != nullptr;
  bool any_ffn = false, any_qkv = false;
  for (int i = 0; i < kLayers; ++i) {
    any_ffn = any_ffn || ane_ffn_eligible_(i);
    any_qkv = any_qkv || ane_qkv_eligible_(i);
  }
  if (_cfg.ane_ffn && any_ffn) {
    AneFeedForward::Options o;
    o.session    = _mc->session();
    o.mc         = _mc;
    o.tag        = "sam3";
    o.hidden     = kD;
    o.ffn        = kF;
    o.seq        = kTok;
    o.rows       = _cfg.ane_rows;
    o.chunk      = sam3_ane_chunk();
    o.gelu       = true;
    o.gelu_exact = true;
    o.biases     = true;
    o.f16        = true;
    o.profile    = prof;
    _ane = AneFeedForward::create(o);
  } else if (_cfg.ane_ffn) {
    _mc->session()->info(
        fmt("sam3: the int8 tier holds the ViT's feed-forward, which the "
            "ANE cannot stage; it stays on the GPU"));
  }
  if (_cfg.ane_ffn && _cfg.ane_qkv && any_qkv) {
    AneFeedForward::Options o;
    o.session    = _mc->session();
    o.mc         = _mc;
    o.tag        = "sam3-qkv";
    o.hidden     = kD;
    o.ffn        = 3 * kD;            // the matmul's output width
    o.seq        = kTok;
    o.rows       = _cfg.ane_rows;
    o.chunk      = sam3_ane_chunk();
    o.matmul     = true;
    o.f16        = true;
    o.int8       = _cfg.ane_int8;
    o.int8_plain = _cfg.ane_int8_plain;
    o.profile    = prof;
    _ane_qkv = AneFeedForward::create(o);
  }
  return _ane != nullptr || _ane_qkv != nullptr;
}

bool
MetalSam3::ane_ffn_eligible_(int i) const
{
  const Layer& L = *_layers[(std::size_t)i];
  return !L.fc1.held() && !L.fc2.held() && !L.fc1.stored() &&
         !L.fc2.stored();
}

bool
MetalSam3::ane_qkv_eligible_(int i) const
{
  const Layer& L = *_layers[(std::size_t)i];
  return !L.qkv.held() && !L.qkv.stored();
}

void
MetalSam3::ane_ffn_stage_(int i)
{
  const Layer& L = *_layers[(std::size_t)i];
  _ane->stage(i,
              std::vector<AneFfnSource>{sam3_ane_src(L.fc1),
                                        sam3_ane_src(L.fc2)},
              0);
}

void
MetalSam3::ane_qkv_stage_(int i)
{
  const Layer& L = *_layers[(std::size_t)i];
  AneFfnSource s;
  s.w = &L.qkv.w;
  _ane_qkv->stage(i, s, 0);
}

void
MetalSam3::ane_join_()
{
  if (_ane) { _ane->join(); }
  if (_ane_qkv) { _ane_qkv->join(); }
}

bool
MetalSam3::uses_matrix_cores() const noexcept
{
  return _ops && _ops->matrix_cores();
}

// ---- the load -------------------------------------------------------------

std::unique_ptr<MetalSam3>
MetalSam3::load(std::shared_ptr<WeightSet> ws, MetalCompute* mc,
                const Config& cfg, std::string* err)
{
  auto fail = [&](const std::string& m) -> std::unique_ptr<MetalSam3> {
    if (err != nullptr) { *err = m; }
    return nullptr;
  };
  if (!ws || mc == nullptr) { return fail("sam3: no weights"); }
  auto m = std::unique_ptr<MetalSam3>(new MetalSam3());
  m->_cfg = cfg;
  m->_mc = mc;
  m->_ws = std::move(ws);
  m->_tok = sam3::ClipTokenizer::load(cfg.tokenizer, err);
  if (!m->_tok) { return nullptr; }
  m->_stream = mc->make_command_stream();
  m->_ops = std::make_unique<relayvsr::Ops>();
  if (!m->_ops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_ops->set_flops(&m->_flops);
  m->_vops = std::make_unique<relayvsr::Ops>();
  if (!m->_vops->load(mc, /*bf16=*/false, err)) { return nullptr; }
  m->_vops->set_flops(&m->_flops);
  if (cfg.i8_tier >= 0) { m->_vops->set_i8(cfg.i8_tier, cfg.autotune); }
  m->_lib = mc->load_library("sam3");
  if (mc->supports_matrix_cores() &&
      std::getenv("VPIPE_SAM3_NO_NAX_ATTN") == nullptr) {
    m->_lib_attn = mc->load_library("attn_steel_nax");
    m->_nax = m->_lib_attn.valid();
  }
  if (!m->_nax) { m->_lib_attn = mc->load_library("attn_steel"); }
  if (!m->_lib.valid() || !m->_lib_attn.valid()) {
    return fail("sam3: a kernel library did not load");
  }
  struct Want {
    ComputeFunction* fn;
    const char* name;
  };
  const Want want[] = {
      {&m->_fn_patch, "sam3_patch_rows"},
      {&m->_fn_pixels, "sam3_pixels"},
      {&m->_fn_embed, "sam3_embed"},
      {&m->_fn_ln, "sam3_ln"},
      {&m->_fn_rope, "sam3_rope"},
      {&m->_fn_add, "sam3_add"},
      {&m->_fn_cvt, "sam3_cvt"},
      {&m->_fn_widen, "sam3_widen"},
      {&m->_fn_copy32, "sam3_copy32"},
      {&m->_fn_act, "sam3_act"},
      {&m->_fn_bias_rows, "sam3_bias_rows"},
      {&m->_fn_add_ln, "sam3_add_ln"},
      {&m->_fn_raster, "sam3_raster"},
      {&m->_fn_deconv, "sam3_deconv"},
      {&m->_fn_text_embed, "sam3_text_embed"},
      {&m->_fn_attn32, "sam3_attn32"},
      {&m->_fn_attn64, "sam3_attn64"},
      {&m->_fn_box_sine, "sam3_box_sine"},
      {&m->_fn_rpb, "sam3_rpb"},
      {&m->_fn_refine, "sam3_refine"},
      {&m->_fn_small_lin, "sam3_small_linear"},
      {&m->_fn_pool, "sam3_pool"},
      {&m->_fn_score, "sam3_score"},
      {&m->_fn_up_add, "sam3_up_add"},
      {&m->_fn_gn_part, "sam3_gn_part"},
      {&m->_fn_gn_stats, "sam3_gn_stats"},
      {&m->_fn_gn_apply, "sam3_gn_apply"},
      {&m->_fn_mask_out, "sam3_mask_out"},
      {&m->_fn_roi, "sam3_roi_align"},
      {&m->_fn_geo_sum, "sam3_geo_sum"},
  };
  for (const Want& wt : want) {
    *wt.fn = m->_lib.function(wt.name);
    if (!wt.fn->valid()) {
      return fail(fmt("sam3: kernel '{}' did not load", wt.name)());
    }
  }
  if (cfg.sage_attn && m->_nax) {
    m->_sage_cfg.enabled = true;
    m->_sage_cfg.pv8 = cfg.sage_pv8;
    m->_sage_cfg.pv8_all_rows = true;
    bool fatal = false;
    m->_sage_vit = MetalSageAttention::load_for_model(mc, false, m->_sage_cfg,
                                                      "sam3", &fatal);
    if (!fatal && m->_sage_vit) {
      m->_sage_enc = MetalSageAttention::load_for_model(
          mc, false, m->_sage_cfg, "sam3", &fatal);
    }
    if (fatal) { return fail("sam3: SageAttention's kernels did not load"); }
    if (!m->_sage_vit || !m->_sage_enc) {
      m->_sage_vit.reset();
      m->_sage_enc.reset();
    }
  }
  const int modes = !m->_sage_vit                             ? 1
                    : m->_sage_vit->pv8_for(m->_sage_cfg) ? 3
                                                          : 2;
  for (int md = 0; md < modes; ++md) {
    for (int i = 0; i < 4; ++i) {
      FunctionConstants fc;
      fc.set_bool(200, (i & 2) != 0).set_bool(201, (i & 1) != 0)
          .set_bool(300, false).set_bool(301, false).set_bool(302, false)
          .set_bool(sage::kQkInt8Constant, md >= 1);
      MetalSageAttention::pv8_constants(fc, md >= 2);
      m->_fn_steel[md][i] = m->_lib_attn.function(
          m->_nax ? "attn_steel_nax_h_bd64" : "attn_steel_h_bd64", fc);
      if (!m->_fn_steel[md][i].valid()) {
        return fail("sam3: the attention kernel did not load");
      }
    }
  }
  if (!m->load_weights_(err)) { return nullptr; }
  if (cfg.tracker && !m->load_tracker_(err)) { return nullptr; }
  return m;
}

bool
MetalSam3::load_neck_(const std::string& pre, Fpn* fpn, std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty() && ok) {
      if (err != nullptr) {
        *err = fmt("sam3: tensor '{}' is missing or not its shape", what)();
      }
      ok = false;
    }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  for (int lv = 0; lv < 3 && ok; ++lv) {
    Fpn& F = fpn[lv];
    F.ups = lv == 0 ? 2 : lv == 1 ? 1 : 0;
    const std::string p = fmt("{}{}.", pre, lv)();
    int c = kD;
    for (int u = 0; u < F.ups; ++u) {
      // scale_layers: [ConvT, GELU, ConvT] (level 0) or [ConvT].
      const std::string q = fmt("{}scale_layers.{}.", p, u == 0 ? 0 : 2)();
      const int co = c / 2;
      F.up_w[u] = keep(w.derived(std::string(kKey) + "up/" + q, [&]() {
        return deconv_(w, mc, q + "weight", c, co);
      }), q + "weight");
      F.up_b[u] = keep(f32_(w, mc, q + "bias"), q + "bias");
      c = co;
    }
    F.cin = c;
    const int cin = c;
    const std::string k = std::string(kKey) + "p1/" + p;
    auto build = [&]() { return dense_(w, mc, p + "proj1.weight", 256, cin); };
    F.p1 = std::make_unique<relayvsr::Proj>(_ops->make_proj(
        w, k + "/", 256, cin, build, [&]() { return w.derived(k, build); },
        relayvsr::tensor_elt(w, mc, p + "proj1.bias", false, kKey)));
    if (!F.p1->valid()) {
      keep(SharedBuffer{}, p + "proj1");
      break;
    }
    _held += dev_bytes_(F.p1->weight_bytes()) +
             dev_bytes_(F.p1->b.byte_size());
    F.p2_w = keep(w.derived(std::string(kKey) + "p2/" + p, [&]() {
      RawTensor r;
      if (!relayvsr::read_raw(w, mc, p + "proj2.weight", &r)) {
        return SharedBuffer{};
      }
      return relayvsr::tap_major_elt(mc, r, false);
    }), p + "proj2.weight");
    F.p2_b = keep(relayvsr::tensor_elt(w, mc, p + "proj2.bias", false, kKey),
                  p + "proj2.bias");
  }
  return ok;
}

bool
MetalSam3::load_weights_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  bool ok = true;
  auto missing = [&](const std::string& what) {
    if (ok && err != nullptr) {
      *err = fmt("sam3: tensor '{}' is missing or not its shape", what)();
    }
    ok = false;
  };
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) { missing(what); }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto f = [&](const std::string& n) {
    return keep(f32_(w, mc, kP + n), n);
  };
  auto derived = [&](const std::string& key,
                     const std::function<SharedBuffer()>& build,
                     const std::string& what) {
    return keep(w.derived(std::string(kKey) + key, build), what);
  };
  auto held = [&](const relayvsr::Proj& pr, const std::string& what) {
    if (!pr.valid()) {
      missing(what);
      return;
    }
    _held += dev_bytes_(pr.weight_bytes());
    if (!pr.b.empty()) { _held += dev_bytes_(pr.b.byte_size()); }
  };
  // A [N, K] linear with its bias.
  auto lin = [&](const std::string& p, int N, int K) {
    relayvsr::Proj pr = _ops->load_proj(w, kP + p + ".weight",
                                        kP + p + ".bias", N, K, kKey);
    held(pr, p);
    return pr;
  };
  // A [N, K] weight built by `build`, its bias read (f16) from `bias`.
  auto made = [&](const std::string& key, int N, int K,
                  const std::function<SharedBuffer()>& build,
                  SharedBuffer bias, const std::string& what) {
    const std::string k = std::string(kKey) + key;
    relayvsr::Proj pr = _ops->make_proj(
        w, k + "/", N, K, build,
        [&]() { return w.derived(k, build); }, std::move(bias));
    held(pr, what);
    return pr;
  };
  // ...the same on the ViT's Ops, which holds its int8 tier's layout.
  auto vlin = [&](const std::string& p, int N, int K) {
    relayvsr::Proj pr = _vops->load_proj(w, kP + p + ".weight",
                                         kP + p + ".bias", N, K, kKey);
    held(pr, p);
    return pr;
  };
  auto vmade = [&](const std::string& key, int N, int K,
                   const std::function<SharedBuffer()>& build,
                   SharedBuffer bias, const std::string& what) {
    const std::string k = std::string(kKey) + key;
    relayvsr::Proj pr = _vops->make_proj(
        w, k + "/", N, K, build,
        [&]() { return w.derived(k, build); }, std::move(bias));
    held(pr, what);
    return pr;
  };
  auto bias16 = [&](const std::string& n) {
    return relayvsr::tensor_elt(w, mc, kP + n, false, kKey);
  };

  // ---- the ViT ----
  const std::string vb = "vision_encoder.backbone.";
  _pe_w = derived("patch", [&]() {
    return dense_(w, mc,
                  std::string(kP) + vb +
                      "embeddings.patch_embeddings.projection.weight",
                  kD, 588, kPatchK);
  }, "patch_embeddings");
  _pos = f(vb + "embeddings.position_embeddings");
  _ln_pre_w = f(vb + "layer_norm.weight");
  _ln_pre_b = f(vb + "layer_norm.bias");
  {
    std::vector<float> c, s;
    rope_table_(kWin, 1.0f, &c, &s);
    _rope_win_c = keep(relayvsr::upload_f32(mc, c), "rope");
    _rope_win_s = keep(relayvsr::upload_f32(mc, s), "rope");
    rope_table_(kGrid, (float)kWin / (float)kGrid, &c, &s);
    _rope_glob_c = keep(relayvsr::upload_f32(mc, c), "rope");
    _rope_glob_s = keep(relayvsr::upload_f32(mc, s), "rope");
  }
  _layers.clear();
  for (int i = 0; i < kLayers && ok; ++i) {
    auto L = std::make_unique<Layer>();
    const std::string p = fmt("{}layers.{}.", vb, i)();
    L->global = is_global_(i);
    L->n1w = f(p + "layer_norm1.weight");
    L->n1b = f(p + "layer_norm1.bias");
    L->n2w = f(p + "layer_norm2.weight");
    L->n2b = f(p + "layer_norm2.bias");
    const std::string a = std::string(kP) + p + "attention.";
    const std::vector<std::string> wn = {a + "q_proj.weight",
                                         a + "k_proj.weight",
                                         a + "v_proj.weight"};
    const std::vector<std::string> bn = {a + "q_proj.bias", a + "k_proj.bias",
                                         a + "v_proj.bias"};
    SharedBuffer qb = w.derived(std::string(kKey) + "qkvb/" + p, [&]() {
      return stack_(w, mc, bn, kD, 1, true);
    });
    L->qkv = vmade("qkv/" + p, 3 * kD, kD,
                   [&, wn]() { return stack_(w, mc, wn, kD, kD, false); },
                   std::move(qb), p + "attention.q_proj");
    L->o = vlin(p + "attention.o_proj", kD, kD);
    L->fc1 = vlin(p + "mlp.fc1", kF, kD);
    L->fc2 = vlin(p + "mlp.fc2", kD, kF);
    _layers.push_back(std::move(L));
  }

  // ---- the neck ----
  if (ok && !load_neck_(std::string(kP) + "vision_encoder.neck.fpn_layers.",
                        _fpn, err)) {
    ok = false;
  }
  {
    const std::vector<float> s = sine72_();
    _pos72 = keep(relayvsr::upload_elt(mc, s, false), "sine");
  }

  // ---- text ----
  const std::string tm = "text_encoder.text_model.";
  _tok_emb = keep(relayvsr::tensor_elt(
                      w, mc, kP + tm + "embeddings.token_embedding.weight",
                      false, kKey),
                  "token_embedding");
  _txt_pos = f(tm + "embeddings.position_embedding.weight");
  _text.clear();
  for (int i = 0; i < kTLayers && ok; ++i) {
    auto L = std::make_unique<TextLayer>();
    const std::string p = fmt("{}encoder.layers.{}.", tm, i)();
    L->n1w = f(p + "layer_norm1.weight");
    L->n1b = f(p + "layer_norm1.bias");
    L->n2w = f(p + "layer_norm2.weight");
    L->n2b = f(p + "layer_norm2.bias");
    const std::string a = std::string(kP) + p + "self_attn.";
    const std::vector<std::string> wn = {a + "q_proj.weight",
                                         a + "k_proj.weight",
                                         a + "v_proj.weight"};
    const std::vector<std::string> bn = {a + "q_proj.bias", a + "k_proj.bias",
                                         a + "v_proj.bias"};
    SharedBuffer qb = w.derived(std::string(kKey) + "qkvb/" + p, [&]() {
      return stack_(w, mc, bn, kTD, 1, true);
    });
    L->qkv = made("qkv/" + p, 3 * kTD, kTD,
                  [&, wn]() { return stack_(w, mc, wn, kTD, kTD, false); },
                  std::move(qb), p + "self_attn.q_proj");
    L->o = lin(p + "self_attn.out_proj", kTD, kTD);
    L->fc1 = lin(p + "mlp.fc1", kTF, kTD);
    L->fc2 = lin(p + "mlp.fc2", kTD, kTF);
    _text.push_back(std::move(L));
  }
  _txt_ln_w = f(tm + "final_layer_norm.weight");
  _txt_ln_b = f(tm + "final_layer_norm.bias");
  _txt_proj = std::make_unique<relayvsr::Proj>(
      lin("text_projection", kH, kTD));

  // ---- the DETR encoder ----
  _enc.clear();
  for (int i = 0; i < 6 && ok; ++i) {
    auto L = std::make_unique<EncLayer>();
    const std::string p = fmt("detr_encoder.layers.{}.", i)();
    L->n1w = f(p + "layer_norm1.weight");
    L->n1b = f(p + "layer_norm1.bias");
    L->n2w = f(p + "layer_norm2.weight");
    L->n2b = f(p + "layer_norm2.bias");
    L->n3w = f(p + "layer_norm3.weight");
    L->n3b = f(p + "layer_norm3.bias");
    relayvsr::Proj* pads[4] = {&L->q, &L->k, &L->v, &L->o};
    const char* nm[4] = {"q_proj", "k_proj", "v_proj", "o_proj"};
    for (int j = 0; j < 4; ++j) {
      const std::string base = std::string(kP) + p + "self_attn." + nm[j];
      const bool out = j == 3;
      SharedBuffer bias = out ? bias16(p + "self_attn.o_proj.bias")
                              : w.derived(std::string(kKey) + "padb/" +
                                              base,
                                          [&]() {
                                            return pad_heads_(
                                                w, mc, base + ".bias", true,
                                                true);
                                          });
      *pads[j] = made("pad/" + base, out ? kH : 512, out ? 512 : kH,
                      [&, base, out]() {
                        return pad_heads_(w, mc, base + ".weight", !out,
                                          false);
                      },
                      std::move(bias), base);
    }
    L->cq = lin(p + "cross_attn.q_proj", kH, kH);
    L->ck = lin(p + "cross_attn.k_proj", kH, kH);
    L->cv = lin(p + "cross_attn.v_proj", kH, kH);
    L->co = lin(p + "cross_attn.o_proj", kH, kH);
    L->fc1 = lin(p + "mlp.fc1", kHF, kH);
    L->fc2 = lin(p + "mlp.fc2", kH, kHF);
    _enc.push_back(std::move(L));
  }

  // ---- the decoder ----
  const std::string dd = "detr_decoder.";
  _dec.clear();
  for (int i = 0; i < 6 && ok; ++i) {
    auto L = std::make_unique<DecLayer>();
    const std::string p = fmt("{}layers.{}.", dd, i)();
    const char* ln[4] = {"self_attn_layer_norm", "text_cross_attn_layer_norm",
                         "vision_cross_attn_layer_norm", "mlp_layer_norm"};
    for (int j = 0; j < 4; ++j) {
      L->ln_w[j] = f(p + ln[j] + ".weight");
      L->ln_b[j] = f(p + ln[j] + ".bias");
    }
    const char* at[3] = {"self_attn", "text_cross_attn", "vision_cross_attn"};
    for (int j = 0; j < 3; ++j) {
      const std::string a = p + at[j] + ".";
      L->q[j] = lin(a + "q_proj", kH, kH);
      L->k[j] = lin(a + "k_proj", kH, kH);
      L->v[j] = lin(a + "v_proj", kH, kH);
      L->o[j] = lin(a + "o_proj", kH, kH);
    }
    L->fc1 = lin(p + "mlp.fc1", kHF, kH);
    L->fc2 = lin(p + "mlp.fc2", kH, kHF);
    _dec.push_back(std::move(L));
  }
  _query = f(dd + "query_embed.weight");
  _ref0 = f(dd + "reference_points.weight");
  _presence_tok = f(dd + "presence_token.weight");
  _out_ln_w = f(dd + "output_layer_norm.weight");
  _out_ln_b = f(dd + "output_layer_norm.bias");
  _pres_ln_w = f(dd + "presence_layer_norm.weight");
  _pres_ln_b = f(dd + "presence_layer_norm.bias");
  _box1 = std::make_unique<relayvsr::Proj>(lin(dd + "box_head.layer1",
                                               kH, kH));
  _box2 = std::make_unique<relayvsr::Proj>(lin(dd + "box_head.layer2",
                                               kH, kH));
  _box3_w = f(dd + "box_head.layer3.weight");
  _box3_b = f(dd + "box_head.layer3.bias");
  _pres1_w = f(dd + "presence_head.layer1.weight");
  _pres1_b = f(dd + "presence_head.layer1.bias");
  _pres2_w = f(dd + "presence_head.layer2.weight");
  _pres2_b = f(dd + "presence_head.layer2.bias");
  _pres3_w = f(dd + "presence_head.layer3.weight");
  _pres3_b = f(dd + "presence_head.layer3.bias");
  _rph1 = std::make_unique<relayvsr::Proj>(lin(dd + "ref_point_head.layer1",
                                               kH, 2 * kH));
  _rph2 = std::make_unique<relayvsr::Proj>(lin(dd + "ref_point_head.layer2",
                                               kH, kH));
  for (int ax = 0; ax < 2; ++ax) {
    const std::string p =
        dd + (ax == 0 ? "box_rpb_embed_x." : "box_rpb_embed_y.");
    SharedBuffer& dst = ax == 0 ? _rpb_x : _rpb_y;
    dst = derived("rpb/" + p, [&]() {
      std::vector<float> all, v;
      const char* parts[4] = {"layer1.weight", "layer1.bias",
                              "layer2.weight", "layer2.bias"};
      const std::size_t want[4] = {512, 256, 2048, 8};
      for (int j = 0; j < 4; ++j) {
        if (!relayvsr::read_f32(w, mc, kP + p + parts[j], &v) ||
            v.size() != want[j]) {
          return SharedBuffer{};
        }
        all.insert(all.end(), v.begin(), v.end());
      }
      return relayvsr::upload_f32(mc, all);
    }, p);
  }

  // ---- scoring ----
  const std::string sc = "dot_product_scoring.";
  _sc_mlp1 = std::make_unique<relayvsr::Proj>(lin(sc + "text_mlp.layer1",
                                                  kHF, kH));
  _sc_mlp2 = std::make_unique<relayvsr::Proj>(lin(sc + "text_mlp.layer2",
                                                  kH, kHF));
  _sc_ln_w = f(sc + "text_mlp_out_norm.weight");
  _sc_ln_b = f(sc + "text_mlp_out_norm.bias");
  _sc_text_w = f(sc + "text_proj.weight");
  _sc_text_b = f(sc + "text_proj.bias");
  _sc_query = std::make_unique<relayvsr::Proj>(lin(sc + "query_proj",
                                                   kH, kH));

  // ---- the mask decoder ----
  const std::string md = "mask_decoder.";
  _md_q = std::make_unique<relayvsr::Proj>(
      lin(md + "prompt_cross_attn.q_proj", kH, kH));
  _md_k = std::make_unique<relayvsr::Proj>(
      lin(md + "prompt_cross_attn.k_proj", kH, kH));
  _md_v = std::make_unique<relayvsr::Proj>(
      lin(md + "prompt_cross_attn.v_proj", kH, kH));
  _md_o = std::make_unique<relayvsr::Proj>(
      lin(md + "prompt_cross_attn.o_proj", kH, kH));
  _md_ln_w = f(md + "prompt_cross_attn_norm.weight");
  _md_ln_b = f(md + "prompt_cross_attn_norm.bias");
  _md_inst = std::make_unique<relayvsr::Proj>(made(
      "inst", kH, kH,
      [&]() {
        return dense_(w, mc, std::string(kP) + md +
                                 "instance_projection.weight", kH, kH);
      },
      bias16(md + "instance_projection.bias"), "instance_projection"));
  for (int j = 0; j < 3; ++j) {
    _md_emb[j] = std::make_unique<relayvsr::Proj>(
        lin(fmt("{}mask_embedder.layers.{}", md, j)(), kH, kH));
  }
  for (int j = 0; j < 2; ++j) {
    const std::string p = fmt("{}pixel_decoder.", md)();
    const std::string c = fmt("{}conv_layers.{}.", p, j)();
    _px_w[j] = derived("px/" + c, [&]() {
      RawTensor r;
      if (!relayvsr::read_raw(w, mc, kP + c + "weight", &r)) {
        return SharedBuffer{};
      }
      return relayvsr::tap_major_elt(mc, r, false);
    }, c + "weight");
    _px_b[j] = keep(bias16(c + "bias"), c + "bias");
    _gn_w[j] = f(fmt("{}norms.{}.weight", p, j)());
    _gn_b[j] = f(fmt("{}norms.{}.bias", p, j)());
  }

  // ---- the geometry encoder (exemplar boxes) ----
  const std::string ge = "geometry_encoder.";
  _g_dir_w = f(ge + "boxes_direct_project.weight");
  _g_dir_b = f(ge + "boxes_direct_project.bias");
  _g_pos_w = f(ge + "boxes_pos_enc_project.weight");
  _g_pos_b = f(ge + "boxes_pos_enc_project.bias");
  _g_label = f(ge + "label_embed.weight");
  _g_cls = f(ge + "cls_embed.weight");
  _g_vln_w = f(ge + "vision_layer_norm.weight");
  _g_vln_b = f(ge + "vision_layer_norm.bias");
  _g_pln_w = f(ge + "prompt_layer_norm.weight");
  _g_pln_b = f(ge + "prompt_layer_norm.bias");
  _g_oln_w = f(ge + "output_layer_norm.weight");
  _g_oln_b = f(ge + "output_layer_norm.bias");
  _g_pool = std::make_unique<relayvsr::Proj>(made(
      "gpool", kH, kH * 49,
      [&]() {
        return dense_(w, mc, std::string(kP) + ge +
                                 "boxes_pool_project.weight", kH, kH * 49);
      },
      bias16(ge + "boxes_pool_project.bias"), "boxes_pool_project"));
  _g_final = std::make_unique<relayvsr::Proj>(lin(ge + "final_proj", kH, kH));
  _geo.clear();
  _geo.resize(3);
  for (int i = 0; i < 3 && ok; ++i) {
    GeoLayer& L = _geo[(std::size_t)i];
    const std::string p = fmt("{}layers.{}.", ge, i)();
    L.n1w = f(p + "layer_norm1.weight");
    L.n1b = f(p + "layer_norm1.bias");
    L.n2w = f(p + "layer_norm2.weight");
    L.n2b = f(p + "layer_norm2.bias");
    L.n3w = f(p + "layer_norm3.weight");
    L.n3b = f(p + "layer_norm3.bias");
    const char* at[2] = {"self_attn.", "cross_attn."};
    for (int j = 0; j < 2; ++j) {
      const std::string a = p + at[j];
      L.q[j] = std::make_unique<relayvsr::Proj>(lin(a + "q_proj", kH, kH));
      L.k[j] = std::make_unique<relayvsr::Proj>(lin(a + "k_proj", kH, kH));
      L.v[j] = std::make_unique<relayvsr::Proj>(lin(a + "v_proj", kH, kH));
      L.o[j] = std::make_unique<relayvsr::Proj>(lin(a + "o_proj", kH, kH));
    }
    L.fc1 = std::make_unique<relayvsr::Proj>(lin(p + "mlp.fc1", kHF, kH));
    L.fc2 = std::make_unique<relayvsr::Proj>(lin(p + "mlp.fc2", kH, kHF));
  }
  return ok;
}

// ---- the working set ------------------------------------------------------

bool
MetalSam3::ensure_scratch_(int masks, int h, int w, std::string* err)
{
  if (_s && _s->masks >= masks && _s->h == h && _s->w == w) { return true; }
  _s.reset();
  const Plan p = plan_(masks, h, w);
  auto s = std::make_unique<Scratch>();
  s->masks = masks;
  s->h = h;
  s->w = w;
  SharedBuffer* slot[] = {
      &s->src, &s->pv, &s->rows, &s->x, &s->n, &s->qkv, &s->att, &s->hid,
      &s->y, &s->vit, &s->ta, &s->tb, &s->fpn0, &s->fpn1, &s->fpn2, &s->tx,
      &s->tn, &s->tqkv, &s->tatt, &s->thid, &s->ty, &s->text, &s->ids,
      &s->ex, &s->en, &s->exp, &s->eq, &s->ek, &s->ev, &s->eo, &s->ey,
      &s->ck, &s->cv, &s->enc, &s->kin, &s->vk, &s->vv, &s->h_, &s->h16,
      &s->hq, &s->qpos, &s->sine, &s->dq, &s->dk, &s->dv, &s->datt,
      &s->dhid, &s->ref, &s->refh, &s->delta, &s->on, &s->onh, &s->rpbx,
      &s->rpby, &s->pres, &s->p32, &s->pq, &s->pt, &s->logits, &s->mx,
      &s->mlog, &s->stats, &s->gnp, &s->picks, &s->out, &s->prompt, &s->gx,
      &s->gn, &s->gln, &s->groi, &s->gbox, &s->gxy, &s->glab, &s->gposin,
      &s->gdir, &s->gpos, &s->gpool};
  static_assert(sizeof(slot) / sizeof(slot[0]) == 77, "the plan's buffers");
  if (p.b.size() != sizeof(slot) / sizeof(slot[0])) {
    if (err != nullptr) { *err = "sam3: the scratch plan is out of step"; }
    return false;
  }
  for (std::size_t i = 0; i < p.b.size(); ++i) {
    *slot[i] = _mc->make_shared_buffer((std::size_t)p.b[i].second);
    if (slot[i]->empty()) {
      if (err != nullptr) {
        *err = fmt("sam3: out of memory ({} MB for the working set)",
                   p.total() >> 20)();
      }
      return false;
    }
  }
  // The queries' position rows start with the presence token's zero.
  std::memset(s->qpos.contents(), 0, s->qpos.byte_size());
  _s = std::move(s);
  // The int8 context and Sage at the forward's shapes, before the first
  // call (grown under an encoder, a superseded copy would live on).
  const int tier = _vops->i8_tier();
  if (tier >= 0) {
    int ka = 0, wn = 0, wk = 0;
    std::int64_t wmax = 0;
    for (const auto& [n, k] : std::vector<std::pair<int, int>>{
             {3 * kD, kD}, {kD, kD}, {kF, kD}, {kD, kF}}) {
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
    if (ka > 0 && !_vops->reserve_i8(kTok, ka, wn, wk)) {
      if (err != nullptr) {
        *err = "sam3: the int8 GEMMs' scratch did not allocate";
      }
      return false;
    }
  }
  if (kTok >= sage_min_rows_()) {
    for (auto [sg, heads] : {std::pair{_sage_vit.get(), 16},
                             std::pair{_sage_enc.get(), 8}}) {
      if (sg == nullptr) { continue; }
      std::string serr;
      const bool pv8 = sg->pv8_for(_sage_cfg);
      sg->reserve_pv8(pv8);
      if (!sg->reserve(heads, heads, kTok, kTok, 64, kNaxBq, kNaxBk, pv8,
                       &serr)) {
        if (err != nullptr) {
          *err = "sam3: SageAttention's scratch did not allocate: " + serr;
        }
        return false;
      }
    }
  }
  return true;
}

bool
MetalSam3::commit_(const char* what, std::string* err)
{
  _flops_total += _flops.pending();
  _flops.flush(_stream);
  std::string ge;
  if (!_stream.commit().wait_ok(&ge)) {
    if (err != nullptr) { *err = fmt("sam3: {} failed: {}", what, ge)(); }
    return false;
  }
  return true;
}

// ---- helpers --------------------------------------------------------------

void
MetalSam3::ln_(ComputeEncoder& enc, const SharedBuffer& x, bool x32,
               const SharedBuffer& w, const SharedBuffer& b,
               const SharedBuffer& y, bool y32, int rows, int D, float eps,
               std::size_t x_off, std::size_t y_off)
{
  enc.set_function(_fn_ln);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, y, y_off);
  enc.set_constant(4, D);
  enc.set_constant(5, eps);
  enc.set_constant(6, x32 ? 1 : 0);
  enc.set_constant(7, y32 ? 1 : 0);
  enc.dispatch({256, (unsigned)rows, 1}, {256, 1, 1});
}

void
MetalSam3::add_(ComputeEncoder& enc, const SharedBuffer& x,
                std::size_t x_off, const SharedBuffer& y, std::size_t y_off,
                std::size_t n)
{
  enc.set_function(_fn_add);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, y, y_off);
  enc.set_constant(2, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalSam3::act_(ComputeEncoder& enc, const SharedBuffer& x, std::size_t n,
                int mode, std::size_t x_off)
{
  enc.set_function(_fn_act);
  enc.set_buffer(0, x, x_off);
  enc.set_constant(1, (unsigned)n);
  enc.set_constant(2, mode);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalSam3::cvt_(ComputeEncoder& enc, const SharedBuffer& a, bool a32,
                std::size_t a_off, const SharedBuffer* b, std::size_t b_off,
                const SharedBuffer& out, std::size_t o_off, std::size_t n)
{
  enc.set_function(_fn_cvt);
  enc.set_buffer(0, a, a_off);
  enc.set_buffer(1, b != nullptr ? *b : out, b != nullptr ? b_off : o_off);
  enc.set_buffer(2, out, o_off);
  enc.set_constant(3, (unsigned)n);
  enc.set_constant(4, a32 ? 1 : 0);
  enc.set_constant(5, b != nullptr ? 1 : 0);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalSam3::widen_(ComputeEncoder& enc, const SharedBuffer& y,
                  std::size_t y_off, const SharedBuffer& x,
                  std::size_t x_off, std::size_t n)
{
  enc.set_function(_fn_widen);
  enc.set_buffer(0, y, y_off);
  enc.set_buffer(1, x, x_off);
  enc.set_constant(2, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalSam3::copy32_(ComputeEncoder& enc, const SharedBuffer& src,
                   std::size_t s_off, const SharedBuffer& dst,
                   std::size_t d_off, std::size_t n)
{
  enc.set_function(_fn_copy32);
  enc.set_buffer(0, src, s_off);
  enc.set_buffer(1, dst, d_off);
  enc.set_constant(2, (unsigned)n);
  enc.dispatch({(unsigned)n, 1, 1}, {256, 1, 1});
}

void
MetalSam3::steel_(ComputeEncoder& enc, const SharedBuffer& q,
                  std::size_t q_off, const SharedBuffer& k,
                  std::size_t k_off, const SharedBuffer& v,
                  std::size_t v_off, std::int64_t row, const SharedBuffer& o,
                  std::int64_t orow, int B, int L, int H, int hd)
{
  const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
  SteelAttnParams p;
  std::memset(&p, 0, sizeof(p));
  p.B = B;
  p.H = H;
  p.D = 64;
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
    st[1] = 64;
    st[2] = row;
  }
  p.O_strides[0] = (std::int64_t)L * orow;
  p.O_strides[1] = 64;
  p.O_strides[2] = orow;
  _flops.attention((long long)B * H, (long long)L * L, hd);
  const bool aq = L % bq == 0, ak = L % bk == 0;
  const int fi = (aq ? 2 : 0) + (ak ? 1 : 0);
  // Sage's int8 QK (and P*V) for one batch of the full sequence: the
  // prologue quantizes the operands where they lie, then the flash kernel
  // built for it.
  MetalSageAttention* sg = H == 16 ? _sage_vit.get() : _sage_enc.get();
  if (sg != nullptr && _nax && B == 1 && L >= sage_min_rows_()) {
    const bool pv8 = sg->pv8_for(_sage_cfg);
    const MetalSageAttention::Operand qo{&q, q_off / 2, (int)row, 64};
    const MetalSageAttention::Operand ko{&k, k_off / 2, (int)row, 64};
    const MetalSageAttention::Operand vo{&v, v_off / 2, (int)row, 64};
    std::string serr;
    if (sg->prepare(enc, qo, ko, H, H, L, L, 64, bq, bk, _sage_cfg, &serr,
                    &vo) &&
        sg->pv8_ready() == pv8) {
      enc.set_function(_fn_steel[pv8 ? 2 : 1][fi]);
      enc.set_buffer(0, q, q_off);
      enc.set_buffer(1, k, k_off);
      enc.set_buffer(2, v, v_off);
      enc.set_buffer(3, o, 0);
      enc.set_constant_bytes(4, &p, sizeof(p));
      sg->bind(enc);
      enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, 1u},
                   {32, 4, 1});
      ++_sage_calls;
      return;
    }
  }
  enc.set_function(_fn_steel[0][fi]);
  enc.set_buffer(0, q, q_off);
  enc.set_buffer(1, k, k_off);
  enc.set_buffer(2, v, v_off);
  enc.set_buffer(3, o, 0);
  enc.set_constant_bytes(4, &p, sizeof(p));
  enc.dispatch({32u * (unsigned)p.NQ, 4u * (unsigned)H, (unsigned)B},
               {32, 4, 1});
}

void
MetalSam3::attn_(ComputeEncoder& enc, const SharedBuffer& q,
                 std::size_t q_off, int qrow, const SharedBuffer& k,
                 std::size_t k_off, const SharedBuffer& v, std::size_t v_off,
                 int krow, const SharedBuffer& o, int orow, int nq, int nk,
                 int valid, int heads, int hd, bool causal, int bias)
{
  Scratch& s = *_s;
  const float scale = 1.0f / std::sqrt((float)hd);
  _flops.attention(heads, (long long)nq * std::min(nk, valid), hd);
  enc.set_function(hd == 64 ? _fn_attn64 : _fn_attn32);
  enc.set_buffer(0, q, q_off);
  enc.set_buffer(1, k, k_off);
  enc.set_buffer(2, v, v_off);
  enc.set_buffer(3, o, 0);
  enc.set_buffer(4, s.rpby, 0);
  enc.set_buffer(5, s.rpbx, 0);
  enc.set_constant(6, qrow);
  enc.set_constant(7, krow);
  enc.set_constant(8, orow);
  enc.set_constant(9, nq);
  enc.set_constant(10, nk);
  enc.set_constant(11, valid);
  enc.set_constant(12, heads);
  enc.set_constant(13, causal ? 1 : 0);
  enc.set_constant(14, bias);
  enc.set_constant(15, scale);
  enc.dispatch({32u, (unsigned)nq, (unsigned)heads}, {32, 4, 1});
}

void
MetalSam3::small_linear_(ComputeEncoder& enc, const SharedBuffer& x,
                         bool x32, const SharedBuffer& w,
                         const SharedBuffer& b, const SharedBuffer& y,
                         std::size_t y_off, int M, int N, int K, bool relu,
                         std::size_t x_off)
{
  _flops.gemm(M, N, K);
  enc.set_function(_fn_small_lin);
  enc.set_buffer(0, x, x_off);
  enc.set_buffer(1, w, 0);
  enc.set_buffer(2, b, 0);
  enc.set_buffer(3, y, y_off);
  enc.set_constant(4, M);
  enc.set_constant(5, N);
  enc.set_constant(6, K);
  enc.set_constant(7, x32 ? 1 : 0);
  enc.set_constant(8, relu ? 1 : 0);
  enc.dispatch({(unsigned)N, (unsigned)M, 1}, {32, 1, 1});
}

// ---- the vision encoder ---------------------------------------------------

void
MetalSam3::vision_(ComputeEncoder& enc, int stop_after)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_vops;
  const int T = kTok;
  enc.set_function(_fn_patch);
  enc.set_buffer(0, s.pv, 0);
  enc.set_buffer(1, s.rows, 0);
  enc.dispatch({(unsigned)kPatchK, (unsigned)T, 1}, {64, 4, 1});
  op.gemm(enc, s.rows, 0, _pe_w, nullptr, s.n, 0, T, kD, kPatchK);
  // The embedding into x (f32), then the pre-norm in place.
  enc.set_function(_fn_embed);
  enc.set_buffer(0, s.n, 0);
  enc.set_buffer(1, _pos, 0);
  enc.set_buffer(2, s.x, 0);
  enc.set_constant(3, kD);
  enc.dispatch({(unsigned)kD, (unsigned)T, 1}, {64, 4, 1});
  ln_(enc, s.x, true, _ln_pre_w, _ln_pre_b, s.x, true, T, kD, 1e-6f);
  auto mark = [&](const char* c) {
    if (_prof != nullptr) { _prof->mark(enc, c); }
  };
  mark("vit.embed");
  // THE NEURAL ENGINE, where asked: built at the first pass; what is
  // staged ahead is forgotten at every pass's start, and layer 0's
  // q / k / v staged now.
  bool ane_on = (_cfg.ane_ffn || _cfg.ane_qkv) && ane_setup_();
  _ane_rows = _ane_qkv_rows = 0;
  if (ane_on) {
    if (_ane) { _ane->forget_staged(); }
    if (_ane_qkv) {
      _ane_qkv->forget_staged();
      if (_ane_qkv->may_split_next() && ane_qkv_eligible_(0)) {
        ane_qkv_stage_(0);
      }
    }
  }
  using Clk = std::chrono::steady_clock;
  auto ms_since = [](Clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clk::now() - t0)
        .count();
  };
  // Everything encoded so far run to its end (the ANE reads what the GPU
  // wrote). A failure is the stream's to report at the next commit; the
  // ANE is then left alone for the rest of the pass.
  auto drain = [&]() {
    _flops_total += _flops.pending();
    _flops.flush(_stream);
    if (!metal_compute::CommandStream::sync_and_reopen(enc)) {
      ane_join_();
      ane_on = false;
      return false;
    }
    return true;
  };
  const std::size_t qkv_row = (std::size_t)3 * kD * 2;
  const std::size_t d_row = (std::size_t)kD * 2, f_row = (std::size_t)kF * 2;
  // The elementwise fusions (VPIPE_SAM3_NO_FUSE=1 the A/B): fc1's GELU in
  // its GEMM's pass, and each residual add with the LayerNorm after it.
  const bool no_fuse = std::getenv("VPIPE_SAM3_NO_FUSE") != nullptr;
  const bool fuse_gelu = !no_fuse;
  const bool fuse_ln = !no_fuse;
  auto add_ln = [&](const SharedBuffer& lw, const SharedBuffer& lb) {
    if (!fuse_ln) {
      add_(enc, s.x, 0, s.y, 0, (std::size_t)T * kD);
      ln_(enc, s.x, true, lw, lb, s.n, false, T, kD, 1e-6f);
      return;
    }
    enc.set_function(_fn_add_ln);
    enc.set_buffer(0, s.x, 0);
    enc.set_buffer(1, s.y, 0);
    enc.set_buffer(2, lw, 0);
    enc.set_buffer(3, lb, 0);
    enc.set_buffer(4, s.n, 0);
    enc.set_constant(5, kD);
    enc.set_constant(6, 1e-6f);
    enc.dispatch({256, (unsigned)T, 1}, {256, 1, 1});
  };
  // The GPU's feed-forward of rows [r0, T) or [0, m): fc1, GELU, fc2.
  auto gpu_ff = [&](const Layer& L, int r0, int m) {
    if (m <= 0) { return; }
    // The GELU in fc1's own pass where its route fuses it.
    const bool fused = fuse_gelu &&
                       op.proj(enc, s.n, (std::size_t)r0 * d_row, L.fc1,
                               s.hid, (std::size_t)r0 * f_row, m, true);
    if (!fuse_gelu) {
      op.proj(enc, s.n, (std::size_t)r0 * d_row, L.fc1, s.hid,
              (std::size_t)r0 * f_row, m);
    }
    mark("vit.fc1");
    if (!fused) {
      act_(enc, s.hid, (std::size_t)m * kF, 0, (std::size_t)r0 * f_row);
      mark("vit.elementwise");
    }
    op.proj(enc, s.hid, (std::size_t)r0 * f_row, L.fc2, s.y,
            (std::size_t)r0 * d_row, m);
    mark("vit.fc2");
  };
  for (int i = 0; i < kLayers; ++i) {
    const Layer& L = *_layers[(std::size_t)i];
    // Each sublayer's split, asked at the layer's start, before staging.
    const AneFeedForward::Plan qp =
        ane_on && _ane_qkv && ane_qkv_eligible_(i)
            ? _ane_qkv->plan_block()
            : AneFeedForward::Plan::kGpu;
    const AneFeedForward::Plan fp =
        ane_on && _ane && ane_ffn_eligible_(i) ? _ane->plan_block()
                                               : AneFeedForward::Plan::kGpu;
    if (qp == AneFeedForward::Plan::kSplit && !_ane_qkv->queued(i)) {
      ane_qkv_stage_(i);
    }
    // The feed-forward's weights on their own queue, under the attention.
    if (fp == AneFeedForward::Plan::kSplit) { ane_ffn_stage_(i); }
    // Layer 0's first norm; every later one rides the add before it.
    if (i == 0) {
      ln_(enc, s.x, true, L.n1w, L.n1b, s.n, false, T, kD, 1e-6f);
      mark("vit.elementwise");
    }
    // q / k / v. Split, the norm is drained, the ANE started on the tail
    // rows, and only then the GPU's head rows encoded.
    int q_rows = 0;
    double q_drain = 0.0;
    if (qp != AneFeedForward::Plan::kGpu) {
      const auto t0 = Clk::now();
      if (drain()) {
        q_drain = ms_since(t0);
        if (qp == AneFeedForward::Plan::kSplit && _ane_qkv->join_stage(i)) {
          q_rows = _ane_qkv->begin(
              s.n,
              std::vector<AneFeedForward::OutSeg>{{&s.qkv, 3 * kD, 0}}, T);
        }
      }
    }
    const auto tq0 = Clk::now();
    op.proj(enc, s.n, 0, L.qkv, s.qkv, 0, T - q_rows);
    if (qp != AneFeedForward::Plan::kGpu && ane_on) {
      if (drain()) {
        const double gpu_ms = ms_since(tq0);
        if (q_rows > 0) {
          const bool ok = _ane_qkv->finish(i, T, gpu_ms, q_drain);
          _ane_qkv_rows += q_rows;
          _flops_total += 2ull * q_rows * (3ull * kD) * kD;
          // Rows the ANE did not write are the GPU's again, biases in.
          const int lost = ok ? -1 : _ane_qkv->lost_row0();
          const int r1 = lost >= 0 && lost < T ? lost : T;
          if (r1 > T - q_rows) {
            enc.set_function(_fn_bias_rows);
            enc.set_buffer(0, s.qkv, (std::size_t)(T - q_rows) * qkv_row);
            enc.set_buffer(1, L.qkv.b, 0);
            enc.set_constant(2, (unsigned)(3 * kD));
            enc.set_constant(3, (unsigned)(r1 - (T - q_rows)));
            enc.dispatch({(unsigned)(3 * kD),
                          (unsigned)(r1 - (T - q_rows)), 1}, {256, 1, 1});
          }
          op.proj(enc, s.n, (std::size_t)r1 * d_row, L.qkv, s.qkv,
                  (std::size_t)r1 * qkv_row, T - r1);
        } else {
          _ane_qkv->note_probe(q_drain, gpu_ms);
        }
      } else if (q_rows > 0) {
        // The stream failed: its error comes at the next commit.
        q_rows = 0;
      }
    }
    // The NEXT layer's q / k / v staged ahead, under this layer's
    // attention and feed-forward -- only after this layer's predict
    // finished (stage() waits for a predict of its module in flight).
    if (ane_on && _ane_qkv && i + 1 < kLayers &&
        _ane_qkv->may_split_next() && ane_qkv_eligible_(i + 1)) {
      ane_qkv_stage_(i + 1);
    }
    mark("vit.qkv");
    enc.set_function(_fn_rope);
    enc.set_buffer(0, s.qkv, 0);
    enc.set_buffer(1, L.global ? _rope_glob_c : _rope_win_c, 0);
    enc.set_buffer(2, L.global ? _rope_glob_s : _rope_win_s, 0);
    enc.set_constant(3, kD);
    enc.set_constant(4, L.global ? 1 : 0);
    enc.dispatch({32u, 32u, (unsigned)T}, {32, 1, 1});
    const int B = L.global ? 1 : 9, len = L.global ? T : kWin * kWin;
    mark("vit.elementwise");
    steel_(enc, s.qkv, 0, s.qkv, (std::size_t)kD * 2, s.qkv,
           (std::size_t)2 * kD * 2, 3 * kD, s.att, kD, B, len, kD / 64, 64);
    mark(L.global ? "vit.attn-global" : "vit.attn-window");
    op.proj(enc, s.att, 0, L.o, s.y, 0, T);
    mark("vit.o");
    add_ln(L.n2w, L.n2b);
    mark("vit.elementwise");
    // The feed-forward, the same way: the ANE takes the tail rows of n
    // into the same rows of y.
    int f_rows = 0;
    double f_drain = 0.0;
    if (fp != AneFeedForward::Plan::kGpu && ane_on) {
      const auto t0 = Clk::now();
      if (drain()) {
        f_drain = ms_since(t0);
        if (fp == AneFeedForward::Plan::kSplit && _ane->join_stage(i)) {
          f_rows = _ane->begin(
              s.n, std::vector<AneFeedForward::OutSeg>{{&s.y, kD, 0}}, T);
        }
      }
    }
    const auto tf0 = Clk::now();
    gpu_ff(L, 0, T - f_rows);
    if (fp != AneFeedForward::Plan::kGpu && ane_on) {
      if (drain()) {
        const double gpu_ms = ms_since(tf0);
        if (f_rows > 0) {
          const bool ok = _ane->finish(i, T, gpu_ms, f_drain);
          _ane_rows += f_rows;
          _flops_total += 4ull * f_rows * (std::uint64_t)kF * kD;
          const int lost = ok ? -1 : _ane->lost_row0();
          if (lost >= 0 && lost < T) { gpu_ff(L, lost, T - lost); }
        } else {
          _ane->note_probe(f_drain, gpu_ms);
        }
      }
    }
    if (i + 1 < kLayers && i != stop_after) {
      const Layer& Ln = *_layers[(std::size_t)i + 1];
      add_ln(Ln.n1w, Ln.n1b);
    } else {
      add_(enc, s.x, 0, s.y, 0, (std::size_t)T * kD);
    }
    mark("vit.elementwise");
    if (i == stop_after) {
      ane_join_();
      return;
    }
  }
  enc.set_function(_fn_raster);
  enc.set_buffer(0, s.x, 0);
  enc.set_buffer(1, s.vit, 0);
  enc.set_constant(2, kD);
  enc.dispatch({(unsigned)kD, (unsigned)T, 1}, {64, 4, 1});
}

void
MetalSam3::neck_(ComputeEncoder& enc, const Fpn* fpn,
                 const SharedBuffer* const* outs)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  for (int lv = 0; lv < 3; ++lv) {
    const Fpn& F = fpn[lv];
    // The current map: [side^2, c] in `cur`.
    const SharedBuffer* cur = &s.vit;
    int side = kGrid, c = kD;
    for (int u = 0; u < F.ups; ++u) {
      const int co = c / 2;
      op.gemm(enc, *cur, 0, F.up_w[u], nullptr, s.ta, 0, side * side,
              4 * co, c);
      enc.set_function(_fn_deconv);
      enc.set_buffer(0, s.ta, 0);
      enc.set_buffer(1, F.up_b[u], 0);
      enc.set_buffer(2, s.tb, 0);
      enc.set_constant(3, side);
      enc.set_constant(4, side);
      enc.set_constant(5, co);
      enc.set_constant(6, (lv == 0 && u == 0) ? 1 : 0);
      enc.dispatch({(unsigned)co, (unsigned)(2 * side), (unsigned)(2 * side)},
                   {64, 4, 1});
      cur = &s.tb;
      side *= 2;
      c = co;
    }
    op.proj(enc, *cur, 0, *F.p1, s.ta, 0, side * side);
    op.conv3x3(enc, s.ta, F.p2_w, F.p2_b, *outs[lv], side, side, 256, 256,
               1, false);
  }
}

// ---- text -----------------------------------------------------------------

// CLIP's text tower as transformers runs it with the prompt's mask: a row
// sees the keys up to itself among the valid ones (a pad row the valid
// ones alone, which only the pad rows' values show).
void
MetalSam3::text_(ComputeEncoder& enc, int valid)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int T = kText;
  enc.set_function(_fn_text_embed);
  enc.set_buffer(0, s.ids, 0);
  enc.set_buffer(1, _tok_emb, 0);
  enc.set_buffer(2, _txt_pos, 0);
  enc.set_buffer(3, s.tx, 0);
  enc.set_constant(4, kTD);
  enc.dispatch({(unsigned)kTD, (unsigned)T, 1}, {64, 1, 1});
  for (const auto& Lp : _text) {
    const TextLayer& L = *Lp;
    ln_(enc, s.tx, true, L.n1w, L.n1b, s.tn, false, T, kTD, 1e-5f);
    op.proj(enc, s.tn, 0, L.qkv, s.tqkv, 0, T);
    attn_(enc, s.tqkv, 0, 3 * kTD, s.tqkv, (std::size_t)kTD * 2, s.tqkv,
          (std::size_t)2 * kTD * 2, 3 * kTD, s.tatt, kTD, T, T, valid, 16,
          64, true, 0);
    op.proj(enc, s.tatt, 0, L.o, s.ty, 0, T);
    add_(enc, s.tx, 0, s.ty, 0, (std::size_t)T * kTD);
    ln_(enc, s.tx, true, L.n2w, L.n2b, s.tn, false, T, kTD, 1e-5f);
    op.proj(enc, s.tn, 0, L.fc1, s.thid, 0, T);
    act_(enc, s.thid, (std::size_t)T * kTF, 0);
    op.proj(enc, s.thid, 0, L.fc2, s.ty, 0, T);
    add_(enc, s.tx, 0, s.ty, 0, (std::size_t)T * kTD);
  }
  ln_(enc, s.tx, true, _txt_ln_w, _txt_ln_b, s.tn, false, T, kTD, 1e-5f);
  op.proj(enc, s.tn, 0, *_txt_proj, s.text, 0, T);
}

// ---- the DETR encoder -----------------------------------------------------

void
MetalSam3::detr_encoder_(ComputeEncoder& enc, int valid)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int T = kTok;
  const std::size_t n = (std::size_t)T * kH;
  // The stream f32 from the 72 x 72 level.
  widen_(enc, s.fpn2, 0, s.ex, 0, n);
  for (const auto& Lp : _enc) {
    const EncLayer& L = *Lp;
    ln_(enc, s.ex, true, L.n1w, L.n1b, s.en, false, T, kH, 1e-5f);
    cvt_(enc, s.en, false, 0, &_pos72, 0, s.exp, 0, n);
    op.proj(enc, s.exp, 0, L.q, s.eq, 0, T);
    op.proj(enc, s.exp, 0, L.k, s.ek, 0, T);
    op.proj(enc, s.en, 0, L.v, s.ev, 0, T);
    steel_(enc, s.eq, 0, s.ek, 0, s.ev, 0, 512, s.eo, 512, 1, T, 8, 32);
    op.proj(enc, s.eo, 0, L.o, s.ey, 0, T);
    add_(enc, s.ex, 0, s.ey, 0, n);
    ln_(enc, s.ex, true, L.n2w, L.n2b, s.en, false, T, kH, 1e-5f);
    op.proj(enc, s.en, 0, L.cq, s.exp, 0, T);
    op.proj(enc, s.prompt, 0, L.ck, s.ck, 0, valid);
    op.proj(enc, s.prompt, 0, L.cv, s.cv, 0, valid);
    attn_(enc, s.exp, 0, kH, s.ck, 0, s.cv, 0, kH, s.ey, kH, T, valid,
          valid, 8, 32, false, 0);
    op.proj(enc, s.ey, 0, L.co, s.exp, 0, T);
    add_(enc, s.ex, 0, s.exp, 0, n);
    ln_(enc, s.ex, true, L.n3w, L.n3b, s.en, false, T, kH, 1e-5f);
    op.proj(enc, s.en, 0, L.fc1, s.hid, 0, T);
    act_(enc, s.hid, (std::size_t)T * kHF, 1);
    op.proj(enc, s.hid, 0, L.fc2, s.ey, 0, T);
    add_(enc, s.ex, 0, s.ey, 0, n);
  }
  cvt_(enc, s.ex, true, 0, nullptr, 0, s.enc, 0, n);
}

// ---- the decoder ----------------------------------------------------------

void
MetalSam3::decoder_(ComputeEncoder& enc, int valid)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int Q = kQ, R = kQ + 1, T = kTok;
  const std::size_t rn = (std::size_t)R * kH;
  // h = [presence token; queries], the boxes from the release's points.
  std::memcpy(s.h_.contents(), _presence_tok.contents(), kH * 4);
  std::memcpy(static_cast<float*>(s.h_.contents()) + kH, _query.contents(),
              (std::size_t)Q * kH * 4);
  {
    const float* r0 = static_cast<const float*>(_ref0.contents());
    float* r = static_cast<float*>(s.ref.contents());
    for (int i = 0; i < Q * 4; ++i) { r[i] = 1.0f / (1.0f + std::exp(-r0[i])); }
  }
  // The image's keys (with position) and values, the same every layer.
  cvt_(enc, s.enc, false, 0, &_pos72, 0, s.kin, 0, (std::size_t)T * kH);
  for (int li = 0; li < 6; ++li) {
    const DecLayer& L = *_dec[(std::size_t)li];
    // The boxes' history, then their position rows and bias tables.
    copy32_(enc, s.ref, 0, s.refh, (std::size_t)li * Q * 4 * 4,
            (std::size_t)Q * 4);
    enc.set_function(_fn_box_sine);
    enc.set_buffer(0, s.ref, 0);
    enc.set_buffer(1, s.sine, 0);
    enc.set_constant(2, Q);
    enc.dispatch({512u, (unsigned)Q, 1}, {64, 4, 1});
    op.proj(enc, s.sine, 0, *_rph1, s.datt, 0, Q);
    act_(enc, s.datt, (std::size_t)Q * kH, 1);
    op.proj(enc, s.datt, 0, *_rph2, s.qpos, (std::size_t)kH * 2, Q);
    enc.set_function(_fn_rpb);
    enc.set_buffer(0, s.ref, 0);
    enc.set_buffer(1, _rpb_x, 0);
    enc.set_buffer(2, _rpb_y, 0);
    enc.set_buffer(3, s.rpbx, 0);
    enc.set_buffer(4, s.rpby, 0);
    enc.set_constant(5, Q);
    enc.dispatch({72u, (unsigned)Q, 2u}, {72, 1, 1});
    // Self-attention: q / k from h + pos, v from h.
    cvt_(enc, s.h_, true, 0, &s.qpos, 0, s.hq, 0, rn);
    cvt_(enc, s.h_, true, 0, nullptr, 0, s.h16, 0, rn);
    op.proj(enc, s.hq, 0, L.q[0], s.dq, 0, R);
    op.proj(enc, s.hq, 0, L.k[0], s.dk, 0, R);
    op.proj(enc, s.h16, 0, L.v[0], s.dv, 0, R);
    attn_(enc, s.dq, 0, kH, s.dk, 0, s.dv, 0, kH, s.datt, kH, R, R, R, 8, 32,
          false, 0);
    op.proj(enc, s.datt, 0, L.o[0], s.dq, 0, R);
    add_(enc, s.h_, 0, s.dq, 0, rn);
    ln_(enc, s.h_, true, L.ln_w[0], L.ln_b[0], s.h_, true, R, kH, 1e-5f);
    // Text cross-attention.
    cvt_(enc, s.h_, true, 0, &s.qpos, 0, s.hq, 0, rn);
    op.proj(enc, s.hq, 0, L.q[1], s.dq, 0, R);
    op.proj(enc, s.prompt, 0, L.k[1], s.ck, 0, valid);
    op.proj(enc, s.prompt, 0, L.v[1], s.cv, 0, valid);
    attn_(enc, s.dq, 0, kH, s.ck, 0, s.cv, 0, kH, s.datt, kH, R, valid,
          valid, 8, 32, false, 0);
    op.proj(enc, s.datt, 0, L.o[1], s.dq, 0, R);
    add_(enc, s.h_, 0, s.dq, 0, rn);
    ln_(enc, s.h_, true, L.ln_w[1], L.ln_b[1], s.h_, true, R, kH, 1e-5f);
    // Vision cross-attention, the box bias on every query row.
    cvt_(enc, s.h_, true, 0, &s.qpos, 0, s.hq, 0, rn);
    op.proj(enc, s.hq, 0, L.q[2], s.dq, 0, R);
    op.proj(enc, s.kin, 0, L.k[2], s.vk, 0, T);
    op.proj(enc, s.enc, 0, L.v[2], s.vv, 0, T);
    attn_(enc, s.dq, 0, kH, s.vk, 0, s.vv, 0, kH, s.datt, kH, R, T, T, 8, 32,
          false, 1);
    op.proj(enc, s.datt, 0, L.o[2], s.dq, 0, R);
    add_(enc, s.h_, 0, s.dq, 0, rn);
    ln_(enc, s.h_, true, L.ln_w[2], L.ln_b[2], s.h_, true, R, kH, 1e-5f);
    // The MLP.
    cvt_(enc, s.h_, true, 0, nullptr, 0, s.h16, 0, rn);
    op.proj(enc, s.h16, 0, L.fc1, s.dhid, 0, R);
    act_(enc, s.dhid, (std::size_t)R * kHF, 1);
    op.proj(enc, s.dhid, 0, L.fc2, s.dq, 0, R);
    add_(enc, s.h_, 0, s.dq, 0, rn);
    ln_(enc, s.h_, true, L.ln_w[3], L.ln_b[3], s.h_, true, R, kH, 1e-5f);
    // The queries' states (layer-normed), their boxes refined.
    ln_(enc, s.h_, true, _out_ln_w, _out_ln_b, s.onh, true, Q, kH, 1e-5f,
        (std::size_t)kH * 4, (std::size_t)li * Q * kH * 4);
    ln_(enc, s.h_, true, _out_ln_w, _out_ln_b, s.on, false, Q, kH, 1e-5f,
        (std::size_t)kH * 4, 0);
    op.proj(enc, s.on, 0, *_box1, s.datt, 0, Q);
    act_(enc, s.datt, (std::size_t)Q * kH, 1);
    op.proj(enc, s.datt, 0, *_box2, s.dq, 0, Q);
    act_(enc, s.dq, (std::size_t)Q * kH, 1);
    small_linear_(enc, s.dq, false, _box3_w, _box3_b, s.delta, 0, Q, 4,
                  kH, false);
    enc.set_function(_fn_refine);
    enc.set_buffer(0, s.ref, 0);
    enc.set_buffer(1, s.delta, 0);
    enc.set_constant(2, Q);
    enc.dispatch({4u, (unsigned)Q, 1}, {4, 32, 1});
    // The presence token's logit.
    ln_(enc, s.h_, true, _pres_ln_w, _pres_ln_b, s.p32, true, 1, kH, 1e-5f);
    // p32 rows: 0 the normed token, 1 / 2 the hidden layers.
    small_linear_(enc, s.p32, true, _pres1_w, _pres1_b, s.pt, 0, 1, kH,
                  kH, true);
    small_linear_(enc, s.pt, true, _pres2_w, _pres2_b, s.p32, 0, 1, kH, kH,
                  true);
    small_linear_(enc, s.p32, true, _pres3_w, _pres3_b, s.pres,
                  (std::size_t)li * 4, 1, 1, kH, false);
  }
}

// ---- scoring --------------------------------------------------------------

void
MetalSam3::scoring_(ComputeEncoder& enc, int valid)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int T = valid;
  // The prompt: LN(text + MLP(text)), its valid rows averaged, projected.
  op.proj(enc, s.prompt, 0, *_sc_mlp1, s.thid, 0, T);
  act_(enc, s.thid, (std::size_t)T * kHF, 1);
  op.proj(enc, s.thid, 0, *_sc_mlp2, s.ty, 0, T);
  widen_(enc, s.prompt, 0, s.tx, 0, (std::size_t)T * kH);
  add_(enc, s.tx, 0, s.ty, 0, (std::size_t)T * kH);
  ln_(enc, s.tx, true, _sc_ln_w, _sc_ln_b, s.tn, false, T, kH, 1e-5f);
  enc.set_function(_fn_pool);
  enc.set_buffer(0, s.tn, 0);
  enc.set_buffer(1, s.pt, 0);
  enc.set_constant(2, kH);
  enc.set_constant(3, valid);
  enc.dispatch({(unsigned)kH, 1, 1}, {256, 1, 1});
  small_linear_(enc, s.pt, true, _sc_text_w, _sc_text_b, s.p32, 0, 1, kH,
                kH, false);
  // Each query's projection against it.
  op.proj(enc, s.on, 0, *_sc_query, s.pq, 0, kQ);
  enc.set_function(_fn_score);
  enc.set_buffer(0, s.pq, 0);
  enc.set_buffer(1, s.p32, 0);
  enc.set_buffer(2, s.logits, 0);
  enc.set_constant(3, kQ);
  enc.set_constant(4, kH);
  enc.dispatch({32u, (unsigned)kQ, 1}, {32, 1, 1});
}

// ---- the mask decoder -----------------------------------------------------

void
MetalSam3::gn_relu_(ComputeEncoder& enc, const SharedBuffer& x, int N,
                    const SharedBuffer& w, const SharedBuffer& b)
{
  Scratch& s = *_s;
  const int C = kH, G = 8, chunk = 1024;
  const int chunks = (N + chunk - 1) / chunk;
  const float count = (float)N * (float)(C / G);
  for (int mode = 0; mode < 2; ++mode) {
    enc.set_function(_fn_gn_part);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, s.stats, 0);
    enc.set_buffer(2, s.gnp, 0);
    enc.set_constant(3, N);
    enc.set_constant(4, C);
    enc.set_constant(5, G);
    enc.set_constant(6, chunk);
    enc.set_constant(7, mode);
    enc.dispatch({256u, (unsigned)chunks, (unsigned)G}, {256, 1, 1});
    enc.set_function(_fn_gn_stats);
    enc.set_buffer(0, s.gnp, 0);
    enc.set_buffer(1, s.stats, 0);
    enc.set_constant(2, chunks);
    enc.set_constant(3, count);
    enc.set_constant(4, mode);
    enc.set_constant(5, 1e-5f);
    enc.dispatch({(unsigned)G, 1, 1}, {(unsigned)G, 1, 1});
  }
  enc.set_function(_fn_gn_apply);
  enc.set_buffer(0, x, 0);
  enc.set_buffer(1, s.stats, 0);
  enc.set_buffer(2, w, 0);
  enc.set_buffer(3, b, 0);
  enc.set_constant(4, N);
  enc.set_constant(5, C);
  enc.set_constant(6, G);
  enc.dispatch({(unsigned)C, (unsigned)N, 1}, {64, 4, 1});
}

void
MetalSam3::pixels_(ComputeEncoder& enc, int valid)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int T = kTok;
  const std::size_t n = (std::size_t)T * kH;
  // The encoder's output after a cross-attention to the prompt.
  ln_(enc, s.ex, true, _md_ln_w, _md_ln_b, s.en, false, T, kH, 1e-5f);
  op.proj(enc, s.en, 0, *_md_q, s.exp, 0, T);
  op.proj(enc, s.prompt, 0, *_md_k, s.ck, 0, valid);
  op.proj(enc, s.prompt, 0, *_md_v, s.cv, 0, valid);
  attn_(enc, s.exp, 0, kH, s.ck, 0, s.cv, 0, kH, s.ey, kH, T, valid, valid,
        8, 32, false, 0);
  op.proj(enc, s.ey, 0, *_md_o, s.exp, 0, T);
  copy32_(enc, s.ex, 0, s.mx, 0, n);
  add_(enc, s.mx, 0, s.exp, 0, n);
  // The FPN: 72 -> 144 -> 288.
  const SharedBuffer* prev = &s.mx;
  bool p32 = true;
  const SharedBuffer* feats[2] = {&s.fpn1, &s.fpn0};
  int side = kGrid;
  for (int j = 0; j < 2; ++j) {
    enc.set_function(_fn_up_add);
    enc.set_buffer(0, *prev, 0);
    enc.set_buffer(1, *feats[j], 0);
    enc.set_buffer(2, s.ta, 0);
    enc.set_constant(3, side);
    enc.set_constant(4, side);
    enc.set_constant(5, kH);
    enc.set_constant(6, p32 ? 1 : 0);
    enc.dispatch({(unsigned)kH, (unsigned)(2 * side), (unsigned)(2 * side)},
                 {64, 4, 1});
    side *= 2;
    op.conv3x3(enc, s.ta, _px_w[j], _px_b[j], s.tb, side, side, kH, kH, 1,
               false);
    gn_relu_(enc, s.tb, side * side, _gn_w[j], _gn_b[j]);
    prev = &s.tb;
    p32 = false;
  }
  // Each query's mask logits: its embedding against the pixels'
  // projection, [288 * 288, 200].
  op.proj(enc, s.tb, 0, *_md_inst, s.ta, 0, kPix);
  op.proj(enc, s.on, 0, *_md_emb[0], s.datt, 0, kQ);
  act_(enc, s.datt, (std::size_t)kQ * kH, 1);
  op.proj(enc, s.datt, 0, *_md_emb[1], s.dq, 0, kQ);
  act_(enc, s.dq, (std::size_t)kQ * kH, 1);
  op.proj(enc, s.dq, 0, *_md_emb[2], s.dk, 0, kQ);
  op.gemm(enc, s.ta, 0, s.dk, nullptr, s.mlog, 0, kPix, kQ, kH);
}

// ---- the geometry encoder -------------------------------------------------

void
MetalSam3::stage_boxes_(const float* cxcywh, const std::int32_t* labels,
                        int nb)
{
  Scratch& s = *_s;
  auto* bx = static_cast<float*>(s.gbox.contents());
  auto* xy = static_cast<float*>(s.gxy.contents());
  auto* lb = static_cast<std::int32_t*>(s.glab.contents());
  auto* pe = static_cast<float*>(s.gposin.contents());
  // The sine of a box's centre (128 a coordinate, (y, x)), then its h, w:
  // Sam3SinePositionEmbedding.encode_1d_positions in f32.
  const float scale = (float)(2.0 * M_PI);
  float dim_t[128];
  for (int k = 0; k < 128; ++k) {
    dim_t[k] = std::pow(10000.0f, (float)(2 * (k / 2)) / 128.0f);
  }
  for (int b = 0; b < nb; ++b) {
    const float cx = cxcywh[b * 4], cy = cxcywh[b * 4 + 1];
    const float bw = cxcywh[b * 4 + 2], bh = cxcywh[b * 4 + 3];
    for (int i = 0; i < 4; ++i) { bx[b * 4 + i] = cxcywh[b * 4 + i]; }
    // xyxy on the 72 x 72 map, as roi_align reads it.
    const float G = (float)kGrid;
    xy[b * 4] = (cx - 0.5f * bw) * G;
    xy[b * 4 + 1] = (cy - 0.5f * bh) * G;
    xy[b * 4 + 2] = (cx + 0.5f * bw) * G;
    xy[b * 4 + 3] = (cy + 0.5f * bh) * G;
    lb[b] = labels[b] != 0 ? 1 : 0;
    float* o = pe + (std::size_t)b * 258;
    const float ye = cy * scale, xe = cx * scale;
    for (int k = 0; k < 128; ++k) {
      const float vy = ye / dim_t[k], vx = xe / dim_t[k];
      o[k] = (k & 1) == 0 ? std::sin(vy) : std::cos(vy);
      o[128 + k] = (k & 1) == 0 ? std::sin(vx) : std::cos(vx);
    }
    o[256] = bh;
    o[257] = bw;
  }
}

void
MetalSam3::geometry_(ComputeEncoder& enc, int valid, int nb)
{
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int T = kTok, R = nb + 1;
  const std::size_t rn = (std::size_t)R * kH;
  // The 72 x 72 level LayerNorm'd (f32), each box's 7 x 7 pool of it,
  // through the 7 x 7 conv (a GEMM over its 12544 features).
  ln_(enc, s.fpn2, false, _g_vln_w, _g_vln_b, s.gln, true, T, kH, 1e-5f);
  enc.set_function(_fn_roi);
  enc.set_buffer(0, s.gln, 0);
  enc.set_buffer(1, s.gxy, 0);
  enc.set_buffer(2, s.groi, 0);
  enc.set_constant(3, nb);
  enc.set_constant(4, kH);
  enc.dispatch({(unsigned)kH, 49u, (unsigned)nb}, {64, 1, 1});
  op.proj(enc, s.groi, 0, *_g_pool, s.gpool, 0, nb);
  small_linear_(enc, s.gbox, true, _g_dir_w, _g_dir_b, s.gdir, 0, nb, kH, 4,
                false);
  small_linear_(enc, s.gposin, true, _g_pos_w, _g_pos_b, s.gpos, 0, nb, kH,
                258, false);
  enc.set_function(_fn_geo_sum);
  enc.set_buffer(0, s.gdir, 0);
  enc.set_buffer(1, s.gpool, 0);
  enc.set_buffer(2, s.gpos, 0);
  enc.set_buffer(3, s.glab, 0);
  enc.set_buffer(4, _g_label, 0);
  enc.set_buffer(5, _g_cls, 0);
  enc.set_buffer(6, s.gn, 0);
  enc.set_constant(7, nb);
  enc.set_constant(8, kH);
  enc.dispatch({(unsigned)kH, (unsigned)R, 1}, {64, 1, 1});
  op.proj(enc, s.gn, 0, *_g_final, s.datt, 0, R);
  ln_(enc, s.datt, false, _g_pln_w, _g_pln_b, s.gx, true, R, kH, 1e-5f);
  // The 72 x 72 level's keys (with position) and values for the
  // cross-attentions.
  cvt_(enc, s.fpn2, false, 0, &_pos72, 0, s.kin, 0, (std::size_t)T * kH);
  for (const GeoLayer& L : _geo) {
    ln_(enc, s.gx, true, L.n1w, L.n1b, s.gn, false, R, kH, 1e-5f);
    op.proj(enc, s.gn, 0, *L.q[0], s.dq, 0, R);
    op.proj(enc, s.gn, 0, *L.k[0], s.dk, 0, R);
    op.proj(enc, s.gn, 0, *L.v[0], s.dv, 0, R);
    attn_(enc, s.dq, 0, kH, s.dk, 0, s.dv, 0, kH, s.datt, kH, R, R, R, 8, 32,
          false, 0);
    op.proj(enc, s.datt, 0, *L.o[0], s.dq, 0, R);
    add_(enc, s.gx, 0, s.dq, 0, rn);
    ln_(enc, s.gx, true, L.n2w, L.n2b, s.gn, false, R, kH, 1e-5f);
    op.proj(enc, s.gn, 0, *L.q[1], s.dq, 0, R);
    op.proj(enc, s.kin, 0, *L.k[1], s.vk, 0, T);
    op.proj(enc, s.fpn2, 0, *L.v[1], s.vv, 0, T);
    attn_(enc, s.dq, 0, kH, s.vk, 0, s.vv, 0, kH, s.datt, kH, R, T, T, 8, 32,
          false, 0);
    op.proj(enc, s.datt, 0, *L.o[1], s.dq, 0, R);
    add_(enc, s.gx, 0, s.dq, 0, rn);
    ln_(enc, s.gx, true, L.n3w, L.n3b, s.gn, false, R, kH, 1e-5f);
    op.proj(enc, s.gn, 0, *L.fc1, s.dhid, 0, R);
    act_(enc, s.dhid, (std::size_t)R * kHF, 1);
    op.proj(enc, s.dhid, 0, *L.fc2, s.dq, 0, R);
    add_(enc, s.gx, 0, s.dq, 0, rn);
  }
  ln_(enc, s.gx, true, _g_oln_w, _g_oln_b, s.prompt, false, R, kH, 1e-5f, 0,
      (std::size_t)valid * kH * 2);
}

// ---- the forward ----------------------------------------------------------

void
MetalSam3::forward_(ComputeEncoder& enc, int valid, int nb)
{
  vision_(enc, -1);
  {
    const SharedBuffer* outs[3] = {&_s->fpn0, &_s->fpn1, &_s->fpn2};
    neck_(enc, _fpn, outs);
  }
  text_(enc, valid);
  // The prompt: the text's valid rows, then (with boxes) the geometry
  // encoder's. A key carries no position, so the valid rows packed
  // ahead of the box tokens attend as the release's padded [text; boxes]
  // under its mask.
  Scratch& s = *_s;
  cvt_(enc, s.text, false, 0, nullptr, 0, s.prompt, 0,
       (std::size_t)valid * kH);
  int rows = valid;
  if (nb > 0) {
    geometry_(enc, valid, nb);
    rows += nb + 1;
  }
  detr_encoder_(enc, rows);
  decoder_(enc, rows);
  scoring_(enc, rows);
  pixels_(enc, rows);
}

void
MetalSam3::resize_1008(const std::uint8_t* rgb, int w, int h,
                       std::size_t row, std::uint8_t* out)
{
  // torchvision's antialiased bilinear on u8 (ATen's separable uint8
  // path): weights in double, normalized, as int16 at the most bits a
  // pass's largest weight fits (<= 22); each output (sum + half) >>
  // bits, clamped; horizontal first, then vertical, a pass skipped where
  // its side does not change.
  struct Taps {
    std::vector<int> start, size;
    std::vector<std::int32_t> wt;   // [out, max taps]
    int maxt = 0, bits = 0;
  };
  auto taps = [](int in, int outn) {
    Taps t;
    const double scale = (double)in / (double)outn;
    const double support = scale >= 1.0 ? scale : 1.0;
    const double inv = scale >= 1.0 ? 1.0 / scale : 1.0;
    std::vector<std::vector<double>> ws((std::size_t)outn);
    double wmax = 0.0;
    t.start.resize((std::size_t)outn);
    t.size.resize((std::size_t)outn);
    for (int i = 0; i < outn; ++i) {
      const double center = scale * (i + 0.5);
      const int xmin = std::max((int)(center - support + 0.5), 0);
      const int xsize = std::min((int)(center + support + 0.5), in) - xmin;
      std::vector<double>& v = ws[(std::size_t)i];
      double tot = 0.0;
      for (int j = 0; j < xsize; ++j) {
        const double x = std::fabs((j + xmin - center + 0.5) * inv);
        const double f = x < 1.0 ? 1.0 - x : 0.0;
        v.push_back(f);
        tot += f;
      }
      if (tot != 0.0) {
        for (double& f : v) { f /= tot; }
      }
      for (double f : v) { wmax = std::max(wmax, f); }
      t.start[(std::size_t)i] = xmin;
      t.size[(std::size_t)i] = xsize;
      t.maxt = std::max(t.maxt, xsize);
    }
    int p = 0;
    for (; p < 22; ++p) {
      if ((int)(0.5 + wmax * (double)(1 << (p + 1))) >= (1 << 15)) { break; }
    }
    t.bits = p;
    t.wt.assign((std::size_t)outn * t.maxt, 0);
    for (int i = 0; i < outn; ++i) {
      const auto& v = ws[(std::size_t)i];
      for (std::size_t j = 0; j < v.size(); ++j) {
        const double f = v[j];
        t.wt[(std::size_t)i * t.maxt + j] =
            f < 0 ? (int)(-0.5 + f * (double)(1 << p))
                  : (int)(0.5 + f * (double)(1 << p));
      }
    }
    return t;
  };
  auto clamp8 = [](std::int64_t v) {
    return (std::uint8_t)std::min<std::int64_t>(std::max<std::int64_t>(v, 0),
                                                255);
  };
  const int O = kIn;
  // Horizontal: [3, h, w] -> [3, h, O].
  std::vector<std::uint8_t> mid((std::size_t)3 * h * O);
  if (w == O) {
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        std::memcpy(&mid[((std::size_t)c * h + y) * O],
                    rgb + ((std::size_t)c * h + y) * row, (std::size_t)O);
      }
    }
  } else {
    const Taps t = taps(w, O);
    const std::int64_t half = (std::int64_t)1 << (t.bits - 1);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < h; ++y) {
        const std::uint8_t* src = rgb + ((std::size_t)c * h + y) * row;
        std::uint8_t* dst = &mid[((std::size_t)c * h + y) * O];
        for (int i = 0; i < O; ++i) {
          std::int64_t acc = half;
          const std::int32_t* wt = &t.wt[(std::size_t)i * t.maxt];
          const int s0 = t.start[(std::size_t)i];
          for (int j = 0; j < t.size[(std::size_t)i]; ++j) {
            acc += (std::int64_t)wt[j] * src[s0 + j];
          }
          dst[i] = clamp8(acc >> t.bits);
        }
      }
    }
  }
  // Vertical: [3, h, O] -> [3, O, O].
  if (h == O) {
    std::memcpy(out, mid.data(), mid.size());
    return;
  }
  const Taps t = taps(h, O);
  const std::int64_t half = (std::int64_t)1 << (t.bits - 1);
  for (int c = 0; c < 3; ++c) {
    for (int i = 0; i < O; ++i) {
      const std::int32_t* wt = &t.wt[(std::size_t)i * t.maxt];
      const int s0 = t.start[(std::size_t)i];
      std::uint8_t* dst = out + ((std::size_t)c * O + i) * O;
      for (int x = 0; x < O; ++x) {
        std::int64_t acc = half;
        for (int j = 0; j < t.size[(std::size_t)i]; ++j) {
          acc += (std::int64_t)wt[j] *
                 mid[((std::size_t)c * h + s0 + j) * O + x];
        }
        dst[x] = clamp8(acc >> t.bits);
      }
    }
  }
}

bool
MetalSam3::segment(const std::uint8_t* rgb, int w, int h, std::size_t row,
                   const std::string& prompt, const std::vector<Box>& boxes,
                   float threshold, int max_masks, Output* out,
                   std::vector<float>* masks, std::string* err)
{
  if ((int)boxes.size() > kMaxBoxes) {
    if (err != nullptr) {
      *err = fmt("sam3: {} boxes; at most {} a picture", boxes.size(),
                 kMaxBoxes)();
    }
    return false;
  }
  out->instances.clear();
  max_masks = std::clamp(max_masks, 1, kQ);
  if (!ensure_scratch_(max_masks, h, w, err)) { return false; }
  Scratch& s = *_s;
  resize_1008(rgb, w, h, row, static_cast<std::uint8_t*>(s.src.contents()));
  std::int32_t ids[kText], am[kText];
  // Boxes alone: the processor's default text.
  _tok->encode(prompt.empty() && !boxes.empty() ? "visual" : prompt, ids,
               am);
  const int nb = (int)boxes.size();
  if (nb > 0) {
    // Normalized cxcywh, as the processor writes them.
    std::vector<float> cx((std::size_t)nb * 4);
    std::vector<std::int32_t> lb((std::size_t)nb);
    for (int b = 0; b < nb; ++b) {
      const Box& bx = boxes[(std::size_t)b];
      const float x0 = bx.x1 / (float)w, y0 = bx.y1 / (float)h;
      const float x1 = bx.x2 / (float)w, y1 = bx.y2 / (float)h;
      cx[(std::size_t)b * 4] = (x0 + x1) / 2.0f;
      cx[(std::size_t)b * 4 + 1] = (y0 + y1) / 2.0f;
      cx[(std::size_t)b * 4 + 2] = x1 - x0;
      cx[(std::size_t)b * 4 + 3] = y1 - y0;
      lb[(std::size_t)b] = bx.positive ? 1 : 0;
    }
    stage_boxes_(cx.data(), lb.data(), nb);
  }
  std::memcpy(s.ids.contents(), ids, sizeof(ids));
  const int valid = (int)std::accumulate(am, am + kText, 0);
  _vops->tune_pending();
  {
    ComputeEncoder enc = _stream.begin_compute();
    enc.set_function(_fn_pixels);
    enc.set_buffer(0, s.src, 0);
    enc.set_buffer(1, s.pv, 0);
    enc.dispatch({3u * kIn * kIn, 1, 1}, {256, 1, 1});
    forward_(enc, valid, nb);
  }
  if (!commit_("a forward", err)) { return false; }
  // Scores, boxes, the kept queries.
  const float* lg = static_cast<const float*>(s.logits.contents());
  const float* pr = static_cast<const float*>(s.pres.contents());
  const float* rf = static_cast<const float*>(s.ref.contents());
  const float pl = std::clamp(pr[5], -10.0f, 10.0f);
  out->presence = 1.0f / (1.0f + std::exp(-pl));
  std::vector<Instance> kept;
  for (int q = 0; q < kQ; ++q) {
    const float sc = out->presence / (1.0f + std::exp(-lg[q]));
    if (!(sc > threshold)) { continue; }
    Instance in;
    in.query = q;
    in.score = sc;
    const float cx = rf[q * 4], cy = rf[q * 4 + 1];
    const float bw = rf[q * 4 + 2], bh = rf[q * 4 + 3];
    in.x1 = (cx - 0.5f * bw) * (float)w;
    in.y1 = (cy - 0.5f * bh) * (float)h;
    in.x2 = (cx + 0.5f * bw) * (float)w;
    in.y2 = (cy + 0.5f * bh) * (float)h;
    kept.push_back(in);
  }
  if ((int)kept.size() > max_masks) {
    std::vector<Instance> by = kept;
    std::stable_sort(by.begin(), by.end(),
                     [](const Instance& a, const Instance& b) {
                       return a.score > b.score;
                     });
    const float cut = by[(std::size_t)max_masks - 1].score;
    std::vector<Instance> k2;
    int left = max_masks;
    for (const Instance& in : kept) {
      if (in.score > cut && left > 0) {
        k2.push_back(in);
        --left;
      }
    }
    for (const Instance& in : kept) {
      if (in.score == cut && left > 0) {
        k2.push_back(in);
        --left;
      }
    }
    std::stable_sort(k2.begin(), k2.end(),
                     [](const Instance& a, const Instance& b) {
                       return a.query < b.query;
                     });
    kept.swap(k2);
  }
  out->instances = kept;
  const int n = (int)kept.size();
  if (masks == nullptr || n == 0) { return true; }
  auto* picks = static_cast<std::int32_t*>(s.picks.contents());
  for (int i = 0; i < n; ++i) { picks[i] = kept[(std::size_t)i].query; }
  {
    ComputeEncoder e2 = _stream.begin_compute();
    e2.set_function(_fn_mask_out);
    e2.set_buffer(0, s.mlog, 0);
    e2.set_buffer(1, s.out, 0);
    e2.set_constant(2, kQ);
    e2.set_constant(3, h);
    e2.set_constant(4, w);
    e2.set_buffer(5, s.picks, 0);
    e2.dispatch({(unsigned)w, (unsigned)h, (unsigned)n}, {32, 8, 1});
  }
  if (!commit_("the masks", err)) { return false; }
  masks->resize((std::size_t)n * h * w);
  std::memcpy(masks->data(), s.out.contents(), masks->size() * 4u);
  return true;
}

// ---- the probe ------------------------------------------------------------

bool
MetalSam3::probe(const float* pixel_values, const std::int32_t* ids,
                 const std::int32_t* mask, Probe* out, std::string* err,
                 const float* boxes_cxcywh, const std::int32_t* labels,
                 int nb)
{
  if (!ensure_scratch_(1, 1, 1, err)) { return false; }
  Scratch& s = *_s;
  std::memcpy(s.pv.contents(), pixel_values, (std::size_t)3 * kIn * kIn * 4);
  std::memcpy(s.ids.contents(), ids, kText * 4);
  int valid = 0;
  for (int i = 0; i < kText; ++i) { valid += mask[i] != 0 ? 1 : 0; }
  nb = boxes_cxcywh != nullptr ? std::clamp(nb, 0, kMaxBoxes) : 0;
  if (nb > 0) { stage_boxes_(boxes_cxcywh, labels, nb); }
  const int T = kTok;
  // Window-major f32 [T, D] -> row-major.
  auto raster = [&](const float* x, int D, std::vector<float>* o) {
    o->assign((std::size_t)T * D, 0.0f);
    for (int t = 0; t < T; ++t) {
      const int win = t / (kWin * kWin), l = t % (kWin * kWin);
      const int gy = (win / 3) * kWin + l / kWin;
      const int gx = (win % 3) * kWin + l % kWin;
      std::memcpy(&(*o)[((std::size_t)gy * kGrid + gx) * D],
                  x + (std::size_t)t * D, (std::size_t)D * 4);
    }
  };
  {
    {
      ComputeEncoder enc = _stream.begin_compute();
      vision_(enc, 0);
    }
    if (!commit_("a probe", err)) { return false; }
    raster(static_cast<const float*>(s.x.contents()), kD, &out->vit0);
  }
  _vops->tune_pending();
  {
    ComputeEncoder enc = _stream.begin_compute();
    forward_(enc, valid, nb);
  }
  if (!commit_("a probe", err)) { return false; }
  raster(static_cast<const float*>(s.x.contents()), kD, &out->vit);
  auto h16 = [](const SharedBuffer& b, std::size_t n) {
    std::vector<float> v(n);
    const auto* p = static_cast<const std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < n; ++i) { v[i] = relayvsr::from_f16(p[i]); }
    return v;
  };
  auto f32 = [](const SharedBuffer& b, std::size_t n) {
    const auto* p = static_cast<const float*>(b.contents());
    return std::vector<float>(p, p + n);
  };
  const SharedBuffer* fp[3] = {&s.fpn0, &s.fpn1, &s.fpn2};
  for (int lv = 0; lv < 3; ++lv) {
    const int side = kMaskSide >> lv;
    const std::size_t px = (std::size_t)side * side;
    const std::vector<float> cl = h16(*fp[lv], px * 256);
    out->fpn[lv].assign(px * 256, 0.0f);
    for (std::size_t p = 0; p < px; ++p) {
      for (int c = 0; c < 256; ++c) {
        out->fpn[lv][(std::size_t)c * px + p] = cl[p * 256 + c];
      }
    }
  }
  out->text = h16(s.text, (std::size_t)kText * kH);
  out->geo.clear();
  if (nb > 0) {
    const std::vector<float> pr =
        h16(s.prompt, (std::size_t)(valid + nb + 1) * kH);
    out->geo.assign(pr.begin() + (std::ptrdiff_t)valid * kH, pr.end());
  }
  out->enc = f32(s.ex, (std::size_t)T * kH);
  out->dec = f32(s.onh, (std::size_t)6 * kQ * kH);
  out->ref = f32(s.refh, (std::size_t)6 * kQ * 4);
  out->presence = f32(s.pres, 6);
  out->logits = f32(s.logits, kQ);
  const std::vector<float> rf = f32(s.ref, (std::size_t)kQ * 4);
  out->boxes.resize((std::size_t)kQ * 4);
  for (int q = 0; q < kQ; ++q) {
    const float cx = rf[q * 4], cy = rf[q * 4 + 1];
    const float bw = rf[q * 4 + 2], bh = rf[q * 4 + 3];
    out->boxes[q * 4] = cx - 0.5f * bw;
    out->boxes[q * 4 + 1] = cy - 0.5f * bh;
    out->boxes[q * 4 + 2] = cx + 0.5f * bw;
    out->boxes[q * 4 + 3] = cy + 0.5f * bh;
  }
  const std::vector<float> ml = h16(s.mlog, (std::size_t)kPix * kQ);
  out->masks.assign((std::size_t)kQ * kPix, 0.0f);
  for (int p = 0; p < kPix; ++p) {
    for (int q = 0; q < kQ; ++q) {
      out->masks[(std::size_t)q * kPix + p] = ml[(std::size_t)p * kQ + q];
    }
  }
  return true;
}

}  // namespace genai
}  // namespace vpipe
