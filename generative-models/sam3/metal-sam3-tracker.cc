// SAM 3's tracker (tracker_model.* and tracker_neck.*): points / boxes for
// one object each and objects carried through a video. See metal-sam3.h.
#include "generative-models/sam3/metal-sam3-impl.h"
#include "generative-models/sam3/metal-sam3.h"
#include "generative-models/sam3/sam3-tokenizer.h"

#include "common/vpipe-format.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/weight-set.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <functional>

namespace vpipe {
namespace genai {

using metal_compute::ComputeEncoder;
using metal_compute::ComputeFunction;
using metal_compute::FunctionConstants;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
using relayvsr::RawTensor;
using namespace sam3_impl;

namespace {

constexpr const char* kT = "tracker_model.";
constexpr int kMS = MetalSam3::kMaskSide;        // 288
constexpr int kMPix = kMS * kMS;                 // 82944
constexpr int kS1 = kMS / 2;                     // 144
constexpr int kMem = 1152;                       // the memory's mask side
constexpr int kMemDim = 64;
constexpr int kMaxTok = 6 + 34;                  // output + sparse tokens
constexpr int kMaxPoints = 32;                   // a prompt's points
constexpr int kMaxCond = 64;                     // pointers of prompted
constexpr int kRecentPtr = 15;                   // pointers of tracked
constexpr int kRecentMem = 6;                    // memories of tracked
constexpr int kCondMem = 4;
constexpr int kMaxMemRows =
    (kCondMem + kRecentMem) * kTok + 4 * (kMaxCond + kRecentPtr);
constexpr float kNoObj = -1024.0f;

// The 72 x 72 sine embedding of `feats` features a axis (normalized,
// y then x, each sin / cos interleaved by pairs), f32 [5184, 2 feats].
std::vector<float>
sine_pos_(int feats)
{
  const int G = MetalSam3::kGrid;
  const float two_pi = (float)(2.0 * M_PI);
  std::vector<float> dim_t((std::size_t)feats);
  for (int k = 0; k < feats; ++k) {
    dim_t[(std::size_t)k] =
        std::pow(10000.0f, (float)(2 * (k / 2)) / (float)feats);
  }
  std::vector<float> out((std::size_t)G * G * 2 * feats);
  for (int y = 0; y < G; ++y) {
    for (int x = 0; x < G; ++x) {
      const float ye = (float)(y + 1) / ((float)G + 1e-6f) * two_pi;
      const float xe = (float)(x + 1) / ((float)G + 1e-6f) * two_pi;
      float* o = &out[((std::size_t)y * G + x) * 2 * feats];
      for (int k = 0; k < feats; ++k) {
        const float vy = ye / dim_t[(std::size_t)k];
        const float vx = xe / dim_t[(std::size_t)k];
        o[k] = (k & 1) == 0 ? std::sin(vy) : std::cos(vy);
        o[feats + k] = (k & 1) == 0 ? std::sin(vx) : std::cos(vx);
      }
    }
  }
  return out;
}

// A Gaussian position embedding (G [2, 128]) of a point in [0, 1]^2:
// [sin, cos] of 2 pi ((2c - 1) G).
void
gauss_pe_(const float* G, float cx, float cy, float* out)
{
  const float x = 2.0f * cx - 1.0f, y = 2.0f * cy - 1.0f;
  const float two_pi = (float)(2.0 * M_PI);
  for (int j = 0; j < 128; ++j) {
    const float v = two_pi * (x * G[j] + y * G[128 + j]);
    out[j] = std::sin(v);
    out[128 + j] = std::cos(v);
  }
}

// The tracker's scratch, by name, in allocation order.
// Each pixel's 8-connected component size within `on` (0 off) [side^2].
void
cc8_sizes_(const std::vector<std::uint8_t>& on, int side,
           std::vector<int>* size)
{
  const int n = side * side;
  size->assign((std::size_t)n, 0);
  std::vector<int> stack, comp;
  std::vector<std::uint8_t> seen((std::size_t)n, 0);
  for (int p0 = 0; p0 < n; ++p0) {
    if (!on[(std::size_t)p0] || seen[(std::size_t)p0]) { continue; }
    comp.clear();
    stack.assign(1, p0);
    seen[(std::size_t)p0] = 1;
    while (!stack.empty()) {
      const int p = stack.back();
      stack.pop_back();
      comp.push_back(p);
      const int y = p / side, x = p % side;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int yy = y + dy, xx = x + dx;
          if (yy < 0 || yy >= side || xx < 0 || xx >= side) { continue; }
          const int q = yy * side + xx;
          if (on[(std::size_t)q] && !seen[(std::size_t)q]) {
            seen[(std::size_t)q] = 1;
            stack.push_back(q);
          }
        }
      }
    }
    for (int p : comp) { (*size)[(std::size_t)p] = (int)comp.size(); }
  }
}

// The release's fill_holes_in_mask_scores on one 288 logit plane: holes
// (background components) of at most `area` pixels set to 0.1, then
// sprinkles (foreground components of at most min(area, foreground / 2))
// to -0.1.
void
fill_holes_(float* m, int area)
{
  const int side = 288, n = side * side;
  std::vector<std::uint8_t> on((std::size_t)n);
  std::vector<int> sz;
  for (int p = 0; p < n; ++p) { on[(std::size_t)p] = m[p] <= 0.0f; }
  cc8_sizes_(on, side, &sz);
  for (int p = 0; p < n; ++p) {
    if (on[(std::size_t)p] && sz[(std::size_t)p] <= area) { m[p] = 0.1f; }
  }
  int fg = 0;
  for (int p = 0; p < n; ++p) {
    on[(std::size_t)p] = m[p] > 0.0f;
    fg += on[(std::size_t)p];
  }
  const int thr = std::min(area, fg / 2);
  cc8_sizes_(on, side, &sz);
  for (int p = 0; p < n; ++p) {
    if (on[(std::size_t)p] && sz[(std::size_t)p] <= thr) { m[p] = -0.1f; }
  }
}

// IoU of two binary planes (union counted at least 1).
float
mask_iou_(const std::vector<std::uint8_t>& a,
          const std::vector<std::uint8_t>& b)
{
  long in = 0, un = 0;
  for (std::size_t p = 0; p < a.size(); ++p) {
    in += a[p] & b[p];
    un += a[p] | b[p];
  }
  return (float)in / (float)std::max(un, 1L);
}

struct TrkPlan {
  std::vector<std::pair<const char*, std::uint64_t>> b;
  std::uint64_t total() const
  {
    std::uint64_t t = 0;
    for (const auto& [n, v] : b) { t += dev_bytes_(v); }
    return t;
  }
};

TrkPlan
trk_plan_(int objects, int h, int w)
{
  TrkPlan p;
  auto add = [&](const char* n, std::uint64_t v) { p.b.emplace_back(n, v); };
  const std::uint64_t T = kTok, P = kMPix, P1 = (std::uint64_t)kS1 * kS1;
  const std::uint64_t O = (std::uint64_t)std::max(objects, 1);
  const std::uint64_t M = kMaxMemRows;
  add("t0", P * 256 * 2);
  add("t1", P1 * 256 * 2);
  add("t2", T * 256 * 2);
  add("f0", P * 32 * 2);
  add("f1", P1 * 64 * 2);
  add("x32", T * 256 * 4);
  add("n16", T * 256 * 2);
  add("q", T * 256 * 2);
  add("k", T * 256 * 2);
  add("v", T * 256 * 2);
  add("o", T * 256 * 2);
  add("o2", T * 256 * 2);
  add("hid", T * 2048 * 2);
  add("pix", T * 256 * 2);
  add("mem", M * kMemDim * 2);
  add("kin", M * kMemDim * 2);
  add("mk", M * 256 * 2);
  add("mv", M * 256 * 2);
  add("K32", T * 256 * 4);
  add("kh", T * 256 * 2);
  add("kpe", T * 256 * 2);
  add("iq", T * 128 * 2);
  add("ik", T * 128 * 2);
  add("iv", T * 128 * 2);
  add("io", T * 128 * 2);
  add("Q32", (std::uint64_t)kMaxTok * 256 * 4);
  add("qh", (std::uint64_t)kMaxTok * 256 * 2);
  add("qpe", (std::uint64_t)kMaxTok * 256 * 2);
  add("tq", (std::uint64_t)kMaxTok * 256 * 2);
  add("tk", (std::uint64_t)kMaxTok * 256 * 2);
  add("tv", (std::uint64_t)kMaxTok * 256 * 2);
  add("to", (std::uint64_t)kMaxTok * 256 * 2);
  add("tt", (std::uint64_t)kMaxTok * 256 * 2);
  add("th", (std::uint64_t)kMaxTok * 2048 * 2);
  add("tok32", O * kMaxTok * 256 * 4);
  add("tokh", O * kMaxTok * 256 * 2);
  add("u1", T * 256 * 2);
  add("u1d", P1 * 64 * 2);
  add("u2", P1 * 128 * 2);
  add("u2d", P * 32 * 2);
  add("sl1", 8 * 256 * 4);
  add("sl2", 8 * 256 * 4);
  add("hyp", O * 4 * 32 * 4);
  add("mlog", O * P * 4 * 4);
  add("heads", O * 8 * 4);
  add("counts", O * 2 * 4);
  add("mtok", O * 4 * 256 * 2);
  add("mm", (std::uint64_t)kMem * kMem * 2);
  add("d1", (std::uint64_t)(kMem / 2) * (kMem / 2) * 4 * 2);
  add("d2", (std::uint64_t)(kMem / 4) * (kMem / 4) * 16 * 2);
  add("d3", (std::uint64_t)(kMem / 8) * (kMem / 8) * 64 * 2);
  add("d4", T * 256 * 2);
  add("fp", T * 256 * 2);
  add("mp", T * kMemDim * 2);
  add("planes", O * (std::uint64_t)std::max(h, 1) * std::max(w, 1) * 4);
  add("pmem", O * 4 * (kMaxCond + kRecentPtr) * kMemDim * 2);
  add("pkin", O * 4 * (kMaxCond + kRecentPtr) * kMemDim * 2);
  // Text tracking: host-written planes (memory, mask inputs, outputs),
  // the mask embedding's two stages.
  add("hp", O * P * 4);
  add("hb", O * P * 4);
  add("op", O * P * 4);
  add("ds252", 252u * 252u * 4);
  add("h16", T * 16 * 4);
  return p;
}

}  // namespace

// ---- the weights ----------------------------------------------------------

struct MetalSam3::Tracker {
  Fpn fpn[3];
  relayvsr::Proj conv_s0, conv_s1;
  struct MaLayer {
    SharedBuffer lnw[3], lnb[3];
    relayvsr::Proj sq, sk, sv, so, cq, ck, cv, co, l1, l2;
  };
  MaLayer ma[4];
  SharedBuffer ma_lnw, ma_lnb;
  SharedBuffer ds_w[4], ds_b[4], ds_lnw[4], ds_lnb[4];
  relayvsr::Proj ds_final, feat_proj, mproj;
  struct Cx {
    SharedBuffer dw_w, dw_b, ln_w, ln_b, scale;
    relayvsr::Proj pw1, pw2;
  };
  Cx cx[2];
  struct TwLayer {
    SharedBuffer lnw[4], lnb[4];
    relayvsr::Proj sq, sk, sv, so, tq, tk, tv, to, iq, ik, iv, io, m1, m2;
  };
  TwLayer tw[2];
  relayvsr::Proj fq, fk, fv, fo;
  SharedBuffer fln_w, fln_b;
  SharedBuffer up1_w, up1_b, up2_w, up2_b, upln_w, upln_b;
  // f32 head weights: [3] proj_in, layers.0, proj_out.
  SharedBuffer hyp_w[4][3], hyp_b[4][3], iou_w[3], iou_b[3], obj_w[3],
      obj_b[3], ptr_w[3], ptr_b[3];
  // Read on the host (f32, shared memory).
  SharedBuffer obj_tok, iou_tok, mask_tok, point_embed, not_a_point,
      no_mask, g_prompt, g_image, no_mem, no_obj_ptr, occl, tenc, tpe_w,
      tpe_b;
  // The mask-input path (text tracking), f32.
  SharedBuffer mds_w, mds_b, me_w1, me_b1, me_l1w, me_l1b, me_w2, me_b2,
      me_l2w, me_l2b, me_w3, me_b3;
  // Built at load.
  SharedBuffer vinit, vtrk, zero4, img_pe, pos32, mpos, rope_c, rope_s;
  ComputeFunction fn_steel256[4], fn_rope_pair, fn_mem_mask, fn_conv3s2,
      fn_dw7, fn_scale_add, fn_add_vec, fn_stab, fn_track_out, fn_ln_small,
      fn_attn16, fn_axpy, fn_mem288, fn_mask_in_mem, fn_mask_ds, fn_me_a,
      fn_me_b, fn_plane_out;
  // Scratch.
  int cap_obj = 0, cap_h = 0, cap_w = 0;
  std::uint64_t scratch_bytes = 0;
  SharedBuffer t0, t1, t2, f0, f1, x32, n16, q, k, v, o, o2, hid, pix, mem,
      kin, mk, mv, K32, kh, kpe, iq, ik, iv, io, Q32, qh, qpe, tq, tk, tv,
      to, tt, th, tok32, tokh, u1, u1d, u2, u2d, sl1, sl2, hyp, mlog, heads,
      counts, mtok, mm, d1, d2, d3, d4, fp, mp, planes, pmem, pkin, hp, hb,
      op, ds252, h16;
};

void
MetalSam3::TrackerDel::operator()(Tracker* t) const
{
  delete t;
}

std::uint64_t
MetalSam3::Track::bytes() const
{
  std::uint64_t b = 0;
  for (const TrackObject& o : objects) {
    for (const auto* v : {&o.cond, &o.recent}) {
      for (const TrackMemory& m : *v) {
        b += dev_bytes_(m.mem.byte_size()) + dev_bytes_(m.ptr.byte_size());
      }
    }
  }
  return b;
}

std::unique_ptr<MetalSam3::Track>
MetalSam3::track_begin(int frames)
{
  auto t = std::make_unique<Track>();
  t->frames = std::max(frames, 0);
  return t;
}

std::uint64_t
MetalSam3::track_object_bytes()
{
  const std::uint64_t mem = dev_bytes_((std::uint64_t)kTok * kMemDim * 2);
  const std::uint64_t ptr = dev_bytes_(256 * 4);
  return (std::uint64_t)(kCondMem + kRecentMem + 1) * mem +
         (std::uint64_t)(kMaxCond + kRecentPtr + 1) * ptr;
}

std::uint64_t
MetalSam3::track_text_host_bytes(int objects)
{
  const std::uint64_t P = kMPix, O = (std::uint64_t)std::max(objects, 1);
  // Detections: logits + binary (kQ at most); objects: the filled mask,
  // its binary, the memory copy; outputs (objects and new ones: cap);
  // the component search (marks, sizes, a stack).
  return (std::uint64_t)kQ * P * 5 + O * P * 9 + O * P * 4 + P * 13;
}

std::uint64_t
MetalSam3::track_scratch_bytes(int objects, int h, int w)
{
  return trk_plan_(objects, h, w).total();
}

namespace {

// The tracker's tensors: kind, name (under tracker_model. unless kNeck),
// and the [N, K] a projection holds.
enum class TK { kProj, kConv1, kF32, kDeconv };
struct TTensor {
  TK kind;
  std::string name;
  int N = 0, K = 0;
};

std::vector<TTensor>
trk_tensors_()
{
  std::vector<TTensor> v;
  auto proj = [&](const std::string& n, int N, int K) {
    v.push_back({TK::kProj, n, N, K});
  };
  auto conv1 = [&](const std::string& n, int N, int K) {
    v.push_back({TK::kConv1, n, N, K});
  };
  auto f32 = [&](const std::string& n) { v.push_back({TK::kF32, n}); };
  conv1("mask_decoder.conv_s0", 32, 256);
  conv1("mask_decoder.conv_s1", 64, 256);
  for (int l = 0; l < 4; ++l) {
    const std::string p = fmt("memory_attention.layers.{}.", l)();
    for (int i = 1; i <= 3; ++i) {
      f32(fmt("{}layer_norm{}.weight", p, i)());
      f32(fmt("{}layer_norm{}.bias", p, i)());
    }
    for (const char* a : {"self_attn.", "cross_attn_image."}) {
      const bool x = a[0] == 'c';
      proj(p + a + "q_proj", 256, 256);
      proj(p + a + "k_proj", 256, x ? 64 : 256);
      proj(p + a + "v_proj", 256, x ? 64 : 256);
      proj(p + a + "o_proj", 256, 256);
    }
    proj(p + "linear1", 2048, 256);
    proj(p + "linear2", 256, 2048);
  }
  f32("memory_attention.layer_norm.weight");
  f32("memory_attention.layer_norm.bias");
  const std::string md = "memory_encoder.mask_downsampler.";
  for (int l = 0; l < 4; ++l) {
    const std::string p = fmt("{}layers.{}.", md, l)();
    f32(p + "conv.weight");
    f32(p + "conv.bias");
    f32(p + "layer_norm.weight");
    f32(p + "layer_norm.bias");
  }
  conv1(md + "final_conv", 256, 256);
  conv1("memory_encoder.feature_projection", 256, 256);
  conv1("memory_encoder.projection", 64, 256);
  for (int l = 0; l < 2; ++l) {
    const std::string p = fmt("memory_encoder.memory_fuser.layers.{}.", l)();
    f32(p + "depthwise_conv.weight");
    f32(p + "depthwise_conv.bias");
    f32(p + "layer_norm.weight");
    f32(p + "layer_norm.bias");
    f32(p + "scale");
    proj(p + "pointwise_conv1", 1024, 256);
    proj(p + "pointwise_conv2", 256, 1024);
  }
  const std::string tr = "mask_decoder.transformer.";
  for (int l = 0; l < 2; ++l) {
    const std::string p = fmt("{}layers.{}.", tr, l)();
    for (int i = 1; i <= 4; ++i) {
      f32(fmt("{}layer_norm{}.weight", p, i)());
      f32(fmt("{}layer_norm{}.bias", p, i)());
    }
    proj(p + "self_attn.q_proj", 256, 256);
    proj(p + "self_attn.k_proj", 256, 256);
    proj(p + "self_attn.v_proj", 256, 256);
    proj(p + "self_attn.o_proj", 256, 256);
    for (const char* a :
         {"cross_attn_token_to_image.", "cross_attn_image_to_token."}) {
      proj(p + a + "q_proj", 128, 256);
      proj(p + a + "k_proj", 128, 256);
      proj(p + a + "v_proj", 128, 256);
      proj(p + a + "o_proj", 256, 128);
    }
    proj(p + "mlp.proj_in", 2048, 256);
    proj(p + "mlp.proj_out", 256, 2048);
  }
  const std::string fa = tr + "final_attn_token_to_image.";
  proj(fa + "q_proj", 128, 256);
  proj(fa + "k_proj", 128, 256);
  proj(fa + "v_proj", 128, 256);
  proj(fa + "o_proj", 256, 128);
  f32(tr + "layer_norm_final_attn.weight");
  f32(tr + "layer_norm_final_attn.bias");
  v.push_back({TK::kDeconv, "mask_decoder.upscale_conv1", 64, 256});
  v.push_back({TK::kDeconv, "mask_decoder.upscale_conv2", 32, 64});
  f32("mask_decoder.upscale_layer_norm.weight");
  f32("mask_decoder.upscale_layer_norm.bias");
  auto head = [&](const std::string& p) {
    for (const char* l : {"proj_in", "layers.0", "proj_out"}) {
      f32(p + l + ".weight");
      f32(p + l + ".bias");
    }
  };
  for (int i = 0; i < 4; ++i) {
    head(fmt("mask_decoder.output_hypernetworks_mlps.{}.", i)());
  }
  head("mask_decoder.iou_prediction_head.");
  head("mask_decoder.pred_obj_score_head.");
  head("object_pointer_proj.");
  for (const char* n :
       {"mask_decoder.obj_score_token.weight", "mask_decoder.iou_token.weight",
        "mask_decoder.mask_tokens.weight", "prompt_encoder.point_embed.weight",
        "prompt_encoder.not_a_point_embed.weight",
        "prompt_encoder.no_mask_embed.weight",
        "prompt_encoder.shared_embedding.positional_embedding",
        "shared_image_embedding.positional_embedding", "no_memory_embedding",
        "no_object_pointer", "occlusion_spatial_embedding_parameter",
        "memory_temporal_positional_encoding",
        "temporal_positional_encoding_projection_layer.weight",
        "temporal_positional_encoding_projection_layer.bias",
        "mask_downsample.weight", "mask_downsample.bias",
        "prompt_encoder.mask_embed.conv1.weight",
        "prompt_encoder.mask_embed.conv1.bias",
        "prompt_encoder.mask_embed.layer_norm1.weight",
        "prompt_encoder.mask_embed.layer_norm1.bias",
        "prompt_encoder.mask_embed.conv2.weight",
        "prompt_encoder.mask_embed.conv2.bias",
        "prompt_encoder.mask_embed.layer_norm2.weight",
        "prompt_encoder.mask_embed.layer_norm2.bias",
        "prompt_encoder.mask_embed.conv3.weight",
        "prompt_encoder.mask_embed.conv3.bias"}) {
    f32(n);
  }
  return v;
}

}  // namespace

std::uint64_t
MetalSam3::tracker_weight_bytes(const std::string& file)
{
  // A tensor's element count off the file's header.
  std::string hdr;
  {
    std::ifstream f(file, std::ios::binary);
    std::uint64_t n = 0;
    f.read(reinterpret_cast<char*>(&n), 8);
    if (!f || n == 0 || n > (64u << 20)) { return 0; }
    hdr.assign(n, '\0');
    f.read(hdr.data(), (std::streamsize)n);
    if (!f) { return 0; }
  }
  auto numel = [&](const std::string& n) -> std::uint64_t {
    const std::size_t at = hdr.find("\"" + n + "\"");
    if (at == std::string::npos) { return 0; }
    const std::size_t sh = hdr.find("\"shape\"", at);
    const std::size_t a = hdr.find('[', sh), e = hdr.find(']', a);
    if (sh == std::string::npos || a == std::string::npos ||
        e == std::string::npos) {
      return 0;
    }
    std::uint64_t m = 1;
    std::size_t i = a + 1;
    while (i < e) {
      m *= std::strtoull(hdr.c_str() + i, nullptr, 10);
      i = hdr.find(',', i);
      if (i == std::string::npos || i > e) { break; }
      ++i;
    }
    return m;
  };
  std::uint64_t b = 0;
  for (const TTensor& t : trk_tensors_()) {
    const std::string n = std::string(kT) + t.name;
    switch (t.kind) {
      case TK::kProj:
      case TK::kConv1:
        b += dev_bytes_((std::uint64_t)t.N * t.K * 2) +
             dev_bytes_((std::uint64_t)t.N * 2);
        break;
      case TK::kF32:
        b += dev_bytes_(numel(n) * 4);
        break;
      case TK::kDeconv:
        b += dev_bytes_((std::uint64_t)4 * t.N * t.K * 2) +
             dev_bytes_((std::uint64_t)t.N * 4);
        break;
    }
  }
  // The neck: level 0 two transposed convs, level 1 one, each level a 1x1
  // and a 3x3 to 256.
  const int cins[3] = {256, 512, 1024};
  b += dev_bytes_((std::uint64_t)4 * 512 * 1024 * 2) + dev_bytes_(512 * 4);
  b += dev_bytes_((std::uint64_t)4 * 256 * 512 * 2) + dev_bytes_(256 * 4);
  b += dev_bytes_((std::uint64_t)4 * 512 * 1024 * 2) + dev_bytes_(512 * 4);
  for (int lv = 0; lv < 3; ++lv) {
    b += dev_bytes_((std::uint64_t)256 * cins[lv] * 2) + dev_bytes_(256 * 2);
    b += dev_bytes_((std::uint64_t)256 * 9 * 256 * 2) + dev_bytes_(256 * 2);
  }
  // Built at load: two vectors, a zero, the image PE (f16), the position
  // (f32), the memory position (f16), the rope tables.
  b += 2 * dev_bytes_(256 * 4) + dev_bytes_(4 * 4);
  b += dev_bytes_((std::uint64_t)kTok * 256 * 2);
  b += dev_bytes_((std::uint64_t)kTok * 256 * 4);
  b += dev_bytes_((std::uint64_t)kTok * kMemDim * 2);
  b += 2 * dev_bytes_((std::uint64_t)kTok * 128 * 4);
  return b;
}

bool
MetalSam3::load_tracker_(std::string* err)
{
  WeightSet& w = *_ws;
  MetalCompute* mc = _mc;
  auto t = std::unique_ptr<Tracker, TrackerDel>(new Tracker());
  bool ok = true;
  auto missing = [&](const std::string& what) {
    if (ok && err != nullptr) {
      *err = fmt("sam3: tracker tensor '{}' is missing or not its shape",
                 what)();
    }
    ok = false;
  };
  auto keep = [&](SharedBuffer b, const std::string& what) {
    if (b.empty()) { missing(what); }
    _held += dev_bytes_(b.byte_size());
    return b;
  };
  auto held = [&](const relayvsr::Proj& pr, const std::string& what) {
    if (!pr.valid()) {
      missing(what);
      return;
    }
    _held += dev_bytes_(pr.weight_bytes());
    if (!pr.b.empty()) { _held += dev_bytes_(pr.b.byte_size()); }
  };
  // Every tracker tensor, by the table.
  std::vector<SharedBuffer> f32s;
  std::vector<relayvsr::Proj> projs;
  std::vector<std::pair<SharedBuffer, SharedBuffer>> decs;
  for (const TTensor& tt : trk_tensors_()) {
    const std::string n = std::string(kT) + tt.name;
    switch (tt.kind) {
      case TK::kProj: {
        relayvsr::Proj pr = _ops->load_proj(w, n + ".weight", n + ".bias",
                                            tt.N, tt.K, kKey);
        held(pr, n);
        projs.push_back(std::move(pr));
        break;
      }
      case TK::kConv1: {
        const std::string k = std::string(kKey) + "c1/" + n;
        const int N = tt.N, K = tt.K;
        auto build = [&]() { return dense_(w, mc, n + ".weight", N, K); };
        relayvsr::Proj pr = _ops->make_proj(
            w, k + "/", N, K, build, [&]() { return w.derived(k, build); },
            relayvsr::tensor_elt(w, mc, n + ".bias", false, kKey));
        held(pr, n);
        projs.push_back(std::move(pr));
        break;
      }
      case TK::kF32:
        f32s.push_back(keep(f32_(w, mc, n), n));
        break;
      case TK::kDeconv: {
        SharedBuffer dw = keep(w.derived(std::string(kKey) + "up/" + n, [&]() {
          return deconv_(w, mc, n + ".weight", tt.K, tt.N);
        }), n);
        SharedBuffer db = keep(f32_(w, mc, n + ".bias"), n + ".bias");
        decs.emplace_back(std::move(dw), std::move(db));
        break;
      }
    }
    if (!ok) { return false; }
  }
  // Hand them out in the table's order.
  std::size_t fi = 0, pi = 0, di = 0;
  auto F = [&]() { return std::move(f32s[fi++]); };
  auto P = [&]() { return std::move(projs[pi++]); };
  t->conv_s0 = P();
  t->conv_s1 = P();
  for (auto& L : t->ma) {
    for (int i = 0; i < 3; ++i) {
      L.lnw[i] = F();
      L.lnb[i] = F();
    }
    L.sq = P(); L.sk = P(); L.sv = P(); L.so = P();
    L.cq = P(); L.ck = P(); L.cv = P(); L.co = P();
    L.l1 = P(); L.l2 = P();
  }
  t->ma_lnw = F();
  t->ma_lnb = F();
  for (int l = 0; l < 4; ++l) {
    t->ds_w[l] = F();
    t->ds_b[l] = F();
    t->ds_lnw[l] = F();
    t->ds_lnb[l] = F();
  }
  t->ds_final = P();
  t->feat_proj = P();
  t->mproj = P();
  for (auto& C : t->cx) {
    C.dw_w = F(); C.dw_b = F(); C.ln_w = F(); C.ln_b = F(); C.scale = F();
    C.pw1 = P(); C.pw2 = P();
  }
  for (auto& L : t->tw) {
    for (int i = 0; i < 4; ++i) {
      L.lnw[i] = F();
      L.lnb[i] = F();
    }
    L.sq = P(); L.sk = P(); L.sv = P(); L.so = P();
    L.tq = P(); L.tk = P(); L.tv = P(); L.to = P();
    L.iq = P(); L.ik = P(); L.iv = P(); L.io = P();
    L.m1 = P(); L.m2 = P();
  }
  t->fq = P(); t->fk = P(); t->fv = P(); t->fo = P();
  t->fln_w = F();
  t->fln_b = F();
  t->up1_w = std::move(decs[di].first);
  t->up1_b = std::move(decs[di++].second);
  t->up2_w = std::move(decs[di].first);
  t->up2_b = std::move(decs[di++].second);
  t->upln_w = F();
  t->upln_b = F();
  auto head = [&](SharedBuffer* hw, SharedBuffer* hb) {
    for (int i = 0; i < 3; ++i) {
      hw[i] = F();
      hb[i] = F();
    }
  };
  for (int i = 0; i < 4; ++i) { head(t->hyp_w[i], t->hyp_b[i]); }
  head(t->iou_w, t->iou_b);
  head(t->obj_w, t->obj_b);
  head(t->ptr_w, t->ptr_b);
  t->obj_tok = F(); t->iou_tok = F(); t->mask_tok = F();
  t->point_embed = F(); t->not_a_point = F(); t->no_mask = F();
  t->g_prompt = F(); t->g_image = F(); t->no_mem = F();
  t->no_obj_ptr = F(); t->occl = F(); t->tenc = F();
  t->tpe_w = F(); t->tpe_b = F();
  t->mds_w = F(); t->mds_b = F();
  t->me_w1 = F(); t->me_b1 = F(); t->me_l1w = F(); t->me_l1b = F();
  t->me_w2 = F(); t->me_b2 = F(); t->me_l2w = F(); t->me_l2b = F();
  t->me_w3 = F(); t->me_b3 = F();
  if (!load_neck_("tracker_neck.fpn_layers.", t->fpn, err)) { return false; }

  // Built here.
  auto up32 = [&](const std::vector<float>& v) {
    return keep(relayvsr::upload_f32(mc, v), "a table");
  };
  auto up16 = [&](const std::vector<float>& v) {
    SharedBuffer b = mc->make_shared_buffer(v.size() * 2);
    if (!b.empty()) {
      auto* o = static_cast<std::uint16_t*>(b.contents());
      for (std::size_t i = 0; i < v.size(); ++i) {
        o[i] = relayvsr::to_f16(v[i]);
      }
    }
    return keep(std::move(b), "a table");
  };
  auto host = [](const SharedBuffer& b) {
    return static_cast<const float*>(b.contents());
  };
  {
    std::vector<float> vi(256), vt(256);
    for (int c = 0; c < 256; ++c) {
      vt[(std::size_t)c] = host(t->no_mask)[c];
      vi[(std::size_t)c] = host(t->no_mem)[c] + host(t->no_mask)[c];
    }
    t->vinit = up32(vi);
    t->vtrk = up32(vt);
    t->zero4 = up32(std::vector<float>(4, 0.0f));
  }
  {
    const float* G = host(t->g_image);
    std::vector<float> pe((std::size_t)kTok * 256);
    for (int i = 0; i < kGrid; ++i) {
      for (int j = 0; j < kGrid; ++j) {
        gauss_pe_(G, ((float)j + 0.5f) / (float)kGrid,
                  ((float)i + 0.5f) / (float)kGrid,
                  &pe[((std::size_t)i * kGrid + j) * 256]);
      }
    }
    t->img_pe = up16(pe);
  }
  t->pos32 = up32(sine72_());
  t->mpos = up16(sine_pos_(kMemDim / 2));
  {
    float fr[64];
    for (int i = 0; i < 64; ++i) {
      fr[i] = 1.0f / std::pow(10000.0f, (float)(4 * i) / 256.0f);
    }
    std::vector<float> cs((std::size_t)kTok * 128), sn(cs.size());
    for (int r = 0; r < kTok; ++r) {
      const float x = (float)(r % kGrid), y = (float)(r / kGrid);
      for (int i = 0; i < 128; ++i) {
        const float a = i < 64 ? x * fr[i] : y * fr[i - 64];
        cs[(std::size_t)r * 128 + i] = std::cos(a);
        sn[(std::size_t)r * 128 + i] = std::sin(a);
      }
    }
    t->rope_c = up32(cs);
    t->rope_s = up32(sn);
  }
  if (!ok) { return false; }

  struct Want {
    ComputeFunction* fn;
    const char* name;
  };
  const Want want[] = {
      {&t->fn_rope_pair, "sam3_rope_pair"},
      {&t->fn_mem_mask, "sam3_mem_mask"},
      {&t->fn_conv3s2, "sam3_conv3s2"},
      {&t->fn_dw7, "sam3_dw7"},
      {&t->fn_scale_add, "sam3_scale_add"},
      {&t->fn_add_vec, "sam3_add_vec"},
      {&t->fn_stab, "sam3_stability"},
      {&t->fn_track_out, "sam3_track_out"},
      {&t->fn_ln_small, "sam3_ln_small"},
      {&t->fn_attn16, "sam3_attn16"},
      {&t->fn_axpy, "sam3_axpy"},
      {&t->fn_mem288, "sam3_mem_mask288"},
      {&t->fn_mask_in_mem, "sam3_mask_in_mem"},
      {&t->fn_mask_ds, "sam3_mask_ds"},
      {&t->fn_me_a, "sam3_mask_embed_a"},
      {&t->fn_me_b, "sam3_mask_embed_b"},
      {&t->fn_plane_out, "sam3_plane_out"},
  };
  for (const Want& wt : want) {
    *wt.fn = _lib.function(wt.name);
    if (!wt.fn->valid()) {
      if (err != nullptr) {
        *err = fmt("sam3: kernel '{}' did not load", wt.name)();
      }
      return false;
    }
  }
  for (int i = 0; i < 4; ++i) {
    FunctionConstants fc;
    fc.set_bool(200, (i & 2) != 0).set_bool(201, (i & 1) != 0)
        .set_bool(300, false).set_bool(301, false).set_bool(302, false)
        .set_bool(sage::kQkInt8Constant, false);
    MetalSageAttention::pv8_constants(fc, false);
    t->fn_steel256[i] = _lib_attn.function(
        _nax ? "attn_steel_nax_h_bd256" : "attn_steel_h_bd256", fc);
    if (!t->fn_steel256[i].valid()) {
      if (err != nullptr) {
        *err = "sam3: the tracker's attention kernel did not load";
      }
      return false;
    }
  }
  _trk = std::move(t);
  return true;
}

// ---- a frame --------------------------------------------------------------

bool
MetalSam3::ensure_trk_scratch_(MetalCompute* mc, Tracker& t, int objects,
                               int h, int w, std::string* err)
{
  objects = std::max(objects, 1);
  if (objects <= t.cap_obj && h * w <= t.cap_h * t.cap_w &&
      h <= t.cap_h && w <= t.cap_w) {
    return true;
  }
  const int O = std::max(objects, t.cap_obj);
  const int H = std::max(h, t.cap_h), W = std::max(w, t.cap_w);
  const TrkPlan p = trk_plan_(O, H, W);
  SharedBuffer* dst[] = {
      &t.t0, &t.t1, &t.t2, &t.f0, &t.f1, &t.x32, &t.n16, &t.q, &t.k, &t.v,
      &t.o, &t.o2, &t.hid, &t.pix, &t.mem, &t.kin, &t.mk, &t.mv, &t.K32,
      &t.kh, &t.kpe, &t.iq, &t.ik, &t.iv, &t.io, &t.Q32, &t.qh, &t.qpe,
      &t.tq, &t.tk, &t.tv, &t.to, &t.tt, &t.th, &t.tok32, &t.tokh, &t.u1,
      &t.u1d, &t.u2, &t.u2d, &t.sl1, &t.sl2, &t.hyp, &t.mlog, &t.heads,
      &t.counts, &t.mtok, &t.mm, &t.d1, &t.d2, &t.d3, &t.d4, &t.fp, &t.mp,
      &t.planes, &t.pmem, &t.pkin, &t.hp, &t.hb, &t.op, &t.ds252, &t.h16};
  static_assert(sizeof(dst) / sizeof(dst[0]) == 62, "the plan's buffers");
  if (p.b.size() != sizeof(dst) / sizeof(dst[0])) {
    if (err != nullptr) { *err = "sam3: the tracker's plan is out of step"; }
    return false;
  }
  for (std::size_t i = 0; i < p.b.size(); ++i) { *dst[i] = SharedBuffer{}; }
  for (std::size_t i = 0; i < p.b.size(); ++i) {
    *dst[i] = mc->make_shared_buffer(p.b[i].second);
    if (dst[i]->empty()) {
      if (err != nullptr) {
        *err = fmt("sam3: out of memory for the tracker's '{}'",
                   p.b[i].first)();
      }
      return false;
    }
  }
  t.cap_obj = O;
  t.cap_h = H;
  t.cap_w = W;
  t.scratch_bytes = p.total();
  return true;
}

// What a text-tracked frame adds to track_frame_.
struct MetalSam3::TextStep {
  int valid = 0;              // the prompt's tokens
  int cap = 1;                // objects at most
  TextProbe* probe = nullptr;
};

bool
MetalSam3::track_frame_(Track& tr,
                        const std::vector<std::pair<int, RawPrompt>>& prompts,
                        int h, int w, std::vector<Tracked>* out,
                        std::vector<float>* masks, TrackProbe* probe,
                        std::string* err, TextStep* text)
{
  Tracker& t = *_trk;
  Scratch& s = *_s;
  const relayvsr::Ops& op = *_ops;
  const int f = tr.next;
  auto host = [](const SharedBuffer& b) {
    return static_cast<const float*>(b.contents());
  };

  // The objects: each prompt starts its object here, in first-seen order.
  std::vector<const RawPrompt*> prompt_of;
  for (const auto& [id, rp] : prompts) {
    if (rp.empty() || (int)rp.size() > kMaxPoints) {
      if (err != nullptr) {
        *err = fmt("sam3: object {}: a prompt of 1 to {} points", id,
                   kMaxPoints)();
      }
      return false;
    }
    bool found = false;
    for (const TrackObject& o : tr.objects) { found |= o.id == id; }
    if (!found) {
      TrackObject o;
      o.id = id;
      tr.objects.push_back(std::move(o));
    }
  }
  const int n = (int)tr.objects.size();
  if (n == 0 && text == nullptr) {
    out->clear();
    masks->clear();
    ++tr.next;
    return true;
  }
  prompt_of.assign((std::size_t)n, nullptr);
  for (int i = 0; i < n; ++i) {
    for (const auto& [id, rp] : prompts) {
      if (tr.objects[(std::size_t)i].id == id) {
        prompt_of[(std::size_t)i] = &rp;
      }
    }
  }
  const int cap = text != nullptr ? std::max(n, text->cap) : n;
  if (!ensure_trk_scratch_(_mc, t, cap, h, w, err)) { return false; }
  bool any_prompted = false;
  for (const RawPrompt* rp : prompt_of) { any_prompted |= rp != nullptr; }

  // ---- the encoders' helpers ----
  auto proj = [&](ComputeEncoder& enc, const SharedBuffer& x,
                  std::size_t xo, const relayvsr::Proj& p,
                  const SharedBuffer& y, std::size_t yo, int M) {
    op.proj(enc, x, xo, p, y, yo, M);
  };
  auto cvt = [&](ComputeEncoder& enc, const SharedBuffer& a, bool a32,
                 std::size_t ao, const SharedBuffer* b, std::size_t bo,
                 const SharedBuffer& o, std::size_t oo, std::size_t cnt) {
    cvt_(enc, a, a32, ao, b, bo, o, oo, cnt);
  };
  auto add_vec = [&](ComputeEncoder& enc, const SharedBuffer& table,
                     std::size_t to, const SharedBuffer* vec, std::size_t vo,
                     const SharedBuffer& o, std::size_t oo, int rows, int C,
                     int mode) {
    enc.set_function(t.fn_add_vec);
    enc.set_buffer(0, table, to);
    enc.set_buffer(1, vec != nullptr ? *vec : t.zero4, vec != nullptr ? vo : 0);
    enc.set_buffer(2, o, oo);
    enc.set_constant(3, rows);
    enc.set_constant(4, C);
    enc.set_constant(5, kTok);
    enc.set_constant(6, vec != nullptr ? 1 : 0);
    enc.set_constant(7, mode);
    enc.dispatch({(unsigned)C, (unsigned)rows, 1}, {64, 4, 1});
  };
  auto rope = [&](ComputeEncoder& enc, const SharedBuffer& x, int rows) {
    if (rows <= 0) { return; }
    enc.set_function(t.fn_rope_pair);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, t.rope_c, 0);
    enc.set_buffer(2, t.rope_s, 0);
    enc.set_constant(3, rows);
    enc.dispatch({128, (unsigned)rows, 1}, {128, 2, 1});
  };
  // One head of 256: q [qL, 256], k / v [kL, 256], o [qL, 256].
  auto steel256 = [&](ComputeEncoder& enc, const SharedBuffer& q,
                      const SharedBuffer& k, const SharedBuffer& v,
                      const SharedBuffer& o, int qL, int kL) {
    const int bq = _nax ? 64 : 32, bk = _nax ? 32 : 16;
    SteelAttnParams p;
    std::memset(&p, 0, sizeof(p));
    p.B = 1;
    p.H = 1;
    p.D = 256;
    p.qL = qL;
    p.kL = kL;
    p.gqa_factor = 1;
    p.scale = 1.0f / 16.0f;
    p.NQ = (qL + bq - 1) / bq;
    p.NK = (kL + bk - 1) / bk;
    p.NQ_aligned = qL / bq;
    p.NK_aligned = kL / bk;
    p.qL_rem = qL - p.NQ_aligned * bq;
    p.kL_rem = kL - p.NK_aligned * bk;
    p.Q_strides[0] = (std::int64_t)qL * 256;
    p.K_strides[0] = p.V_strides[0] = (std::int64_t)kL * 256;
    p.O_strides[0] = (std::int64_t)qL * 256;
    for (auto* st : {p.Q_strides, p.K_strides, p.V_strides, p.O_strides}) {
      st[1] = 256;
      st[2] = 256;
    }
    _flops.attention(1, (long long)qL * kL, 256);
    const int fi = (qL % bq == 0 ? 2 : 0) + (kL % bk == 0 ? 1 : 0);
    enc.set_function(t.fn_steel256[fi]);
    enc.set_buffer(0, q, 0);
    enc.set_buffer(1, k, 0);
    enc.set_buffer(2, v, 0);
    enc.set_buffer(3, o, 0);
    enc.set_constant_bytes(4, &p, sizeof(p));
    enc.dispatch({32u * (unsigned)p.NQ, 4u, 1u}, {32, 4, 1});
  };
  auto attn16 = [&](ComputeEncoder& enc, const SharedBuffer& q, int qrow,
                    const SharedBuffer& k, const SharedBuffer& v, int krow,
                    const SharedBuffer& o, int orow, int nq, int nk) {
    _flops.attention(8, (long long)nq * nk, 16);
    enc.set_function(t.fn_attn16);
    enc.set_buffer(0, q, 0);
    enc.set_buffer(1, k, 0);
    enc.set_buffer(2, v, 0);
    enc.set_buffer(3, o, 0);
    enc.set_buffer(4, s.rpby, 0);
    enc.set_buffer(5, s.rpbx, 0);
    enc.set_constant(6, qrow);
    enc.set_constant(7, krow);
    enc.set_constant(8, orow);
    enc.set_constant(9, nq);
    enc.set_constant(10, nk);
    enc.set_constant(11, nk);
    enc.set_constant(12, 8);
    enc.set_constant(13, 0);
    enc.set_constant(14, 0);
    enc.set_constant(15, 0.25f);
    enc.dispatch({32u, (unsigned)nq, 8u}, {32, 4, 1});
  };
  // A head of three (f32 weights): x row (f16 at byte x_off) -> y f32.
  auto head3 = [&](ComputeEncoder& enc, const SharedBuffer& x,
                   std::size_t x_off, const SharedBuffer* hw,
                   const SharedBuffer* hb, int N, const SharedBuffer& y,
                   std::size_t y_off) {
    small_linear_(enc, x, false, hw[0], hb[0], t.sl1, 0, 1, 256, 256, true,
                  x_off);
    small_linear_(enc, t.sl1, true, hw[1], hb[1], t.sl2, 0, 1, 256, 256,
                  true);
    small_linear_(enc, t.sl2, true, hw[2], hb[2], y, y_off, 1, N, 256,
                  false);
  };

  // ---- the memory attention for object i (into t.pix) ----
  struct MemPick {
    const TrackMemory* m;
    int tidx;   // memory_temporal_positional_encoding's row
  };
  auto memory_attention = [&](ComputeEncoder& enc, int i) {
    const TrackObject& ob = tr.objects[(std::size_t)i];
    // Memories: the 4 latest prompted frames (row 6), and any prompted or
    // tracked frame among the 6 before (row offset - 1).
    std::vector<MemPick> mems;
    std::vector<const TrackMemory*> conds;
    for (const TrackMemory& m : ob.cond) {
      if (!m.mem.empty()) { conds.push_back(&m); }
    }
    std::sort(conds.begin(), conds.end(),
              [](const TrackMemory* a, const TrackMemory* b) {
                return a->frame > b->frame;
              });
    for (std::size_t c = 0; c < conds.size(); ++c) {
      if (c < (std::size_t)kCondMem) {
        mems.push_back({conds[c], kRecentMem});
      } else if (f - conds[c]->frame <= kRecentMem) {
        mems.push_back({conds[c], f - conds[c]->frame - 1});
      }
    }
    for (const TrackMemory& m : ob.recent) {
      const int d = f - m.frame;
      if (d >= 1 && d <= kRecentMem && !m.mem.empty()) {
        mems.push_back({&m, d - 1});
      }
    }
    // Pointers: every prompted frame, the tracked frames within reach.
    const int maxp =
        tr.frames > 0 ? std::min(tr.frames, 16) : 16;
    std::vector<std::pair<const TrackMemory*, int>> ptrs;
    for (const TrackMemory& m : ob.cond) {
      if (m.frame <= f) { ptrs.emplace_back(&m, f - m.frame); }
    }
    for (const TrackMemory& m : ob.recent) {
      const int d = f - m.frame;
      if (d >= 1 && d < maxp) { ptrs.emplace_back(&m, d); }
    }
    const int nm = (int)mems.size(), np = (int)ptrs.size();
    const int rows = nm * kTok + 4 * np, ex = 4 * np;
    // Pointer tokens and their positions on the host, staged per object
    // (the GPU copies them after the frames).
    const std::size_t pst =
        (std::size_t)i * 4 * (kMaxCond + kRecentPtr) * kMemDim * 2;
    {
      auto* mem = reinterpret_cast<std::uint16_t*>(
          static_cast<char*>(t.pmem.contents()) + pst);
      auto* kin = reinterpret_cast<std::uint16_t*>(
          static_cast<char*>(t.pkin.contents()) + pst);
      const float* W = host(t.tpe_w);
      const float* B = host(t.tpe_b);
      const float denom = (float)std::max(maxp - 1, 1);
      float dim_t[128];
      for (int k = 0; k < 128; ++k) {
        dim_t[k] = std::pow(10000.0f, (float)(2 * (k / 2)) / 128.0f);
      }
      for (int j = 0; j < np; ++j) {
        const float* pv = host(ptrs[(std::size_t)j].first->ptr);
        const float pos = (float)ptrs[(std::size_t)j].second / denom;
        float pe[256], pp[64];
        for (int k = 0; k < 128; ++k) {
          pe[k] = std::sin(pos / dim_t[k]);
          pe[128 + k] = std::cos(pos / dim_t[k]);
        }
        for (int c = 0; c < 64; ++c) {
          float a = B[c];
          for (int k = 0; k < 256; ++k) { a += W[c * 256 + k] * pe[k]; }
          pp[c] = a;
        }
        for (int sp = 0; sp < 4; ++sp) {
          const std::size_t r = (std::size_t)j * 4 + sp;
          for (int c = 0; c < 64; ++c) {
            const float m = pv[sp * 64 + c];
            mem[r * 64 + c] = relayvsr::to_f16(m);
            kin[r * 64 + c] = relayvsr::to_f16(m + pp[c]);
          }
        }
      }
    }
    for (int j = 0; j < nm; ++j) {
      const std::size_t off = (std::size_t)j * kTok * kMemDim * 2;
      cvt(enc, mems[(std::size_t)j].m->mem, false, 0, nullptr, 0, t.mem, off,
          (std::size_t)kTok * kMemDim);
      add_vec(enc, t.mpos, 0, &t.tenc,
              (std::size_t)mems[(std::size_t)j].tidx * kMemDim * 4, t.kin,
              off, kTok, kMemDim, 0);
      cvt(enc, t.kin, false, off, &t.mem, off, t.kin, off,
          (std::size_t)kTok * kMemDim);
    }
    if (np > 0) {
      const std::size_t off = (std::size_t)nm * kTok * kMemDim * 2;
      cvt(enc, t.pmem, false, pst, nullptr, 0, t.mem, off,
          (std::size_t)ex * kMemDim);
      cvt(enc, t.pkin, false, pst, nullptr, 0, t.kin, off,
          (std::size_t)ex * kMemDim);
    }
    // x = features + 0.1 pos (f32).
    enc.set_function(t.fn_axpy);
    enc.set_buffer(0, t.t2, 0);
    enc.set_buffer(1, t.pos32, 0);
    enc.set_buffer(2, t.x32, 0);
    enc.set_constant(3, (std::uint32_t)(kTok * 256));
    enc.set_constant(4, 0.1f);
    enc.dispatch({(unsigned)(kTok * 256), 1, 1}, {256, 1, 1});
    for (int l = 0; l < 4; ++l) {
      const Tracker::MaLayer& L = t.ma[l];
      // Self-attention.
      ln_(enc, t.x32, true, L.lnw[0], L.lnb[0], t.n16, false, kTok, 256,
          1e-5f);
      proj(enc, t.n16, 0, L.sq, t.q, 0, kTok);
      proj(enc, t.n16, 0, L.sk, t.k, 0, kTok);
      proj(enc, t.n16, 0, L.sv, t.v, 0, kTok);
      rope(enc, t.q, kTok);
      rope(enc, t.k, kTok);
      steel256(enc, t.q, t.k, t.v, t.o, kTok, kTok);
      proj(enc, t.o, 0, L.so, t.o2, 0, kTok);
      add_(enc, t.x32, 0, t.o2, 0, (std::size_t)kTok * 256);
      // Cross-attention to the memory.
      ln_(enc, t.x32, true, L.lnw[1], L.lnb[1], t.n16, false, kTok, 256,
          1e-5f);
      proj(enc, t.n16, 0, L.cq, t.q, 0, kTok);
      rope(enc, t.q, kTok);
      proj(enc, t.kin, 0, L.ck, t.mk, 0, rows);
      proj(enc, t.mem, 0, L.cv, t.mv, 0, rows);
      rope(enc, t.mk, rows - ex);
      steel256(enc, t.q, t.mk, t.mv, t.o, kTok, rows);
      proj(enc, t.o, 0, L.co, t.o2, 0, kTok);
      add_(enc, t.x32, 0, t.o2, 0, (std::size_t)kTok * 256);
      // The MLP.
      ln_(enc, t.x32, true, L.lnw[2], L.lnb[2], t.n16, false, kTok, 256,
          1e-5f);
      proj(enc, t.n16, 0, L.l1, t.hid, 0, kTok);
      act_(enc, t.hid, (std::size_t)kTok * 2048, 1);
      proj(enc, t.hid, 0, L.l2, t.o2, 0, kTok);
      add_(enc, t.x32, 0, t.o2, 0, (std::size_t)kTok * 256);
    }
    ln_(enc, t.x32, true, t.ma_lnw, t.ma_lnb, t.pix, false, kTok, 256, 1e-5f);
  };

  // ---- small helpers ----
  auto deconv = [&](ComputeEncoder& enc, const SharedBuffer& y,
                    const SharedBuffer& b, const SharedBuffer& o, int H,
                    int W, int C) {
    enc.set_function(_fn_deconv);
    enc.set_buffer(0, y, 0);
    enc.set_buffer(1, b, 0);
    enc.set_buffer(2, o, 0);
    enc.set_constant(3, H);
    enc.set_constant(4, W);
    enc.set_constant(5, C);
    enc.set_constant(6, 0);
    enc.dispatch({(unsigned)C, (unsigned)(2 * W), (unsigned)(2 * H)},
                 {32, 4, 1});
  };
  auto ln_small = [&](ComputeEncoder& enc, const SharedBuffer& x,
                      const SharedBuffer& lw, const SharedBuffer& lb,
                      int rows, int D, bool gelu) {
    enc.set_function(t.fn_ln_small);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, lw, 0);
    enc.set_buffer(2, lb, 0);
    enc.set_buffer(3, x, 0);
    enc.set_constant(4, rows);
    enc.set_constant(5, D);
    enc.set_constant(6, 1e-6f);
    enc.set_constant(7, gelu ? 1 : 0);
    enc.dispatch({(unsigned)rows, 1, 1}, {256, 1, 1});
  };
  auto conv3s2 = [&](ComputeEncoder& enc, const SharedBuffer& x,
                     const SharedBuffer& cw, const SharedBuffer& cb,
                     const SharedBuffer& y, int H, int Cin, int Cout) {
    _flops.gemm((long long)(H / 2) * (H / 2), Cout, 9 * Cin);
    enc.set_function(t.fn_conv3s2);
    enc.set_buffer(0, x, 0);
    enc.set_buffer(1, cw, 0);
    enc.set_buffer(2, cb, 0);
    enc.set_buffer(3, y, 0);
    enc.set_constant(4, H);
    enc.set_constant(5, H);
    enc.set_constant(6, Cin);
    enc.set_constant(7, Cout);
    const unsigned tx = (unsigned)std::min(Cout, 64);
    enc.dispatch({(unsigned)Cout, (unsigned)(H / 2), (unsigned)(H / 2)},
                 {tx, 256u / tx > 16 ? 16u : 256u / tx, 1});
  };

  // ---- the prompt tokens of object i (host) ----
  std::vector<int> nts((std::size_t)cap), npts((std::size_t)cap, 0);
  // A slot past the objects (a text-tracked frame's new ones) takes the
  // no-prompt tokens.
  auto prep_tok = [&](int i) {
    const RawPrompt* rp = i < n ? prompt_of[(std::size_t)i] : nullptr;
    std::vector<float> tok((std::size_t)kMaxTok * 256, 0.0f);
    std::memcpy(&tok[0], host(t.obj_tok), 256 * 4);
    std::memcpy(&tok[256], host(t.iou_tok), 256 * 4);
    std::memcpy(&tok[512], host(t.mask_tok), 4 * 256 * 4);
    int r = 6;
    const float* nap = host(t.not_a_point);
    if (rp != nullptr) {
      npts[(std::size_t)i] = (int)rp->size();
      for (const auto& pt : *rp) {
        float* o = &tok[(std::size_t)r * 256];
        const int lab = (int)pt[2];
        if (lab < 0) {
          std::memcpy(o, nap, 256 * 4);
        } else {
          gauss_pe_(host(t.g_prompt), (pt[0] + 0.5f) / (float)kIn,
                    (pt[1] + 0.5f) / (float)kIn, o);
          const float* pe = host(t.point_embed) + std::min(lab, 3) * 256;
          for (int c = 0; c < 256; ++c) { o[c] += pe[c]; }
        }
        ++r;
      }
      std::memcpy(&tok[(std::size_t)r * 256], nap, 256 * 4);   // the pad
      ++r;
    } else {
      std::memcpy(&tok[(std::size_t)r * 256], nap, 256 * 4);
      std::memcpy(&tok[(std::size_t)(r + 1) * 256], nap, 256 * 4);
      r += 2;
    }
    nts[(std::size_t)i] = r;
    float* d32 = static_cast<float*>(t.tok32.contents()) +
                 (std::size_t)i * kMaxTok * 256;
    auto* d16 = static_cast<std::uint16_t*>(t.tokh.contents()) +
                (std::size_t)i * kMaxTok * 256;
    for (std::size_t c = 0; c < tok.size(); ++c) {
      d32[c] = tok[c];
      d16[c] = relayvsr::to_f16(tok[c]);
    }
    auto* cn = static_cast<std::uint32_t*>(t.counts.contents()) + i * 2;
    cn[0] = cn[1] = 0;
  };
  for (int i = 0; i < n; ++i) { prep_tok(i); }

  // ---- the mask decoder of object i over t.K32 ----
  auto decode = [&](ComputeEncoder& enc, int i) {
    const int nt = nts[(std::size_t)i];
    const std::size_t to32 = (std::size_t)i * kMaxTok * 256 * 4;
    const std::size_t to16 = (std::size_t)i * kMaxTok * 256 * 2;
    const std::size_t ntc = (std::size_t)nt * 256, kc = (std::size_t)kTok * 256;
    copy32_(enc, t.tok32, to32, t.Q32, 0, ntc);
    auto qpe = [&]() {
      cvt(enc, t.Q32, true, 0, &t.tokh, to16, t.qpe, 0, ntc);
    };
    auto qh = [&]() { cvt(enc, t.Q32, true, 0, nullptr, 0, t.qh, 0, ntc); };
    auto kpe = [&]() {
      cvt(enc, t.K32, true, 0, &t.img_pe, 0, t.kpe, 0, kc);
      cvt(enc, t.K32, true, 0, nullptr, 0, t.kh, 0, kc);
    };
    for (int l = 0; l < 2; ++l) {
      const Tracker::TwLayer& L = t.tw[l];
      // Token self-attention (the first block without the position).
      qh();
      if (l == 0) {
        proj(enc, t.qh, 0, L.sq, t.tq, 0, nt);
        proj(enc, t.qh, 0, L.sk, t.tk, 0, nt);
      } else {
        qpe();
        proj(enc, t.qpe, 0, L.sq, t.tq, 0, nt);
        proj(enc, t.qpe, 0, L.sk, t.tk, 0, nt);
      }
      proj(enc, t.qh, 0, L.sv, t.tv, 0, nt);
      attn_(enc, t.tq, 0, 256, t.tk, 0, t.tv, 0, 256, t.to, 256, nt, nt, nt,
            8, 32, false, 0);
      proj(enc, t.to, 0, L.so, t.tt, 0, nt);
      if (l == 0) {
        widen_(enc, t.tt, 0, t.Q32, 0, ntc);
      } else {
        add_(enc, t.Q32, 0, t.tt, 0, ntc);
      }
      ln_(enc, t.Q32, true, L.lnw[0], L.lnb[0], t.Q32, true, nt, 256, 1e-5f);
      // Tokens to the image.
      qpe();
      kpe();
      proj(enc, t.qpe, 0, L.tq, t.tq, 0, nt);
      proj(enc, t.kpe, 0, L.tk, t.ik, 0, kTok);
      proj(enc, t.kh, 0, L.tv, t.iv, 0, kTok);
      attn16(enc, t.tq, 128, t.ik, t.iv, 128, t.to, 128, nt, kTok);
      proj(enc, t.to, 0, L.to, t.tt, 0, nt);
      add_(enc, t.Q32, 0, t.tt, 0, ntc);
      ln_(enc, t.Q32, true, L.lnw[1], L.lnb[1], t.Q32, true, nt, 256, 1e-5f);
      // The MLP.
      qh();
      proj(enc, t.qh, 0, L.m1, t.th, 0, nt);
      act_(enc, t.th, (std::size_t)nt * 2048, 1);
      proj(enc, t.th, 0, L.m2, t.tt, 0, nt);
      add_(enc, t.Q32, 0, t.tt, 0, ntc);
      ln_(enc, t.Q32, true, L.lnw[2], L.lnb[2], t.Q32, true, nt, 256, 1e-5f);
      // The image to the tokens.
      qpe();
      qh();
      proj(enc, t.kpe, 0, L.iq, t.iq, 0, kTok);
      proj(enc, t.qpe, 0, L.ik, t.tk, 0, nt);
      proj(enc, t.qh, 0, L.iv, t.tv, 0, nt);
      attn16(enc, t.iq, 128, t.tk, t.tv, 128, t.io, 128, kTok, nt);
      proj(enc, t.io, 0, L.io, t.o2, 0, kTok);
      add_(enc, t.K32, 0, t.o2, 0, kc);
      ln_(enc, t.K32, true, L.lnw[3], L.lnb[3], t.K32, true, kTok, 256,
          1e-5f);
    }
    qpe();
    kpe();
    proj(enc, t.qpe, 0, t.fq, t.tq, 0, nt);
    proj(enc, t.kpe, 0, t.fk, t.ik, 0, kTok);
    proj(enc, t.kh, 0, t.fv, t.iv, 0, kTok);
    attn16(enc, t.tq, 128, t.ik, t.iv, 128, t.to, 128, nt, kTok);
    proj(enc, t.to, 0, t.fo, t.tt, 0, nt);
    add_(enc, t.Q32, 0, t.tt, 0, ntc);
    ln_(enc, t.Q32, true, t.fln_w, t.fln_b, t.Q32, true, nt, 256, 1e-5f);
    qh();
    // The heads.
    const std::size_t hd = (std::size_t)i * 8 * 4;
    head3(enc, t.qh, 1 * 512, t.iou_w, t.iou_b, 4, t.heads, hd);
    head3(enc, t.qh, 0, t.obj_w, t.obj_b, 1, t.heads, hd + 16);
    for (int m = 0; m < 4; ++m) {
      head3(enc, t.qh, (std::size_t)(2 + m) * 512, t.hyp_w[m], t.hyp_b[m], 32,
            t.hyp, (std::size_t)m * 32 * 4);
    }
    cvt(enc, t.qh, false, 2 * 512, nullptr, 0, t.mtok,
        (std::size_t)i * 4 * 256 * 2, 4 * 256);
    // Upscaled: two transposed convs, the high-resolution levels added.
    op.gemm(enc, t.kh, 0, t.up1_w, nullptr, t.u1, 0, kTok, 4 * 64, 256);
    deconv(enc, t.u1, t.up1_b, t.u1d, kGrid, kGrid, 64);
    cvt(enc, t.u1d, false, 0, &t.f1, 0, t.u1d, 0, (std::size_t)kS1 * kS1 * 64);
    ln_small(enc, t.u1d, t.upln_w, t.upln_b, kS1 * kS1, 64, true);
    op.gemm(enc, t.u1d, 0, t.up2_w, nullptr, t.u2, 0, kS1 * kS1, 4 * 32, 64);
    deconv(enc, t.u2, t.up2_b, t.u2d, kS1, kS1, 32);
    cvt(enc, t.u2d, false, 0, &t.f0, 0, t.u2d, 0, (std::size_t)kMPix * 32);
    act_(enc, t.u2d, (std::size_t)kMPix * 32, 0);
    const std::size_t mo = (std::size_t)i * kMPix * 4 * 4;
    small_linear_(enc, t.u2d, false, t.hyp, t.zero4, t.mlog, mo, kMPix, 4, 32,
                  false);
    enc.set_function(t.fn_stab);
    enc.set_buffer(0, t.mlog, mo);
    enc.set_buffer(1, t.counts, (std::size_t)i * 8);
    enc.set_constant(2, kMPix);
    enc.set_constant(3, 0);
    enc.set_constant(4, 0.05f);
    enc.dispatch({(unsigned)kMPix, 1, 1}, {256, 1, 1});
  };

  // ---- the memory encoder over t.mm (its mask input) into `mem` ----
  auto mem_chain = [&](ComputeEncoder& enc, bool present,
                       const SharedBuffer& mem) {
    conv3s2(enc, t.mm, t.ds_w[0], t.ds_b[0], t.d1, kMem, 1, 4);
    ln_small(enc, t.d1, t.ds_lnw[0], t.ds_lnb[0], (kMem / 2) * (kMem / 2),
             4, true);
    conv3s2(enc, t.d1, t.ds_w[1], t.ds_b[1], t.d2, kMem / 2, 4, 16);
    ln_small(enc, t.d2, t.ds_lnw[1], t.ds_lnb[1], (kMem / 4) * (kMem / 4),
             16, true);
    conv3s2(enc, t.d2, t.ds_w[2], t.ds_b[2], t.d3, kMem / 4, 16, 64);
    ln_small(enc, t.d3, t.ds_lnw[2], t.ds_lnb[2], (kMem / 8) * (kMem / 8),
             64, true);
    conv3s2(enc, t.d3, t.ds_w[3], t.ds_b[3], t.d4, kMem / 8, 64, 256);
    ln_(enc, t.d4, false, t.ds_lnw[3], t.ds_lnb[3], t.d4, false, kTok, 256,
        1e-6f);
    act_(enc, t.d4, (std::size_t)kTok * 256, 0);
    proj(enc, t.d4, 0, t.ds_final, t.o2, 0, kTok);
    proj(enc, t.t2, 0, t.feat_proj, t.fp, 0, kTok);
    cvt(enc, t.fp, false, 0, &t.o2, 0, t.fp, 0, (std::size_t)kTok * 256);
    for (const Tracker::Cx& C : t.cx) {
      enc.set_function(t.fn_dw7);
      enc.set_buffer(0, t.fp, 0);
      enc.set_buffer(1, C.dw_w, 0);
      enc.set_buffer(2, C.dw_b, 0);
      enc.set_buffer(3, t.n16, 0);
      enc.set_constant(4, kGrid);
      enc.set_constant(5, kGrid);
      enc.set_constant(6, 256);
      enc.dispatch({256, (unsigned)kGrid, (unsigned)kGrid}, {64, 4, 1});
      ln_(enc, t.n16, false, C.ln_w, C.ln_b, t.n16, false, kTok, 256,
          1e-6f);
      proj(enc, t.n16, 0, C.pw1, t.hid, 0, kTok);
      act_(enc, t.hid, (std::size_t)kTok * 1024, 0);
      proj(enc, t.hid, 0, C.pw2, t.o2, 0, kTok);
      enc.set_function(t.fn_scale_add);
      enc.set_buffer(0, t.fp, 0);
      enc.set_buffer(1, t.o2, 0);
      enc.set_buffer(2, C.scale, 0);
      enc.set_constant(3, kTok);
      enc.set_constant(4, 256);
      enc.dispatch({256, (unsigned)kTok, 1}, {64, 4, 1});
    }
    proj(enc, t.fp, 0, t.mproj, t.mp, 0, kTok);
    add_vec(enc, t.mp, 0, present ? nullptr : &t.occl, 0, mem, 0,
            kTok, kMemDim, 1);
  };

  // ---- phase A: features, memory, decoders ----
  std::vector<SharedBuffer> probe_pix((std::size_t)n);
  _vops->tune_pending();
  relayvsr::Profile prof("a tracked frame", "VPIPE_SAM3_PROFILE", "SAM 3");
  _prof = prof.on() ? &prof : nullptr;
  struct ProfOff {
    relayvsr::Profile** p;
    ~ProfOff() { *p = nullptr; }
  } prof_off{&_prof};
  auto mark = [&](ComputeEncoder& enc, const char* c) {
    if (_prof != nullptr) { _prof->mark(enc, c); }
  };
  {
    ComputeEncoder enc = _stream.begin_compute();
    if (from_rgb_) {
      enc.set_function(_fn_pixels);
      enc.set_buffer(0, s.src, 0);
      enc.set_buffer(1, s.pv, 0);
      enc.dispatch({3u * kIn * kIn, 1, 1}, {256, 1, 1});
    }
    mark(enc, "pixels");
    vision_(enc, -1);
    const SharedBuffer* outs[3] = {&t.t0, &t.t1, &t.t2};
    neck_(enc, t.fpn, outs);
    proj(enc, t.t0, 0, t.conv_s0, t.f0, 0, kMPix);
    proj(enc, t.t1, 0, t.conv_s1, t.f1, 0, kS1 * kS1);
    mark(enc, "neck");
    if (text != nullptr) {
      // The detector over the same ViT output: the prompt's instances.
      const SharedBuffer* douts[3] = {&s.fpn0, &s.fpn1, &s.fpn2};
      neck_(enc, _fpn, douts);
      text_(enc, text->valid);
      cvt(enc, s.text, false, 0, nullptr, 0, s.prompt, 0,
          (std::size_t)text->valid * kH);
      detr_encoder_(enc, text->valid);
      decoder_(enc, text->valid);
      scoring_(enc, text->valid);
      pixels_(enc, text->valid);
    }
    for (int i = 0; i < n; ++i) {
      if (prompt_of[(std::size_t)i] != nullptr) {
        add_vec(enc, t.t2, 0, &t.vinit, 0, t.K32, 0, kTok, 256, 2);
      } else {
        memory_attention(enc, i);
        if (probe != nullptr) {
          probe_pix[(std::size_t)i] =
              _mc->make_shared_buffer((std::size_t)kTok * 256 * 2);
          cvt(enc, t.pix, false, 0, nullptr, 0, probe_pix[(std::size_t)i], 0,
              (std::size_t)kTok * 256);
        }
        add_vec(enc, t.pix, 0, &t.vtrk, 0, t.K32, 0, kTok, 256, 2);
      }
      decode(enc, i);
    }
    mark(enc, "memory-attn+decode");
  }
  if (!commit_("a tracked frame", err)) { return false; }

  // ---- the choices ----
  struct Pick {
    int tok = 0, mask = 0;
    bool present = false;
  };
  std::vector<Pick> picks((std::size_t)n);
  out->assign((std::size_t)n, Tracked{});
  for (int i = 0; i < n; ++i) {
    const float* hd = host(t.heads) + (std::size_t)i * 8;
    float iou[4];
    for (int k = 0; k < 4; ++k) { iou[k] = 1.0f / (1.0f + std::exp(-hd[k])); }
    int best = 1;
    for (int k = 2; k < 4; ++k) {
      if (iou[k] > iou[best]) { best = k; }
    }
    const bool prompted = prompt_of[(std::size_t)i] != nullptr;
    const bool multi = !prompted || npts[(std::size_t)i] <= 1;
    Pick& pk = picks[(std::size_t)i];
    if (multi) {
      pk.tok = pk.mask = best;
    } else {
      const auto* cn = static_cast<const std::uint32_t*>(t.counts.contents()) +
                       i * 2;
      const float st = cn[1] > 0 ? (float)cn[0] / (float)cn[1] : 1.0f;
      pk.tok = 0;
      pk.mask = st >= 0.98f ? 0 : best;
    }
    pk.present = hd[4] > 0.0f;
    Tracked& r = (*out)[(std::size_t)i];
    r.id = tr.objects[(std::size_t)i].id;
    r.score = hd[4];
    r.iou = iou[pk.mask];
  }

  // ---- a text-tracked frame: the detections against the objects ----
  // Sam3VideoModel's streaming step: NMS on the detections, association
  // by mask IoU, new objects, occlusion suppression, reconditioning, the
  // memories' masks and the outputs (no hotstart in streaming).
  struct OutPlane {
    int id = 0;
    std::vector<float> plane;    // 288 x 288 logits
    float prob = 0, det_score = 0, logit = 0;
  };
  std::vector<int> newd, recond((std::size_t)n, -1);
  std::vector<float> det_prob;
  std::vector<std::vector<float>> det_plane;
  std::vector<std::uint8_t> mem_present((std::size_t)n, 0),
      new_present;
  std::vector<OutPlane> outs;
  bool rerun = false;
  if (text != nullptr) {
    const int P = kMPix;
    // Detections: score = sigmoid(logit) x presence, over 0.5, NMS at
    // mask IoU 0.1 (best first), in query order.
    const float* lg = host(s.logits);
    const float pres =
        1.0f / (1.0f + std::exp(-std::clamp(host(s.pres)[5], -10.0f,
                                            10.0f)));
    const auto* ml = static_cast<const std::uint16_t*>(s.mlog.contents());
    std::vector<int> valid;
    std::vector<float> prob(kQ);
    for (int q = 0; q < kQ; ++q) {
      prob[(std::size_t)q] = pres / (1.0f + std::exp(-lg[q]));
      if (prob[(std::size_t)q] > 0.5f) { valid.push_back(q); }
    }
    std::vector<std::vector<float>> vpl(valid.size());
    std::vector<std::vector<std::uint8_t>> vbin(valid.size());
    for (std::size_t k = 0; k < valid.size(); ++k) {
      vpl[k].resize((std::size_t)P);
      vbin[k].resize((std::size_t)P);
      for (int px = 0; px < P; ++px) {
        const float v = relayvsr::from_f16(
            ml[(std::size_t)px * kQ + (std::size_t)valid[k]]);
        vpl[k][(std::size_t)px] = v;
        vbin[k][(std::size_t)px] = v > 0.0f;
      }
    }
    std::vector<std::size_t> order(valid.size());
    for (std::size_t k = 0; k < order.size(); ++k) { order[k] = k; }
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t a, std::size_t b) {
                       return prob[(std::size_t)valid[a]] >
                              prob[(std::size_t)valid[b]];
                     });
    std::vector<std::uint8_t> alive(valid.size(), 1), keep(valid.size(), 0);
    for (std::size_t a : order) {
      if (!alive[a]) { continue; }
      keep[a] = 1;
      alive[a] = 0;
      for (std::size_t b = 0; b < valid.size(); ++b) {
        if (alive[b] && mask_iou_(vbin[a], vbin[b]) > 0.1f) {
          alive[b] = 0;
        }
      }
    }
    std::vector<std::vector<std::uint8_t>> det_bin;
    for (std::size_t k = 0; k < valid.size(); ++k) {
      if (!keep[k]) { continue; }
      det_prob.push_back(prob[(std::size_t)valid[k]]);
      det_plane.push_back(std::move(vpl[k]));
      det_bin.push_back(std::move(vbin[k]));
    }
    const int nd = (int)det_prob.size();
    // The objects' masks: the chosen token's logits (-1024 where the
    // object is absent), holes filled.
    std::vector<std::vector<float>> trk((std::size_t)n);
    std::vector<std::vector<std::uint8_t>> tbin((std::size_t)n);
    for (int i = 0; i < n; ++i) {
      const Pick& pk = picks[(std::size_t)i];
      const float* mi = host(t.mlog) + (std::size_t)i * P * 4;
      auto& v = trk[(std::size_t)i];
      v.resize((std::size_t)P);
      for (int px = 0; px < P; ++px) {
        v[(std::size_t)px] =
            pk.present ? mi[(std::size_t)px * 4 + pk.mask] : kNoObj;
      }
      fill_holes_(v.data(), 16);
      tbin[(std::size_t)i].resize((std::size_t)P);
      for (int px = 0; px < P; ++px) {
        tbin[(std::size_t)i][(std::size_t)px] = v[(std::size_t)px] > 0.0f;
      }
    }
    // Association.
    std::vector<int> hc((std::size_t)n, -1);   // object -> a confident det
    if (n == 0) {
      for (int d = 0; d < nd; ++d) { newd.push_back(d); }
    } else if (nd > 0) {
      for (int d = 0; d < nd; ++d) {
        float best = -1.0f;
        int bi = 0;
        bool any = false;
        for (int i = 0; i < n; ++i) {
          const float u = mask_iou_(det_bin[(std::size_t)d],
                                    tbin[(std::size_t)i]);
          any |= u >= 0.1f;
          if (u > best) {
            best = u;
            bi = i;
          }
        }
        const bool fresh = det_prob[(std::size_t)d] >= 0.7f && !any;
        if (fresh) { newd.push_back(d); }
        if (!fresh && det_prob[(std::size_t)d] >= 0.8f && best >= 0.8f) {
          hc[(std::size_t)bi] = d;
        }
      }
    }
    const int room = std::max(text->cap - n, 0);
    if ((int)newd.size() > room) {
      std::stable_sort(newd.begin(), newd.end(), [&](int a, int b) {
        return det_prob[(std::size_t)a] > det_prob[(std::size_t)b];
      });
      newd.resize((std::size_t)room);
    }
    // Reconditioning every 16th frame: a confident object's memory from
    // its matching detection, the frame made a prompted one.
    if (f % 16 == 0) {
      for (int i = 0; i < n; ++i) {
        const float* hd = host(t.heads) + (std::size_t)i * 8;
        if (hc[(std::size_t)i] >= 0 && hd[4] > 0.8f) {
          recond[(std::size_t)i] = hc[(std::size_t)i];
        }
      }
    }
    // Occlusion: of two objects overlapping (IoU >= 0.7), the one
    // occluded more recently is suppressed.
    if (n > 0) {
      std::vector<std::uint8_t> sup((std::size_t)n, 0);
      std::vector<int> lo((std::size_t)n);
      for (int i = 0; i < n; ++i) {
        lo[(std::size_t)i] = tr.objects[(std::size_t)i].last_occluded;
      }
      if (n > 1) {
        for (int i = 0; i < n; ++i) {
          for (int j = i + 1; j < n; ++j) {
            if (mask_iou_(tbin[(std::size_t)i], tbin[(std::size_t)j]) <
                0.7f) {
              continue;
            }
            const int li = lo[(std::size_t)i], lj = lo[(std::size_t)j];
            if (li > lj && lj > -1) { sup[(std::size_t)i] = 1; }
            if (lj > li && li > -1) { sup[(std::size_t)j] = 1; }
          }
        }
      }
      for (int i = 0; i < n; ++i) {
        bool any = false;
        for (std::uint8_t b : tbin[(std::size_t)i]) { any |= b != 0; }
        if (!any || sup[(std::size_t)i]) {
          tr.objects[(std::size_t)i].last_occluded = f;
        }
        if (sup[(std::size_t)i]) {
          std::fill(trk[(std::size_t)i].begin(), trk[(std::size_t)i].end(),
                    -10.0f);
        }
      }
    }
    // The memories' masks: a reconditioned object's detection (0 / 1),
    // then objects that would lose most of their area to a stronger one
    // at each pixel suppressed.
    for (int i = 0; i < n; ++i) {
      if (recond[(std::size_t)i] < 0) { continue; }
      const auto& dp = det_plane[(std::size_t)recond[(std::size_t)i]];
      for (int px = 0; px < P; ++px) {
        trk[(std::size_t)i][(std::size_t)px] =
            dp[(std::size_t)px] >= 0.5f ? 1.0f : 0.0f;
      }
    }
    std::vector<std::vector<float>> hr = trk;
    if (n > 1) {
      std::vector<long> before((std::size_t)n, 0), after((std::size_t)n, 0);
      for (int px = 0; px < P; ++px) {
        int am = 0;
        for (int i = 1; i < n; ++i) {
          if (trk[(std::size_t)i][(std::size_t)px] >
              trk[(std::size_t)am][(std::size_t)px]) {
            am = i;
          }
        }
        for (int i = 0; i < n; ++i) {
          const float v = trk[(std::size_t)i][(std::size_t)px];
          before[(std::size_t)i] += v > 0.0f;
          const float nv = i == am ? v : std::min(v, -10.0f);
          after[(std::size_t)i] += nv > 0.0f;
        }
      }
      for (int i = 0; i < n; ++i) {
        const float ratio = (float)after[(std::size_t)i] /
                            (float)std::max(before[(std::size_t)i], 1L);
        if (ratio < 0.3f) {
          for (float& v : hr[(std::size_t)i]) { v = std::min(v, -10.0f); }
        }
      }
    }
    float* hpp = static_cast<float*>(t.hp.contents());
    for (int i = 0; i < n; ++i) {
      bool any = false;
      for (float v : hr[(std::size_t)i]) { any |= v > 0.0f; }
      mem_present[(std::size_t)i] = any;
      std::memcpy(hpp + (std::size_t)i * P, hr[(std::size_t)i].data(),
                  (std::size_t)P * 4);
    }
    rerun = !newd.empty();
    // New objects: their detection masks as mask inputs (>= 0.5).
    float* hbp = static_cast<float*>(t.hb.contents());
    new_present.assign(newd.size(), 0);
    for (std::size_t j = 0; j < newd.size(); ++j) {
      const auto& dp = det_plane[(std::size_t)newd[j]];
      float* o = hbp + (std::size_t)(n + (int)j) * P;
      bool any = false;
      for (int px = 0; px < P; ++px) {
        o[px] = dp[(std::size_t)px] >= 0.5f ? 1.0f : 0.0f;
        any |= o[px] > 0.0f;
      }
      new_present[j] = any;
      prep_tok(n + (int)j);
    }
    // The outputs' low-res masks, ids ascending (the objects, then the
    // new ones).
    for (int i = 0; i < n; ++i) {
      const float* hd = host(t.heads) + (std::size_t)i * 8;
      OutPlane o;
      o.id = tr.objects[(std::size_t)i].id;
      o.plane = recond[(std::size_t)i] >= 0
                    ? det_plane[(std::size_t)recond[(std::size_t)i]]
                    : trk[(std::size_t)i];
      o.logit = hd[4];
      o.prob = 1.0f / (1.0f + std::exp(-hd[4]));
      o.det_score = tr.objects[(std::size_t)i].det_score;
      outs.push_back(std::move(o));
    }
    for (std::size_t j = 0; j < newd.size(); ++j) {
      OutPlane o;
      o.id = tr.next_id + (int)j;
      o.plane = det_plane[(std::size_t)newd[j]];
      fill_holes_(o.plane.data(), 16);
      // A new object has no tracker score yet: its detection's.
      o.det_score = o.prob = det_prob[(std::size_t)newd[j]];
      o.logit = std::log(o.prob / std::max(1.0f - o.prob, 1e-12f));
      outs.push_back(std::move(o));
    }
    float* opp = static_cast<float*>(t.op.contents());
    for (std::size_t k = 0; k < outs.size(); ++k) {
      std::memcpy(opp + k * P, outs[k].plane.data(), (std::size_t)P * 4);
    }
    if (text->probe != nullptr) {
      TextProbe& tp = *text->probe;
      tp.lr_ids.clear();
      tp.lowres.clear();
      for (const OutPlane& o : outs) {
        tp.lr_ids.push_back(o.id);
        tp.lowres.insert(tp.lowres.end(), o.plane.begin(), o.plane.end());
      }
      tp.det_scores = det_prob;
    }
  }

  // ---- phase B: pointers, memories, the masks ----
  const int nn = (int)newd.size();
  std::vector<TrackMemory> recs((std::size_t)(n + nn));
  for (int i = 0; i < n + nn; ++i) {
    TrackMemory& m = recs[(std::size_t)i];
    m.frame = f;
    m.mem = _mc->make_shared_buffer((std::size_t)kTok * kMemDim * 2);
    m.ptr = _mc->make_shared_buffer(256 * 4);
    if (m.mem.empty() || m.ptr.empty()) {
      if (err != nullptr) { *err = "sam3: out of memory for a memory"; }
      return false;
    }
    if (i < n && !picks[(std::size_t)i].present) {
      std::memcpy(m.ptr.contents(), host(t.no_obj_ptr), 256 * 4);
    }
  }
  {
    ComputeEncoder enc = _stream.begin_compute();
    for (int i = 0; i < n; ++i) {
      const Pick& pk = picks[(std::size_t)i];
      TrackMemory& m = recs[(std::size_t)i];
      const bool remember = tr.remember || text != nullptr;
      if (pk.present && remember) {
        head3(enc, t.mtok, ((std::size_t)i * 4 + pk.tok) * 512, t.ptr_w,
              t.ptr_b, 256, m.ptr, 0);
      }
      const std::size_t mo = (std::size_t)i * kMPix * 4 * 4;
      if (!remember) {
        // No later frame reads it: no memory.
      } else if (text != nullptr &&
                 (!rerun || recond[(std::size_t)i] >= 0)) {
        // The step's own mask (filled, suppressed, reconditioned),
        // resized straight to 1152, sigmoid.
        enc.set_function(t.fn_mem288);
        enc.set_buffer(0, t.hp, (std::size_t)i * kMPix * 4);
        enc.set_buffer(1, t.mm, 0);
        enc.dispatch({(unsigned)kMem, (unsigned)kMem, 1}, {16, 16, 1});
        mem_chain(enc, mem_present[(std::size_t)i] != 0, m.mem);
      } else {
        // The decoder's mask (a text frame with new objects runs the
        // tracker again with mask inputs: binarized).
        enc.set_function(t.fn_mem_mask);
        enc.set_buffer(0, t.mlog, mo);
        enc.set_buffer(1, t.mm, 0);
        enc.set_constant(2, pk.mask);
        enc.set_constant(3, pk.present ? 0 : 1);
        enc.set_constant(4, any_prompted || rerun ? 1 : 0);
        enc.dispatch({(unsigned)kMem, (unsigned)kMem, 1}, {16, 16, 1});
        mem_chain(enc, pk.present, m.mem);
      }
      if (text == nullptr && h > 0 && w > 0) {
        enc.set_function(t.fn_track_out);
        enc.set_buffer(0, t.mlog, mo);
        enc.set_buffer(1, t.planes, 0);
        enc.set_constant(2, pk.mask);
        enc.set_constant(3, pk.present ? 0 : 1);
        enc.set_constant(4, h);
        enc.set_constant(5, w);
        enc.set_constant(6, i);
        enc.dispatch({(unsigned)w, (unsigned)h, 1}, {16, 16, 1});
      }
    }
    // New objects: their mask input through the prompt encoder's mask
    // embedding into the decoder (no memory), and into their memory.
    for (int j = 0; j < nn; ++j) {
      const int slot = n + j;
      const std::size_t bo = (std::size_t)slot * kMPix * 4;
      enc.set_function(t.fn_mask_ds);
      enc.set_buffer(0, t.hb, bo);
      enc.set_buffer(1, t.mds_w, 0);
      enc.set_buffer(2, t.mds_b, 0);
      enc.set_buffer(3, t.ds252, 0);
      enc.dispatch({252, 252, 1}, {16, 16, 1});
      enc.set_function(t.fn_me_a);
      enc.set_buffer(0, t.ds252, 0);
      enc.set_buffer(1, t.me_w1, 0);
      enc.set_buffer(2, t.me_b1, 0);
      enc.set_buffer(3, t.me_l1w, 0);
      enc.set_buffer(4, t.me_l1b, 0);
      enc.set_buffer(5, t.me_w2, 0);
      enc.set_buffer(6, t.me_b2, 0);
      enc.set_buffer(7, t.me_l2w, 0);
      enc.set_buffer(8, t.me_l2b, 0);
      enc.set_buffer(9, t.h16, 0);
      enc.dispatch({(unsigned)kGrid, (unsigned)kGrid, 1}, {8, 8, 1});
      enc.set_function(t.fn_me_b);
      enc.set_buffer(0, t.h16, 0);
      enc.set_buffer(1, t.me_w3, 0);
      enc.set_buffer(2, t.me_b3, 0);
      enc.set_buffer(3, t.t2, 0);
      enc.set_buffer(4, t.K32, 0);
      enc.dispatch({256, (unsigned)kTok, 1}, {64, 4, 1});
      decode(enc, slot);
      enc.set_function(t.fn_mask_in_mem);
      enc.set_buffer(0, t.hb, bo);
      enc.set_buffer(1, t.mm, 0);
      enc.dispatch({(unsigned)kMem, (unsigned)kMem, 1}, {16, 16, 1});
      mem_chain(enc, new_present[(std::size_t)j] != 0,
                recs[(std::size_t)slot].mem);
    }
    if (text != nullptr && !outs.empty() && h > 0 && w > 0) {
      enc.set_function(t.fn_plane_out);
      enc.set_buffer(0, t.op, 0);
      enc.set_buffer(1, t.planes, 0);
      enc.set_constant(2, h);
      enc.set_constant(3, w);
      enc.dispatch({(unsigned)w, (unsigned)h, (unsigned)outs.size()},
                   {16, 16, 1});
    }
  }
  if (!commit_("a tracked frame's memories", err)) { return false; }
  prof.host("memories");
  if (text == nullptr && masks != nullptr && h > 0 && w > 0) {
    const std::size_t pl = (std::size_t)h * w;
    masks->assign(host(t.planes), host(t.planes) + (std::size_t)n * pl);
  }
  // New objects: their pointers, from the decoder's best of the three
  // masks (its object score and the mask input both saying present).
  if (nn > 0) {
    {
    ComputeEncoder enc = _stream.begin_compute();
    for (int j = 0; j < nn; ++j) {
      const int slot = n + j;
      const float* hd = host(t.heads) + (std::size_t)slot * 8;
      int best = 1;
      for (int k = 2; k < 4; ++k) {
        if (hd[k] > hd[best]) { best = k; }
      }
      TrackMemory& m = recs[(std::size_t)slot];
      if (hd[4] > 0.0f && new_present[(std::size_t)j]) {
        head3(enc, t.mtok, ((std::size_t)slot * 4 + best) * 512, t.ptr_w,
              t.ptr_b, 256, m.ptr, 0);
      } else {
        std::memcpy(m.ptr.contents(), host(t.no_obj_ptr), 256 * 4);
      }
    }
    }
    if (!commit_("the new objects' pointers", err)) { return false; }
  }
  // The outputs: masks at the picture's size, the empty ones left out,
  // each pixel to the most probable object covering it.
  if (text != nullptr) {
    const std::size_t pl = (std::size_t)std::max(h, 0) * std::max(w, 0);
    std::vector<std::size_t> kept;
    for (std::size_t k = 0; k < outs.size() && pl > 0; ++k) {
      const float* pk = host(t.planes) + k * pl;
      bool any = false;
      for (std::size_t q = 0; q < pl && !any; ++q) { any = pk[q] > 0.0f; }
      if (any) { kept.push_back(k); }
    }
    out->clear();
    if (masks != nullptr) { masks->assign(kept.size() * pl, 0.0f); }
    for (std::size_t r = 0; r < kept.size(); ++r) {
      const OutPlane& o = outs[kept[r]];
      const float* pk = host(t.planes) + kept[r] * pl;
      Tracked tk;
      tk.id = o.id;
      tk.score = o.logit;
      tk.det_score = o.det_score;
      tk.prob = o.prob;
      int x1 = w, y1 = h, x2 = 0, y2 = 0;
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          if (pk[(std::size_t)y * w + x] > 0.0f) {
            x1 = std::min(x1, x);
            y1 = std::min(y1, y);
            x2 = std::max(x2, x + 1);
            y2 = std::max(y2, y + 1);
          }
        }
      }
      tk.x1 = x1;
      tk.y1 = y1;
      tk.x2 = x2;
      tk.y2 = y2;
      out->push_back(tk);
    }
    // Non-overlap (the processor's, two objects or more): a pixel to the
    // first of the highest tracker probabilities among the objects
    // covering it, kept only where that probability is above 0.
    if (masks != nullptr) {
      const bool one = kept.size() == 1;
      for (std::size_t q = 0; q < pl; ++q) {
        int best = -1;
        float bp = 0.0f;
        for (std::size_t r = 0; r < kept.size(); ++r) {
          const float v = host(t.planes)[kept[r] * pl + q] > 0.0f
                              ? outs[kept[r]].prob
                              : 0.0f;
          if (best < 0 || v > bp) {
            best = (int)r;
            bp = v;
          }
        }
        if (one) {
          (*masks)[q] = host(t.planes)[kept[0] * pl + q] > 0.0f ? 1.f : 0.f;
        } else if (best >= 0 && bp > 0.0f) {
          (*masks)[(std::size_t)best * pl + q] = 1.0f;
        }
      }
    }
  }

  // ---- the probe ----
  if (probe != nullptr) {
    auto h16 = [](const SharedBuffer& b, std::size_t off, std::size_t cnt,
                  std::vector<float>* o) {
      const auto* p = reinterpret_cast<const std::uint16_t*>(
                          static_cast<const char*>(b.contents()) + off);
      const std::size_t at = o->size();
      o->resize(at + cnt);
      for (std::size_t k = 0; k < cnt; ++k) {
        (*o)[at + k] = relayvsr::from_f16(p[k]);
      }
    };
    // [side^2, C] -> [C, side, side]
    auto chw = [&](const SharedBuffer& b, int side, int C,
                   std::vector<float>* o) {
      std::vector<float> v;
      h16(b, 0, (std::size_t)side * side * C, &v);
      o->assign(v.size(), 0.0f);
      for (std::size_t px = 0; px < (std::size_t)side * side; ++px) {
        for (int c = 0; c < C; ++c) {
          (*o)[(std::size_t)c * side * side + px] = v[px * C + c];
        }
      }
    };
    chw(t.f0, kMS, 32, &probe->neck[0]);
    chw(t.f1, kS1, 64, &probe->neck[1]);
    chw(t.t2, kGrid, 256, &probe->neck[2]);
    for (int i = 0; i < n; ++i) {
      const float* ml = host(t.mlog) + (std::size_t)i * kMPix * 4;
      const float* hd = host(t.heads) + (std::size_t)i * 8;
      const Pick& pk = picks[(std::size_t)i];
      if (prompt_of[(std::size_t)i] != nullptr) {
        for (int k = 0; k < 4; ++k) {
          for (int px = 0; px < kMPix; ++px) {
            probe->dec_masks.push_back(ml[(std::size_t)px * 4 + k]);
          }
          probe->dec_iou.push_back(1.0f / (1.0f + std::exp(-hd[k])));
        }
        probe->dec_obj.push_back(hd[4]);
      } else {
        h16(probe_pix[(std::size_t)i], 0, (std::size_t)kTok * 256,
            &probe->memattn);
      }
      const float* pv = host(recs[(std::size_t)i].ptr);
      probe->ptr.insert(probe->ptr.end(), pv, pv + 256);
      h16(recs[(std::size_t)i].mem, 0, (std::size_t)kTok * kMemDim,
          &probe->mem);
      for (int px = 0; px < kMPix; ++px) {
        probe->masks.push_back(pk.present ? ml[(std::size_t)px * 4 + pk.mask]
                                          : kNoObj);
      }
      probe->scores.push_back(hd[4]);
    }
  }

  // ---- keep the memories ----
  for (int i = 0; i < n; ++i) {
    TrackObject& ob = tr.objects[(std::size_t)i];
    if (prompt_of[(std::size_t)i] != nullptr || recond[(std::size_t)i] >= 0) {
      ob.cond.push_back(std::move(recs[(std::size_t)i]));
      if ((int)ob.cond.size() > kMaxCond) { ob.cond.erase(ob.cond.begin()); }
    } else {
      ob.recent.push_back(std::move(recs[(std::size_t)i]));
    }
    const int nf = f + 1;   // the next frame
    ob.recent.erase(std::remove_if(ob.recent.begin(), ob.recent.end(),
                                   [&](const TrackMemory& m) {
                                     return nf - m.frame > kRecentPtr;
                                   }),
                    ob.recent.end());
    for (TrackMemory& m : ob.recent) {
      if (nf - m.frame > kRecentMem) { m.mem = SharedBuffer{}; }
    }
    std::vector<TrackMemory*> conds;
    for (TrackMemory& m : ob.cond) { conds.push_back(&m); }
    std::sort(conds.begin(), conds.end(),
              [](const TrackMemory* a, const TrackMemory* b) {
                return a->frame > b->frame;
              });
    for (std::size_t c = kCondMem; c < conds.size(); ++c) {
      if (nf - conds[c]->frame > kRecentMem) { conds[c]->mem = SharedBuffer{}; }
    }
  }
  // A text-tracked frame's new objects, prompted here by their masks.
  for (int j = 0; j < nn; ++j) {
    TrackObject ob;
    ob.id = tr.next_id++;
    ob.det_score = det_prob[(std::size_t)newd[(std::size_t)j]];
    ob.cond.push_back(std::move(recs[(std::size_t)(n + j)]));
    tr.objects.push_back(std::move(ob));
  }
  ++tr.next;
  prof.host("host-bookkeeping");
  prof.report(_mc, fmt("{} object(s)", n)());
  return true;
}

// ---- the public calls -----------------------------------------------------

std::uint64_t
MetalSam3::trk_scratch_held_() const
{
  return _trk->scratch_bytes;
}

void
MetalSam3::trk_release_()
{
  Tracker& t = *_trk;
  for (SharedBuffer* b :
       {&t.t0, &t.t1, &t.t2, &t.f0, &t.f1, &t.x32, &t.n16, &t.q, &t.k, &t.v,
        &t.o, &t.o2, &t.hid, &t.pix, &t.mem, &t.kin, &t.mk, &t.mv, &t.K32,
        &t.kh, &t.kpe, &t.iq, &t.ik, &t.iv, &t.io, &t.Q32, &t.qh, &t.qpe,
        &t.tq, &t.tk, &t.tv, &t.to, &t.tt, &t.th, &t.tok32, &t.tokh, &t.u1,
        &t.u1d, &t.u2, &t.u2d, &t.sl1, &t.sl2, &t.hyp, &t.mlog, &t.heads,
        &t.counts, &t.mtok, &t.mm, &t.d1, &t.d2, &t.d3, &t.d4, &t.fp, &t.mp,
        &t.planes, &t.pmem, &t.pkin, &t.hp, &t.hb, &t.op, &t.ds252,
        &t.h16}) {
    *b = SharedBuffer{};
  }
  t.cap_obj = t.cap_h = t.cap_w = 0;
  t.scratch_bytes = 0;
}

bool
MetalSam3::track(Track& tr, const std::uint8_t* rgb, int w, int h,
                 std::size_t row,
                 const std::vector<std::pair<int, ObjectPrompt>>& prompts,
                 std::vector<Tracked>* out, std::vector<float>* masks,
                 std::string* err)
{
  if (!_trk) {
    if (err != nullptr) { *err = "sam3: the tracker is not loaded"; }
    return false;
  }
  if (w <= 0 || h <= 0) {
    if (err != nullptr) { *err = "sam3: an empty frame"; }
    return false;
  }
  if (!ensure_scratch_(1, h, w, err)) { return false; }
  const auto t0 = std::chrono::steady_clock::now();
  resize_1008(rgb, w, h, row, static_cast<std::uint8_t*>(_s->src.contents()));
  if (std::getenv("VPIPE_SAM3_PROFILE") != nullptr) {
    std::fprintf(stderr, "SAM 3 profile: resize_1008 %.1f ms (host)\n",
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count());
  }
  // The processor's coordinates: the picture's pixels scaled to 1008, a
  // box as two corners labelled 2 and 3 ahead of the points.
  const float sx = (float)kIn / (float)w, sy = (float)kIn / (float)h;
  std::vector<std::pair<int, RawPrompt>> raw;
  for (const auto& [id, p] : prompts) {
    RawPrompt rp;
    if (p.has_box) {
      rp.push_back({p.box.x1 * sx, p.box.y1 * sy, 2.0f});
      rp.push_back({p.box.x2 * sx, p.box.y2 * sy, 3.0f});
    }
    for (const Point& pt : p.points) {
      rp.push_back({pt.x * sx, pt.y * sy, pt.positive ? 1.0f : 0.0f});
    }
    raw.emplace_back(id, std::move(rp));
  }
  from_rgb_ = true;
  const bool ok = track_frame_(tr, raw, h, w, out, masks, nullptr, err);
  from_rgb_ = false;
  return ok;
}

bool
MetalSam3::track_probe(Track& tr, const float* pixel_values,
                       const std::vector<std::pair<int, RawPrompt>>& prompts,
                       TrackProbe* out, std::string* err)
{
  if (!_trk) {
    if (err != nullptr) { *err = "sam3: the tracker is not loaded"; }
    return false;
  }
  if (!ensure_scratch_(1, 1, 1, err)) { return false; }
  std::memcpy(_s->pv.contents(), pixel_values,
              (std::size_t)3 * kIn * kIn * 4);
  std::vector<Tracked> res;
  return track_frame_(tr, prompts, 0, 0, &res, nullptr, out, err);
}

bool
MetalSam3::track_text_probe(Track& tr, const float* pixel_values, int w,
                            int h, const std::string& prompt,
                            int max_objects, std::vector<Tracked>* out,
                            std::vector<float>* masks, TextProbe* probe,
                            std::string* err)
{
  if (!_trk) {
    if (err != nullptr) { *err = "sam3: the tracker is not loaded"; }
    return false;
  }
  if (prompt.empty()) {
    if (err != nullptr) { *err = "sam3: text tracking without a prompt"; }
    return false;
  }
  if (!ensure_scratch_(1, std::max(h, 1), std::max(w, 1), err)) {
    return false;
  }
  if (pixel_values != nullptr) {
    std::memcpy(_s->pv.contents(), pixel_values,
                (std::size_t)3 * kIn * kIn * 4);
  }
  std::int32_t ids[kText], am[kText];
  _tok->encode(prompt, ids, am);
  std::memcpy(_s->ids.contents(), ids, sizeof(ids));
  TextStep ts;
  ts.valid = (int)std::accumulate(am, am + kText, 0);
  ts.cap = std::max(max_objects, 1);
  ts.probe = probe;
  return track_frame_(tr, {}, h, w, out, masks, nullptr, err, &ts);
}

bool
MetalSam3::track_text(Track& tr, const std::uint8_t* rgb, int w, int h,
                      std::size_t row, const std::string& prompt,
                      int max_objects, std::vector<Tracked>* out,
                      std::vector<float>* masks, std::string* err)
{
  if (w <= 0 || h <= 0) {
    if (err != nullptr) { *err = "sam3: an empty frame"; }
    return false;
  }
  if (!_trk) {
    if (err != nullptr) { *err = "sam3: the tracker is not loaded"; }
    return false;
  }
  if (!ensure_scratch_(1, h, w, err)) { return false; }
  resize_1008(rgb, w, h, row, static_cast<std::uint8_t*>(_s->src.contents()));
  from_rgb_ = true;
  const bool ok = track_text_probe(tr, nullptr, w, h, prompt, max_objects,
                                   out, masks, nullptr, err);
  from_rgb_ = false;
  return ok;
}

}  // namespace genai
}  // namespace vpipe
