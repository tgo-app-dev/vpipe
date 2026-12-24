// SAM 3's internals shared by its two sources (metal-sam3.cc, the
// detector; metal-sam3-tracker.cc, the tracker): constants, helpers and
// the detector's scratch. Not installed.
#ifndef VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_IMPL_H
#define VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_IMPL_H

#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/sam3/metal-sam3.h"

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {
namespace sam3_impl {

constexpr const char* kKey = "sam3/";
constexpr const char* kP = "detector_model.";
constexpr int kD = 1024;       // the ViT's width
constexpr int kF = 4736;       // its MLP
constexpr int kLayers = 32;
constexpr int kTD = 1024;      // the text tower's width
constexpr int kTF = 4096;
constexpr int kTLayers = 24;
constexpr int kH = 256;        // the DETR width
constexpr int kHF = 2048;
constexpr int kPatchK = 640;   // 3 x 14 x 14 = 588, padded
constexpr int kPix = MetalSam3::kMaskSide * MetalSam3::kMaskSide;
constexpr int kTok = MetalSam3::kTok;
constexpr int kQ = MetalSam3::kQueries;
constexpr int kPR = MetalSam3::kPromptRows;

// The steel flash-attention parameter block, as attn_steel.metal reads it.
struct SteelAttnParams {
  int B, H, D, qL, kL, gqa_factor;
  float scale;
  int NQ, NK;
  int NQ_aligned, NK_aligned;
  int qL_rem, kL_rem, qL_off;
  std::int64_t Q_strides[3], K_strides[3], V_strides[3], O_strides[3];
};

// A device buffer's footprint: whole 16 KB pages.
inline std::uint64_t
dev_bytes_(std::uint64_t b)
{
  return b == 0 ? 0 : (b + 16383u) / 16384u * 16384u;
}

// A checkpoint tensor (`name` whole) as f32, a derived entry.
metal_compute::SharedBuffer f32_(WeightSet& ws,
                                 metal_compute::MetalCompute* mc,
                                 const std::string& name);
// A [N, K] linear's weight as f16 (K zero-padded to pad_k).
metal_compute::SharedBuffer dense_(WeightSet& ws,
                                   metal_compute::MetalCompute* mc,
                                   const std::string& name, int N, int K,
                                   int pad_k = 0);
// A ConvTranspose2d(k2, s2) [Cin, Cout, 2, 2] as the GEMM weight
// [4 Cout, Cin], rows (a, b, co).
metal_compute::SharedBuffer deconv_(WeightSet& ws,
                                    metal_compute::MetalCompute* mc,
                                    const std::string& name, int Cin,
                                    int Cout);
// The 72 x 72 level's sine position embedding, f32 [5184, 256].
std::vector<float> sine72_();

}  // namespace sam3_impl

struct MetalSam3::Scratch {
  int masks = 0, h = 0, w = 0;
  metal_compute::SharedBuffer src, pv, rows, x, n, qkv, att, hid, y, vit, ta, tb, fpn0,
      fpn1, fpn2, tx, tn, tqkv, tatt, thid, ty, text, ids, ex, en, exp, eq,
      ek, ev, eo, ey, ck, cv, enc, kin, vk, vv, h_, h16, hq, qpos, sine, dq,
      dk, dv, datt, dhid, ref, refh, delta, on, onh, rpbx, rpby, pres, p32,
      pq, pt, logits, mx, mlog, stats, gnp, picks, out, prompt, gx, gn,
      gln, groi, gbox, gxy, glab, gposin, gdir, gpos, gpool;
};

}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_SAM3_METAL_SAM3_IMPL_H
