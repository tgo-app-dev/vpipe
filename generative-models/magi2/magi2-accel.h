#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_ACCEL_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_ACCEL_H

// INTERNAL to generative-models/magi2/: what the preview DiT and the
// refiner share of their acceleration -- the int8 GEMM tiers over their
// block projections, the GEMM routes those fall back to, and the
// SageAttention switch. Not installed, not exported.
//
// THE INT8 TIERS are the image DiTs' (shared/i8-gemm.h), matrix cores
// only: -1 off, 0 accurate (the bf16 weight quantized per call, groups of
// 64, K >= 1024 and >= 1024 rows), 1 fast (held int8 at a coarse rotated
// group), 2 token (held int8 a weight row x a token, K rotated in blocks of
// 256), 3 token_plain (the same unrotated). What they take is every block
// projection a model runs through Gemms::proj -- q|k|v, the attention's
// output projection, the MLPs and the preview's split / merge / shared
// experts. What they leave in bf16: the per-head gate (24 or 32 outputs a
// row, too narrow to gain), the f32 embedders, routers and heads, and the
// preview's ROUTED experts, which run their own grouped kernel.
//
// SAGEATTENTION (shared/metal-sage-attention.h) runs inside the matrix-core
// flash kernel both models dispatch on an M5: the int8 QK, and with
// `sage_pv8` the P*V too -- over the preview's sinks and the refiner's
// block-sparse window alike.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-encoder.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/fp8-expand.h"
#include "generative-models/shared/fp8-layout.h"
#include "generative-models/shared/sage-attention.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace vpipe {
class FlexData;
namespace genai {

class GpuFlopsTally;
class I8GemmContext;
class MetalLlamaWeights;
class TpChannel;
struct TpShare;
class WeightSet;

namespace magi2 {

// ---- the int8 tiers ------------------------------------------------------

// The tier the graph asked for (the accel bag's i8_gemm and i8_gemm_tier):
// -1 when i8_gemm is off.
int asked_i8_tier(const FlexData* accel);
// ...as the engine runs it: -1 without matrix cores; VPIPE_I8_GEMM,
// VPIPE_I8_TIER and VPIPE_I8_TOKEN_ROT override, as everywhere.
int effective_i8_tier(int asked, bool matrix_cores);
// "off", "accurate", "fast", "token", "token_plain".
const char* tier_name(int tier);
// The group an [N, K] projection is HELD at on `tier` (fast or token), as
// I8GemmContext::fast_group picks it; 0 where the tier holds nothing or its
// layout does not take K -- that projection stays bf16.
int held_group(int K, int tier);
// What such a projection holds: its codes and scales, or its bf16 weight
// -- or, from a pack of `bits` (4 or 8, group 64) the tier does not hold,
// the pack.
std::uint64_t proj_bytes(int N, int K, int tier, int bits = 0);

// ---- SageAttention -------------------------------------------------------

// Whether a model asked for `cfg` runs SageAttention on a box with or
// without matrix cores: the matrix-core attention is its only kernel
// (VPIPE_MAGI2_NO_NAX_ATTN=1 keeps the steel one, and Sage with it off),
// and VPIPE_NO_SAGE_ATTN turns it off everywhere.
bool sage_runs(const sage::Config& cfg, bool matrix_cores);
// Whether its P*V runs in int8 at sampling step `step` (-1: unknown, every
// step): sage_pv8 from sage_pv8_from_step on (-1 there: every step).
bool sage_pv8_at(const sage::Config& cfg, int step);

// ---- one block projection -------------------------------------------------

// ---- model-quantize packs --------------------------------------------------

// A MODEL-QUANTIZE PACK of a tensor: its affine codes under the tensor's
// own name (U32 [..., cols * bits / 32], a row's values a little-endian
// bit stream, as MLX packs them), its bf16 scales and biases [...,
// cols / group] under pack_part(name, "scales" / "biases") -- `.weight`
// replaced for a linear, appended for an N-D stack (the routed experts).
// Quantized along the LAST axis; each value scale * code + bias.
std::string pack_part(const std::string& name, const char* part);
//
// A COMFYUI-QUANTIZED tensor (a `.comfy_quant` record beside it -- the
// community packs of MAGI-2: int8 ConvRot, ConvRot W4A4, W4A8, NVFP4;
// shared/fp8-layout.h reads each) is the other kind: `comfy` set, `f8`
// how it is stored, `bits` 8 (int8) or 4 (the nibble formats), `group` 0.
// Kept as stored and widened per call (shared/fp8-expand.h's Expander),
// or converted into the held layout on a tier that holds one.
struct PackInfo {
  int bits = 0;                   // 0: the tensor is not a pack
  int group = 0;
  std::uint64_t bytes = 0;        // every part as stored
  bool comfy = false;
  fp8::Weight f8;
};
// What an [m x N, K] stacked projection holds at `tier`: the held layout
// where the tier holds one at K, else a pack or ComfyUI tensor as stored
// (`pk`), else bf16.
std::uint64_t stack_bytes(int m, int N, int K, int tier,
                          const PackInfo& pk);
// A tensor's last axis as a model reads it: a pack's at its group of 64
// (pack_of checks the rest at load), else as stored. 0 if missing.
std::int64_t logical_cols(const MetalLlamaWeights& src,
                          const std::string& name);
// `name`'s pack at `cols` logical columns. False with `err` for a pack
// this port cannot run: bits other than 4 or 8, a group other than 64,
// scales or biases missing, not bf16, or not the codes' shape; true with
// bits 0 for a tensor that is not a pack.
bool pack_of(const MetalLlamaWeights& src, const std::string& name,
             std::int64_t cols, PackInfo* out, std::string* err);

// One [N, K] projection as a model holds it: a bf16 weight (a window into
// the checkpoint's tensor, which stacks a per-modality layer's three), or
// -- on a tier that holds the layout and a K it takes -- its int8 codes
// [N, K] and scales at group `gc`, or a MODEL-QUANTIZE PACK kept as stored
// (codes `q`, bf16 scales / biases [N, K / 64]), widened to bf16 per call.
struct Proj {
  metal_compute::SharedBuffer w;
  metal_compute::SharedBuffer codes, scales;
  int gc = 0;                     // 0: not the int8 layout
  metal_compute::SharedBuffer q, qs, qb;
  int bits = 0;                   // 0: not a pack
  int n = 0, k = 0;
  // A ComfyUI-quantized slab kept as stored (PackInfo::comfy): its codes
  // `q`, its scale `qs` (f32, a row's or one), its relative / block scales
  // `qb` (W4A8, NVFP4) and the codebook; how they read (f8's fields).
  bool comfy = false;
  fp8::Weight f8;
  metal_compute::SharedBuffer qcb;
  // False: never the int8 route, whatever the tier -- held as stored (bf16,
  // or a pack widened per call) and run dense. MAGI-2's split_linear: its
  // output is what the router picks experts from, and an int8 activation
  // there moves the picks (load_stacked / load_cut's `i8`).
  bool i8 = true;
  // A later slab of a ComfyUI stack whose one scale / codebook it shares
  // with the first: not counted again in bytes().
  bool shares = false;
  bool held() const noexcept { return gc != 0; }
  bool packed() const noexcept { return bits != 0 && gc == 0; }
  bool valid() const noexcept
  {
    return n > 0 && k > 0 &&
           (held()     ? !codes.empty() && !scales.empty()
            : packed() ? !q.empty() && !qs.empty() && (comfy || !qb.empty())
                       : !w.empty());
  }
  std::uint64_t bytes() const noexcept
  {
    return held()     ? codes.byte_size() + scales.byte_size()
           : packed() ? q.byte_size() + qb.byte_size() +
                            (shares && !f8.per_row ? 0 : qs.byte_size()) +
                            (shares ? 0 : qcb.byte_size())
                      : w.byte_size();
  }
};

// The GEMM routes of one bf16 model.
class Gemms {
 public:
  Gemms();
  ~Gemms();
  Gemms(const Gemms&) = delete;
  Gemms& operator=(const Gemms&) = delete;

  // The dense kernels: matmul2d on matrix cores (VPIPE_MAGI2_NO_MMA2=1
  // keeps the steel tiles), the steel tiles otherwise. False with `err`
  // when a kernel this port cannot run without is missing.
  bool load(metal_compute::MetalCompute* mc, std::string* err);
  bool matrix_cores() const noexcept { return _mma; }

  // The model's tally for the achieved-FLOP/s meter (shared/dit-flops.h):
  // every dense() and proj() adds its 2MNK to it as it is encoded --
  // once, whichever route runs it and however many row bands. Null: none.
  void set_flops(GpuFlopsTally* t) noexcept { _flops = t; }

  // The int8 tier, settled BEFORE the first load_stacked: a tier that
  // holds the layout converts each projection as it loads. `tier` is
  // effective_i8_tier's answer; false (tier -1 here) where the context
  // declines -- no matrix cores, or its kernels missing.
  bool set_i8(int tier, bool autotune);
  int i8_tier() const noexcept { return _i8_tier; }

  // A [m * N, K] bf16 tensor -- a per-modality layer's three stacked, or
  // one -- as its m projections: windows into the cached tensor, or on a
  // holding tier the layout, converted once into a derived entry of the
  // set (the bf16 read uncached and dropped) under `key`. A PACK (pack_of)
  // likewise: converted into the held layout where the tier holds one and
  // takes its width, else windows into its cached codes, scales and
  // biases, widened per call (into one scratch, made here at the widest
  // pack's [N, K] bf16 -- pack_scratch_bytes). False with `err`.
  // `i8` false: the projection never takes the int8 route (Proj::i8).
  bool load_stacked(WeightSet& ws, const std::string& name, int m, int N,
                    int K, const std::string& key, std::vector<Proj>* out,
                    std::string* err, bool i8 = true);
  // The widening scratch the packs kept as stored need: their widest [N, K]
  // at bf16 (0: none).
  std::uint64_t pack_scratch_bytes() const noexcept { return _wdeq_need; }
  // A RANK'S SHARE of the same tensor (tensor parallel): of each slab, its
  // `rows` [first, end) of N in order -- an output cut -- and of every
  // row its columns [c0, c1) of K (c1 0: all) -- an input cut. Read
  // UNCACHED into buffers of the model's own (only the rows of a row cut
  // are read; a column cut reads the tensor and drops it), never into the
  // set's cache: the whole tensor is what a rank must not hold. On a
  // holding tier the share's own layout, converted from the cut. False
  // with `err`.
  bool load_cut(WeightSet& ws, const std::string& name, int m, int N, int K,
                const std::vector<std::pair<int, int>>& rows, int c0, int c1,
                std::vector<Proj>* out, std::string* err, bool i8 = true);

  // THE 16-BIT ROWS (accel::kI8GemmAllRows false, the default). A
  // sequence whose prompt and soundtrack rows sit beside the picture's
  // runs those rows' projections in 16 bits and the picture's in int8:
  // proj_rows' rows [r16, M) take the dense route on the projection's
  // 16-bit weight -- the checkpoint's bf16 where it is held (the accurate
  // tier), else the held layout widened back to bf16 (its weight's
  // rounding stays, the activation's quantization goes). Settled BEFORE
  // the first load: on a holding tier the widening scratch is then made at
  // load, at the widest held projection (pack_scratch_bytes counts it).
  void set_keep16(bool on) noexcept { _keep16 = on; }
  bool keep16() const noexcept { return _keep16; }

  // y[M, N] = x[M, K] W[N, K]^T, bf16, byte offsets -- matmul2d from 64
  // rows on matrix cores, else the steel tiles, in row bands that keep each
  // operand under 2^30 elements (matmul2d's 2 GB line; the steel kernel's
  // int indices).
  // `bias` [N], where given: added in f32 before the one rounding, on
  // both routes (matmul2d's _bias tiles -- n128 to K 6144, n128x256 past
  // it: no tn2 twin -- the steel tiles' has_bias), where fused_bias();
  // without it, nothing is added.
  void dense(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x, std::size_t x_off,
             const metal_compute::SharedBuffer& w, std::size_t w_off,
             const metal_compute::SharedBuffer& y, std::size_t y_off, int M,
             int N, int K,
             const metal_compute::SharedBuffer* bias = nullptr) const;
  // dense() takes a bias on every route (the matmul2d _bias tiles loaded,
  // or no matrix-core route): false, a caller adds its own.
  bool fused_bias() const noexcept { return !_mma || _mma_bias; }
  // ...through the projection's route: a held layout's tier GEMM, the
  // accurate tier's per-call quantization where it takes the shape, else
  // dense -- in the same row bands.
  void proj(metal_compute::ComputeEncoder& enc,
            const metal_compute::SharedBuffer& x, std::size_t x_off,
            const Proj& p, const metal_compute::SharedBuffer& y,
            std::size_t y_off, int M) const;
  // ...rows [0, r16) through proj()'s route, rows [r16, M) in 16 bits
  // (proj16). r16 >= M: proj().
  void proj_rows(metal_compute::ComputeEncoder& enc,
                 const metal_compute::SharedBuffer& x, std::size_t x_off,
                 const Proj& p, const metal_compute::SharedBuffer& y,
                 std::size_t y_off, int M, int r16) const;
  // ...every row in 16 bits: dense on the bf16 weight, a pack widened or
  // a held layout widened back first (into the one scratch).
  void proj16(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& x, std::size_t x_off,
              const Proj& p, const metal_compute::SharedBuffer& y,
              std::size_t y_off, int M) const;

  // THE ACTIVATION QUANTIZED BY THE CALLER (a norm or a gate fused into
  // the quantizer). A held projection's activation layout: its group
  // (Proj::gc -- I8GemmContext::kTokenGroup, or the fast tier's 256 / 512
  // / 1024) and whether it is rotated (the fast tier always; the token
  // tier unless token_plain). act_scratch hands out the context's
  // activation codes [M, K] and scales for M rows at that group -- a
  // caller writes them -- and proj_quantized then runs the held GEMM over
  // them (false, nothing encoded, where M, K or the group are not the
  // ones handed out, or the tier declines the shape).
  bool act_rotated(int gc) const noexcept;
  bool act_scratch(int M, int K, int gc, metal_compute::SharedBuffer* xq,
                   metal_compute::SharedBuffer* as) const;
  // Whether proj_quantized takes p over M rows (the GEMM's own limits).
  bool quantized_accepts(const Proj& p, int M) const noexcept;
  bool proj_quantized(metal_compute::ComputeEncoder& enc, const Proj& p,
                      const metal_compute::SharedBuffer& y,
                      std::size_t y_off, int M) const;

  // At the top of a forward, with no encoder open: the accurate tier's
  // split-K tuning of the shapes it met (a no-op otherwise).
  void tune_pending();
  // ...and the int8 context's scratch at the forward's largest shapes (see
  // i8_scratch_bytes), made before anything is encoded: grown shape by
  // shape inside one command buffer, every smaller copy would stay alive
  // until it completes.
  struct Shape;
  bool reserve(int M, const std::vector<Shape>& projs);
  // The int8 context's grow-only scratch given back (between generations).
  void release_scratch();
  // GEMMs on the int8 route / dense, since load (engagement checks).
  long i8_gemms() const noexcept { return _n_i8; }
  long dense_gemms() const noexcept { return _n_dense; }
  // Packs widened per call, since load.
  long widened() const noexcept { return _n_widened; }

  // The rows a band of an [N, K] GEMM takes (see dense()).
  static int band_rows(int N, int K);
  // A projection's shape, and `rows` where it runs over fewer than M (an
  // MLP's chunk).
  struct Shape {
    int n = 0, k = 0;
    int rows = 0;               // 0: M
  };
  // What the int8 context holds at most in a forward whose projections
  // (`projs`, each [n, k]) run over up to M rows, at `tier`. A projection
  // runs the int8 route where the tier holds its layout or, held or not,
  // where the ACCURATE route takes its depth (k >= 1024). Held: the
  // activation's codes and scales at the widest k, over a band. Grown only
  // where some projection runs the accurate route: the widest such
  // weight's per-call codes, and -- where its tuner runs -- the tuner's
  // rows and the split-K planes (two f32 [rows, n] at the widest n, or
  // the context's whole 512 MB budget where one is 9216 deep or more).
  // Each buffer at the largest of the shapes, as reserve() makes it.
  static std::uint64_t i8_scratch_bytes(int tier, bool autotune, int M,
                                        const std::vector<Shape>& projs);

 private:
  // dense() without the count: proj()'s fallbacks, which proj() counted.
  void dense_(metal_compute::ComputeEncoder& enc,
              const metal_compute::SharedBuffer& x, std::size_t x_off,
              const metal_compute::SharedBuffer& w, std::size_t w_off,
              const metal_compute::SharedBuffer& y, std::size_t y_off, int M,
              int N, int K,
              const metal_compute::SharedBuffer* bias = nullptr) const;

  metal_compute::MetalCompute* _mc = nullptr;
  GpuFlopsTally* _flops = nullptr;
  bool _mma = false;
  bool _mma_bias = false;   // the matmul2d _bias tiles loaded
  std::unique_ptr<I8GemmContext> _i8;
  int _i8_tier = -1;
  // A pack's codes widened to bf16 into _wdeq (its [N, K]).
  bool widen_(metal_compute::ComputeEncoder& enc, const Proj& p) const;

  metal_compute::ComputeLibrary _lib_gemm, _lib_mma, _lib_dq;
  metal_compute::ComputeFunction _fn_dq4, _fn_dq8;
  // A ComfyUI-quantized tensor's widening (int8, W4A4 / W4A8, NVFP4).
  fp8::Expander _f8x;
  bool _f8x_ok = false;
  // A ComfyUI tensor's parts read (`cached`: the set's entries, kept; else
  // read uncached for a conversion) and widened whole into `dst`.
  bool comfy_parts_(WeightSet& ws, const std::string& name,
                    const PackInfo& pk, bool cached,
                    metal_compute::SharedBuffer* q,
                    metal_compute::SharedBuffer* s,
                    metal_compute::SharedBuffer* r,
                    metal_compute::SharedBuffer* cb, std::string* err);
  bool comfy_widen_(metal_compute::ComputeEncoder& enc,
                    const fp8::Weight& f8,
                    const metal_compute::SharedBuffer& q,
                    const metal_compute::SharedBuffer& s,
                    const metal_compute::SharedBuffer& r,
                    const metal_compute::SharedBuffer& cb,
                    const metal_compute::SharedBuffer& dst, int N,
                    int K) const;
  std::uint64_t _wdeq_need = 0;
  bool _keep16 = false;
  // The 16-bit rows' widening of a held layout, made at load (above).
  bool need_wdeq_(std::uint64_t bytes, std::string* err);
  metal_compute::ComputeFunction _fn_dgemm, _fn_dgemm_bn64, _fn_mma_n128,
      _fn_mma_deep, _fn_mma_tn2, _fn_mma_n128_b, _fn_mma_deep_b;
  // A held layout widened back to bf16, for a GEMM its tier declines
  // (none at this model's shapes: grown only if one does) -- and a pack's
  // per-call widening (made at load, at the widest).
  mutable metal_compute::SharedBuffer _wdeq;
  // A rank's cuts' GPU work (a pack widened, a share's layout built), one
  // stream for the load: a fresh queue's first commit costs 1-2 ms.
  std::optional<metal_compute::CommandStream> _cut_cs;
  metal_compute::CommandStream& cut_stream_();
  mutable long _n_i8 = 0, _n_dense = 0, _n_widened = 0;
};

// ---- the ranks run one checkpoint ---------------------------------------
//
// A split's ranks must run the same weights: MAGI-2's routes on its own
// split projection and router on every rank, so a compressed copy beside
// its original (or two fine-tunes of one shape) would pick other experts
// on each and sum a silent mix. A checkpoint's IDENTITY: a digest of
// every tensor's name, dtype and shape and of 64 bytes of each at three
// places (its start, middle and end).
std::uint64_t checkpoint_id(const MetalLlamaWeights& src);
// Whether a rank's share asks for it (tp_extra::kCheckpointId, stated
// alike to every rank where all list tensor-parallel-checkpoint-id/1).
bool tp_checks_checkpoint(const TpShare& share);
// ...exchanged as a generation's first exchange (`seq`), before its
// first partial: false, with `err` naming both, where any rank's differs.
// Sent as small integers in f32, so a transport that copies (two ranks)
// and one that sums (more) both hand back what it can be checked against.
bool tp_same_checkpoint(metal_compute::MetalCompute* mc, TpChannel& ch,
                        int ranks, std::uint64_t id, std::uint64_t seq,
                        std::string* err);

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_ACCEL_H
