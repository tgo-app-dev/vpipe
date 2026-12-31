// MAGI-2 (the base model's root: model-*.safetensors + its index) to an
// INT8 CONVROT pack -- ComfyUI's `int8_tensorwise` with `convrot`, the
// layout comfy_kitchen writes and shared/fp8.h reads:
//
//   <W>               I8  the codes, the source's shape
//   <W>.weight_scale  F32 one scale a row ([..., rows, 1])
//   <W>.comfy_quant   U8  {"format": "int8_tensorwise", "convrot": true,
//                          "convrot_groupsize": 256}
//
// where a row is the last axis (a projection's inputs) and the codes
// quantize W * H^T, H the normalized REGULAR Hadamard over each group of
// 256 inputs (kron powers of [[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]]
// / 2; symmetric and orthogonal): the weight is (H code) * scale / 16,
// group by group -- fp8::convrot_unrotate's arithmetic, and the GPU's
// i8_convrot_dequant to the bit. The scale is a row's absmax / 127.
//
// What is quantized: the routed experts (every MoE layer's
// `moe_mlp.W_gate_up` and `moe_mlp.W_down`, 97% of the checkpoint's
// bytes) -- and with `trunk` the block projections too (attention q|k|v
// and output, split / merge, the shared, modality and dense MLPs), in
// the same form under ComfyUI's `.weight` spelling: codes at
// `<P>.weight`, `<P>.weight_scale`, `<P>.comfy_quant` (the community's
// INT8 ConvRot pack's layout). Routers, the per-head gate, the
// hyper-connections, norms, embedders and heads stay as stored, as does
// any projection whose inputs are not a multiple of 256. Everything else
// is copied as stored.
//
// WRITTEN SHARD FOR SHARD: each source shard becomes one output shard of
// the same name, its header computed up front and its data written once,
// straight into place (a temp name, renamed when whole) -- so the output
// needs its own size of disk and no more, and a run stopped part way
// resumes at the first shard not finished. The rest of the root (the
// audio latent statistics, the licence) is hard-linked, or copied across
// devices.

#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_QUANTIZE_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_QUANTIZE_H

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace vpipe {
namespace genai {
namespace magi2 {

constexpr int kConvrotGroup = 256;

// Whether `name` is a tensor the pack quantizes (a routed-expert stack;
// with `trunk`, a block projection's `.weight` too).
bool base_quantizes(const std::string& name, bool trunk = false);

struct BaseQuantizeReport {
  int shards = 0;           // written
  int shards_kept = 0;      // already whole from an earlier run
  int tensors_quantized = 0;
  std::uint64_t bytes_in = 0, bytes_out = 0;
};

// `src_root` to `out_root`. `progress(done, total)` in bytes of the
// source read; `stop()` asked between pieces. `convert(shard)`, where
// given, picks the shards to pack: the rest are hard-linked (copied
// across devices) as stored -- a partial pack, for tests of a layer
// subset. False + *err on a failure (a partial shard is removed;
// finished ones stay for a rerun).
bool quantize_base_int8_convrot(
    const std::string& src_root, const std::string& out_root,
    BaseQuantizeReport* report, std::string* err,
    const std::function<bool()>& stop = {},
    const std::function<void(std::uint64_t, std::uint64_t)>& progress = {},
    const std::function<bool(const std::string&)>& convert = {},
    bool trunk = false);

// One row of `k` bf16 values (k a multiple of kConvrotGroup) to its codes
// and scale -- the writer's arithmetic, for tests.
float convrot_quantize_row(const std::uint16_t* w, std::size_t k,
                           std::int8_t* codes);

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_QUANTIZE_H
