#ifndef VPIPE_GENERATIVE_MODELS_MOSS_SFX_METAL_MOSS_SFX_DIT_H
#define VPIPE_GENERATIVE_MODELS_MOSS_SFX_METAL_MOSS_SFX_DIT_H

// MetalMossSfxDit -- MOSS-SoundEffect-v2.0's Wan audio DiT.
//
// A 30-layer flow-matching transformer: patch embed (a 1x1 conv, so a
// GEMM), adaLN-modulated self-attention with 1-D RoPE, cross-attention
// into a fixed 512-token text context, and an ungated GELU FFN. The
// reference is Wan's DiTBlock. Activations are f16. The Euler step and
// the guidance mix stay on the host in f32.
//
// Matrix cores (M5): matmul2d GEMMs and NAX attention at head dim 128.
// INT8, matrix cores only: the block projections (q/k/v/o of both
// attentions, and both FFN linears). `accurate` quantizes the f16
// weight per call; `fast`, `token` and `token_plain` hold the int8
// layout. A GEMM under the int8 row floor dequantizes and runs f16.
// The text and time MLPs stay f16.

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/shared/dit-flops.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::metal_compute {
class MetalCompute;
class ComputeEncoder;
}

namespace vpipe::genai {

class I8GemmContext;
class WeightSet;

class MetalMossSfxDit {
public:
  struct Config {
    int dim = 1536;
    int ffn_dim = 8960;
    int heads = 12;
    int layers = 30;
    int in_dim = 128;
    int out_dim = 128;
    int text_dim = 2048;
    int text_len = 512;
    int freq_dim = 256;
    float eps = 1e-6f;
    // -1 off, 0 accurate, 1 fast, 2 token, 3 token_plain.
    int i8_tier = -1;
    bool autotune = true;
    int head_dim() const { return heads > 0 ? dim / heads : 0; }
  };

  static int effective_i8_tier(int i8_tier, bool matrix_cores);
  static const char* i8_tier_name(int tier);

  // `dir` is the repository root or its transformer/ folder.
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err = nullptr);

  // `ws` is transformer/. The model keeps it.
  static std::unique_ptr<MetalMossSfxDit> load(
      std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
      const Config& cfg, std::string* err = nullptr);
  ~MetalMossSfxDit();

  const Config& config() const { return _cfg; }
  std::size_t resident_bytes() const;
  // Scratch for a full 30 s clip at `i8_tier` (-1 is f16). The stage
  // books this before the model exists.
  static std::size_t plan_scratch_bytes(const Config& c, int i8_tier);
  std::size_t scratch_bytes() const;

  // What transformer/ holds once loaded, from tensor headers. 0 if the
  // directory cannot be read. `effective_tier` >= 1 stores the block
  // projections as int8.
  static std::size_t transformer_weight_bytes(const std::string& root,
                                              int effective_tier = -1);

  using ProgressFn = std::function<bool(int done, int total)>;

  // One network evaluation. `x` and `y` are channel-major [in_dim, T].
  // `context` is [text_len, text_dim] f32 (the zero tail included).
  // `timestep` is sigma * 1000, the value the reference feeds the DiT.
  bool forward(const std::vector<float>& x, float timestep,
               const std::vector<float>& context, std::vector<float>* y,
               std::string* err = nullptr);

  // The full clip: `frames` latent frames, torch CPU noise for `seed`,
  // `steps` Euler steps, guidance `cfg`. `pos` / `neg` are the text
  // encoder's last hidden states, each [text_len, text_dim], zero past
  // the real tokens. The result is channel-major [out_dim, frames].
  // Stopped early: false, and `err` empty.
  bool sample(const std::vector<float>& pos, const std::vector<float>& neg,
              int frames, std::uint64_t seed, int steps, float cfg,
              float shift, std::vector<float>* latent,
              const ProgressFn& progress, std::string* err = nullptr);

  bool uses_mma() const { return _use_mma; }
  bool uses_attn_nax() const { return _use_nax; }
  int i8_tier() const { return _i8_tier; }
  long long i8_gemms() const { return _i8_gemms; }
  // GEMMs dispatched on matmul2d since load.
  long long mma_gemms() const { return _mma_gemms; }
  long long i8_dequant_gemms() const { return _i8_deq_gemms; }
  const GpuFlopsTally& gpu_flops() const noexcept { return _flops; }

  // `ms` is the Euler loop. `fwd_ms` is the forwards alone. The
  // FLOP count lives on gpu_flops(), the tally the stage reads.
  struct Stats {
    int evals = 0;
    double ms = 0.0;
    double fwd_ms = 0.0;
  };
  const Stats& stats() const { return _stats; }

private:
  MetalMossSfxDit() = default;
  struct Proj {
    metal_compute::SharedBuffer w, codes, scales;
    int n = 0, k = 0, gc = 0;
    bool empty() const { return w.empty() && codes.empty(); }
    std::size_t bytes() const
    {
      return w.byte_size() + codes.byte_size() + scales.byte_size();
    }
  };
  struct Block {
    Proj q, k, v, o, cq, ck, cv, co, ff0, ff2;
    metal_compute::SharedBuffer q_b, k_b, v_b, o_b;
    metal_compute::SharedBuffer cq_b, ck_b, cv_b, co_b;
    metal_compute::SharedBuffer nq, nk, cnq, cnk;
    metal_compute::SharedBuffer ff0_b, ff2_b, n3w, n3b;
  };

  bool init_(const std::shared_ptr<WeightSet>& ws,
             metal_compute::MetalCompute* mc, const Config& cfg,
             std::string* err);
  bool ensure_(int frames);
  bool specialize_(int frames);
  void time_mod_(float timestep, std::vector<float>* t_emb,
                 std::vector<float>* t_mod) const;
  bool gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x, std::size_t xe,
             const Proj& w, const metal_compute::SharedBuffer* bias,
             const metal_compute::SharedBuffer& y, std::size_t ye, int M);
  void dense_gemm_(metal_compute::ComputeEncoder& enc,
                   const metal_compute::SharedBuffer& x, std::size_t xe,
                   const metal_compute::SharedBuffer& w,
                   const metal_compute::SharedBuffer* bias,
                   const metal_compute::SharedBuffer& y, std::size_t ye,
                   int M, int N, int K);
  metal_compute::CommandStream& stream_();

  Config _cfg;
  int _i8_tier = -1;
  bool _use_mma = false;
  bool _use_nax = false;
  long long _i8_gemms = 0;
  long long _mma_gemms = 0;
  long long _i8_deq_gemms = 0;
  int _scratch_T = 0;
  int _spec_T = 0;
  Stats _stats;
  GpuFlopsTally _flops;

  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  std::unique_ptr<I8GemmContext> _i8;
  metal_compute::CommandStream _stream;
  metal_compute::ComputeLibrary _lib_gemm, _lib_mma, _lib_elt, _lib_rope;
  metal_compute::ComputeLibrary _lib_rms;
  metal_compute::ComputeLibrary _lib_attn;
  metal_compute::ComputeFunction _fn_gemm, _fn_gemm_bm64;
  metal_compute::ComputeFunction _fn_gemm_bm64bn64, _fn_mma, _fn_mma_deep;
  metal_compute::ComputeFunction _fn_bias, _fn_add, _fn_gelu, _fn_gate;
  metal_compute::ComputeFunction _fn_ln_mod, _fn_ln_aff, _fn_rms, _fn_rope;
  metal_compute::ComputeFunction _fn_attn_self, _fn_attn_cross;

  std::vector<Block> _blocks;
  Proj _patch, _text1, _text2, _head;
  metal_compute::SharedBuffer _patch_b, _text1_b, _text2_b, _head_b;
  // Host f32. Per-layer adaLN table [6 * dim], head table [2 * dim],
  // and the time MLP: [dim, freq], [dim, dim], [6*dim, dim].
  std::vector<std::vector<float>> _mod_h;
  // One buffer per block. A command buffer reads these when it runs, so
  // a single scratch overwritten between blocks would apply the last
  // table to every layer.
  std::vector<metal_compute::SharedBuffer> _mod_gpu;
  std::vector<float> _head_mod_h;
  std::vector<float> _tw1, _tb1, _tw2, _tb2, _tpw, _tpb;

  metal_compute::SharedBuffer _xin, _x, _n, _q, _k, _v, _qh, _kh, _raw;
  metal_compute::SharedBuffer _att, _tmp, _ff, _ctx, _th, _yout;
  metal_compute::SharedBuffer _mod, _hmod, _rcos, _rsin;
  metal_compute::SharedBuffer _ap_self, _ap_cross, _wdeq;
};

}  // namespace vpipe::genai

#endif
