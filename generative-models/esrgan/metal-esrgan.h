#ifndef VPIPE_GENERATIVE_MODELS_ESRGAN_METAL_ESRGAN_H
#define VPIPE_GENERATIVE_MODELS_ESRGAN_METAL_ESRGAN_H

#include "apple-silicon/metal-compute/metal-compute.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::genai {

class WeightSet;

// An RRDB ESRGAN (old-arch keys, as 4x-UltraSharp ships, or the basicsr
// names). Nearest-neighbour upsample. No attention: sage_attn / sage_pv8
// are recorded and do not change the forward.
struct EsrganArch {
  int in_ch = 3;
  int out_ch = 3;
  int nf = 64;
  int gc = 32;
  int blocks = 0;
  int scale = 0;          // 1, 2, 4 or 8
  bool old_keys = true;
  bool pixel_shuffle = false;
  // Old-arch sequential indices (model.N). Unused when old_keys is false.
  int up_at[3] = {};
  int hr_at = 0;
  int last_at = 0;
  std::string prefix;     // "" or "params." / "params_ema."
};

struct EsrganAccel {
  // -1 off. 0 accurate, 1 fast, 2 token, 3 token_plain.
  int i8_tier = -1;
  bool hw_conv = true;
  bool sage_attn = false;
  bool sage_pv8 = false;
  bool autotune = true;
};

class MetalEsrgan {
public:
  static std::string resolve_file(const std::string& path);
  static bool is_checkpoint(const std::string& path);
  static bool read_arch(const std::string& file, EsrganArch* arch,
                        std::string* err);
  // f16 weights, the hardware-conv twin where `hw` is set, and on the
  // fast / token tiers (`i8_tier` >= 1, the effective tier) every conv's
  // int8 layout held beside them where held_group admits it. An upper
  // bound: load() holds a layout only where the context agrees.
  static std::size_t weight_bytes(const EsrganArch& a, bool hw,
                                  int i8_tier = -1);
  // The int8 group a conv of depth K = 9 cin and `cout` outputs is held
  // at on `i8_tier` (1 fast, 2 token, 3 token_plain): the default
  // context's answer (VPIPE_I8_FAST_GROUP read as it reads it). 0: kept
  // f16 only.
  static int held_group(int K, int cout, int i8_tier);
  // One window's GPU scratch at h x w (the input). `i8_tier` < 0 omits
  // the im2col buffer, the int8 context's
  // bound and the int8 hardware-conv scratch (the quantized activation,
  // the folded weight, the per-channel step and the per-output scale).
  // The context allocates its bound; this figure counts it so a stage
  // can book it.
  static std::size_t plan_scratch_bytes(const EsrganArch& a, int h, int w,
                                        int i8_tier);
  // The hardware conv, where the GPU has matrix cores and
  // VPIPE_ESRGAN_NO_HWCONV is unset.
  static bool hw_conv_wanted(const metal_compute::MetalCompute* mc);

  // `ws` from open_weight_set (the manager's). The model keeps it for
  // its life; the weights are read uncached into its own buffers.
  static std::unique_ptr<MetalEsrgan>
  load(std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
       const EsrganAccel& accel, std::string* err);

  // Planar RGB in [0, 1], planar RGB out, unclamped. h and w must fit
  // the scratch prepare() built (or prepare is implied by the first call).
  bool prepare(int h, int w, std::string* err);
  bool forward(const float* nchw, int h, int w, float* out_nchw,
               std::string* err);

  const EsrganArch& arch() const noexcept { return _arch; }
  int effective_i8_tier() const noexcept { return _i8_tier; }
  bool uses_hw_conv() const noexcept { return _use_hw; }
  // Recorded from the config. This network has no attention, so neither
  // flag changes the forward.
  bool sage_asked() const noexcept { return _sage_attn || _sage_pv8; }
  bool sage_applies() const noexcept { return false; }
  std::size_t resident_bytes() const noexcept { return _weight_bytes; }
  std::size_t scratch_bytes() const noexcept { return _scratch_bytes; }
  std::uint64_t flops_flushed() const noexcept;
  int i8_gemms() const noexcept { return _i8_last; }
  int nax_i8() const noexcept { return _nax_last; }
  bool uses_nax_i8() const noexcept { return _nax_i8; }
  int hw_convs() const noexcept { return _hw_last; }
  int gather_convs() const noexcept { return _gather_last; }

  ~MetalEsrgan();

private:
  struct Conv {
    metal_compute::SharedBuffer w, b, whwio;
    // Fast / token layout, when that tier can hold this K. Empty on
    // the accurate tier and wherever fast_group declines.
    metal_compute::SharedBuffer codes, scales;
    int cin = 0;
    int cout = 0;
    int gc = 0;
  };
  struct Rdb {
    Conv c[5];
  };
  struct Rrdb {
    Rdb r[3];
  };

  MetalEsrgan() = default;
  bool build_(std::string* err);
  bool ensure_(int h, int w, std::string* err);
  // Int8 hardware 3x3. False before any dispatch when the conv or the
  // window does not fit (then conv_ falls through).
  bool nax_i8_(metal_compute::ComputeEncoder& enc, const Conv& c,
               const metal_compute::SharedBuffer& in,
               const metal_compute::SharedBuffer& out, int h, int w,
               int epi);
  bool conv_(metal_compute::ComputeEncoder& enc, const Conv& c,
             const metal_compute::SharedBuffer& in,
             const metal_compute::SharedBuffer& out, int h, int w, int epi,
             bool up2);
  bool rdb_(metal_compute::ComputeEncoder& enc, const Rdb& r, int h, int w);
  void copy_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& src,
             const metal_compute::SharedBuffer& dst, std::uint32_t n);
  void scale_add_(metal_compute::ComputeEncoder& enc,
                  const metal_compute::SharedBuffer& x,
                  const metal_compute::SharedBuffer& d, float s,
                  std::uint32_t n);
  template <class F>
  void each_(F&& f)
  {
    f(_first);
    f(_trunk);
    f(_hr);
    f(_last);
    for (Rrdb& b : _body) {
      for (Rdb& r : b.r) {
        for (Conv& c : r.c) { f(c); }
      }
    }
    for (Conv& c : _up) { f(c); }
  }

  std::shared_ptr<WeightSet> _ws;
  EsrganArch _arch;
  int _i8_tier = -1;
  bool _use_hw = false;
  bool _sage_attn = false;
  bool _sage_pv8 = false;
  metal_compute::MetalCompute* _mc = nullptr;
  metal_compute::CommandStream _cs;
  metal_compute::ComputeLibrary _lib_gemm, _lib_esrgan, _lib_elt, _lib_hw;
  metal_compute::ComputeFunction _fn_s1[2][2];    // epi 0/1, bn 32/64
  metal_compute::ComputeFunction _fn_up[2];       // lrelu up2, bn 32/64
  metal_compute::ComputeFunction _fn_copy, _fn_add, _fn_lrelu, _fn_pack;
  metal_compute::ComputeFunction _fn_im2col;
  metal_compute::ComputeFunction _fn_hw[2][2][2]; // epi, tile, tail
  metal_compute::ComputeFunction _fn_nax[3];     // s1, tile 64/32/16
  metal_compute::ComputeFunction _fn_i8_zero, _fn_i8_amax, _fn_i8_steps;
  metal_compute::ComputeFunction _fn_i8_fold, _fn_i8_quant;
  Conv _first, _trunk, _hr, _last;
  std::vector<Rrdb> _body;
  std::vector<Conv> _up;
  // _orig keeps conv_first for the trunk shortcut. _skip is one RRDB's
  // input.
  metal_compute::SharedBuffer _feat, _tmp, _skip, _orig, _cat, _in, _out;
  metal_compute::SharedBuffer _col;
  // Int8 hardware conv, one call at a time: quantized activation,
  // folded weight, per-channel step, per-output scale.
  metal_compute::SharedBuffer _xq, _wq, _astep, _wscale;
  metal_compute::SharedBuffer _g[4];
  int _alloc_h = 0, _alloc_w = 0;
  std::size_t _weight_bytes = 0;
  std::size_t _scratch_bytes = 0;
  float _i8_alpha = 0.25f;
  bool _nax_i8 = false;
  int _i8_last = 0, _nax_last = 0, _hw_last = 0, _gather_last = 0;
  class I8Holder;
  std::unique_ptr<I8Holder> _i8;
  class FlopsHolder;
  std::unique_ptr<FlopsHolder> _flops;
};

}  // namespace vpipe::genai

#endif
