#ifndef VPIPE_STAGES_VAE_ENCODE_STAGE_H
#define VPIPE_STAGES_VAE_ENCODE_STAGE_H

#include "apple-silicon/tensor-beat.h"
#include "common/job.h"
#include "pipeline/runtime-context.h"
#include "pipeline/typed-stage.h"

// The Qwen-Image VAE encoder (MetalKrea2Vae, with_encoder) is a from-scratch,
// MLX-free metal-compute module on the VPIPE_BUILD_APPLE_SILICON axis. On
// non-Apple builds the stage is an inert stub.
#ifdef VPIPE_BUILD_APPLE_SILICON
#include "stages/minimax-h3-parts.h"
#include "stages/model-memory.h"
#include "generative-models/krea2/metal-krea2-vae.h"
#include "generative-models/flux2/metal-flux2-vae.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/vae-model-registry.h"
#include "generative-models/wan/metal-wan-vae.h"
#endif

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vpipe {

// Map an `input_range` name to the (scale, offset) that take a raw F32
// sample to the VAE's [-1, 1]: `value * scale + offset`.
//
// EXPOSED FOR TESTING, and it is worth a test of its own. The dtype does
// not say what an f32 RGB beat's numbers mean, and this stage assumed
// [-1, 1] while the tree's only f32 RGB producer (`video-to-rgb`, whose
// `normalize` defaults ON) emits [0, 1]. The result encoded `p` where
// `2p - 1` was meant: every latent came back at half contrast with its
// blacks at mid grey, which still decodes to a recognisable picture --
// so nothing failed, and a round trip that should have scored 43 dB
// scored 8.
//
// False on an unknown name, which the stage turns into a config failure.
bool vae_input_range_scale(const std::string& name, float* scale,
                           float* offset);

// VAE encode stage: the mirror of vae-decode -- it turns an RGB image into a
// latent. Runs the Qwen-Image VAE encoder (AutoencoderKLQwenImage) on the
// metal-compute backend, emitting the WHITENED latent that the generate-image
// stage's `latent` port consumes for img2img (and that vae-decode round-trips
// back to an image).
//
//   iport0  TensorBeatPayload, U8 or f32 RGB, channel-first. [3, H, W] is one
//           picture; [frames, 3, H, W] is a CLIP (what temporal-stack emits),
//           encoded in ONE call because a video VAE is causal. U8 is 0..255;
//           an f32 beat is read per the `input_range` config, [0,1] by
//           default. Converted to [-1,1] and encoded to the posterior mode.
//
//   iport1  OPTIONAL FlexDataPayload model reference (from a `model-select`
//           source). Latched on the first beat; OVERRIDES the hf_dir config so
//           a graph's conditioner / DiT / vae-encode / vae-decode can share one
//           model choice. When wired, the VAE load is DEFERRED to the first
//           process() (the beat only arrives after the init barrier).
//
//   oport0  TensorBeatPayload, an f32 latent [z_dim, H/8, W/8] (channel-first,
//           unpacked, WHITENED -- (x-mean)/std) -- the same format the
//           generate-image stage emits, so it flows into the `latent` port
//           there (img2img init) or straight back into vae-decode. A video
//           family emits [z_dim, T, h, w]; the shape is the ENCODER's, not
//           one predicted here.
//
// OUT-OF-TREE FAMILIES are consulted first, through VaeModelRegistry --
// the same order and the same reason as vae-decode. The built-in
// `_class_name` chain below cannot be joined from a plugin, and its
// FALLBACK is "krea2", so a checkpoint it does not recognise is not
// refused but misread: a family whose latent is 32x at 128 channels
// would be encoded at 8x and 16, and the beat would look fine. A family
// that claims a checkpoint and supplies no encoder therefore leaves this
// stage INERT rather than falling through.
//
// Config (FlexData object on the 4th constructor parameter):
//   hf_dir     (string, OPTIONAL) -- the Krea-2-Turbo model directory; the VAE
//                                    weights are read from <hf_dir>/vae (or
//                                    hf_dir itself if it is already a vae dir).
//                                    A model-select source on iport1 overrides
//                                    it; required only when iport1 is unwired.
//   target_width, target_height (int, optional) -- when BOTH are set (and
//                                    multiples of 8), the input image is
//                                    letterbox-resized to this size before
//                                    encoding: the picture is scaled to fit
//                                    with its original aspect ratio, centered,
//                                    and the leftover top/bottom (or left/right)
//                                    is padded. Lets an arbitrarily-sized
//                                    reference feed a fixed-size text-to-image.
//   pad_color  (array [r,g,b] 0..255, or a name "black"/"white"/"gray";
//                                    default black) -- the letterbox pad color.
class VaeEncodeStage final : public TypedStage<VaeEncodeStage> {
public:
  static constexpr const char* kTypeName = "vae-encode";

  VaeEncodeStage(const SessionContextIntf* session,
                 std::string               id,
                 std::vector<InEdge>       iports,
                 FlexData                  config);
  ~VaeEncodeStage() override;

  // The settled acceleration bag (i8_gemm, i8_gemm_tier, ...): what a
  // registered family is handed and the Qwen-Image codec is set from. A
  // test seam, as GenerateImageStage's.
  const FlexData& accel_settings() const noexcept { return _accel; }

  Job initialize(RuntimeContext& ctx) override;

  // The VAE this stage loads. Small next to the DiT and the encoder,
  // but it is resident during a decode and nothing else declares it.
  std::vector<ResourceClaim> declare_resources() const override;
  std::vector<ResourceClaim> decide_resources() const override;
  // See Stage::declare_memory.
  StageMemory declare_memory() const override;

  // The VAE directory this stage names, resolved ONE way so the claim,
  // the plan and the pool cannot name different things. See the twin in
  // VaeDecodeStage for why the generic resolver is not enough.
  std::string vae_dir_for_release_() const;

  // Where this stage reads its VAE: resolve_vae_dir(root), or -- when
  // `video_vae_dir` speaks for this root (minimax-h3-parts.h) and no
  // registered family claims it -- the H3 video VAE that key names, as
  // resolve_vae_dir names a partition's (the outer `video_vae/`, or a
  // Comfy-Org file). A path holding none answers as itself and is
  // refused at load.
  std::string vae_resolved_(const std::string& root) const;
  // The path MiniMax-H3's own resolver reads the video VAE from: `root`,
  // or `video_vae_dir`'s where it speaks for this root.
  std::string h3_vae_root_(const std::string& root) const;

  // Latch a `model-select` constant before the planning phase, so
  // the claim above is made against the model this graph will
  // actually run rather than against an empty hf_dir.
  void apply_constant(unsigned iport, const FlexData& beat) override;
  void reset_run_state() override;
  Job process   (RuntimeContext& ctx) override;

  const StageSpec& spec() const noexcept override;

  // Test-only accessors.
  const std::string& hf_dir()          const noexcept { return _hf_dir; }
  std::uint64_t      latents_emitted() const noexcept { return _latents_emitted; }

private:
  // One picture (or clip) -> one latent; null, having said why, when it
  // cannot be. Serves both the `image` port and each item of `images`.
  // `release`, when given, is called once the picture's pixels are in
  // the buffer the VAE encodes from -- `in` is not read after it.
  // `mask`: MiniMax-H3's inpaint mask for a clip (the `mask` port), or
  // null -- the latent is then the inpaint condition.
  std::unique_ptr<TensorBeatPayload>
  encode_one_(const TensorBeat& in, const std::string& what,
              const std::function<void()>& release = {},
              const TensorBeat* mask = nullptr);
  // What a picture's sideband says of where it sits, carried onto its
  // latent: a picture padded out to a canvas (image-resample
  // `pad_to_grid`, sideband::kCropBox) and the size a picture was shrunk
  // from (`shrink_to_grid`, kResizeTo / kResizeFilter), which an edit
  // made at this size returns to. Only for a still encoded at its own
  // size (a target_width/height letterbox would move it), and for each
  // picture of the `images` list as for one on `image`.
  void carry_placement_(bool still, const FlexData& in_sideband,
                        TensorBeatPayload& out) const;
  // The inpaint mask (iport 3) last read; held when the port ends.
  std::unique_ptr<BeatPayloadIntf> _mask_beat;
  bool _mask_ignored_said = false;
  // `masked_pixels: pre_norm`: the holes black before the normalization.
  bool _mask_pre_norm = false;

  // ---- the stage's own working set, in the plan ---------------------
  // What it allocates to encode a picture beside the VAE's weights: the
  // copy of the pixels the VAE encodes from, a float picture where one
  // has to be built (a letterbox resample, a registered family's float
  // API), and the latent. Not the encoder's own working set, which is
  // the VAE class's. Claimed as `scratch_label_()` at a planned size --
  // the picture is not known at launch -- and revised by every beat
  // BEFORE it allocates.
  std::string scratch_label_() const;
  // The VAE's weight claims (declare_resources adds the scratch).
  std::vector<ResourceClaim> declare_weights_() const;
  std::size_t planned_scratch_() const;
#ifdef VPIPE_BUILD_APPLE_SILICON
  // A registered family's encode working set (vae-host-ext.h), 0 when it
  // does not say.
  static std::size_t encode_working_(genai::VaeModelFamily* f,
                                     const std::string& root, int frames,
                                     int h, int w);
#endif
  void revise_scratch_(std::size_t bytes);
  std::size_t _scratch_stated = 0;

  std::string _hf_dir;
  // `vae_dir`: the VAE's WEIGHTS when they are not the model's own (a
  // Draw Things .ckpt); the config is still the model's. Empty: none.
  std::string _vae_weights;
  // MiniMax-H3's video VAE from a folder of its own (`video_vae_dir`,
  // stages/minimax-h3-parts.h), read through vae_resolved_() and
  // h3_vae_root_(); its text encoder's key names the idle rule's peer.
  // Unset: the model root's.
  minimax_h3_parts::Parts _h3_parts;
  // `_vae_weights` resolved (a registry key or a path); empty when unset.
  std::string vae_weights_() const;
  // Optional letterbox resize target (both > 0 => enabled). Multiples of 8.
  int _target_w = 0;
  int _target_h = 0;
  // Letterbox pad color, per channel in 0..255 (default black).
  int _pad_r = 0;
  int _pad_g = 0;
  int _pad_b = 0;
  std::string _family;   // "krea2" | "flux2" | "wan" | ... | a plugin's
  // Video frames the wan conditioning clip spans. Must match the
  // generate-video stage's `frames`: the conditioning latent is
  // the VAE encoding of image-then-blanks over exactly that many
  // frames, and the DiT concatenates it channel-wise onto a noise
  // latent of that shape.
  int _frames = 81;
  // `posterior: sample` (a MiniMax-H3 clip) and its seed.
  bool _posterior_sample = false;
  std::uint64_t _posterior_seed = 42;
  // How to read an F32 RGB beat's values -- see kInputRangeDoc. Held as
  // the scale/offset that map a raw sample to the VAE's [-1, 1], so the
  // string is parsed once at config time and never at a pixel.
  float _f32_scale = 2.0f;
  float _f32_offset = -1.0f;
  std::uint64_t _latents_emitted = 0;

  // Parse the `pad_color` config attr into _pad_r/_pad_g/_pad_b (0..255).
  // Accepts an [r,g,b] array, a name (black/white/gray|grey), or a single
  // gray level; leaves the black default on an unrecognized value.
  void parse_pad_color_();

  // Model iport bookkeeping (used only when a model-select source is wired):
  // latch the model beat once, and load the VAE at most once (lazily, since
  // the beat only arrives after the init barrier).
  bool _model_latched  = false;
  bool _load_attempted = false;

#ifdef VPIPE_BUILD_APPLE_SILICON
  // Loaded lazily (one per the detected family) by ensure_loaded_ -- from
  // initialize() when the model comes from config, or from process() when it
  // arrives on the model iport. Left null on failure so the stage stays inert
  // (process() warns + emits nothing).
  std::unique_ptr<genai::MetalKrea2Vae> _vae;
  std::unique_ptr<genai::MetalFlux2Vae> _flux2_vae;
  std::unique_ptr<genai::MetalWanVae>   _wan_vae;
  // MiniMax-H3's video VAE, encoder half: a keyframe anchor for FL2VA.
  std::unique_ptr<genai::MetalMiniMaxH3VideoVae> _h3_vae;

  // An OUT-OF-TREE family (VaeModelRegistry), consulted BEFORE the
  // built-in `_class_name` chain -- the same order vae-decode uses. Null
  // for every built-in checkpoint, and then nothing here costs anything.
  genai::VaeModelFamily*             _vae_family = nullptr;
  // What _vae_family points at when the family reads this stage's part
  // keys (genai::claim_with_parts); the registry's own otherwise.
  std::shared_ptr<genai::VaeModelFamily> _vae_family_ref;
  std::unique_ptr<genai::VaeEncoder> _plugin_enc;

  // Resolve _hf_dir + load the VAE encoder (idempotent: the _load_attempted
  // guard runs the body at most once). No-op when _hf_dir is still empty.
  void ensure_loaded_();

  // ---- idle unload -------------------------------------------------------
  // The VAE weights are small next to a DiT, but on a memory-bounded box the
  // decode's own activation working set has to fit BESIDE whatever is still
  // resident, and this stage is idle for the whole denoise. `unload_when_idle`
  // (auto | always | never) drops the VAE after each beat and reloads it on the
  // next one; auto decides from physical RAM vs the pipeline's weight bytes,
  // the same rule the DiT and conditioner stages use.
  model_memory::UnloadPolicy _unload_cfg = model_memory::UnloadPolicy::kAuto;
  bool _unload_idle   = false;
  bool _autotune      = true;     // kernel tuners measure (kAutotune)
  // The pictures say they are a series (beat::kBatch in the sideband):
  // hold the VAE until end of stream rather than per beat.
  bool _batch         = false;
  bool _unload_resolved = false;
  bool _unloaded      = false;
  bool _quiet_reload  = false;   // reload logs at debug, not info
  void load_note_(const VpipeFormat& msg) const;
  void unload_vae_();
  std::size_t h3_held_bytes_(const std::string& vae_dir) const;
  void reload_vae_();
#endif
  // The acceleration settings as a BAG, for a registered VAE family.
  // See generative-models/shared/accel-settings.h. Every tier in it is
  // off unless a graph asks: a codec's output is looked at directly, so
  // an approximation here has nowhere to be absorbed.
  FlexData _accel{};
};

}

#endif
