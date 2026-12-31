#ifndef VPIPE_STAGES_MINIMAX_H3_MODEL_CONFIG_STAGE_H
#define VPIPE_STAGES_MINIMAX_H3_MODEL_CONFIG_STAGE_H

#include "generative-models/minimax-h3/minimax-h3-dials.h"
#include "generative-models/minimax-h3/minimax-h3-video-attention.h"
#include "stages/latent-preview.h"
#include "stages/lora-slots.h"
#include "stages/model-config-source.h"

#include <array>
#include <string>
#include <vector>

namespace vpipe {

// Source stage: the MINIMAX-H3-specific half of a `generate-video`
// request.
//
// H3 generates video AND audio from one packed sequence, which is where
// all of its knobs come from and why none of them means anything to a
// video-only family. The two modalities run their own sigma schedules
// (video shift 12, audio shift 3) stepped in lockstep; the pinned
// CONDITION rows -- keyframe anchors, and on Ref2VA the reference
// soundtracks -- sit at a timestep of their own rather than being
// denoised; and the soundtrack has a duration, normally the video's but
// not necessarily. H3 is guidance-DISTILLED, so unlike Wan it has no
// guidance scale at all: there is no unconditional pass to blend with.
//
// The beat is a FlexData object tagged `generate-video-config`; the
// consuming stage passes it to
// MetalMiniMaxH3Transformer::GenerationParams unread, so a knob added
// there needs no change in `generate-video`. See
// stages/model-config-source.h for the contract.
//
// With no trigger iport wired it emits once and signals done. With one
// wired, each inbound beat re-emits (any payload -- receipt is the
// signal); EOS upstream ends the stage.
//
// Configuration (FlexData object):
//   video_shift  (real) -- sigma shift for the VIDEO schedule (12.0)
//   audio_shift  (real) -- sigma shift for the AUDIO schedule (3.0)
//   condition_timestep       (real) -- the level the pinned keyframe
//                              rows are conditioned at; 1.0 is CLEAN in
//                              this model's t = 1 - sigma convention
//   condition_audio_timestep (real) -- the same for a Ref2VA reference
//                              SOUNDTRACK's rows
//   audio_seconds (real) -- soundtrack duration; 0 derives it from the
//                              video's frames / fps, which is what keeps
//                              the two modalities the same length
//   sigmas (string) -- the VIDEO's sigmas as run, comma-separated, in
//                              place of `steps` and the shifts' grid; the
//                              audio's mapped through the two shifts, as
//                              ComfyUI's DiT maps them
//   linear_branch (string) -- VDN-H3 release root; turns every main
//                              block's attention into the hybrid. A
//                              SECOND checkpoint beside the DiT, not a
//                              replacement for it
//   lora / lora2 .. lora8 (+ _scale, _qkv_layout) -- EIGHT runtime
//                              LoRA slots, applied together: the usual
//                              pairing is a few-step Turbo distillation
//                              and style or identity adapters, with
//                              independent, live strengths
//   dials (+ dial_dir) -- steering DIALS (minimax-h3-dials.h): rows of
//                              {dial, strength, time}, constant or on a
//                              time curve over the clip
//   preview_vae (+ preview_every, preview_max_edge, preview_frames) --
//                              a tiny autoencoder for LIVE previews on
//                              generate-video's `preview` oport; see
//                              stages/latent-preview.h
class MiniMaxH3ModelConfigStage final
  : public ModelConfigSourceStage<MiniMaxH3ModelConfigStage> {
public:
  static constexpr const char* kTypeName = "minimax-h3-model-config";

  MiniMaxH3ModelConfigStage(const SessionContextIntf* session,
                            std::string               id,
                            std::vector<InEdge>       iports,
                            FlexData                  config);

  const StageSpec& spec() const noexcept override;

  // The beat this stage emits. Public so a test can read it without
  // running a pipeline, and so the shape stays one expression.
  FlexData resolved_config() const;
  // The default log line would print the object; this one reads the
  // audio duration out loud, which "0" does not.
  void report_config(const FlexData& fd) const;

private:
  double _video_shift   = 12.0;
  double _audio_shift   = 3.0;
  double _cond_timestep = 1.0;
  double _cond_audio_timestep = 1.0;
  double _audio_seconds = 0.0;
  std::int64_t _min_generation_area = 0;
  double _refine_start  = -1.0;
  double _refine_shift  = 6.0;
  // A scheduler port's grid's shift; 0 for the model's own.
  double _schedule_shift = 0.0;
  // The video's sigmas as run (`sigmas`); empty for the model's own grid.
  std::vector<double> _sigmas;
  // The video token attention map (`video_attention_*`); inactive: off.
  genai::minimax_h3::VideoAttention _video_attention;
  // The audio's sigmas as run (`audio_sigmas`); empty: the video's mapped.
  std::vector<double> _audio_sigmas;
  // The VDN-H3 release root, or empty for the stock attention.
  std::string _linear_branch;
  // The ControlNet (`controlnet`), its strength, places (empty: the
  // file's own spread) and whether its hints reach the soundtrack.
  std::string      _controlnet;
  double           _controlnet_scale = 1.0;
  std::vector<double> _controlnet_scales;
  std::vector<int> _controlnet_places;
  bool             _controlnet_audio = false;
  std::string      _all_modes;   // all_modes_trained: "", auto, on, off
  std::string      _audio_mode = "generate";   // audio: generate, silent
  // A two-stage adapter's mode (fast / cinema / draft); empty: its own.
  std::string _two_stage_mode;
  // The runtime-LoRA slots, `lora` .. `lora8` (stages/lora-slots.h).
  struct LoraSlot {
    std::string path;
    double      scale = 1.0;
    // "auto" | "flat" | "per_head"; empty keeps the beat silent. See the
    // key's doc -- it decides whether a FUSED qkv adapter's rows are
    // permuted into a per-head DiT's order.
    std::string qkv;
  };
  std::array<LoraSlot, lora_slots::kSlots> _lora;
  // The dial rows (`dials`, minimax-h3-dials.h) and where their relative
  // names are read from (`dial_dir`).
  std::vector<genai::minimax_h3::DialRow> _dials;
  std::string _dial_dir;
  // TaoMate-H3's streaming method: "auto" (run it when an adapter slot
  // holds the TaoMate adapter), "on", "off".
  std::string _taomate;
  // Where its clean-K/V cache lives: "auto" (on disk, 8-bit with
  // i8_gemm), "bf16", "int8" (on disk), "memory".
  std::string _taomate_kv;
  LatentPreviewSpec _preview;
};

}  // namespace vpipe

#endif
