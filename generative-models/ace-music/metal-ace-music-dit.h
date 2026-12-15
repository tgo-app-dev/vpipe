// metal-ace-music-dit.h -- ACE-Music V1 Flash's DiT side on metal-compute:
// the two causal text towers that turn the caption and the lyrics into
// conditions, the bidirectional flow backbone, its ab3 sampler, MLX's
// seeded noise, and the reference's streaming windows.
//
// The reference (acemusic/backend/{pytorch,mlx}/dit*.py, acemusic/
// timeline.py, acemusic/lm/conditions.py) was READ, not run; the goldens
// are tools/dump_ace_music_dit_golden.py's restatements of it.
//
// THE STACKS. All three are Qwen3.5-shaped (transformers' Qwen3_5
// decoder layers): every fourth layer gated full attention (8 query heads
// x 256 over 2 kv heads, q / k RMSNorm (1 + w), NEOX rotary over the
// first 64 dims of a head, theta 1e7, the output times sigmoid of a gate
// the q projection carries beside each head), the rest a gated DeltaNet
// (16 + 16 heads x 128, a causal width-4 conv + SiLU over q|k|v, q and k
// L2-normed with eps on the SUM -- the reference's chunk rule, not MLX's
// eps on the mean -- decay exp(-exp(A_log) softplus(a + dt_bias)), beta
// sigmoid(b), the output through a gated RMSNorm (plain w) times SiLU(z)),
// SwiGLU MLPs, Qwen3.5's (1 + w) RMSNorms. The towers (hidden 1024) are
// causal and read one token row a position. The backbone (hidden 2048) is
// bidirectional: attention unmasked, and the DeltaNet layers of odd index
// below the refiner (1, 5, 9, 13, 17) and refiner layer 21 scan the
// sequence REVERSED. Layers 18-23 add the refiner: each audio row's query
// (the attention layer's normed, rotated q; the DeltaNet's raw post-conv
// q) attends 16 learned keys / values, and refiner_scale times that update
// joins the mixer's output on the audio rows.
//
// Not MetalQwenModel: that class is a causal LM (paged K/V, a decode
// loop), names its tensors as the LM releases do, and L2-normalizes the
// DeltaNet's q / k as MLX does (eps on the mean); the backbone needs a
// bidirectional, reversing, refining stack it does not have. One stack
// here serves all three.
//
// THE FLOW. A forward packs [prompt_proj(prompt) | lyric_proj(lyric) |
// the vocal null token | t_embed(t) | the audio rows], the audio rows
// proj_in(target_proj(value) | src_proj(source) | mask_embed[mask] |
// time_embed[marks]) + ace_music_token_proj(ace_music_token_embed[codes]),
// runs the backbone, and reads velocity = flow_head(proj_out^T(hidden)).
// The sampler is the reference's ab3 over 15 intervals of linspace(1, 0)
// at shift 1 (16 forwards: the first interval's midpoint costs one more),
// on the host in f32, the reference rows re-noised at each forward and
// the redo rows cross-faded after.
//
// ELEMENT TYPE: f16 by default (the backbone's residual peaks ~6e3, the
// towers' ~40: inside f16) -- sums and norms in f32, each op's output
// rounded once. Config::bf16 runs bf16, the reference's dtype.
//
// Not done here: classifier-free guidance (APG) -- a scale other than 1
// is refused by name; the stage wiring.

#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DIT_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DIT_H

#include "apple-silicon/metal-compute/command-stream.h"
#include "apple-silicon/metal-compute/compute-library.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "generative-models/relayvsr/relayvsr-ops.h"
#include "generative-models/shared/dit-flops.h"
#include "generative-models/shared/sage-attention.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::metal_compute {
class ComputeEncoder;
class MetalCompute;
}  // namespace vpipe::metal_compute

namespace vpipe::genai {

class Tokenizer;
class WeightSet;
class MetalSageAttention;

namespace ace_music {

// ---- the conditions' texts (lm/conditions.py) ----
struct Metas {
  std::string bpm, timesignature, keyscale;  // empty / "-1" / "N/A": N/A
  double duration_seconds = 0;
};
// "# Instruction\n...\n\n# Caption\n<caption>\n\n# Metas\n<metas>
// <|endoftext|>\n".
std::string caption_prompt(const std::string& caption, const Metas& m);
// "# Languages\n<language>\n\n# Lyric\n<lyrics><|endoftext|>\n".
std::string lyric_prompt(const std::string& language,
                         const std::string& lyrics);
// The DiT's language line: "zxx" for lyrics with no words outside
// [section] tags, else the plan's first code unless it is unknown / und /
// zxx / none / null / N/A. The reference then asks py3langid; that is not
// ported -- false, with `err` saying the language must be given.
bool dit_language(const std::string& planned, const std::string& lyrics,
                  std::string* out, std::string* err);
// The language line a song is rendered with: `given` (the request's or
// the model config's) where it says one -- "zxx" all the same for an
// instrumental --, else dit_language(planned, lyrics); and where that
// finds none for a song with words, "en", `note` then saying so and
// naming the `language` key (left empty otherwise).
std::string song_language(const std::string& given,
                          const std::string& planned,
                          const std::string& lyrics, std::string* note);
// The tokenizer's ids for `text` (added tokens such as <|endoftext|> split
// out leftmost-longest, as transformers' does), cut to `max_ids` (512 for
// the caption, 2048 for the lyrics), no BOS / EOS.
std::vector<std::int32_t> tokenize(const Tokenizer& tok,
                                   const std::string& text, int max_ids);

// ---- the streaming windows (acemusic/timeline.py) ----
// Latent frames: a first window of 256 rows, then hops of 512 with 256
// rows of context; the last `redo` rows of a window's context are
// generated again and cross-faded (12, 16 or 32), the rest locked.
// `fixed_window`: every window 768 rows (previous - overlap + 768).
struct DitWindow {
  int start = 0, end = 0;  // latent rows [start, end)
  int overlap = 0;         // context rows carried in (the reference)
  int redo = 0;            // the last of them regenerated
  bool final = false;      // the song ends here
  int locked() const noexcept { return overlap - redo; }
  int frames() const noexcept { return end - start; }
};
class DitTimeline {
public:
  static constexpr int kContext = 256;
  static constexpr int kHop = 512;
  static constexpr int kWindow = 768;
  explicit DitTimeline(int redo = 16, bool fixed_window = false,
                       bool retake = false)
      : _redo(redo), _fixed(fixed_window), _retake(retake)
  {
  }
  // The next window once `available` music tokens are in (`closed`: no
  // more will come); false while it must wait.
  bool next_window(int available, bool closed, DitWindow* out) const;
  void accept(const DitWindow& w) noexcept { _latent = w.end; }
  int latent() const noexcept { return _latent; }

private:
  int _redo = 16;
  bool _fixed = false, _retake = false;
  int _latent = 0;
};

}  // namespace ace_music

class MetalAceMusicDit {
public:
  // One Qwen3.5-shaped stack.
  struct Stack {
    int hidden = 0, inter = 0, layers = 24;
    int heads = 8, kv_heads = 2, head_dim = 256;
    int gdn_k_heads = 16, gdn_v_heads = 16, gdn_dk = 128, gdn_dv = 128;
    int conv = 4;
    int full_every = 4;  // layer i is full attention at i % 4 == 3
    float eps = 1e-6f;
    float rope_theta = 1e7f;
    int rot = 64;  // rotary dims of a head
    bool is_full(int i) const noexcept
    {
      return i % full_every == full_every - 1;
    }
  };
  struct Config {
    Stack text, backbone;
    int vocab = 248320;
    int prompt_max_ids = 512, lyric_max_ids = 2048;
    int latent = 128;          // channels a latent frame
    int music_codes = 32768;   // ace_music_token_embed rows
    int music_dim = 512;
    int time_marks = 4096;     // time_embed rows
    int refiner_from = 18;     // layers [18, layers) refine
    int refiner_keys = 16;
    int silence_rows = 10000;  // silence_latents rows (host f32)
    int steps = 15;            // ab3 intervals (16 forwards)
    float shift = 1.0f;
    // The element type by stack. MEASURED against fp32 (M4 Pro): f16 the
    // backbone at 0.13x the reference's bf16 distance (bf16 1.00x), the
    // caption tower 0.12x (0.95x); the LYRIC tower's last layer reaches
    // |h| ~2e5 (its residual's outlier token: f16 overflows), so it runs
    // bf16 (0.95x). A text tower's output is handed over in the
    // backbone's type.
    bool bf16 = false;                       // the backbone and flow
    bool tower_bf16[2] = {false, true};      // caption, lyric
    // Test knobs (mutations): every DeltaNet scanned forward; the rotary
    // over the whole head; MLX's L2 form (eps on the mean).
    bool no_reverse = false;
    bool rotary_whole_head = false;
    bool l2_mean = false;
    // THE BACKBONE'S ACCELERATION TIERS (matrix cores only; the stage
    // hands relayvsr::effective_i8_tier's answer). `i8_tier`: its block
    // projections (q|k|v, o, the DeltaNet's in / out, gate|up, down) --
    // -1 off, 0 accurate (quantized per call, K >= 1024), 1 fast, 2
    // token, 3 token_plain (held as their layout, converted once as they
    // load). The towers and the flow's own projections stay 16-bit (the
    // lyric tower runs bf16: it overflows f16). `autotune` false: the
    // accurate tier's split-K tuner times nothing. `sage_attn`: the
    // backbone's attention's QK^T in int8 (SageAttention at head dim 256
    // on the matrix-core flash kernel), `sage_pv8` the P*V too.
    int i8_tier = -1;
    bool autotune = true;
    bool sage_attn = false;
    bool sage_pv8 = false;
    int sage_mode() const noexcept
    {
      return sage_attn ? (sage_pv8 ? 2 : 1) : 0;
    }
  };
  enum Parts : unsigned { kTowers = 1u, kBackbone = 2u, kAll = 3u };

  // <root>/dit when it holds config.json + weights.safetensors, else root
  // itself when it does; empty otherwise.
  static std::string dit_dir(const std::string& root);
  static bool config_from_dir(const std::string& dir, Config* out,
                              std::string* err);

  // What load() holds for `parts`, to the byte (buffer sizes, not pages;
  // the silence rows as the host vector that holds them).
  static std::uint64_t held_bytes(const Config& c, unsigned parts);
  // A tower run over `ids` ids (its activations, the rotary tables, the
  // output rows), as allocated (each buffer page-rounded).
  static std::uint64_t tower_scratch_bytes(const Config& c, int ids);
  // A window's GPU working set: the backbone's activations at
  // `text_rows` (prompt + lyric) + 2 + `frames` rows and the flow's
  // per-window inputs, as allocated (page-rounded).
  static std::uint64_t window_scratch_bytes(const Config& c, int text_rows,
                                            int frames);
  // The sampler's host state over `frames` (f32 vectors).
  static std::uint64_t window_host_bytes(int frames);

  static std::unique_ptr<MetalAceMusicDit> load(
      std::shared_ptr<WeightSet> ws, metal_compute::MetalCompute* mc,
      const Config& cfg, unsigned parts, std::string* err);
  ~MetalAceMusicDit();
  MetalAceMusicDit(const MetalAceMusicDit&) = delete;
  MetalAceMusicDit& operator=(const MetalAceMusicDit&) = delete;

  const Config& config() const noexcept { return _cfg; }
  // Bytes held by the parts loaded (the sum of the kept buffers).
  std::uint64_t held() const noexcept;
  // The scratch held now (tower + window), its buffers' sizes.
  std::uint64_t scratch_held() const noexcept;
  void release_scratch();
  // Lets the towers go (their weights and scratch).
  void release_towers();

  // ---- conditions ----
  // A tower's output: element-type rows [n, text hidden].
  struct Text {
    metal_compute::SharedBuffer rows;
    int n = 0;
  };
  bool encode_text(int which /* 0 caption, 1 lyrics */,
                   const std::vector<std::int32_t>& ids, Text* out,
                   std::string* err);
  // Rows handed in on the host (f32 [n, hidden]), rounded once.
  Text text_from_host(const float* rows, int n) const;
  bool text_to_host(const Text& t, std::vector<float>* out) const;

  // ---- the flow ----
  // One forward (tests, benches): velocity [frames, 128] f32 for the
  // given value / source rows, chunk mask and codes at time t. `capture`
  // (optional) receives the packed input and every layer's hidden rows
  // (f32 [S, 2048]), committing a layer at a time.
  struct Capture {
    std::vector<float> packed;
    std::vector<std::vector<float>> layers;
  };
  bool velocity(const Text& prompt, const Text& lyric, int frames,
                const float* value, const float* source,
                const std::int32_t* mask, const std::int32_t* codes,
                float t, std::vector<float>* out, Capture* capture,
                std::string* err);

  // AceMusicFlashDiT.generate: `frames` music codes -> latent rows
  // [frames, 128] (row-major, f32). `reference` holds `ref_rows` rows
  // (the window's context), the last `redo` of them regenerated and
  // cross-faded; `noise` at least `frames` rows ([frames, 128]).
  // `full_context` (the whole song): an odd song gets one more row of
  // silence (mask 0, the last code) that takes part in attention.
  struct Request {
    const Text* prompt = nullptr;
    const Text* lyric = nullptr;
    const std::int32_t* codes = nullptr;
    int frames = 0;
    const float* reference = nullptr;
    int ref_rows = 0;
    int redo = 0;
    const float* noise = nullptr;
    bool full_context = false;
    float cfg_scale = 1.0f;
  };
  bool generate(const Request& r, std::vector<float>* latent,
                std::string* err);
  // A window of the timeline: codes [start, end) of the song, its
  // reference from `song` (the latent rows so far, [rows, 128]); the
  // noise is the song seed's 768 streaming rows (whole: `frames` rows).
  bool generate_window(const Text& prompt, const Text& lyric,
                       const std::int32_t* song_codes,
                       const ace_music::DitWindow& w,
                       const std::vector<float>& song,
                       const std::vector<float>& noise,
                       std::vector<float>* latent, std::string* err);

  // MLX's mx.random.normal((rows, 128), key=mx.random.key(seed)) in f32,
  // bit for bit (on the GPU, as MLX draws it).
  bool noise(std::uint64_t seed, int rows, std::vector<float>* out,
             std::string* err);
  // silence_latents [rows, 128] (f32).
  const std::vector<float>& silence() const noexcept { return _silence; }

  // Row-major [frames, 128] -> channel-major [128, frames] (the decoder's
  // latent layout).
  static std::vector<float> channel_major(const std::vector<float>& rows,
                                          int frames);

  // FLOPs counted since load (GEMMs + attention), forwards run.
  std::uint64_t flops_counted() const noexcept { return _flops.flushed(); }
  long forwards() const noexcept { return _forwards; }
  // The backbone's tiers' scratch at a forward of `rows` rows (the int8
  // context's and SageAttention's), inside window_scratch_bytes.
  static std::uint64_t accel_bytes(const Config& c, int rows);
  // What engaged: the backbone's int8 tier (-1 off), its int8 GEMMs and
  // its attention calls on SageAttention (pv8: with the int8 P*V) since
  // load.
  int i8_tier() const noexcept;
  long i8_gemms() const noexcept;
  long sage_calls() const noexcept { return _sage_calls; }
  long sage_pv8_calls() const noexcept { return _sage_pv8_calls; }

private:
  MetalAceMusicDit() = default;

  struct Norm {
    metal_compute::SharedBuffer w;
  };
  // w [N, K], b [N] or empty; a backbone block projection on a holding
  // int8 tier holds its codes and scales instead (relayvsr::Proj).
  using Lin = relayvsr::Proj;
  struct Layer {
    bool full = false;
    metal_compute::SharedBuffer in_norm, post_norm;
    // attention: [q|gate per head (Hq * 512) | k | v] x H
    Lin qkv, o;
    metal_compute::SharedBuffer q_norm, k_norm;
    // DeltaNet: [qkv 6144 | z 2048 | b 16 | a 16] x H
    Lin gdn_in, gdn_out;
    metal_compute::SharedBuffer conv_w, A_log, dt_bias, gdn_norm;
    // MLP: [gate | up] x H, down
    Lin gate_up, down;
    // refiner
    metal_compute::SharedBuffer ref_k, ref_v, ref_scale;
  };
  struct StackW {
    Stack s;
    std::vector<Layer> layers;
    metal_compute::SharedBuffer final_norm;
    bool backbone = false;
    bool bf16 = false;  // its element type
  };
  // One element type's kernels and GEMM route.
  struct Elt {
    bool loaded = false;
    std::unique_ptr<relayvsr::Ops> ops;
    metal_compute::ComputeLibrary lib, lib_gdn;
    metal_compute::ComputeFunction fn_rms, fn_add_rms, fn_attn_qk,
        fn_attn_gate, fn_gdn_qk, fn_gated_norm, fn_swiglu, fn_silu, fn_add,
        fn_copy, fn_refiner, fn_normal, fn_conv, fn_step;
    std::map<unsigned, metal_compute::ComputeFunction> attn;
  };
  Elt& E() noexcept { return _e[_bf ? 1 : 0]; }
  bool load_elt_(bool bf16, std::string* err);
  struct Scratch {
    int rows = 0;
    metal_compute::SharedBuffer h, n, f, cv, qn, y, mix, u, decay, beta,
        st0, st1, cst, cos, sin, prm;
  };

  bool init_(unsigned parts, std::string* err);
  bool load_stack_(const std::string& prefix, const std::string& norm,
                   const Stack& s, bool backbone, StackW* out,
                   std::string* err);
  Lin lin_(const std::string& w, const std::string& b, int N, int K,
           bool transpose = false);
  Lin fused_(const std::string& key, const std::vector<std::string>& names,
             int K);
  metal_compute::SharedBuffer elt_(const std::string& name);
  metal_compute::SharedBuffer f32_(const std::string& name);
  bool rows_read_(const std::string& name, const std::int32_t* ids, int n,
                  void* dst) const;

  static void stack_sizes_(const Config& c, const Stack& s, bool backbone,
                           std::vector<std::size_t>* v);
  static std::vector<std::size_t> scratch_sizes_(const Config& c,
                                                 const Stack& s, int rows,
                                                 bool backbone);
  bool ensure_scratch_(Scratch* sc, const Stack& s, int rows,
                       bool backbone);
  void rope_(Scratch* sc, const Stack& s, int rows);

  // The stack over sc->h's `rows` rows (input already in h): its final
  // norm into sc->n. `a0` the first audio row (backbone; rows: none).
  bool run_stack_(const StackW& st, Scratch* sc, int rows, bool causal,
                  int a0, Capture* capture, std::string* err);
  void gemm_(metal_compute::ComputeEncoder& enc,
             const metal_compute::SharedBuffer& x, std::size_t x_off,
             const Lin& l, const metal_compute::SharedBuffer& y,
             std::size_t y_off, int M, bool block = false);
  void add_rms_(metal_compute::ComputeEncoder& enc, Scratch* sc, int rows,
                int H, const metal_compute::SharedBuffer* y, bool y_rev,
                const metal_compute::SharedBuffer& w, bool n_rev, int a0,
                float eps);
  void attention_(metal_compute::ComputeEncoder& enc, const StackW& st,
                  const Layer& L, Scratch* sc, int rows, bool causal);
  void gdn_(metal_compute::ComputeEncoder& enc, const StackW& st,
            const Layer& L, Scratch* sc, int rows);
  void mlp_(metal_compute::ComputeEncoder& enc, const StackW& st,
            const Layer& L, Scratch* sc, int rows);
  bool layer_reversed_(const StackW& st, int i) const;
  const metal_compute::ComputeFunction& attn_fn_(bool causal, int rows,
                                                 int i8 = 0);
  // Before a forward, no encoder open: the int8 context's pending tunes
  // and both scratches at the forward's rows.
  bool reserve_accel_(int rows, std::string* err);
  Lin block_lin_(const std::string& key,
                 const std::vector<std::string>& names, int N, int K);
  metal_compute::SharedBuffer fused_build_(
      const std::vector<std::string>& names, int N, int K) const;

  // The window's constant inputs (prefix rows, the audio cat's constant
  // columns, the music rows), then one forward's velocity from them.
  bool begin_window_(const Text& prompt, const Text& lyric, int frames,
                     const float* source, const std::int32_t* mask,
                     const std::int32_t* codes, std::string* err);
  bool forward_(const float* value, float t, std::vector<float>* out,
                Capture* capture, std::string* err);

  Config _cfg;
  std::shared_ptr<WeightSet> _ws;
  metal_compute::MetalCompute* _mc = nullptr;
  Elt _e[2];
  bool _bf = false;  // the element type the next encodes run in
  unsigned _parts = 0;
  std::string _file;           // dit/weights.safetensors
  std::uint64_t _data0 = 0;    // its first data byte

  StackW _tower[2], _back;
  // the flow
  Lin _target, _src, _prompt_p, _lyric_p, _proj_in, _music_p, _t0, _t2,
      _proj_out, _head;
  metal_compute::SharedBuffer _mask_embed, _time_embed, _music_embed,
      _vocal;
  std::vector<float> _silence;
  int _silence_rows = 0;

  metal_compute::ComputeLibrary _lib_attn, _lib_attn_nax;
  bool _nax = false;

  metal_compute::CommandStream _stream;
  Scratch _tsc, _bsc;
  // per-window state
  int _P = 0, _L = 0, _F = 0, _S = 0;
  metal_compute::SharedBuffer _pre, _cat, _music, _t_in, _t_mid, _val,
      _tgt, _vel, _ids;
  mutable GpuFlopsTally _flops;
  long _forwards = 0;
  // SageAttention on the backbone (Config::sage_attn, matrix cores).
  std::unique_ptr<MetalSageAttention> _sage;
  sage::Config _sage_cfg;
  long _sage_calls = 0, _sage_pv8_calls = 0;
};

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_ACE_MUSIC_METAL_ACE_MUSIC_DIT_H
