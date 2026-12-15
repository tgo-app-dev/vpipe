// Qwen3.8-Flash-Next as llama.cpp writes it (GGUF architecture
// `qwen4exp`): its config, its tensors presented under the Hugging Face
// names MetalQwenModel's hyper-connection loader reads, and its routed
// experts converted -- exactly -- into the expert cache's affine layout.
//
// What llama.cpp's converter changed, each restored here (MEASURED
// against the MLX oQ5e pack of the same BF16 source):
//   * every zero-centred norm is stored as 1 + w (hyper-connection,
//     q / k, the indexer's and the PLE's); the GDN's gated norm is not;
//   * ssm_a = -exp(A_log);
//   * the GDN's 48 value heads are STRIDED, GGUF head j * 16 + k holding
//     HF head k * 3 + j -- in in_proj_qkv's v rows, in_proj_z, a and b,
//     dt_bias, A_log, conv1d's v channels and out_proj's columns; put
//     back in HF order here, so the model runs one layout;
//   * the indexer's q | k is two tensors, the n-gram table one tensor
//     of 320M rows, its hash tables metadata.
//
// The non-expert projections are held as affine w8 at group 32 -- the
// form every block format here but Q6_K and IQ2_S takes EXACTLY (a
// group's scale in bf16 the only rounding); those two and the float
// sources re-encoded to it -- and the router stays dense. A routed expert is converted from its blocks to
// affine codes at group 32 with NOTHING rounded but each group's scale
// and bias in the compute dtype (ggml-blocks.h: to_affine32), at one
// gate|up width and one down width for the whole stack (the widest any
// layer needs; a narrower layer's codes widen exactly).
#ifndef VPIPE_GENERATIVE_MODELS_GGUF_QWEN4EXP_H
#define VPIPE_GENERATIVE_MODELS_GGUF_QWEN4EXP_H

#include "generative-models/shared/gguf-convert.h"
#include "generative-models/shared/gguf-read.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace vpipe::genai {

class GgufFile;
struct ModelConfig;

// A `qwen4exp` GGUF's config, as the safetensors release's config.json
// would give it (architecture Qwen4ExpForConditionalGeneration -- or
// Qwen4MoeForConditionalGeneration where the file is Qwen4's, see
// gguf_is_qwen4 -- its text_config, the w8 group). A file carrying its
// MTP head as llama.cpp's `nextn` blocks (qwen4exp.nextn_predict_layers)
// states the model's layers without them and mtp_num_hidden_layers.
bool gguf_to_qwen4exp_config(const GgufFile& g, ModelConfig* out);

// Whether a `qwen4exp` GGUF is Qwen4's (Qwen/Qwen4-35B-A3B and its
// series) rather than Qwen3.8-Flash-Next: llama.cpp names its
// pre-tokenizer "qwen4", and its chat template is Qwen4's protocol (the
// reasoning-effort system turn). The two are one architecture; what
// differs is the conversation format.
bool gguf_is_qwen4(const GgufFile& g);

// The layers a `qwen4exp` GGUF's model has: block_count less its MTP
// head's nextn blocks.
int gguf_qwen4exp_main_layers(const GgufFile& g);

// A STANDALONE MTP head for a `qwen4exp` model -- unsloth's
// MTP/mtp-*.gguf: Qwen's updated head (2026-12-07, trained to draft
// several tokens) published apart, its nextn block alone beside a token
// table and head the model has already -- named by file, or the one in a
// folder. "" none.
std::string gguf_qwen4exp_head_file(const std::string& path);

// Whether `g` is such a head file (its nextn block alone, no layer of the
// model): never the model, wherever it is found (model-detect).
bool gguf_qwen4exp_is_head(const GgufFile& g);

// Whether `head` (a gguf_qwen4exp_head_file) is a head for the model GGUF
// `model`: the same architecture, layers and widths. False, with *err,
// where it is not.
bool gguf_qwen4exp_head_fits(const std::string& model,
                             const std::string& head, std::string* err);

// That head in place of the one `model` carries (GgufFile::overlay over
// its nextn block), before any converter or reader is made over it.
bool gguf_qwen4exp_take_head(GgufFile& model, const std::string& head,
                             std::string* err);

// A part of one fused GGUF tensor: rows [r0, r0 + nrows) and columns
// [c0, c0 + ncols) of it (0 rows / cols: the rest), columns on the
// format's block grid.
struct GgufQwen4ExpSlice {
  std::int64_t r0 = 0, nrows = 0, c0 = 0, ncols = 0;
};

class GgufQwen4ExpConverter : public GgufConverterBase {
public:
  explicit GgufQwen4ExpConverter(const GgufFile* gguf);
  ~GgufQwen4ExpConverter() override;
  GgufQwen4ExpConverter(const GgufQwen4ExpConverter&) = delete;
  GgufQwen4ExpConverter& operator=(const GgufQwen4ExpConverter&) = delete;

  const std::vector<ConvertedTensorSpec>& specs() const override {
    return _specs;
  }
  bool convert(const ConvertedTensorSpec& spec, std::uint8_t* dst) override;
  std::size_t staged_bytes() const override;

  // The routed experts' widths (gate|up, down) and group.
  int gate_bits() const { return _gb; }
  int down_bits() const { return _db; }

private:
  enum class Kind {
    kW8,        // decoded, re-encoded affine w8 g64 (weight/scales/biases)
    kF32,       // a float tensor as f32 (minus one, permuted, A_log)
    kI64,       // a metadata int array
    kExpert,    // a routed-expert stack (weight/scales/biases)
  };
  struct Src {
    Kind kind = Kind::kF32;
    int part = 0;                        // 0 weight, 1 scales, 2 biases
    std::vector<std::string> gguf;       // row-concatenated sources
    std::string key;                     // kI64: the metadata key
    bool minus_one = false;              // zero-centred norm: 1 + w stored
    bool a_log = false;                  // ssm_a -> log(-ssm_a)
    int vrows = 0;      // permute v-head row blocks from this row on
    int vcols = 0;      // permute v-head column blocks (out_proj)
    int vunit = 0;      // rows (cols) a v-head (0: no permutation)
    int bits = 8;       // kExpert
    // A SLICE of one source (a fused tensor's part): rows [r0, r0 +
    // nrows) and columns [c0, c0 + ncols) of it; 0 rows / cols = all.
    // Columns on the format's block grid.
    std::int64_t r0 = 0, nrows = 0, c0 = 0, ncols = 0;
  };
  using Slice = GgufQwen4ExpSlice;
  void build_();
  void add_w8_(const std::string& hf, std::vector<std::string> gguf,
               int vrows = -1, int vunit = 0, bool vcols = false,
               Slice slice = {});
  // One layer's tensors: block `l` under the Hugging Face prefix `p`
  // (a main layer's, or the MTP head's "mtp.layers.0.").
  void add_layer_(int l, const std::string& p, bool full);
  // A hyper-connection block `hf` from the GGUF's `g` + _norm / _down /
  // _up (/ _inject) -- or down and inject fused (`g`_down_inject).
  void add_hc_(const std::string& hf, const std::string& g, bool inject);
  void add_f32_(const std::string& hf, const std::string& gguf,
                bool minus_one = false, int vunit = 0, int vrow0 = 0,
                bool a_log = false);
  void add_i64_(const std::string& hf, const std::string& key);
  void add_expert_(const std::string& hf, const std::string& gguf, int bits);
  // HF v-head h's GGUF head (llama.cpp strides them).
  int v_src_(int h) const;
  // One projection's products from its one pass: its scales and biases
  // (bf16), and its codes where a scale or bias was asked for first --
  // mapped, kept until each part is served, the sources dropped as the
  // pass ends. At most kHeldW8 projections' (a load that never asks a
  // part rebuilds rather than holds).
  struct W8 {
    MappedBytes scales, biases, codes;
    bool built = false;
    int served = 0;
    std::uint64_t used = 0;   // the last call that touched it (LRU)
  };
  std::uint64_t _w8tick = 0;
  static constexpr std::size_t kHeldW8 = 3;
  // The codes into `codes` (nullptr: kept in `out`) and the groups into
  // `out`; the sources let go after.
  bool build_w8_(const Src& s, W8& out, std::uint8_t* codes) const;

  const GgufFile* _g;
  // The blocks READ uncached (gguf-read.h), not faulted through the
  // mapping: the routed experts and the w8 projections' sources.
  std::unique_ptr<GgufReader> _rd;
  // convert() one call at a time (the WeightSet's lock serializes its
  // callers already: this keeps the contract here).
  std::mutex _mu;
  std::vector<ConvertedTensorSpec> _specs;
  std::unordered_map<std::string, Src> _src;
  std::unordered_map<std::string, W8> _w8;    // by projection base name
  // A routed-expert stack's parts not yet served (codes, scales, biases):
  // the first part asked for converts the stack once -- its source read
  // once -- and keeps the other two here until they are asked for.
  // The stacks' parts not yet served, at most kHeldStacks stacks' -- the
  // least recently used let go when a fourth begins (its parts reconverted
  // if asked later). The loader asks a layer's gate and up parts
  // interleaved (gate's codes, up's codes, gate's scales, ...): ONE stack
  // held reconverted each three times, a cold Flash-Next load 18 -> 25 s
  // (MEASURED). Each slot's bytes are mapped and REUSED from layer to
  // layer. Load-time memory no plan books: a slot's two kept parts
  // (scales and biases, ~1/4 of a stack's codes, in the loader's order).
  static constexpr int kHeldStacks = 3;   // a layer's gate, up, down
  struct XParts {
    std::string base;
    bool kept[3] = {false, false, false};
    std::uint64_t used = 0;               // the last call that touched it
    MappedBytes buf[3];
  };
  XParts _xp[kHeldStacks];
  std::uint64_t _xtick = 0;
  // Every routed-expert part not yet served, by name: empty, the slots
  // and the reader's pool are let go -- whatever order the parts came in,
  // however often a stack was converted.
  std::unordered_set<std::string> _xparts_left;
  void release_experts_();
  int _nk = 16, _nv = 48;                     // GDN key / value heads
  int _vd = 128, _kd = 128;                   // their dims
  int _hc_s = 4, _hc_r = 0;                   // hyper-connection S, rank
  int _interval = 4;
  int _gb = 0, _db = 0;                       // the experts' widths
};

// A routed expert's GGUF rows into the expert cache's affine parts (see
// LayerLoad::affine_expert_parts: gate|up interleaved by row, then down;
// group 32). `gate`, `up` and `down` are one expert's slab of each stack
// as the file holds it ([N, K] rows of blocks); `bf16` the compute dtype
// the scales and biases are written in. False where a format has no
// exact affine form at the stack's widths.
bool qwen4exp_expert_to_affine(std::uint32_t gate_type,
                               const std::uint8_t* gate,
                               std::uint32_t up_type, const std::uint8_t* up,
                               std::uint32_t down_type,
                               const std::uint8_t* down, int I, int H,
                               int gb, int db, bool bf16,
                               std::uint8_t* const* dst);

// The PLE table's rows (per_layer_token_embd) decode: `n` rows of `dim`
// values of `type` at `src` into bf16 or f16.
bool qwen4exp_rows(std::uint32_t type, const std::uint8_t* src,
                   std::int64_t n, int dim, bool bf16, std::uint16_t* out);

}  // namespace vpipe::genai

#endif  // VPIPE_GENERATIVE_MODELS_GGUF_QWEN4EXP_H
