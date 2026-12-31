#ifndef VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_TEXT_H
#define VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_TEXT_H

// MAGI-2-preview's text conditioning, as the release's
// inference/model/qwen35.py and inference_engine.py do it (read, not run):
//
//   * the RAW prompt, no chat template -- a JSON caption (the release's
//     prompt enhancer writes one, {"global_layer": ..., "dynamic_layer":
//     ...}) is first turned into a compact markdown (json_to_compact_
//     markdown), anything else passed as written;
//   * Qwen's tokenizer with a pre-tokenizer step in front that ISOLATES
//     every CJK character (a Split, behavior "isolated") -- and, as its
//     regex engine reads the pattern, every character from '0' to 'U'
//     too (see magi2-text.cc) -- truncated at 7000 tokens;
//   * the condition is Qwen3.5-27B's hidden_states[-3] -- the un-normed
//     output of its third-to-last layer -- every row kept;
//   * the negative is a fixed prompt (DEFAULT_NEGATIVE_PROMPT);
//   * image-to-video addresses the image from the prompt: the text gets
//     "reference_layer:The first frame refers to <Figure 1>" appended (a
//     JSON caption a reference_layer field instead), and the image's
//     special token is the MEAN of the condition's rows over the tokens
//     that overlap "<Figure 1>".

#include <cstdint>
#include <string>
#include <vector>

namespace vpipe {
namespace genai {

class Tokenizer;

namespace magi2 {

inline constexpr int kMaxTextTokens = 7000;
// The condition's tap counted from the end: hidden_states[-3] of the
// text model -- the output of layer n_layers - 3 (0-based).
inline constexpr int kTapFromEnd = 3;
inline constexpr const char* kFigureToken = "<Figure 1>";

// The release's default negative prompt.
const std::string& negative_prompt();

// _normalize_prompt: a prompt that parses as a JSON object or array goes
// through json_to_compact_markdown -- which returns it as written unless
// it is an object with a "global_layer" -- anything else as written.
std::string normalize_prompt(const std::string& prompt);

// _ensure_figure_tokens: a JSON object prompt gets
// "reference_layer": ["The first frame refers to <Figure 1>"] (and is
// re-serialized as Python's json.dumps(ensure_ascii=False) writes it); any
// other prompt has "reference_layer:The first frame refers to <Figure 1>"
// appended.
std::string with_figure_reference(const std::string& prompt);

// The token ids of an already-normalized text: special tokens split out
// as the HF tokenizer does, every CJK character its own pre-token, the
// rest through the tokenizer's own pre-tokenizer; at most kMaxTextTokens.
std::vector<std::int32_t> encode(const Tokenizer& tok,
                                 const std::string& text);

// The indices of the tokens of `ids` (the encode of `text`) whose bytes
// overlap `target`'s first occurrence in `text`; empty when it is absent.
std::vector<int> target_span(const Tokenizer& tok,
                             const std::vector<std::int32_t>& ids,
                             const std::string& text,
                             const std::string& target);

// ---- MAGI-2 (the base model) -----------------------------------------------
//
// inference/model/text_encoder.py (read, not run): ONE user chat message,
// rendered by Qwen3.5-27B's own chat template (no generation prompt),
//
//   <|im_start|>user\n RULES  "ref_1 / figure_1: " <image> "\n"
//   "ref_2 / video_1: " <video> "\n"  "ref_3 / audio_1: [音频素材]\n" ...
//   "User Prompt:\n" prompt <|im_end|>\n
//
// (the content stripped as Jinja's trim does), the stock tokenizer -- no
// CJK split -- and then the tail REBUILT: everything after the label
// "User Prompt:" up to <|im_end|> replaced by encode("\n") +
// encode(prompt), so the prompt is tokenized apart from the newline and
// keeps its trailing whitespace. The condition is hidden_states[-3]
// (layer 61 of 64) of the rows from the prompt's first token to the end
// (<|im_end|> and "\n" included). An audio reference is a text
// placeholder; a picture or clip its vision block, the pads counted by
// the caller (the tower's grid).
inline constexpr int kBaseMaxPromptTokens = 16384;
inline constexpr int kBaseTapFromEnd = 3;
const std::string& base_rules();

struct BaseReference {
  enum class Kind { kImage, kVideo, kAudio };
  Kind kind = Kind::kAudio;
  // A picture's or clip's MERGED grid (the tower's grid / 2 a side): its
  // pad tokens are mh x mw a cell. 0 for audio.
  int mh = 0, mw = 0;
  // A clip's cells (frames / 2) and each cell's timestamp, the
  // processor's: the mean of its two frames' index / fps (an odd count's
  // last frame repeated). A picture: one cell, no timestamp.
  int cells = 1;
  std::vector<double> cell_seconds;
};

// A clip's cell timestamps: `frames` sampled at `fps`, merged in pairs
// (Qwen3-VL's _calculate_timestamps).
std::vector<double> base_cell_seconds(int frames, double fps);

struct BasePrompt {
  std::vector<std::int32_t> ids;
  // The first row of the condition (the prompt's first token).
  int prompt_start = 0;
  // Each visual reference's pad run, a run a cell (a clip's cells are
  // runs of their own, each behind its timestamp), in order: its first
  // row and count, and the reference it belongs to.
  struct Slot {
    BaseReference::Kind kind;
    int row0 = 0;
    int count = 0;
    int ref = 0;      // index into the references given
    int cell = 0;     // the cell of that reference
  };
  std::vector<Slot> slots;
  // The 3-D rotary positions [3, ids.size()] (t | h | w), Qwen3.5's
  // get_rope_index: text one position a token; a cell's pads at the run's
  // base (t) and base + row / base + col (h / w), the next text at base +
  // max(mh, mw).
  std::vector<std::int32_t> positions;
};

// The message's ids, as the release builds them; false (with `err`) when
// the prompt is over kBaseMaxPromptTokens or the tokenizer lacks a token.
bool base_prompt(const Tokenizer& tok, const std::string& prompt,
                 const std::vector<BaseReference>& refs, BasePrompt* out,
                 std::string* err = nullptr);

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe

#endif  // VPIPE_GENERATIVE_MODELS_MAGI2_MAGI2_TEXT_H
