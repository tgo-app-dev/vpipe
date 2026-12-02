#ifndef VPIPE_GENERATIVE_MODELS_TOKENIZER_H
#define VPIPE_GENERATIVE_MODELS_TOKENIZER_H

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "common/vpipe-api.h"

VPIPE_API_BEGIN

namespace vpipe {
class SessionContextIntf;
}

namespace vpipe::genai {

class GgufFile;

// Hugging Face style byte-level BPE tokenizer parsed from a
// `tokenizer.json` file. Covers the Llama / Qwen / GPT-2 family of
// vocabularies: model.type == "BPE", a byte-level alphabet, and a
// (optionally absent) pre-tokenizer regex that splits raw input
// into chunks before BPE merging.
//
// v1 scope (this commit):
//
//   * Encoder: pre-tokenizer regex (std::regex / ECMAScript syntax,
//     no \p{L}/\p{N}) followed by byte-level encoding and BPE
//     merging. Real-Llama-3.1's Unicode-aware regex requires a
//     follow-up backend.
//   * Decoder: bulk + streaming. The streaming decoder buffers
//     partial UTF-8 sequences across tokens so callers never see
//     a half-codepoint chunk.
//   * Special tokens: looked up by symbolic name (e.g.
//     "<|begin_of_text|>"). They are NOT auto-recognized in input
//     text -- callers prepend the appropriate id explicitly.
//
// Thread safety: a constructed Tokenizer is immutable; encode(),
// decode(), step(), and special_token_id() are MT-safe. The
// StreamDecoder holds per-stream state and is owned by one thread
// at a time.
class Tokenizer {
public:
  // Build from a tokenizer.json file. Returns nullptr on failure
  // (failure reported through `session->warn()`).
  static std::unique_ptr<Tokenizer>
  from_huggingface_json(std::string_view          path,
                        const SessionContextIntf* session);

  // For round-trip tests and other callers that already have the
  // tokenizer.json content in memory: parse from a literal string.
  // `tag` appears in error messages so the caller knows what was
  // being parsed.
  // Build from an open GGUF checkpoint's embedded tokenizer (the
  // `tokenizer.ggml.*` metadata: tokens / merges / token_type / model / pre).
  // Used for pure-GGUF model dirs that ship no tokenizer.json. The
  // `tokenizer.ggml.model` field selects the scheme, matching the HF fast
  // tokenizer: "gpt2" -> GPT-2 byte-level BPE (Qwen, Llama-3 -- the Ġ/Ċ
  // alphabet + the \p{L}/\p{N} pre-tokenizer); "llama" / other SentencePiece
  // (Gemma) -> metaspace BPE (U+2581 marker + ByteFallback). nullptr on failure.
  static std::unique_ptr<Tokenizer>
  from_gguf(const GgufFile& gguf, const SessionContextIntf* session);

  // Build from a tiktoken rank file (`<base64 bytes> <rank>` per line,
  // e.g. the `qwen.tiktoken` YuE2 ships in place of a tokenizer.json).
  // There is no merges list: the pair BPE merges is the adjacent pair
  // whose concatenation has the lowest rank, which is how tiktoken
  // itself encodes. The pre-tokenizer is the Qwen pattern -- the
  // \p{L}/\p{N} split, one digit per pre-token. `specials` take the ids
  // after the last rank, in order. nullptr on failure.
  static std::unique_ptr<Tokenizer>
  from_tiktoken(std::string_view                  path,
                std::span<const std::string>      specials,
                const SessionContextIntf*         session);

  // For round-trip tests and other callers that already have the
  // tokenizer.json content in memory: parse from a literal string.
  // `tag` appears in error messages so the caller knows what was
  // being parsed.
  static std::unique_ptr<Tokenizer>
  from_huggingface_string(std::string_view          json,
                          std::string_view          tag,
                          const SessionContextIntf* session);

  ~Tokenizer();

  Tokenizer(const Tokenizer&)            = delete;
  Tokenizer& operator=(const Tokenizer&) = delete;

  // Encode UTF-8 text. Does NOT add BOS/EOS or any other special
  // marker; callers (typically the chat template) prepend the
  // appropriate special id via special_token_id() if needed.
  std::vector<std::int32_t>
  encode(std::string_view text) const;

  // Bulk decode. Same byte-level + special-token rules as the
  // streaming decoder, but materialises the whole string at once.
  std::string
  decode(std::span<const std::int32_t> ids) const;

  // Per-generation streaming decoder state. Holds at most a few
  // pending UTF-8 continuation bytes between calls.
  struct StreamDecoder {
    std::string pending;   // bytes that don't yet form a complete
                           // UTF-8 sequence
  };

  StreamDecoder
  make_stream_decoder() const;

  // Feed one token id, get back the next renderable text chunk.
  // The chunk is the longest prefix of the cumulative byte stream
  // that ends on a complete UTF-8 codepoint. Empty when the new
  // id closes a multi-byte sequence whose start is still in the
  // pending buffer (rare; a 4-byte codepoint split across tokens
  // can produce up to three empty step() returns in a row).
  std::string
  step(StreamDecoder& sd, std::int32_t id) const;

  // Look up a special token id by symbolic name (e.g.
  // "<|begin_of_text|>"). Returns -1 when the name is unknown.
  std::int32_t
  special_token_id(std::string_view name) const;

  // Collapse every run of whitespace to one space and strip the ends.
  //
  // This is NOT part of any tokenizer.json -- it is the preprocessing
  // the T5 family's callers apply before tokenizing, and both
  // transformers' T5Tokenizer and diffusers' WanPipeline.prompt_clean do
  // it. Skipping it is not cosmetic: a trailing space becomes a real
  // extra token, and a tab or newline becomes UNKNOWN (the metaspace
  // substitution only knows about ' '), so the model is conditioned on a
  // prompt with a hole in it. Exposed here rather than hidden inside
  // encode() because it is a caller's convention, not the model's --
  // a tokenizer must still reproduce its own tokenizer.json exactly.
  static std::string whitespace_clean(std::string_view text);

  // Vocab size including special tokens. The id space is dense in
  // [0, vocab_size()).
  std::int32_t vocab_size() const noexcept;

  // For diagnostics + tests.
  bool has_pre_tokenizer() const noexcept;
  std::size_t merge_count() const noexcept;
  std::size_t special_token_count() const noexcept;

private:
  // tokenizer-stream.h's step reaches Impl through it (tokenizer.cc):
  // the same decode with the reasoning block's state, which
  // StreamDecoder cannot carry. A friend CLASS, so this installed header
  // names, and the library exports, no function for it.
  friend struct ReasoningStreamAccess;
  Tokenizer();
  class Impl;
  std::unique_ptr<Impl> _impl;
};

}

VPIPE_API_END

#endif
