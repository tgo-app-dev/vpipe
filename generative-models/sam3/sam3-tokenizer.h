// SAM 3's text tokenizer: CLIP's byte-level BPE as the release's
// tokenizer.json states it -- NFC, runs of whitespace to one space,
// lowercase; the CLIP split ('s 't 're 've 'm 'll 'd, letter runs, single
// digits, runs of anything else; whitespace dropped); bytes mapped as
// GPT-2's; BPE with "</w>" closing each word; <|startoftext|> ...
// <|endoftext|>, padded with <|endoftext|> to the context of 32 (the
// processor's padding="max_length"), attention mask 1 over the real ids.
//
// \p{N} is read as the decimal digits (Nd): a CLIP prompt meets Nl / No
// (Roman numerals, superscripts) rarely, and they then split as "other".
#ifndef VPIPE_GENAI_SAM3_TOKENIZER_H
#define VPIPE_GENAI_SAM3_TOKENIZER_H

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vpipe::genai::sam3 {

class ClipTokenizer {
public:
  static constexpr int kContext = 32;
  static constexpr std::int32_t kBos = 49406;
  static constexpr std::int32_t kEos = 49407;

  // tokenizer.json (its model's vocab and merges). Null with *err set.
  static std::unique_ptr<ClipTokenizer> load(const std::string& json_path,
                                             std::string* err);
  ~ClipTokenizer();

  // The ids between bos and eos, unpadded.
  std::vector<std::int32_t> encode_words(const std::string& text) const;
  // bos + ids + eos padded to kContext with eos, and the mask (1 over
  // bos .. eos). A prompt past the context keeps its first kContext - 2
  // ids and the eos, and says so through *truncated.
  void encode(const std::string& text, std::int32_t ids[kContext],
              std::int32_t mask[kContext], bool* truncated = nullptr) const;

private:
  ClipTokenizer();
  struct Impl;
  std::unique_ptr<Impl> _p;
};

}  // namespace vpipe::genai::sam3

#endif
