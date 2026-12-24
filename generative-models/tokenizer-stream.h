#ifndef VPIPE_GENERATIVE_MODELS_TOKENIZER_STREAM_H
#define VPIPE_GENERATIVE_MODELS_TOKENIZER_STREAM_H

// A GENERATION'S STREAMED DECODE THAT FOLLOWS ITS REASONING BLOCK.
//
// Tokenizer::step rewrites a family's reasoning tokens to the unified
// thinking markers, one token at a time, with no memory of the block: a
// block closes at the family's text content token. Inkling 2 may go
// from its reasoning message straight to a tool call's message, with no
// text message between: its block closes at the reasoning MESSAGE's end
// too, and only an open block closes -- which needs the block's state
// between tokens. Tokenizer::StreamDecoder cannot carry it: installed,
// its layout is frozen in the plugin ABI (a plugin allocates it, and the
// library constructs and writes it). So the state lives here, in a
// header the tree compiles and the install does not ship, and every
// in-tree streamer decodes through it; Tokenizer::step keeps its rule
// for plugins. Tokenizer::decode, whose state is its own call's, takes
// the same rule as this.

#include <cstdint>
#include <string>

#include "generative-models/tokenizer.h"

namespace vpipe::genai {

struct ReasoningStream {
  Tokenizer::StreamDecoder sd;
  bool in_thinking = false;   // a reasoning block is open
  // A family whose messages carry text headers (Muse Glimmer): inside
  // one, and its text so far.
  bool in_header = false;
  std::string header;
};

ReasoningStream make_reasoning_stream(const Tokenizer& tok);

// Tokenizer::step, the block followed: the next renderable chunk.
std::string step(const Tokenizer& tok, ReasoningStream& rs, std::int32_t id);

}  // namespace vpipe::genai

#endif
