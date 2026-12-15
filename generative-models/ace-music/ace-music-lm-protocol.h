// ace-music-lm-protocol.h -- ACE-Music V1 Flash's writing protocol over
// its looped language model: the prompt a request makes, the three stages
// (a plan, an optional ABC score, the music tokens), their masks, stops,
// limits and samplers, the plan's retries and given fields, the score's
// unfinished-bar cut and the duration rules; out come the music tokens
// (25 a second) and the DiT's conditions.
//
// The reference (acemusic/lm/{contract,stages}.py, acemusic/options.py,
// acemusic/backend/pytorch/lm_transformers.py) was READ, not run.
//
// WHAT IS NOT THE REFERENCE'S: the draw. Each stage samples off its own
// generator (std::mt19937_64 at the stage's seed: the plan seed + attempt
// x 1000003, the score the seed, the music the seed + 1), so a request is
// reproducible for a seed but not torch.multinomial's tokens. Everything
// before the draw -- mask, window penalty, temperature, softmax, top-k and
// top-p -- is the reference's; the top-p is the Mac (MLX) backend's rule
// (the nucleus measured against the top-k mass, renormalized), not the
// Transformers runtime's whole-mass one.

#ifndef VPIPE_GENERATIVE_MODELS_ACE_MUSIC_ACE_MUSIC_LM_PROTOCOL_H
#define VPIPE_GENERATIVE_MODELS_ACE_MUSIC_ACE_MUSIC_LM_PROTOCOL_H

#include "generative-models/ace-music/ace-music-params.h"
#include "generative-models/ace-music/metal-ace-music-dit.h"
#include "generative-models/ace-music/metal-ace-music-drafter.h"
#include "generative-models/ace-music/metal-ace-music-lm.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace vpipe::genai {
class Tokenizer;
}

namespace vpipe::genai::ace_music {

struct LmRequest {
  std::string caption, lyrics;
  double duration = 0;      // seconds; 0 = the plan's
  double max_duration = 0;  // 0 = 600
  double bpm = 0;           // 0 = not given
  std::string keyscale, timesignature;  // empty = not given
  bool abc = true;    // the model writes an ABC score
  bool music = true;  // the music tokens
  std::string score;  // a cover's ABC score (forces abc)
  std::int64_t seed = 0;
  LmSamplingSet sampling;
};

// options.validate_options' rules for the fields above: strips, the 4096
// character bound, the duration clamps, a cover score's completion and
// its key / metre / tempo as given values. False with `err`.
bool validate_request(LmRequest* r, std::string* err);

// ---- the prompt (contract.py) ----
bool is_instrumental_lyric(const std::string& lyrics);
// "# Caption\n...\n\n# Lyric\n...\n", cut at 4096 code points. Empty
// with `err` on an empty caption.
std::string prepare_user_prompt(const std::string& caption,
                                const std::string& lyrics,
                                std::string* err);
std::string build_chat_prompt(const std::string& user);
// The whole chat prefix a request's stages read, "use_abc" as asked.
std::string chat_prompt(const LmRequest& r, bool use_abc, std::string* err);
// The given plan fields, in the plan's order (bpm, duration, keyscale,
// timesignature as the request gives them).
std::vector<std::pair<std::string, std::string>>
given_fields(const LmRequest& r);

// ---- the plan (stages.py, contract.py) ----
// The plan cut at the first given field it lacks or writes otherwise,
// with that field appended as given; none when every field reads as given.
std::optional<std::string>
given_plan_prefix(const std::string& plan,
                  const std::vector<std::pair<std::string, std::string>>&
                      given);
struct PlanMeta {
  std::string caption;   // usable, or empty
  std::string bpm, keyscale, timesignature, language;  // str(value)
  std::string duration;  // str(value); empty = absent
  bool has_duration = false;
  double duration_value = 0;  // float(value) when it reads as one
  bool duration_numeric = false;
};
// parse_cot_metadata: the text between the think tags as YAML.
bool parse_plan(const std::string& plan, PlanMeta* out, std::string* err);
// replace_cot_field: one value changed in place (added before </think>
// when absent).
std::string replace_plan_field(const std::string& plan,
                               const std::string& key,
                               const std::string& value);
// ---- the score ----
std::string completed_abc_prefix(const std::string& text);

// ---- formatting as Python prints numbers ----
std::string py_g15(double v);  // format(v, ".15g")
std::string py_str(double v);  // str(int(v)) when whole, else repr(v)

// ---- the sampler (lm_transformers.pick) ----
// One id from `logits` (head.count() values over `head`'s rows): window
// penalty over `history`, temperature, softmax, top-k then top-p
// measured against the top-k mass (the MLX backend's truncate),
// renormalized, drawn with `rng`.
std::int32_t pick(const std::vector<float>& logits, const HeadRows& head,
                  const LmSampling& s,
                  const std::vector<std::int32_t>& history,
                  std::mt19937_64& rng);

// pick()'s distribution, apart: the ids taken (in the order the draw
// walks them), their probabilities before renormalizing, and the sum the
// draw scales by (a probability is p / ks). draw(dist(...)) IS pick().
struct LmDist {
  std::vector<std::int32_t> ids;
  std::vector<float> p;
  double ks = 0;
  // An id's probability (0 when not taken).
  double prob(std::int32_t id) const;
};
void dist(const std::vector<float>& logits, const HeadRows& head,
          const LmSampling& s, const std::vector<std::int32_t>& history,
          LmDist* out);
std::int32_t draw(const LmDist& d, std::mt19937_64& rng);

// The standard speculative acceptance (Leviathan et al.; the reference's
// sampled_round): draft d, drawn from q, is kept with probability
// min(1, p(d) / q(d)); a rejected position is redrawn from
// norm(max(0, p - q)) (p itself where that is empty). `u` is the accept
// test's uniform in [0, 1). Returns true when kept; else *redraw is set.
bool accept_draft(const LmDist& p, const LmDist& q, std::int32_t d,
                  double u, std::mt19937_64& rng, std::int32_t* redraw);
// Test seam: 1 draws the residual unnormalized, 2 ignores q (accepts
// with probability p). Each must fail the distributional test.
void set_test_accept_mutation(int m);

// ---- a run ----
struct LmStageStats {
  int prefill_tokens = 0;
  double prefill_seconds = 0;
  int tokens = 0;           // sampled
  double decode_seconds = 0;
  int runs = 0;             // sample() calls (retries, forced fields)
  // Speculative rounds (DSpark): verifies run, drafts proposed and kept,
  // the drafter's time (inside decode_seconds), plain steps between.
  int rounds = 0, drafted = 0, accepted = 0, steps = 0;
  double draft_seconds = 0;
  // Inside decode_seconds too: the verifies (the target's forward and
  // head read back), the host's draws and acceptance after them, the
  // commits (K/V rollback, the drafter's ingest), the plain steps.
  double verify_seconds = 0, accept_seconds = 0, commit_seconds = 0,
         step_seconds = 0;
  // The stage's tokens drawn when the chooser let the drafter go (-1:
  // never).
  int let_go_at = -1;
};

// How many drafts a round proposes: measured per stage (the rounds' cost
// against each draft position's kept share, Inkling 2's DraftChoice; 0
// drafts -- a plain step -- is an arm), or pinned.
struct DraftChoice {
  static constexpr int kArms = 8;          // 0 .. 7 drafts
  static constexpr int kTries = 4;   // the first untimed
  static constexpr double kDecay = 0.98;   // the shares' memory
  static constexpr double kCostKeep = 0.9; // a count's cost average
  // A round's ms at each count; no draft's is the target's step ALONE
  // (what a round costs once the drafter is let go).
  double ms[kArms] = {};
  int n[kArms] = {};
  double tried[kArms] = {}, kept[kArms] = {};  // draft position i (from 1)
  long rounds = 0;
  // Settled picks in a row whose best was no draft at all; past
  // kGiveUp the stage lets the drafter go (no captures, no ingest: a
  // plain step), and so does every later call of the stage.
  static constexpr int kGiveUp = 16;
  int zero_run = 0;
  bool gave_up = false;
  int pick(int most);
  void note(int nd, double ms_per_round, int kept_n);
  double expect(int k) const;
};

// Speculative decoding of the stages: a drafter (null = plain), the
// drafts a round (-1 measured, else pinned at min(n, the stage's cap)).
// The acceptance rule: DraftAcceptance above.
// How a sampled round keeps its drafts: REJECTION (the default) samples
// each draft from the drafter's own processed distribution q and keeps it
// with probability min(1, p / q) -- the output follows the target's
// distribution, not the plain decode's draws; EXACT drafts the drafter's
// argmax and keeps a draft while the target's draw (the plain decode's,
// from the same seed) equals it -- token for token the plain decode.
// Greedy (top-k 1) is the plain decode under either.
enum class DraftAcceptance { kRejection, kExact };

struct LmDraft {
  MetalAceMusicDrafter* drafter = nullptr;
  DraftAcceptance acceptance = DraftAcceptance::kRejection;
  int drafts = -1;
  // Measured, at least this many a round where the cap allows ("on").
  int least = 0;
  // The stages' caps (the MLX runtime's DRAFT_CAP at width 1).
  int cap_plan = 7, cap_abc = 7, cap_music = 4;
};

struct LmResult {
  std::string plan;   // "<think>...</think>", the duration as conditioned
  std::string score;  // the ABC, through its last bar, no "</abc>"
  std::vector<std::int32_t> music_codes;  // 0..32767, 25 a second
  // The DiT's conditions.
  std::string caption;      // the plan's, else the request's
  bool caption_from_plan = false;
  std::string lyrics;
  Metas metas;              // bpm, timesignature, keyscale, duration
  std::string language;     // the plan's (may be empty)
  int plan_attempts = 0;    // retries of the plan
  int plan_forced = 0;      // given-field rewrites
  bool score_cut = false;   // an unclosed score cut at its last bar
  bool score_dropped = false;  // no bar: music without a score
  LmStageStats plan_stats, abc_stats, music_stats;
};

// Drive the stages. `progress`, when set, hears (stage, tokens) as a
// stage samples; returning false stops the run (an error "stopped").
// `on_music`, when set, sees the music codes so far after each one is
// drawn -- `out`'s DiT conditions (caption, lyrics, metas, language) are
// already filled then -- and stops the run likewise: a caller renders
// streaming windows there, between the music tokens.
bool run_lm(MetalAceMusicLm& lm, const Tokenizer& tok,
            const LmRequest& request, LmResult* out, std::string* err,
            const std::function<bool(const char*, int)>& progress = {},
            const std::function<bool(const std::vector<std::int32_t>&)>&
                on_music = {},
            const LmDraft& draft = {});

// The prompt's ids as the reference's tokenizer.encode makes them
// (added tokens split out of the text).
std::vector<std::int32_t> encode_text(const Tokenizer& tok,
                                      const std::string& text);

// The ids' text as the reference's tokenizer.decode writes it: the
// think tags literal (vpipe's Tokenizer renders them as its markers).
std::string decode_text(const Tokenizer& tok,
                        const std::vector<std::int32_t>& ids);

}  // namespace vpipe::genai::ace_music

#endif
