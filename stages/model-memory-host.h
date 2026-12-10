// model-memory-host.h -- sizing for the host's own models, beside the
// shared rules of model-memory.h.
//
// NOT INSTALLED AND NOT EXPORTED, on purpose. What is declared here sizes
// machinery no plugin can reach (the routed-expert cache lives inside the
// host's Qwen stack, which the SDK does not ship), so putting it in
// model-memory.h would export a symbol no plugin can use -- and a plugin
// that called it anyway would fail to load on every ABI-8 host built
// before it, ahead of any version or feature check. Keep it here until the
// machinery it sizes is offered to plugins, and then behind a feature.

#ifndef VPIPE_STAGES_MODEL_MEMORY_HOST_H
#define VPIPE_STAGES_MODEL_MEMORY_HOST_H

#include "generative-models/lm-run-memory.h"
#include "pipeline/memory-plan.h"
#include "stages/model-memory.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace vpipe {
class SessionContextIntf;
namespace model_memory {

// scratch_claims' key read back into its label and bytes, for the
// planner and for an in-tree stage revising what it booked, so the
// encoding is spelled in one place. The label is everything before the
// LAST '|' (a label may hold one). False where the key has no '|'; bytes
// 0 where they do not read as a number. Host-only: a plugin writes keys
// through scratch_claims and never reads one back.
bool scratch_key_parts(std::string_view key, std::string* label,
                       std::size_t* bytes);

// THE ROUTED-EXPERT CACHE a Mixture-of-Experts model takes on this box
// (MetalQwenModel::Config::expert_cache_bytes): 0 when its whole preload
// fits beside its peers -- plan_streaming's rule, total RAM and the
// irreversible headroom, so every stage answers alike -- else its experts'
// bytes LESS the shortfall, never below one layer's worth (`layer_experts`:
// a prefill step may route to every expert of a layer at once). `dir` is
// counted at its preload whether or not it is declared yet; `experts` is
// what its routed experts hold resident, `scratch` what it allocates to
// run (K/V, activations) beside them.
std::size_t moe_expert_cache(const SessionContextIntf* session,
                             const std::string& dir, std::size_t preload,
                             std::size_t experts, std::size_t layer_experts,
                             std::size_t scratch,
                             std::size_t headroom = kStreamHeadroom);

// THE CLAIMS OF A STAGE THAT HOLDS A LANGUAGE MODEL in `dir` (text-chat,
// visual-qa, realtime-vqa), one rule for all of them:
//   * its weights -- STREAMABLE at the routed-expert cache's floor for a
//     Mixture-of-Experts model (the rest of the model and one layer of
//     experts; a hyper-connection model's n-gram table, read by row, no
//     part of it), else held whole;
//   * a Qwen vision tower's activation scratch at the largest picture it
//     admits -- `picture_pixels`, or the checkpoint's own bound (16.7 MP
//     on a Qwen3-VL repo: ~5 GB) when 0, or `picture_tokens` merged
//     tokens' worth when that is set, none when < 0 -- unphased and labelled
//     "vision:<label>": per STAGE, since two stages encode at once;
//   * with `run.draft_head`, the model's own draft head where loading it
//     is optional (DeepSeek-V4.1's DSpark), held whole beside the weights;
//   * what it RUNS in beside them -- its K/V and per-context state, a
//     prefill's activations, the decode scratch -- as `run` shapes it
//     (genai::lm_run_bytes), unphased and labelled lm_run_label(dir): per
//     CHECKPOINT, as the stages naming one share its loaded model. The
//     loader sizes a routed-expert cache beside that same figure.
// `memory_limit` (bytes, 0 none) is the host's limit on what the model
// holds (genai::load_spec::kMemoryLimitMb): a Mixture of Experts' weights
// are then booked at what its cache sized within the limit leaves it
// holding (kClaimHeldBytes), never under the floor, so the plan its peers
// size against has the room the limit gives them. A dense model is booked
// whole, as it loads. `expert_cache` (bytes, 0 none) is the cache the host
// asks for (genai::load_spec::kExpertCacheMb): the weights are booked at
// the rest of the model and that cache at most, within the limit alike.
// `ngram_resident`: the host asks for an n-gram table read by row to be
// held (genai::load_spec::kNgramResident) -- booked with the rest then,
// as it may be. `vision_dir`: a vision tower the checkpoint does not carry
// (a DeepSeek-V4.1 GGUF's), as the stage resolved it for the load
// (load_spec::kVisionDir) -- its weights and its encode booked from it;
// "" the one found beside the checkpoint, if any.
std::vector<ResourceClaim> lm_claims(const SessionContextIntf* session,
                                     const std::string& dir,
                                     const std::string& label,
                                     const genai::LmRunShape& run,
                                     std::int64_t picture_pixels = 0,
                                     int picture_tokens = 0,
                                     std::size_t memory_limit = 0,
                                     std::size_t expert_cache = 0,
                                     bool ngram_resident = false,
                                     const std::string& vision_dir = {});

// int, on a weights claim's `extra`: the most the component will HOLD,
// when that is less than its checkpoint weighs and it is not a floor -- a
// Mixture of Experts whose routed-expert cache is sized within a host's
// memory limit; an F32 file held narrowed or in an int8 layout; adapter
// factors a streamed DiT spills. The weights planner books the
// checkpoint at it (never under the claim's floor, never over the
// checkpoint). Read through DeliveringResourceClaim
// (pipeline/resource-claim-delivery.h). Host-only: host stages set it;
// no plugin is offered it yet.
inline constexpr std::string_view kClaimHeldBytes = "held_bytes";

// A REGISTERED CODEC'S CLAIMS AT WHAT ITS FAMILY SAYS IT HOLDS: each
// weights claim in `claims` whose checkpoint a holding in `holdings` names
// (by canonical path) gets kClaimHeldBytes = that holding's preload --
// the family's own figure for a file that weighs more than the codec it
// loads (MAGI-2's Stable Audio Open file is the whole model; its Wan2.2
// VAE's encoder half is all its picture encoder keeps). A holding with no
// preload, or naming nothing claimed, changes nothing.
void claims_at_holdings(std::vector<ResourceClaim>* claims,
                        const std::vector<StageHolding>& holdings);

// THE RESIDENCY RESERVE of a model resident in `phase` that grows a
// resident set by measurement -- a conditioning encoder streaming through
// the raw-source slots (MetalQwenModel::Config::stream_decode): the widest
// activation scratch the plan books for any OTHER phase. Those arenas are
// what may allocate while the encoder still holds its set -- a DiT's
// forward and a VAE decode of an earlier prompt run beside the next
// prompt's conditioning, and an encoder kept past its beat (kept warm, a
// `keep` policy) sits beside this one's -- and no reading of free memory
// can see them coming. Its own phase is left out: what the encoder's
// forward allocates is in its hands before it admits a layer.
std::size_t residency_reserve_beside(const SessionContextIntf* session,
                                     std::string_view phase);

// WHAT A MODEL KEPT RESIDENT BETWEEN ITS USES SITS BESIDE. A model loaded
// for `phase` (MiniMax-H3's video decoder, the decode) and kept after it
// is still resident through every OTHER phase of the next clip -- where
// its claim, if phased, told the plan it is absent. So: each phase's
// weights with `dir` in them (weight_footprint's union: once, whatever it
// claimed), that phase's declared scratch (`headroom` where it declared
// none), `beside` (what is held through every phase: warm holds) -- the
// worst of them, LESS `need`, the working set of `phase` itself, which
// the caller adds back with its own band; `phase`'s own figure is its
// weights with `dir` and `beside`. So `peers + need` is the worst phase's.
std::size_t kept_beside_every_phase(const SessionContextIntf* session,
                                    const std::string& dir,
                                    std::string_view phase,
                                    std::size_t need, std::size_t beside,
                                    std::size_t headroom = kHeadroom);

// THE WIDEST WEIGHT A DiT FORWARD WIDENS per GEMM into its one dequant
// scratch (Krea 2's and Qwen-Image 2.1's `_w_deq`), as bf16 [N, K], off
// the checkpoint's headers: an FP8 or NVFP4 weight kept as its codes (K
// its logical width -- an NVFP4 row stores half), on any GPU; and with
// `affine` (a pack on the matrix-core route, which dequantizes it), an
// affine-quantized one, K off its scales at the config's group. 0 when
// the forward widens nothing.
std::size_t widened_weight_bytes(const std::string& dit_dir,
                                 bool affine = false);

}  // namespace model_memory
}  // namespace vpipe

#endif  // VPIPE_STAGES_MODEL_MEMORY_HOST_H
