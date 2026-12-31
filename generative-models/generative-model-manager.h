#ifndef VPIPE_GENERATIVE_MODELS_GENERATIVE_MODEL_MANAGER_H
#define VPIPE_GENERATIVE_MODELS_GENERATIVE_MODEL_MANAGER_H

#include "common/flex-data.h"
#include "common/session-member.h"
#include "generative-models/loaded-language-model.h"
#include "generative-models/weight-registry.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/vpipe-api.h"

VPIPE_API_BEGIN

namespace vpipe {
class SessionContextIntf;
}

// Header is portable: every nested type is either a built-in or a
// forward-declared opaque pointer, so common/session.cc can include
// this unconditionally and the unique_ptr<...> member destructor in
// ~Session sees a complete type even on builds where the .cc impl
// (apple-silicon only) isn't linked. Same trick we use for
// CoreMLModelManager.

namespace vpipe::genai {

class LoadedLanguageModel;   // defined in a later slice
class WeightSet;             // generative-models/weight-set.h

// Parameters that fully determine which model is loaded and how the
// per-load resources (page pool size, KV dtype) are sized. The
// manager dedupes by the full spec, not just the directory: loading
// the same HF dir at a different dtype yields a separate
// LoadedLanguageModel.
struct LoadSpec {
  // Path to a Hugging Face style directory containing config.json,
  // tokenizer.json, and one or more *.safetensors shards.
  std::string   hf_dir;

  // Compute / weight dtype the model runs at. Encoded here as a
  // string ("bf16", "f16", "f32") so the header stays portable
  // (mlx::core::Dtype is an MLX type that we don't pull into the
  // public surface yet). The .cc impl maps the string to MLX at
  // load time; bad values error out cleanly.
  std::string   compute_dtype = "bf16";

  // K/V cache page size in tokens. Smaller pages waste less when
  // sequences are short; larger pages reduce indirection. Default
  // tuned for general-purpose chat workloads.
  int           page_tokens   = 512;

  // Page-pool capacity. seq_len <= page_tokens * max_pages across
  // all contexts of this model combined.
  std::uint32_t max_pages     = 4096;

  // Anything this struct has no field for: see common/flex-bag.h. Keys
  // read here: load_spec::* below.
  FlexData extra;
};

// LoadSpec::extra keys.
namespace load_spec {
// string: a SEPARATE MTP drafter to decode with -- a directory holding the
// draft head's own model.safetensors (+ config.json, model_type
// "qwen3_5_mtp"): mlx-community's Qwen3.8-27B-MTP-4bit beside its
// Qwen3.8-27B-4bit, whose conversion drops the head. Absent / "": only the
// head the model's own directory carries (optiq/mtp.safetensors, in-shard
// mtp.*). Part of the cache key: the drafter changes what is loaded.
inline constexpr std::string_view kMtpDir = "mtp_dir";
// string: where a model whose checkpoint carries no VISION TOWER finds its
// release's (a DeepSeek-V4.1 GGUF: the release's ViT, aligner and image
// markers with its config.json). Absent: looked for beside the checkpoint
// (DeepseekV41Config::vision_dir). Part of the cache key, as kMtpDir.
inline constexpr std::string_view kVisionDir = "vision_dir";
// string: a separate DFlash / DFlash 2 block DRAFTER's directory (its
// config.json names DFlashDraftModel or DFlash2DraftModel), attached after
// the model loads; see speculative-decode.h. Absent / "": none. Part of the
// cache key.
inline constexpr std::string_view kDraftDir = "draft_dir";
// int: the precision that drafter is held at in memory -- 0 as stored, 8
// or 4 affine group-64. Absent: 8. Part of the cache key.
inline constexpr std::string_view kDraftBits = "draft_bits";
// bool: WIRE the model's buffers as they are allocated, so the compressor
// never takes the weights while they are read (on a box without that much
// free, the first forward then spent 30 s bringing them back; wired, 2 s).
// The GPU wires them at first use anyway: no memory is held that the model
// would not hold. What it wired is charged to the wired pool while the
// model lives. Absent: false. Not part of the cache key -- it changes how
// the model is held, not what is loaded.
inline constexpr std::string_view kWireWeights = "wire_weights";
// int: the most the model may hold in all, MB -- its weights as held, a
// Mixture of Experts' expert cache, a conversation's state and working
// memory. A model whose routed experts can live in a cache (DeepSeek-
// V4.1-Flash, a Qwen3.x MoE) sizes the cache within it, and a draft head
// that loads only where every expert is resident loads only where they
// all are within it; a dense model loads whole regardless. Absent / 0:
// the box's memory alone. Not part of the cache key, as wire_weights: a
// model loaded already is handed over at the size it was loaded at.
inline constexpr std::string_view kMemoryLimitMb = "memory_limit_mb";
// int: the routed experts' cache of a Mixture of Experts whose experts can
// live in one (DeepSeek-V4.1-Flash, a Qwen3.x MoE), MB -- at most this,
// within kMemoryLimitMb: a Qwen MoE's within the larger of its own sizing
// and the GPU's working set beside the rest, DeepSeek's within its own
// sizing (85% of the working set). Smaller leaves
// room for a longer context and for models beside it, larger decodes
// faster (fewer experts read from disk). Every expert stays resident only
// where all of them fit within it, and a draft head that loads only with
// every expert resident (DeepSeek's DSpark) loads only then. A dense
// model ignores it. Absent / 0: the model's own sizing. Not part of the
// cache key, as kMemoryLimitMb: a model loaded already is handed over at
// the size it was loaded at, and the plan books it at what it holds.
inline constexpr std::string_view kExpertCacheMb = "expert_cache_mb";
// bool: a model with an n-gram embedding table read by row from disk
// (Qwen3.8-Flash-Next's and Qwen4's -- a GGUF's table file too -- tens of
// GB) holds it in memory instead -- filled
// after the load, so loading takes no longer, and a prompt's rows then
// come from memory rather than a few hundred thousand disk reads. Taken
// only where the model with every routed expert resident and the table
// fit (within kMemoryLimitMb and kExpertCacheMb as well); otherwise the
// rows are read from disk as without it. Absent / false: from disk. Not
// part of the cache key, as kMemoryLimitMb.
inline constexpr std::string_view kNgramResident = "ngram_resident";
// object: FAR MEMORY for a Mixture of Experts' expert cache
// (generative-models/far-memory.h) -- {"transport": <name>, "params":
// {...}}, opened by the manager as the model loads; its experts selected
// next most often after those the cache holds are kept there. One that
// does not open is said and the model loads without it. Not part of the
// cache key, as kMemoryLimitMb: a model loaded already is handed over
// with the far tier it was loaded with.
inline constexpr std::string_view kFarMemory = "far_memory";
}  // namespace load_spec

// Session-shared cache of loaded language models. Two loads with the
// same LoadSpec (including dtype + page sizing) share one in-memory
// model; loads with different specs parallelise. Same machinery as
// CoreMLModelManager:
//
//   * `_cache` holds weak_ptrs so the model unloads when the last
//     caller drops its shared_ptr.
//   * `_mu` guards the map; the actual load runs OUTSIDE the lock so
//     concurrent loads of different keys don't serialise.
//   * A double-checked second lock-and-store path means at most one
//     load wastes work in the rare two-callers-same-key race; either
//     winner is correct.
//
// v1 scaffold: `load()` currently logs an `unimplemented` warning and
// returns nullptr. The full pipeline (ModelLoader -> Tokenizer ->
// ContextManager -> LlamaModelExec) lands in subsequent commits.
class GenerativeModelManager final : public SessionMember {
  VPIPE_ABI_OPAQUE;   // host-owned: see vpipe/export.h
public:
  explicit GenerativeModelManager(const SessionContextIntf* session);

  GenerativeModelManager(const GenerativeModelManager&)            = delete;
  GenerativeModelManager& operator=(const GenerativeModelManager&) = delete;

  // NOT defaulted: the weight sets have to go first.
  //
  // Members destruct in REVERSE declaration order, so `_weights` -- the
  // WeightRegistry every set deregisters from -- dies before
  // `_weight_sets`. A defaulted destructor therefore has the sets
  // deregistering against a destroyed registry, which aborts on a lock
  // of a dead mutex ("mutex lock failed: Invalid argument") AFTER the
  // run has finished its work, at teardown, where it reads as a crash
  // with no cause.
  //
  // This was unreachable while the map held WEAK references: the manager
  // owned no set, and none of them outlived the models. Owning them is
  // what made it reachable.
  //
  // Clearing here rather than reordering the members, because the order
  // that fixes it is not visibly load-bearing and the next person to
  // tidy the declarations would undo it.
  ~GenerativeModelManager() override;

  // Returns a shared model handle, loading on first request for this
  // spec. Returns nullptr on failure (the failure is reported through
  // session->warn()). v1 always returns nullptr.
  std::shared_ptr<LoadedLanguageModel>
  load(const LoadSpec& spec);

  // Diagnostics / tests: number of live entries in the cache. Walks
  // the map under `_mu`; not on any hot path.
  std::size_t cached_count() const;

  // ---- a language model kept WARM ------------------------------------
  //
  // A host that runs a graph per request -- an app's assistant, asked to
  // rewrite one prompt and then another -- would read the whole
  // checkpoint again for each, and make it resident to the GPU again.
  // MEASURED on a 24 GB M5 Pro with Qwen3.8-27B 4-bit (16 GB): the read
  // 3-4 s, the first command buffer's residency 2.5 s on a quiet box and
  // 31 s on one already 3.5 GB into swap -- before every first token.
  //
  // A model kept warm outlives its last user by `seconds`: the next load
  // of the same spec is handed it, no read, no warmup (load()'s weak
  // cache entry stays alive). Each call renews the time. It goes sooner
  // when a launch declares weights but not its directory -- what is
  // starting needs the room more (release_warm_unclaimed, from the weight
  // planner's end_plan) -- and at the manager's end. 0 drops it now.
  //
  // PLUGIN ABI 8: these three methods are ADDITIONS (vpipe_sdk_check);
  // the class is opaque, so the members behind them are not. Nothing else
  // of the hold is exported -- its reaper is a lambda, see `_warm`.
  void keep_warm(const std::shared_ptr<LoadedLanguageModel>& lm,
                 const std::string& dir, double seconds);
  // Drop the warm models whose directory this launch has not declared --
  // the language models and the models stages built (keep_model_warm,
  // below). Nothing when it declares no weights at all (an export, a
  // probe): those compete for nothing a model holds. Returns how many
  // went.
  std::size_t release_warm_unclaimed();
  // The language models kept warm; not the models stages built.
  std::size_t warm_count() const;
  // The directories of the models kept warm now -- both kinds, each once
  // -- and the bytes of K/V the language models hold, their parked
  // conversations' too. The weights planner (stages/model-memory.cc)
  // weighs the directories against a launch.
  std::vector<std::string> warm_dirs() const;
  std::size_t warm_kv_bytes() const;

  // ---- any other model kept WARM ------------------------------------
  //
  // The same hold for what a stage BUILDS from a checkpoint -- a DiT, a
  // VAE, a conditioning encoder. A host running a graph per picture had
  // each built again for every one: the weights read into the model's
  // own buffers (a streamed DiT's resident set, an int8 layout, a VAE's
  // converted convs), and handed back as the graph went. MEASURED on an
  // M5 Ultra, Qwen-Image-2.1 Turbo 1024^2 x 8 steps from Draw Things'
  // i8x DiT, the same prompt again: 5.4 s a picture, of which 0.85 s
  // the DiT's blocks read back in its first step and 0.69 s the VAE's
  // load and int8 conversion -- the steps themselves 0.36 s each.
  //
  // A stage that built a model hands it here as it ends
  // (keep_model_warm), under its `kind` (the class, which is what
  // take_warm casts back to), the checkpoint's `dir` (what launches
  // claim) and a `key` naming every setting that changed what was
  // built -- precision tier, attention, adapters. The next stage asking
  // for all three is handed it (take_warm_model), built and resident;
  // one hold a key. Another model of the same kind and directory under
  // another key is let go when one is kept or taken: its settings
  // changed, and the old build would only take room.
  //
  // It lives `seconds` from the keep (0 lets it go now), goes when a
  // launch that does not claim its directory would not fit beside it
  // (release_warm_unclaimed, as a warm language model) and at the
  // manager's end -- which the session runs while its MetalCompute is
  // still there, for a DiT gives its wired buffers back through it as it
  // goes. `bytes` is what it holds, for that test. A plugin may keep its
  // own models: plugins are never unloaded, so the deleter `model`
  // carries outlives the hold.
  //
  // PLUGIN ABI 8: ADDITIONS, as keep_warm's; the members behind them sit
  // after `_phase_asserted`. A plugin built before them never calls them
  // and sees the same answers from the calls above until a host keeps a
  // stage's model; one that calls them does not load on an ABI 8 host
  // without them (the symbol is missing; no feature names them).
  void keep_model_warm(const std::string& kind, const std::string& dir,
                       const std::string& key, std::shared_ptr<void> model,
                       std::size_t bytes, double seconds);
  std::shared_ptr<void> take_warm_model(const std::string& kind,
                                        const std::string& dir,
                                        const std::string& key);
  // The bytes the models kept warm for `dir` hold (0: none).
  std::size_t warm_model_bytes(const std::string& dir) const;

  // What each hold above keeps NOW, one entry a hold -- for a host's
  // view of its memory (SessionIntf::memory_report). A language model's:
  // `kind` "language-model", its directory, `bytes` what its load left
  // WIRED (0 when it loaded unwired: an LM reads its weights into its
  // own members, which nothing else counts), `kv_bytes` its K/V with its
  // parked conversations'. A model a stage built: its kind, directory
  // and the `bytes` it was kept with (0 where the stage said none) --
  // which take in what it keeps through its checkpoint's weight set (a
  // DiT's trunk), so they OVERLAP that set's weight_report() bytes.
  // `seconds`: how long it stays unless it is used again.
  //
  // PLUGIN ABI 8: an ADDITION, as warm_model_bytes; WarmUsage is a new
  // type of its own, no member of the class.
  struct WarmUsage {
    std::string kind;
    std::string dir;
    std::size_t bytes    = 0;
    std::size_t kv_bytes = 0;
    double      seconds  = 0;
  };
  std::vector<WarmUsage> warm_report() const;
  // The same report, with what each hold HOLDS beside it in `held`, one
  // entry an entry of the report and in its order: a language model's
  // whole hold as a launch weighs it beside itself (warm_held_bytes, but
  // of THIS hold -- two loads of one directory under other settings are
  // two holds) -- its wired bytes, what a full pool left unwired, what it
  // filled after its load (an n-gram table held in memory, never wired);
  // nullopt where nothing counted it (a model that loaded unwired) and
  // for a model a stage built. Taken under the one lock the report is.
  // Host-only, as warm_held_bytes: no symbol, the report's type unchanged.
  __attribute__((visibility("hidden"))) std::vector<WarmUsage>
  warm_report(std::vector<std::optional<std::size_t>>* held) const;

  template <class T>
  std::shared_ptr<T>
  take_warm(const std::string& kind, const std::string& dir,
            const std::string& key)
  {
    return std::static_pointer_cast<T>(take_warm_model(kind, dir, key));
  }

  // ---- a CONVERSATION kept by key ------------------------------------
  //
  // A host that runs a graph per turn of a conversation -- an agent that
  // asks, acts on the answer, then asks again -- would prefill the whole
  // conversation each turn: seconds per thousand tokens on a large
  // model, and the conversation only grows. The context it ended on is
  // PARKED here instead, under the host's key, with the model while it is
  // kept warm: the next graph naming the key takes it back and prefills
  // only what is new (text-chat's `context`).
  //
  // It lives as long as the warm hold. When the hold goes -- its time
  // out, a launch that needs the room (release_warm_unclaimed), the
  // manager's end -- a context parked with a `spill_path` is SAVED there
  // first (LoadedLanguageModel::save_context), and the next turn reads it
  // back rather than prefilling it again; without one it is let go.
  // Parked on a model not kept warm, it is saved (or let go) at once.
  // One context a key: parking another replaces it. `meta` is the
  // caller's own -- what the context covers.
  //
  // PLUGIN ABI 8: ADDITIONS, as the hold's three above.
  void park_context(const std::string&                          key,
                    const std::shared_ptr<LoadedLanguageModel>& lm,
                    LoadedLanguageModel::Context                ctx,
                    std::string                                 meta,
                    const std::string&                          spill_path);
  // Taken back: the context parked under `key` on `lm`, with its meta;
  // false when there is none (another model's under the key stays).
  bool take_context(const std::string&                          key,
                    const std::shared_ptr<LoadedLanguageModel>& lm,
                    LoadedLanguageModel::Context*               ctx,
                    std::string*                                meta);
  // Let go, unsaved: the conversation is over. A file saved for it
  // before is the caller's to remove. False when none was parked.
  bool drop_context(const std::string& key);

  // ---- shared non-LM models ----------------------------------------
  //
  // The LM cache above dedups language models. This does the same for
  // everything else -- DiTs, VAEs, text encoders, TTS -- so a graph
  // whose conditioner, DiT, vae-encode and vae-decode all name one
  // model directory loads its weights ONCE instead of four times.
  //
  // `kind` names the model class ("boogu-dit", "flux2-vae"): it is part
  // of the key, so two different classes reading the same directory
  // never collide. `variant` is any further config that changes the
  // bytes (quantization width, streaming mode); "" when nothing does.
  // `build` runs OUTSIDE the lock and only on a miss.
  //
  // LIFETIME. The cache holds weak references, so the model dies with
  // its last holder exactly as an un-shared one did -- but "last
  // holder" now spans stages. A stage dropping its handle while a peer
  // still holds one keeps the weights alive, which is the point.
  template <class T>
  std::shared_ptr<T>
  shared_model(const std::string&                        kind,
               const std::string&                        dir,
               const std::string&                        variant,
               const std::function<std::shared_ptr<T>()>& build)
  {
    const std::string key = shared_key_(kind, dir, variant);
    if (auto hit = lookup_shared_(key)) {
      return std::static_pointer_cast<T>(hit);
    }
    std::shared_ptr<T> made = build ? build() : nullptr;
    if (!made) { return nullptr; }
    // Double-checked: another caller may have won the race while we
    // were loading. Either instance is correct; keep the stored one so
    // everyone converges on a single copy.
    if (auto hit = store_shared_(key, made)) {
      return std::static_pointer_cast<T>(hit);
    }
    return made;
  }

  // Look up WITHOUT loading: returns the live instance for this key or
  // null. Lets a caller reuse a SUPERSET another stage already built --
  // vae-decode reusing vae-encode's encoder-capable VAE, which decodes
  // just as well -- instead of loading its own narrower copy.
  template <class T>
  std::shared_ptr<T>
  existing_model(const std::string& kind,
                 const std::string& dir,
                 const std::string& variant)
  {
    if (auto hit = lookup_shared_(shared_key_(kind, dir, variant))) {
      return std::static_pointer_cast<T>(hit);
    }
    return nullptr;
  }

  // Diagnostics / tests: live entries in the shared-model cache.
  std::size_t shared_count() const;

  // ---- checkpoint weights ------------------------------------------
  //
  // The single place a checkpoint's weights are opened and cached. Ask
  // for a directory and get the ONE WeightSet for it; a second caller
  // naming the same directory gets the same object, so its weights are
  // loaded once and borrowed by everyone who names it.
  //
  // The MANAGER owns it. A caller holds a borrow, and dropping the last
  // borrow does not unmap the checkpoint -- it hands the decision to
  // release_unheld_(), which parks a recyclable set and drops one that
  // is not. So two pipelines over one model share its bytes whether or
  // not their lifetimes overlap.
  //
  // This is dedup at the TENSOR level, which is what makes it robust:
  // two models over one checkpoint share every tensor they have in
  // common no matter what order they were built in or which subset each
  // one needs. (Deduping whole MODEL objects instead needs whoever
  // builds the superset to win the race, and stage initialize() bodies
  // run concurrently, so that ordering is not ours to assume.)
  //
  // Returns null when the directory holds no readable checkpoint.
  // `variant` separates sets that must NOT share bytes despite one
  // directory; leave it "" unless that is genuinely the case.
  std::shared_ptr<WeightSet> weight_set(const std::string& dir,
                                        const std::string& variant = {});

  // Live entries in the weight-set cache (diagnostics / tests).
  std::size_t weight_set_count() const;

  // True when `dir` already has an open weight set, i.e. a model naming
  // it again would share the bytes rather than add any. Matches on the
  // directory, whatever variant the set was opened under.
  bool holds_weights(const std::string& dir) const;

  // Weight bytes this session is holding right now, summed over open
  // checkpoints -- each counted ONCE however many models share it.
  //
  // This is the number a memory decision wants, and it is strictly
  // better than summing directory sizes off disk: it excludes what is
  // shared, and it reflects what a model is ACTUALLY holding rather
  // than what its files weigh. A streaming DiT is the clearest case --
  // it holds only its pinned prefix, so a peer stage sizing the box
  // against it sees the real (small) number instead of the full
  // checkpoint.
  //
  // Includes mapped bytes, which the OS can reclaim on its own; that is
  // the conservative reading and matches what the on-disk estimate it
  // replaces would have counted.
  std::size_t resident_weight_bytes() const;

  // ---- declared intent ---------------------------------------------
  //
  // A stage announcing, BEFORE any model loads, that this graph will
  // open `dir`. Until the declarations are cleared, resident_weight_bytes()
  // counts a declared checkpoint at whichever is larger: what it is
  // actually holding, or `expected_bytes`.
  //
  // The max() is what makes a decision taken mid-load correct. A peer
  // that is 30% through loading a 19 GB DiT genuinely holds 30% of it,
  // and a stage sizing the box against that number would conclude it has
  // room it does not have.
  //
  // Declarations persist for the whole run, and that is deliberate.
  //
  // The obvious alternative -- drop them once loading is done, on the
  // grounds that the real bytes are then authoritative -- is WRONG here,
  // because a weight set only knows what it CACHED. Models that read
  // uncached hold their weights in their own members: the LMs do
  // exactly this (see WeightSet::read), so a 2.9 GB checkpoint reports
  // ~0.6 GB of cached tensors and the rest is invisible. Clearing would
  // make an LM's weights vanish from the accounting the moment it
  // finished loading, which is precisely when peers start sizing the box
  // against it.
  //
  // So the estimate stands unless the model itself says otherwise --
  // see revise_declaration(), which the streaming DiTs use to report
  // the much smaller amount they actually keep.
  // `phase` names a lifetime this checkpoint is held for (see
  // ResourceClaim::phase and model_memory's vocabulary). Empty -- the
  // default -- means held for the whole run, which is what every
  // ordinary declaration says. Two dirs in DIFFERENT non-empty phases
  // assert they are never resident together, which is what lets
  // phase_footprint() take a maximum instead of a sum.
  //
  // A dir declared twice with different phases keeps the WIDER answer
  // (persistent wins over any phase), because two stages disagreeing
  // about a checkpoint's lifetime is not a reason to believe the
  // shorter one.
  // `floor_bytes` is the least this checkpoint can be made to hold -- a
  // block-streaming DiT's trunk plus its slots. 0 means it has no
  // smaller form. Stored PER DIRECTORY so it goes through the same
  // dedup and phase narrowing the sizes do: a floor summed beside a
  // deduped total is not comparable to it, and the smaller of the two
  // is then always the total, which makes the floor do nothing.
  void declare_weights(const std::string& dir, std::size_t expected_bytes,
                       const std::string& phase = std::string(),
                       const std::string& last_phase = std::string(),
                       std::size_t floor_bytes = 0);

  // Set the phase of an ALREADY-declared checkpoint. The second half of
  // the planning split: declarations describe, this decides. A dir that
  // was never declared is ignored -- there is nothing to refine, and the
  // declare pass dropped it for a reason (usually an absent component).
  //
  // Two stages naming DIFFERENT phases for one checkpoint fall back to
  // persistent. They disagree about when it is held, and the only
  // answer consistent with both is that it is held throughout.
  void set_declaration_phase(const std::string& dir,
                             const std::string& phase);

  // Correct a declaration downward (or upward) once the model knows what
  // it really holds. The streaming DiTs are the case that needs it: a
  // 20 GB checkpoint streamed block-by-block keeps only its pinned
  // prefix, and left at its on-disk estimate it would push every peer
  // into streaming they do not need.
  //
  // HELD AT THE DECLARED FLOOR: a nonzero revision below it is raised to
  // it, because a model reporting straight after load has not built its
  // streaming slots yet, and the floor already counts them. 0 still
  // withdraws the declaration outright.
  void revise_declaration(const std::string& dir, std::size_t bytes);

  // Drop every declaration. PipelineRuntime calls this at the start of
  // each launch, so one run's estimates never leak into the next.
  void clear_declarations();
  // Launches seen: clear_declarations() counts one, and every launch's
  // plan opens with it, before any stage initializes. A stage tags its
  // request to a SHARED model with it (LoadedLanguageModel::
  // request_i8_prefill), so a request of an earlier launch -- one a warm
  // model still carries -- is told from this launch's. Host-only.
  __attribute__((visibility("hidden"))) std::uint64_t
  launch_epoch() const noexcept;

  // True when `dir` is already accounted for -- open, or declared. The
  // question a footprint calculation asks before adding a directory's
  // on-disk size, so it does not count the same checkpoint twice.
  bool accounts_for(const std::string& dir) const;
  // True when THIS launch has declared `dir` (declare_weights) -- unlike
  // accounts_for(), which a checkpoint merely open also satisfies. What
  // tells a model kept warm that the launch uses it apart from one it
  // only sits beside.
  bool declares(const std::string& dir) const;

  // ---- the streaming signal ------------------------------------------
  //
  // A model reporting that it decided to STREAM `dir` block by block
  // rather than hold it. Recorded by model_memory::plan_streaming(), so
  // every DiT family raises it from one place.
  //
  // Why a peer needs to know. A streaming DiT immediately calls
  // revise_declaration() down to its pinned prefix, which is honest --
  // that IS all it holds -- but it erases the evidence that the box was
  // tight, and the revised number then reads as roominess to whoever
  // sizes next. MEASURED on the M5 16 GB box: the FLUX.2 DiT concluded
  // "footprint 11 GB + 6 GB vs 16 GB RAM -> STREAM blocks" and, seconds
  // later, the conditioner sized against its revised 3321 MB, concluded
  // there was room, and kept a 1.2 GB text encoder resident. The run
  // then spent the whole denoise at 9.3 GB compressed with 3.8 GB of
  // swap, and the DiT could not keep a single block.
  //
  // So this is the one fact the revision throws away, kept explicitly:
  // somebody in this graph is already paying per-step disk reads for
  // want of RAM. It is a MEASUREMENT of a decision that was taken, not a
  // prediction -- which is what makes it safe to act on after the init
  // barrier.
  void note_streaming(const std::string& dir);

  // Did any model in this run decide to stream? The question a stage
  // asks before choosing to keep something resident.
  bool any_streaming() const;

  // ---- phased footprint ----------------------------------------------
  //
  // What a stage running in `phase` has to coexist with: everything
  // declared for the whole run, plus only the claims of its OWN phase.
  // Weights belonging to another phase are excluded, which is the whole
  // value of declaring one.
  //
  // With an EMPTY phase this is the box-level peak instead: persistent
  // plus the LARGEST single phase. That is the right answer for a stage
  // that does not know when it runs, and it is what the accounting says
  // the machine must survive.
  //
  // NOT the same as resident_weight_bytes(), and the difference is the
  // point. That one sums everything -- the no-release worst case -- and
  // remains what bounded() asks, deliberately: a stage deciding WHETHER
  // to release must not consult a number that already assumes it did.
  // Reading the phased figure there would make the assumption prove
  // itself.
  std::size_t phase_footprint(const std::string& phase) const;

  // The same figure with every streamable checkpoint counted at its
  // FLOOR instead of its size -- what the graph must hold if everything
  // that can stream does. Deduped and phase-narrowed exactly as
  // phase_footprint() is, which is the whole point: the two are then
  // comparable, and their difference is what streaming is worth.
  std::size_t phase_footprint_floor(const std::string& phase) const;

  // The PEAK a constrained box must hold: the largest sum of everything
  // alive at once, walking the phases in order, with every streamable
  // component at its floor and the activation scratch included.
  //
  // Distinct from phase_footprint({}) in what it does with an interval:
  // that one asks "persistent plus the widest single phase", which
  // cannot express a latent alive across three of them. `by_phase`, when
  // given, is filled with the per-phase totals so a caller can say WHICH
  // moment is the tight one.
  std::size_t phase_peak(std::vector<std::pair<std::string, std::size_t>>*
                             by_phase = nullptr) const;

  // The RUNNING ORDER of the phase vocabulary, handed in rather than
  // known here.
  //
  // The manager stores phases as opaque strings on purpose -- it is the
  // thing that dedups checkpoints, not the thing that knows what a
  // denoise is -- but an INTERVAL cannot be evaluated without an order.
  // Taking it as data keeps the vocabulary in the one place that
  // documents it (model_memory's kPhase* constants) while letting the
  // peak be computed here, where the claims live.
  void set_phase_order(std::vector<std::string> phases);

  // ---- activation scratch ---------------------------------------------
  //
  // Memory a stage ALLOCATES to run, as opposed to the weights it holds.
  // Declared before anything runs, phased like weights (an arena exists
  // only while its stage is running), and kept in its own ledger so
  // resident_weight_bytes() keeps meaning what it says.
  //
  // Two claims under one label are the same arena named twice and count
  // ONCE, at the larger -- the same rule declare_weights uses for a
  // checkpoint two stages both name.
  void declare_scratch(const std::string& label, std::size_t bytes,
                       const std::string& phase,
                       const std::string& last_phase = std::string());

  // Declared scratch for `phase`; with an empty phase, the widest single
  // phase plus anything unphased -- the peak rule weights use.
  std::size_t scratch_bytes(const std::string& phase) const;

  // One declared arena's bytes (0 when `label` was never declared) -- so a
  // model sizing itself beside the plan can leave its OWN arena out of the
  // peers it counts. Host-only: NOT exported (no plugin sizes a host
  // model, and an exported method would be a new symbol a plugin built
  // against this header fails to load without on an older ABI-8 host).
  __attribute__((visibility("hidden"))) std::size_t
  declared_scratch(const std::string& label) const;
  // What the plan counts for `dir`'s weights -- the larger of what its
  // set holds and what was declared, as phase_footprint() adds it; 0 when
  // neither -- so a model sizing itself beside the plan leaves out
  // exactly its own share (a checkpoint booked under its size on disk, as
  // a limited expert cache's is, would otherwise take its peers' room
  // with it). Host-only, as declared_scratch.
  __attribute__((visibility("hidden"))) std::size_t
  planned_weight_bytes(const std::string& dir) const;
  // Whether phase_footprint(`phase`) counts `dir`'s weights: declared
  // unphased (or open and undeclared), or in a phase its claims put it
  // in. False for a checkpoint the plan has not heard of. Host-only, as
  // declared_scratch.
  __attribute__((visibility("hidden"))) bool
  counts_in_phase(const std::string& dir, const std::string& phase) const;
  // What the language models kept warm for `dir` hold in WEIGHTS, as
  // their loads measured it (wired, or kept unwired by a full pool); 0
  // when none was measured (a load not wired). A Mixture of Experts holds
  // its expert cache, not the experts it reads from disk: DeepSeek-V4.1-
  // Flash's oQ4e under a 32 GB cache ~41 GB of a 432 GB checkpoint.
  // Host-only, as declared_scratch.
  __attribute__((visibility("hidden"))) std::size_t
  warm_held_bytes(const std::string& dir) const;
  // What they hold for their RUNS beside the weights and the K/V
  // (resident_kv_bytes counts that): the forward's scratch, grown to the
  // largest piece a turn needed and kept -- exact where the model says
  // (LoadedLanguageModel::run_state_bytes), else the run arena the plan
  // booked for it when it was let go (its K/V's capacity in it: a bound
  // from above). Host-only, as declared_scratch.
  __attribute__((visibility("hidden"))) std::size_t
  warm_run_bytes(const std::string& dir) const;
  // What their loads left wired, charged to the wired pool while they
  // live -- the language models' and, where a stage noted it
  // (note_warm_wired), a built model's: a DiT kept warm stays wired.
  // Host-only, as declared_scratch.
  __attribute__((visibility("hidden"))) std::size_t
  warm_wired_bytes(const std::string& dir) const;
  // What a model a stage keeps warm (keep_model_warm: its kind, dir and
  // key) holds WIRED, for the pool test a launch makes beside it --
  // MiniMax-H3's DiT keeps its blocks wired, 15-60 GB. Host-only.
  __attribute__((visibility("hidden"))) void
  note_warm_wired(const std::string& kind, const std::string& dir,
                  const std::string& key, std::size_t bytes);

  // Correct a declared arena to its real size.
  //
  // An arena's size is a function of the BEAT, not of configuration: a
  // video decode's transient scales with the pixel frame count, which
  // is the VAE's expansion of the latent, and an image EDIT's geometry
  // comes from the reference image and is in no config at all. So the
  // plan declares what it can compute, or model_memory::kUnknownArena
  // when it can compute nothing, and this supplies the truth.
  //
  // Refuses to CREATE, exactly as revise_declaration does for weights.
  // The plan stays authoritative about what exists and runtime only
  // supplies magnitudes -- which is also what makes a mistyped label a
  // no-op rather than a phantom entry nobody planned for.
  void revise_scratch(const std::string& label, std::size_t bytes);

  // Drop every scratch declaration, at the start of each launch.
  void clear_scratch();

  // STANDING HOLDINGS: what a graph that keeps running across other
  // launches holds -- a chat server on a lane of its own beside a
  // picture's graph on another. A launch's plan begins by dropping every
  // declaration (clear_declarations / clear_scratch); a standing
  // holding is declared again there, unphased, so the running graph's
  // weights and arenas count in every later launch's plan (and in what
  // a model kept warm is weighed beside), as a model kept warm's do.
  // `owner` names the holder (its stage's label); a second call
  // replaces its holdings, drop_standing withdraws them (its graph
  // stopped). Weights by checkpoint dir, arenas by label, each at its
  // bytes. Host-only (hidden).
  struct StandingHolding {
    std::string name;    // a checkpoint dir, or an arena's label
    std::size_t bytes = 0;
  };
  __attribute__((visibility("hidden"))) void
  hold_standing(const std::string& owner,
                std::vector<StandingHolding> weights,
                std::vector<StandingHolding> arenas);
  __attribute__((visibility("hidden"))) void
  drop_standing(const std::string& owner);
  // Every standing holding's bytes together (0: none).
  __attribute__((visibility("hidden"))) std::size_t
  standing_bytes() const;

  // A stage reporting that it has actually let go of `dir` -- the
  // release its phase declaration promised.
  //
  // The promise is otherwise unfalsifiable, and it is load-bearing: a
  // peer took an IRREVERSIBLE streaming decision on the strength of it.
  // So a phase-declared checkpoint that is never released has the run
  // sized against memory that was never freed, and the symptom is
  // thrash with no line in the log connecting it to a cause. Recording
  // the release lets clear_declarations() say so at the end of the run;
  // see the audit there.
  void note_phase_released(const std::string& dir);

  // ---- parking -------------------------------------------------------
  //
  // Hand one checkpoint's owned weights to the kernel as purgeable,
  // outside the memory-cap policy. Returns the bytes parked, which is 0
  // when the set holds nothing parkable.
  //
  // That zero is not an error and is the common case for a language
  // model: parking walks a set's CACHED tensors, and an LM reads its
  // weights uncached (WeightSet::read) into its own members, where the
  // registry cannot see them. A caller that wants an LM parked has to
  // make the MODEL a WeightOwner; until then this reports 0 and the
  // weights simply stay resident.
  //
  // Distinct from enforce_memory_cap(), which parks least-recently-used
  // sets to chase a global cap. This is a stage saying "I am done with
  // this one for now" -- the reclaimable middle between keeping weights
  // pinned and destroying them. The next access reactivates, re-reading
  // from disk only if the kernel actually took the pages.
  std::size_t park_weights(const std::string& dir);

  // ---- KV -----------------------------------------------------------
  //
  // KV / recurrent-state bytes across every language model this manager
  // is holding. Separate from the weights on purpose: weights are
  // allocated once at load and then constant, while KV grows with the
  // conversation. Accounting that only sees weights reads as healthy
  // right up to the point a long context exhausts the box.
  //
  // Note what this means for the load-time decisions: at the moment a
  // stage sizes the box, KV is ~0 for every model, so folding it into
  // that estimate would add nothing. It is the number a running memory
  // CAP needs, and what a memory report has to show to be honest.
  std::size_t resident_kv_bytes() const;

  // Everything this manager can account for: weights + KV. Still not the
  // whole process -- activations, the Metal heap, CoreML models and LMDB
  // sit outside it -- so treat it as the dominant term, not a total.
  std::size_t resident_bytes() const;

  // ---- memory cap ---------------------------------------------------
  //
  // A ceiling on what this session keeps ACTIVELY resident: weight bytes
  // plus KV. 0 (the default) means no cap.
  //
  // "Actively" is the load-bearing word. Going over the cap does NOT
  // fail a load -- it PARKS weights, handing their pages to the kernel
  // as purgeable. Parked pages survive whenever nothing else needs the
  // RAM (so the cost is usually nothing at all) and are reclaimed when
  // something does, and the next access to a parked set takes them back,
  // re-reading from disk only if they were actually taken. So the cap
  // bounds what the process INSISTS on holding, not what it has
  // allocated, and overshooting degrades throughput rather than
  // correctness.
  //
  // What it does not cover: activations, the Metal heap, CoreML models
  // and LMDB are outside the manager entirely. It is a cap on the
  // dominant term.
  // ---- the WIRED POOL --------------------------------------------------
  //
  // One pool for everything vpipe plans to hold: streamed blocks, the
  // trunk, activation scratch, the VAE. Wired (mlock'd) memory cannot be
  // compressed or swapped, so what is in the pool is what this process
  // will genuinely keep -- and what is outside it is what the OS may
  // take back at any moment.
  //
  // WHY A POOL AND NOT A BUDGET PER MODEL. A per-model ceiling is a
  // guess about how the box divides, made by each model separately and
  // therefore never adding up to the box. MEASURED on the M4 Pro: the
  // DiT alone wired 32 GB against its own half-of-RAM ceiling while the
  // scratch, the trunk and the VAE stayed reclaimable beside it, which
  // is the wrong half to protect -- those are the allocations a forward
  // cannot proceed without.
  //
  // `pct` is an UP-TO, not a reservation. When mlock refuses -- another
  // process holds wired memory, or the system limit is nearer than the
  // fraction implies -- the pool collapses to what was actually granted
  // (note_wired_pool_refused) and callers stop asking for more. So the figure
  // is a ceiling on ambition, never a promise.
  //
  // 0 turns wiring off entirely and is the answer for a box where
  // nothing should be made unreclaimable.
  void        set_wired_pool_pct(int pct);
  int         wired_pool_pct() const;

  // An ABSOLUTE ask, in bytes, instead of a share of the box. 0 -- the
  // default -- means "use the percentage".
  //
  // Both spellings exist because they answer different questions. A
  // percentage travels: the same session config is sensible on a 16 GB
  // laptop and a 64 GB desktop, which is what a shipped default needs.
  // An absolute figure is what an operator reaches for when the box is
  // shared with something the percentage cannot see -- another vpipe, a
  // database, a build -- and "leave 20 GB alone" is the only statement
  // that means the same thing tomorrow.
  //
  // Set, it REPLACES the percentage rather than combining with it. A min
  // of the two would make one of them silently inert and leave no way to
  // tell which was in force, and this figure is reported and edited at
  // run time.
  void        set_wired_pool_bytes(std::size_t bytes);
  std::size_t wired_pool_bytes() const;

  // What the GPU can keep resident before Metal starts paging --
  // device()->recommendedMaxWorkingSetSize(). 0 when there is no device
  // to ask, which is every non-Apple build and every unit test.
  //
  // A HARD CAP on the ask above, not advice. Everything the pool holds
  // is a Metal buffer, so wiring past this point does not buy residency
  // -- it buys a working set the driver has to page against, which is
  // the cost the pool exists to avoid, paid twice. On Apple Silicon it
  // tracks the usable slice of system RAM and follows an
  // `iogpu.wired_limit_mb` override, so an operator who has raised that
  // gets the higher ceiling without vpipe having to know.
  //
  // Cached after the first successful query: it is a device property,
  // and wired_pool_limit() is asked once per BUFFER on the wiring path.
  std::size_t wired_pool_device_max() const;

  // What the pool will actually hold: the ask (absolute, or pct% of
  // believed physical RAM), capped by the device maximum, and then by
  // the smaller ceiling the box turned out to grant if mlock ever
  // refused. 0 when wiring is off.
  std::size_t wired_pool_limit() const;
  std::size_t wired_pool_used() const;

  // The CONFIGURED ceiling: the ask capped by the device maximum, before
  // any refusal lowered it. wired_pool_limit() below this means the pool
  // is collapsed -- by whichever model or tier met the refusal -- and a
  // model that did not see it can tell, which is how it knows to ask
  // again rather than live inside someone else's cap.
  std::size_t wired_pool_ask() const;

  // Collapse the ceiling to what is held now. What wire_into_pool() does
  // on a real shortage; public so the policy built on it can be exercised
  // without having to provoke the kernel.
  void        note_wired_pool_refused();

  // Would `bytes` more fit? Asked before an allocation the caller could
  // still decline to make, so it does not have to be undone.
  bool        wired_pool_can_take(std::size_t bytes) const;

  // Wire `b` and charge it to the pool, returning the bytes actually
  // wired (0 when wiring is off, the pool is full, `b` is not a buffer the
  // pool wires -- see pool_wirable() -- or mlock refused).
  //
  // Only a SHORTAGE collapses the pool to what is held: ENOMEM / EAGAIN on
  // anonymous memory, because a box that said no once will say no again
  // and the alternative is a caller spinning against a ceiling it can
  // never reach. A refusal that is the BUFFER's own property -- a
  // file-backed page, a heap slice's EPERM -- skips that buffer and leaves
  // the ceiling alone. A caller tells the two apart afterwards with
  // wired_pool_can_take(): still true means "skipped, go on".
  std::size_t wire_into_pool(metal_compute::SharedBuffer& b);

  // Buffers below this are not a pool question and are never wired. They
  // come from MetalCompute's shared small-buffer heap -- a slice of pages
  // the heap owns -- or are a few scalars, and mlock on them fails for
  // reasons that say nothing about the box. MEASURED on an M4 Pro:
  // identical LTX-2.5 runs froze the pool at 5.7, 7.6 and 15.6 GB because
  // the first refusal was a 64-byte buffer (ENOMEM) or an 8 KB heap slice
  // (EPERM), and the collapse left every later block unwired.
  static constexpr std::size_t kMinWiredBytes = 64 * 1024;
  static bool pool_wirable(const metal_compute::SharedBuffer& b) noexcept;

  // Memory WIRED ON THIS PROCESS'S BEHALF by someone else -- CoreML pins
  // an ANE module's program and IOSurface weight slots itself (MEASURED
  // ~500 MB at LTX-2.5's 4096x16384 feed-forward) -- charged against the
  // pool so every model sizing its resident set plans around it. Not
  // capped: the pages are wired whether or not the pool agrees, and an
  // honest overdraft beats a pool that believes it has room.
  void        charge_external_wired(std::size_t bytes);
  void        release_external_wired(std::size_t bytes);

  // Give `b`'s pages back: munlock, and drop the pool's charge for them.
  //
  // Safe on a buffer that is still in use. It used to be the opposite --
  // set_wired(false) also flipped the buffer to purgeable VOLATILE, so
  // unwiring something a model was still reading let the kernel discard
  // it underneath its owner, and on a mapped SUBVIEW it discarded pages
  // belonging to other handles as well. set_wired now restores
  // NonVolatile; parking is mark_inactive()'s separate, tracked path.
  //
  // What is still true is that unwiring is not free to do speculatively:
  // it gives back protection the next allocation may not get again.
  void        unwire_from_pool(metal_compute::SharedBuffer& b);

  // TRY THE FULL ASK AGAIN after a refusal.
  //
  // wire_into_pool() collapses the ceiling to what was granted when
  // mlock refuses, because a box that said no once will usually say no
  // again and the alternative is a caller spinning against a limit it
  // cannot reach. But "usually" is not "always": the refusal may have
  // been another process's momentary spike, and without this the pool
  // stays collapsed for the whole run on the strength of one syscall --
  // MEASURED, a 9 GB pool that granted 5857 MB held a resident set at 16
  // of 50 blocks for the rest of the run.
  //
  // The caller decides WHEN, because only it knows what a cheap retry
  // costs: a model calls this at a forward boundary, so a genuinely
  // full box pays one failed mlock per forward and no more.
  void        reopen_wired_pool();

  // Whether a graph that does not fit the pool is REFUSED or merely
  // reported. See parse_wired_pool_enforce_config for why the default is
  // to report.
  void        set_wired_pool_enforced(bool on);
  bool        wired_pool_enforced() const;

  // ---- letting go of a checkpoint --------------------------------------
  //
  // The manager owns every set it opened (see `_weight_sets`), so a
  // stage that is finished has only to drop its own reference. What
  // happens next is release_unheld_()'s to decide, and there are exactly
  // two answers:
  //
  //   * RECYCLABLE -> kept and PARKED. A relaunch, or a second pipeline
  //     over the same model, pays neither a reopen nor -- unless the box
  //     actually took the pages -- a re-read. Nothing is holding the box
  //     hostage either: parked pages are purgeable, so an unborrowed
  //     checkpoint is spare capacity that happens to still be useful.
  //   * NOT RECYCLABLE -> dropped. A set specialised to a run's
  //     parameters would be silently wrong for a launch that does not
  //     share them; see WeightSet::recyclable().
  //
  // pool_weights() asks for that settling to happen NOW rather than at
  // whatever unrelated moment reaches release_unheld_() next. It is safe
  // in either order against the caller's own resets -- before, it finds
  // the caller still borrowing and settles nothing; after, it settles
  // immediately -- and it can no longer be the only thing standing
  // between a checkpoint and oblivion, which is what it was when this
  // map held weak references.
  //
  // NOTHING PARKS A BORROWED SET -- not this, not park_weights(), not
  // the memory cap, not reclaim_at_least(). They all go through
  // park_if_unborrowed_(), which is the only thing in this class that
  // parks.
  //
  // The rule exists because a borrower holds ALIASES of the very buffers
  // a park makes purgeable, and reads them in a forward pass that never
  // asks the set for anything. Any access through the SET repairs every
  // alias at once; a forward pass that reads one first is unordered with
  // that, and if the kernel took the pages it reads zeros with nothing
  // on its path to notice. The manager cannot tell a live model that is
  // idle from one mid-forward, so it does not try.
  //
  // The cost is that the cap and reclaim_at_least() can only take what
  // nobody is using, and they SAY so when they fall short rather than
  // reporting the standing mapped-and-KV excuse. What returns borrowed
  // bytes is a stage letting go -- an `unload_when_idle` policy, or the
  // explicit free the image and video stages do before a large decode --
  // not a smaller cap.
  //
  // The other way to close it would be a model registering as its own
  // WeightOwner and reactivating at a forward boundary, which is the
  // shape WeightOwner::note_parked() makes possible. That buys back
  // reclaim from a loaded-but-idle model, at the price of a hook every
  // model has to remember; the borrow rule needs nothing remembered.
  void        pool_weights(const std::string& dir,
                           const std::string& variant = std::string());
  // Give a checkpoint's bytes BACK, rather than merely making them
  // reclaimable. What `unload_when_idle: destroy` means, and the one
  // thing release_unheld_() will not do for a recyclable set.
  //
  // Refuses a BORROWED set for the same reason parking does: a stage
  // does not get to unmap a checkpoint a peer is reading. Returns the
  // bytes actually dropped.
  std::size_t drop_weights(const std::string& dir);

  // Bytes of checkpoints NOBODY is borrowing -- reclaimable in full, so
  // this is capacity rather than occupancy. Report it as such.
  std::size_t pooled_bytes() const;
  // SETTLE every checkpoint nobody is borrowing, now: park the recyclable,
  // drop the rest (release_unheld_). Session::unload_pipeline asks it once
  // the pipeline is gone. Settling ran only when something asked for it
  // -- a text encoder's own pool_weights() -- so a finished graph's DiT
  // and VAE stayed resident and UNPARKED, counted against the process and
  // never reclaimable, until some later call happened to settle them.
  // Returns the bytes parked.
  std::size_t settle_unborrowed();
  // DROP every checkpoint nobody is borrowing: its bytes given back now,
  // not kept for a later run (which reads it again). What stays is what
  // is BORROWED at this moment -- by a loaded pipeline's stages, launched
  // or not, or by a model kept warm -- and nothing else: a running
  // pipeline's stage that has let its model go for now loses it. Returns
  // the bytes dropped (a parked set counts in full).
  std::size_t drop_unborrowed();
  // Drop pooled sets until `want` bytes have been given back. Returns
  // what was actually freed.
  std::size_t pool_evict(std::size_t want);
  // TEST HOOK: run once, by the next settle (release_unheld_), after it
  // has chosen what to park and let go of its lock, and before it parks
  // -- the window a concurrent weight_set() could hand a chosen set out
  // in. A test fills it with that hand-out.
  void        set_before_park_for_test(std::function<void()> hook);

  void        set_memory_cap(std::size_t bytes);
  std::size_t memory_cap() const;

  // THE SWAP ALLOWANCE: how much memory a preflight may plan to displace
  // into the compressor or the swap file, on top of what the OS reports
  // as reclaimable.
  //
  // It is the OPPOSITE KNOB to the wired pool, and the two are set
  // independently on purpose. The pool bounds what this process makes
  // unswappable -- over-allocating there takes the machine down, so it
  // keeps its cushion. This bounds what a run may push OUT, which costs
  // throughput and nothing else: the pages that go are other processes'
  // resident anonymous ones, and the failure mode is a slower box, not a
  // dead one.
  //
  // It exists because `available_physical` counts free + purgeable +
  // file-backed pages and deliberately excludes dirty anonymous memory
  // that would need swap. That exclusion is right for a durable
  // decision, and too strict for a single clip: macOS 27 keeps less in
  // the file cache and pushes less to the compressor unasked than 26
  // did, so a pipeline that ran before the upgrade reads as short by a
  // couple of GB while the memory is still there -- it is merely
  // somebody else's anonymous pages rather than cache.
  //
  // WHAT IT DOES NOT GRANT. Nothing is reserved, held or promised. The
  // figure only widens the arithmetic of a preflight gate, so it can be
  // raised or lowered at any moment -- including mid-run -- with nothing
  // to give back. That is why, unlike the wired pool, there is no
  // shrink-while-running refusal.
  //
  // Honoured by the video preflight (GenerateVideoStage). The image
  // stage still gates on the unwidened figure.
  void        set_swap_allowance_bytes(std::size_t bytes);
  std::size_t swap_allowance_bytes() const;

  // WHAT THE BOX COULD ACTUALLY GIVE UP: resident anonymous memory
  // belonging to OTHER processes, which the OS can compress or swap but
  // which `available_physical` excludes by design.
  //
  // The allowance above is a ceiling on spending this; this is the
  // supply. A caller wants min() of the two -- permission and
  // availability are different questions, and on a box whose memory is
  // mostly wired or already compressed this returns little or nothing,
  // so the gate stays strict without the allowance having to change.
  //
  // DELIBERATELY UNDER-COUNTED, three ways. Purgeable pages come off
  // because available_physical already counts them. The WHOLE
  // system-wide wired figure comes off, including its file-backed part,
  // which errs low. And THIS PROCESS'S OWN anonymous bytes come off:
  // swapping vpipe to make room for vpipe buys nothing and thrashes the
  // forward we are sizing. Self-WIRED bytes are deliberately NOT
  // subtracted -- they are unswappable and already counted in the
  // system wired figure, so removing them again would double-count.
  //
  // A system query, not manager state: static, and 0 when the kernel
  // will not answer.
  static std::size_t swappable_other_bytes();

  // The same query with its TERMS, for a caller that has to explain the
  // answer rather than only use it.
  //
  // A zero `spare` reads two ways that call for opposite responses: an
  // idle box with no other-process anonymous memory to give (correct --
  // the allowance is simply not needed), or a box whose wired total
  // already exceeds its anonymous pages, which is the subtraction being
  // pessimistic. MEASURED on an idle 24 GB M5 Pro: 2.27 GB anonymous
  // against 2.26 GB wired, so `spare` clamped to 0 while 18456 MB of
  // reclaimable RAM carried the clip unaided. Without the terms those
  // two are indistinguishable from each other and from a bug.
  //
  // ONE SAMPLE, which is why this is a struct rather than an accessor
  // per term: four separate queries would read the machine at four
  // instants and print terms that do not add up to the figure the gate
  // actually used.
  struct SwapSupply {
    std::size_t anon      = 0;  // internal_page_count, bytes
    std::size_t purgeable = 0;
    std::size_t wired     = 0;  // system-wide, subtracted in full
    std::size_t self_anon = 0;  // this task's own anonymous bytes
    std::size_t spare     = 0;  // what swappable_other_bytes() returns
  };
  static SwapSupply swap_supply();

  // Weights currently held UNPARKED, plus KV. This is the number the cap
  // is compared against; resident_bytes() counts parked sets too.
  std::size_t active_bytes() const;

  // Park least-recently-used weight sets until active_bytes() is under
  // the cap, or nothing parkable is left. Returns the bytes handed over.
  //
  // Runs automatically after each checkpoint opens and each model loads.
  // Exposed for tests and for a caller that has just allocated something
  // large the manager cannot see.
  std::size_t enforce_memory_cap();

  // Park least-recently-used weight sets until at least `bytes` have been
  // handed to the kernel, or nothing parkable is left. Returns the bytes
  // parked, which may be less than asked (or 0).
  //
  // Separate from enforce_memory_cap() because that one is a no-op
  // without a configured cap, and the caller here has a different
  // question: not "am I over my budget" but "I am ABOUT to allocate
  // something large that the manager cannot see -- make room". Video
  // activations are the case it exists for: a MiniMax-H3 forward's
  // scratch is ~200 KB per row, so a 19k-row packed sequence needs ~3.9
  // GB that no weight accounting knows about.
  //
  // Parking is cheap and reversible (pages go purgeable; the next access
  // takes them back, re-reading from disk only if the kernel actually
  // took them), so asking for room that turns out not to be needed costs
  // throughput at worst. It cannot park mapped weights or KV.
  std::size_t reclaim_at_least(std::size_t bytes);

  // What is resident right now, per checkpoint. The point of routing
  // loads through the manager is that this question has an answer: how
  // much each model is holding, how much of it is OS-reclaimable
  // (mapped) versus owned, how many holders it has, and which optional
  // parts were actually needed. Feeds diagnostics and any policy that
  // has to decide what to give up first.
  struct WeightUsage {
    std::string dir;
    std::size_t bytes        = 0;
    std::size_t mapped_bytes = 0;   // clean file-backed; OS reclaims
    std::size_t copied_bytes = 0;   // owned; parkable + reloadable
    std::size_t tensors      = 0;
    std::size_t parts        = 0;
    long        holders      = 0;   // models BORROWING it; 0 = idle
    // Handed to the kernel as purgeable. The main residency fact about
    // a checkpoint, and the only one a caller cannot work out from the
    // byte counts: a parked set still shows its full `bytes`.
    bool        parked       = false;
  };
  std::vector<WeightUsage> weight_report() const;

  // Session-wide weight residency (see weight-registry.h). Models
  // register their weight buffers here so idle ones can be parked --
  // kept allocated but reclaimable -- instead of being destroyed and
  // reloaded. Shared by every model family, not just the LMs this
  // manager caches, because the RAM they compete for is one pool.
  WeightRegistry& weights() noexcept { return _weights; }

private:
  struct Key {
    std::string   hf_dir;
    std::string   compute_dtype;
    int           page_tokens;
    std::uint32_t max_pages;
    std::string   mtp_dir;
    std::string   draft_dir;     // load_spec::kDraftDir, canonical
    int           draft_bits = 8;
    std::string   vision_dir;    // load_spec::kVisionDir, canonical

    bool operator==(const Key& o) const noexcept
    {
      return page_tokens == o.page_tokens
          && max_pages   == o.max_pages
          && compute_dtype == o.compute_dtype
          && hf_dir       == o.hf_dir
          && mtp_dir      == o.mtp_dir
          && draft_dir    == o.draft_dir
          && draft_bits   == o.draft_bits
          && vision_dir   == o.vision_dir;
    }
  };
  struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept;
  };

  // Canonicalized "kind|dir|variant" key for shared_model().
  std::string shared_key_(const std::string& kind,
                          const std::string& dir,
                          const std::string& variant) const;
  // Live entry for `key`, or null. Takes _shared_mu.
  std::shared_ptr<void> lookup_shared_(const std::string& key);
  // Store `v` unless another thread already stored one, in which case
  // the WINNER is returned (and the caller drops its own copy).
  std::shared_ptr<void> store_shared_(const std::string&           key,
                                      const std::shared_ptr<void>& v);

  // Bytes per canonical checkpoint dir -- live sets plus declarations,
  // each counted at max(held, estimate). The one computation behind
  // both resident_weight_bytes() and phase_footprint(), so the two can
  // never disagree about what a checkpoint costs, only about which ones
  // to add together.
  // `use_floor` counts a checkpoint that declared one at its floor.
  std::unordered_map<std::string, std::size_t>
  per_dir_bytes_(bool use_floor = false) const;
  std::size_t phase_footprint_(const std::string& phase,
                               bool use_floor) const;

  // The BORROW RULE, and the only place in this class that parks.
  // Declines a set anything is borrowing; see the definition for why
  // `borrowers` is passed in rather than derived. `epoch` is the set's
  // hand-out count read in the same walk, under _ws_mu: the park is
  // abandoned if the set was handed out since
  // (WeightSet::park_unless_borrowed_since).
  std::size_t park_if_unborrowed_(const std::shared_ptr<WeightSet>& ws,
                                  long borrowers, std::uint64_t epoch);
  // The form without a hand-out count PARKS NOTHING. It is kept only
  // because ABI 8's snapshot lists it as an exported symbol; without the
  // count noted where the park was decided, it cannot tell that a
  // borrower arrived after that.
  std::size_t park_if_unborrowed_(const std::shared_ptr<WeightSet>& ws,
                                  long borrowers);

  // Settle every checkpoint nobody is borrowing: PARK it if it is
  // recyclable, DROP it if it is not. Returns the bytes parked.
  //
  // This is what replaces "dies with its last holder". A shared_ptr has
  // no hook for "the count just fell", and polling for one would cost
  // more than the sweep does, so it runs wherever the manager is already
  // doing work -- an open, a release, a cap pass. The consequence worth
  // knowing is that a checkpoint stays UNPARKED between the moment its
  // last borrower lets go and the next such moment; pool_weights() is
  // how a stage that has just finished asks for it to be settled now.
  //
  // Parks nothing that is still borrowed, which is the whole point: the
  // manager cannot know a live model is idle, and a set parked under one
  // hands its reader pages the kernel may discard.
  std::size_t release_unheld_();

  mutable std::mutex                                          _shared_mu;
  std::unordered_map<std::string, std::weak_ptr<void>>        _shared;
  mutable std::mutex                                          _ws_mu;
  // THE MANAGER OWNS EVERY CHECKPOINT IT OPENED -- a STRONG reference,
  // and the single fact the rest of this file's residency policy rests
  // on. A stage that loads a model borrows from here; a stage that is
  // finished lets go of its borrow. Neither can take a checkpoint away
  // from a peer, and neither has to re-read one a peer already paid for.
  //
  // It used to be weak, which made the FIRST stage to load the owner and
  // the last to let go the undertaker. Sharing then worked only for
  // OVERLAPPING lifetimes: a second pipeline over the same model, opened
  // one second after the first ended, re-read the whole checkpoint from
  // disk. The removable pool was a strong reference bolted alongside to
  // recover that one case, entered only when a stage explicitly handed a
  // set over; it is gone, because this map now is it.
  //
  // What replaces "dies with its last holder" is release_unheld_():
  // a set nothing borrows is PARKED (kept, purgeable, reactivated on the
  // next read) if it is recyclable, and DROPPED if it is not. So the
  // bytes are still reclaimable -- by the kernel, or by evict_unheld_()
  // under an explicit ask -- but they are reclaimable on the manager's
  // terms rather than on whichever stage happened to finish last.
  std::unordered_map<std::string, std::shared_ptr<WeightSet>> _weight_sets;
  // canonical dir -> estimated bytes; see declare_weights().
  std::unordered_map<std::string, std::size_t>                _declared;
  // canonical dir -> the floor it can be reduced to, when it has one.
  std::unordered_map<std::string, std::size_t>                _declared_floor;
  // canonical dir -> the LAST phase it is alive in; see
  // ResourceClaim::last_phase. Absent means it ends where it began.
  std::unordered_map<std::string, std::string>                _phase_last;
  // Phase name -> position in the running order, from set_phase_order.
  std::vector<std::string>                                    _phase_order;
  // -1 when `p` is empty or not in the order: an unphased claim is alive
  // throughout, and an unrecognised one is treated the same way, which
  // is the direction that over-counts rather than under-counts.
  int phase_index_(const std::string& p) const;
  // canonical dirs a model decided to stream; see note_streaming().
  std::unordered_set<std::string>                             _streaming;
  // canonical dir -> phase it was declared for ("" = whole run).
  std::unordered_map<std::string, std::string>                _phase;
  // canonical dirs whose owner reported the release its phase promised.
  std::unordered_set<std::string>                             _released;
  // label -> {bytes, phase}, for declared activation scratch.
  struct ScratchClaim {
    std::size_t bytes = 0;
    std::string phase;
    std::string last_phase;
  };
  std::unordered_map<std::string, ScratchClaim>               _scratch;
  WeightRegistry                                              _weights;
  std::atomic<std::size_t>                                    _memory_cap{0};
  // The swap allowance, in bytes. 4 GB by default -- see
  // set_swap_allowance_bytes for why a default above zero is the honest
  // setting and why it carries no shrink-while-running rule.
  std::atomic<std::size_t>                                    _swap_allowance{
      4ull << 30};
  // The wired pool. `_pool_pct` is what was asked for; `_pool_granted`
  // is the ceiling after the box refused, 0 meaning "not refused yet".
  std::atomic<int>                                            _pool_pct{0};
  // The absolute ask, 0 when the percentage is in force.
  std::atomic<std::size_t>                                    _pool_bytes{0};
  // recommendedMaxWorkingSetSize, cached on first successful query.
  mutable std::atomic<std::size_t>                            _pool_devmax{0};
  std::atomic<std::size_t>                                    _pool_used{0};
  std::atomic<std::size_t>                                    _pool_granted{0};
  std::atomic<bool>                                           _pool_enforce{false};
  // Said-once guards for the two ways wiring stops (see wire_into_pool).
  mutable std::atomic<bool>                                   _pool_full_said{false};
  mutable std::atomic<bool>                                   _pool_refused_said{false};
  mutable std::mutex                                          _mu;
  std::unordered_map<Key,
                     std::weak_ptr<LoadedLanguageModel>,
                     KeyHash>                                 _cache;
  // The keys being loaded now: another load of one waits for it.
  std::unordered_set<Key, KeyHash>                            _loading;
  std::condition_variable                                     _loading_cv;

  // Kept warm (keep_warm): each model, its canonical directory, until
  // when. The reaper thread (started by the first keep_warm, stopped and
  // joined by the destructor) drops each at its time. Its loop is a
  // LAMBDA in keep_warm, deliberately not a private method: this class
  // sits in an exported region, so every method of it -- private ones
  // too -- is a libvpipe symbol the ABI snapshot records, and once
  // recorded it could not be removed within ABI 8. (It briefly was one,
  // reap_warm_(), before any ABI 8 build with it was published.)
  // A conversation parked on a warm model (park_context): its key, its
  // context, the caller's meta, where it is saved when the hold goes.
  struct Parked {
    std::string                  key;
    LoadedLanguageModel::Context ctx;
    std::string                  meta;
    std::string                  spill;
  };
  // `parked` after `lm`: members go in reverse, so the contexts are
  // released while the model they live in is still there.
  // `run_booked`: the run arena the plan booked for it (lm_run_label)
  // when it was let go -- warm_run_bytes' figure where the model cannot
  // say what its runs hold.
  struct Warm {
    std::shared_ptr<LoadedLanguageModel>  lm;
    std::string                           dir;
    std::chrono::steady_clock::time_point until;
    std::vector<Parked>                   parked;
    std::size_t                           run_booked = 0;
  };
  // Models loaded with load_spec::kWireWeights and the bytes their load
  // left wired, charged to the pool; given back once the model is gone
  // (checked at each load, keep_warm, release and expiry). `held`: what
  // it holds (warm_held_bytes) -- its wired bytes, what a full pool
  // kept unwired, which counts the load's freed temporaries too (a bound
  // from above), and what it fills after the load
  // (LoadedLanguageModel::filled_after_load_bytes). Guarded by _warm_mu.
  struct Wired {
    std::weak_ptr<LoadedLanguageModel> lm;
    std::size_t                        bytes;
    std::size_t                        held = 0;
  };
  std::vector<Wired>       _wired_lms;
  mutable std::mutex       _warm_mu;
  std::condition_variable  _warm_cv;
  std::vector<Warm>        _warm;
  std::thread              _warm_reaper;
  bool                     _warm_stop = false;
  // See set_before_park_for_test(). Guarded by _ws_mu.
  std::function<void()>    _before_park_for_test;
  // canonical dir -> the phase interval stages ASSERTED for it at declare
  // time ({first, last} positions in the running order), kept apart from
  // `_phase`: an unphased declaration of the same key clears `_phase` to
  // "undecided", and a later refinement must widen to these rather than
  // replace them -- see set_declaration_phase.
  //
  // LAST, and new members go after it: this class is opaque, but the
  // inline weights() above reads `_weights` at an offset compiled into
  // every plugin that calls it, so nothing may be inserted ahead of it
  // within ABI 8 (the snapshot records it: "read inline").
  std::unordered_map<std::string, std::pair<int, int>> _phase_asserted;

  // Models kept warm that are not language models (keep_model_warm),
  // under _warm_mu with `_warm`, expired by the same reaper. Its loop is
  // `_warm_reap`, a lambda the constructor makes, so keep_warm and
  // keep_model_warm start one thread for both without a method of its
  // own (see `_warm`).
  struct WarmModel {
    std::string                           kind;
    std::string                           dir;
    std::string                           key;
    std::shared_ptr<void>                 model;
    std::size_t                           bytes = 0;
    std::chrono::steady_clock::time_point until;
    std::size_t                           wired = 0;   // note_warm_wired
  };
  std::vector<WarmModel>   _warm_models;
  std::function<void()>    _warm_reap;

  // canonical dir -> every phase a PHASED statement placed it in (bit i
  // = position i of the running order), declared or decided: what a
  // phased checkpoint is counted in. `_phase` / `_phase_last` keep the
  // hull, and the hull is wrong for a checkpoint two stages hold apart --
  // MiniMax-H3's video VAE, encoding references in the condition and
  // decoding in the decode, put 5 GB into a denoise neither holds it in.
  // Unphased (`_phase` empty) still means the whole run. Last, as above.
  std::unordered_map<std::string, std::uint64_t> _phase_bits;

  // launch_epoch(): bumped by clear_declarations(). Last, as above.
  std::atomic<std::uint64_t> _launch_epoch{0};

  // hold_standing: owner -> {weights, arenas}, under _ws_mu. Last, as
  // above.
  struct Standing {
    std::vector<StandingHolding> weights, arenas;
  };
  std::unordered_map<std::string, Standing> _standing;
};

}

VPIPE_API_END

#endif
