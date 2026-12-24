#include "stages/model-memory.h"
#include "generative-models/magi2/magi2-family.h"
#include "generative-models/magi2/magi2-layout.h"
#include "generative-models/magi2/metal-magi2-turbo.h"
#include "stages/model-memory-host.h"

#include "common/host-report.h"
#include "common/flex-bag.h"
#include "common/flex-data.h"
#include "common/vpipe-format.h"
#include "common/fs-scan.h"
#include "generative-models/gemma4/gemma4-unified-embedder.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/model-loader.h"
#include "generative-models/deepseek-v41/metal-deepseek-v41-model-exec.h"
#include "generative-models/deepseek-v41/metal-deepseek-v41-vision.h"
#include "generative-models/inkling2/metal-inkling2-model.h"
#include "generative-models/inkling2/metal-inkling2-vision.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-model.h"
#include "generative-models/muse-glimmer/metal-muse-glimmer-vision.h"
#include "generative-models/lfm3/metal-lfm3-vision.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/shared/gguf-convert.h"
#include "generative-models/qwen3/metal-qwen-vision.h"
#include "generative-models/shared/drawthings-store.h"
#include "generative-models/shared/fp8-layout.h"
#include "generative-models/shared/gguf-file.h"
#include "generative-models/shared/stream-sizing.h"
#include "generative-models/wan/metal-wan-vae.h"
#include "stages/model-detect.h"
#include "interfaces/session-context-intf.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/resource-claim-delivery.h"

#include <fcntl.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace vpipe {
namespace model_memory {

namespace {

// The running order. One list, so phase_order() and phase_count() cannot
// disagree about what exists or in what sequence.
constexpr std::string_view kPhasesInOrder[] = {
    kPhaseCondition, kPhaseDenoise, kPhaseDecodeAudio, kPhaseDecode,
};

}  // namespace

int
phase_order(std::string_view phase)
{
  for (int i = 0; i < (int)(sizeof(kPhasesInOrder) / sizeof(*kPhasesInOrder));
       ++i) {
    if (kPhasesInOrder[i] == phase) { return i; }
  }
  return -1;
}

int
phase_count()
{
  return (int)(sizeof(kPhasesInOrder) / sizeof(*kPhasesInOrder));
}

std::string_view
phase_name(int index)
{
  if (index < 0 || index >= phase_count()) { return {}; }
  return kPhasesInOrder[index];
}

std::size_t
phys_ram()
{
  // VPIPE_RAM_LIMIT_MB caps what every memory decision in the tree BELIEVES the
  // box has. That makes a bounded-box configuration reproducible on a big
  // machine (the 16 GB streaming/unload path is otherwise only testable on a
  // 16 GB machine), and it doubles as a way to leave headroom for other work.
  // stream-sizing.h honours the same variable so the pinned-block count
  // agrees.
  if (const char* e = std::getenv("VPIPE_RAM_LIMIT_MB")) {
    const long long mb = std::atoll(e);
    if (mb > 0) { return (std::size_t)mb << 20; }
  }
  std::uint64_t mem = 0;
  std::size_t len = sizeof(mem);
  if (sysctlbyname("hw.memsize", &mem, &len, nullptr, 0) != 0) { return 0; }
  return (std::size_t)mem;
}

namespace {

// A GGUF weighs what it is SERVED at, not its file: the converter repacks
// (Q8_0 to w8 at group 64, a ternary pack's trits to 2-bit affine -- a
// 5.95 GB PTQ1_0 file holds 7.6 GB), and that presented layout is what
// the model holds. The projector beside it (the mmproj the loader picks)
// is read into the tower at the compute dtype's two bytes an element. 0
// when `path` (a .gguf, or a directory holding one) opens as none.
std::size_t
gguf_served_bytes_(const std::string& path)
{
  auto w = genai::MetalLlamaWeights::open_model(path);
  if (!w || !w->is_gguf()) { return 0; }
  std::size_t served = 0;
  for (const std::string& nm : w->tensor_names()) {
    if (const auto* ti = w->info(nm)) { served += (std::size_t)ti->nbytes; }
  }
  // A drafter's GGUF (DFlash, DSpark) has no tower: the projector beside
  // it -- or one folder up, where a dflash/ folder keeps it -- is the
  // model's, counted in the model's claim.
  if (const auto g = genai::GgufFile::open(genai::find_gguf_in_dir(path))) {
    const auto a = g->get_string("general.architecture");
    if (a && (*a == "dflash" || *a == "dspark")) { return served; }
    // Muse Glimmer holds its Q4_K projections repacked (q4u), and its
    // tower as MetalMuseGlimmerVisionEncoder holds it (3.5 MB past the
    // mmproj's served bytes)
    if (a && *a == "muse-glimmer") {
      const std::string mm =
          genai::MetalMuseGlimmerVisionEncoder::find_mmproj(path);
      return genai::MetalMuseGlimmerModel::held_bytes(*g) +
             (mm.empty() ? 0
                         : genai::MetalMuseGlimmerVisionEncoder::weight_bytes(
                               mm));
    }
  }
  return served + genai::mmproj_served_bytes(path);
}

// What an NVFP4 Qwen stack's native load adds to its bytes on disk
// (MetalQwenModel::nvfp4_held_bytes: its linears served at 148 bytes a
// 256 inputs against the file's 144, an int8 token table in bf16) --
// the PE expander's 17.9 GB held 0.57 GB more than it booked by its
// size. 0 for any other checkpoint. Only a candidate is opened (a file
// whose header names E4M3 scales beside a token table and an MLP gate;
// a directory whose config says NVFP4), and the answer is kept per path
// and file stamp: the planner asks for a checkpoint's size many times a
// launch.
std::size_t
nvfp4_growth_(const std::string& path, bool is_file)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  // The stamp: what would make an answer stale.
  const char* const kCfgs[] = {"config.json", "hf_quant_config.json"};
  std::string stamp;
  if (is_file) {
    const auto t = fs::last_write_time(fs::path(path), ec);
    stamp = std::to_string(fs::file_size(fs::path(path), ec)) + ":" +
            std::to_string((long long)t.time_since_epoch().count());
  } else {
    for (const char* cfg : kCfgs) {
      const auto t = fs::last_write_time(fs::path(path) / cfg, ec);
      if (!ec) {
        stamp += std::string(cfg) + ":" +
                 std::to_string((long long)t.time_since_epoch().count()) + ";";
      }
    }
  }
  static std::mutex mu;
  static std::map<std::string, std::pair<std::string, std::size_t>> memo;
  {
    std::lock_guard<std::mutex> g(mu);
    auto it = memo.find(path);
    if (it != memo.end() && it->second.first == stamp) {
      return it->second.second;
    }
  }
  bool candidate = false;
  if (is_file) {
    std::ifstream f(path, std::ios::binary);
    std::uint64_t n = 0;
    if (f.read(reinterpret_cast<char*>(&n), 8) && n > 0 &&
        n <= ((std::uint64_t)256 << 20)) {
      std::string hdr((std::size_t)n, '\0');
      candidate = (bool)f.read(hdr.data(), (std::streamsize)n) &&
                  hdr.find("F8_E4M3") != std::string::npos &&
                  hdr.find("embed_tokens") != std::string::npos &&
                  hdr.find("gate_proj") != std::string::npos;
    }
  } else {
    for (const char* cfg : kCfgs) {
      std::ifstream f(fs::path(path) / cfg);
      if (!f) { continue; }
      const std::string text((std::istreambuf_iterator<char>(f)),
                             std::istreambuf_iterator<char>());
      candidate = candidate || text.find("NVFP4") != std::string::npos;
    }
  }
  std::size_t growth = 0;
  if (candidate) {
    if (auto w = genai::MetalLlamaWeights::open_model(path)) {
      std::size_t stored = 0;
      const std::size_t held =
          genai::MetalQwenModel::nvfp4_held_bytes(*w, &stored);
      if (held > stored) { growth = held - stored; }
    }
  }
  std::lock_guard<std::mutex> g(mu);
  memo[path] = {stamp, growth};
  return growth;
}

}  // namespace

std::size_t
dir_weights_bytes(const std::string& dir)
{
  namespace fs = std::filesystem;
  if (dir.empty()) { return 0; }
  std::size_t total = 0;
  std::error_code ec;
  // A GGUF named by file (hf_dir takes one) or by its directory.
  if (fs::path(dir).extension() == ".gguf") {
    return gguf_served_bytes_(dir);
  }
  // A checkpoint named by FILE, not by directory (a Comfy-Org repack:
  // one .safetensors per component). Without this the iterator below
  // just fails and reports 0 -- and a 66 GB DiT that sizes as free is
  // worse than no accounting at all, because every peer then plans
  // against a box that does not exist.
  if (fs::is_regular_file(fs::path(dir), ec) && !ec) {
    // A torch.save() file maps as a shard too (shared/torch-zip.h), so a
    // component named by one weighs what it holds.
    const std::string ext = fs::path(dir).extension().string();
    if (ext != ".safetensors" && ext != ".pth" && ext != ".ckpt") {
      return 0;
    }
    // A DRAW THINGS store weighs what it is SERVED at, not what it stores:
    // its i8x weights and q8p palettes are presented (and, on every route
    // but the unrotated token tier, held) as f16 / bf16 -- about twice
    // their bytes on disk -- and the AdaLN a MiniMax-H3 bake retires is
    // subtracted in those same units (adaln_retired_bytes sums presented
    // sizes). Sized by the file, the dense route held ~2x its estimate
    // and an H3 .ckpt subtracted AdaLN at twice what the file carried for
    // it. The i8x code / scale aliases are the same weight again and are
    // not counted.
    if (ext == ".ckpt") {
      bool store = false;
      const int fd = ::open(dir.c_str(), O_RDONLY);
      if (fd >= 0) {
        store = genai::drawthings::looks_like(fd);
        ::close(fd);
      }
      if (store) {
        if (auto w = genai::MetalLlamaWeights::open_model(dir)) {
          std::size_t served = 0;
          for (const std::string& nm : w->tensor_names()) {
            const auto ends = [&](std::string_view sx) {
              return nm.size() >= sx.size() &&
                     nm.compare(nm.size() - sx.size(), sx.size(), sx) == 0;
            };
            if (ends(".i8x") || ends(".i8x_scales")) { continue; }
            if (const auto* ti = w->info(nm)) {
              served += (std::size_t)ti->nbytes;
            }
          }
          if (served > 0) { return served; }
        }
      }
    }
    const std::uintmax_t n = fs::file_size(fs::path(dir), ec);
    if (ec) { return 0; }
    // An NVFP4 language model or text encoder named by its file (a
    // ComfyUI repack) weighs what its load holds.
    return (std::size_t)n +
           (ext == ".safetensors" ? nvfp4_growth_(dir, true) : 0);
  }
  bool gguf = false;
  // A RE-SHARDED REPO fetched over an older copy leaves the older shards
  // beside the new (fishaudio/drama-3: eight shards became fifteen of the
  // same tensors), and the loader reads the ones the index names. So in a
  // directory holding shards of two counts ("-of-00008", "-of-00015"),
  // only the counts its index names weigh -- all of them where the index
  // names none on disk, as the loader then globs.
  struct Shard {
    fs::path path;
    std::size_t bytes;
    std::string of;   // "-of-NNNNN", or "" for an unsharded file
  };
  std::map<fs::path, std::vector<Shard>> by_dir;
  for (fs::recursive_directory_iterator it(dir, ec), end; it != end;
       it.increment(ec)) {
    if (is_appledouble(it->path())) { continue; }
    if (it->is_regular_file(ec) && it->path().extension() == ".safetensors") {
      const std::string nm = it->path().filename().string();
      const std::size_t at = nm.rfind("-of-");
      by_dir[it->path().parent_path()].push_back(
          {it->path(), (std::size_t)it->file_size(ec),
           at == std::string::npos ? std::string() : nm.substr(at)});
    }
    gguf = gguf || it->path().extension() == ".gguf";
  }
  for (const auto& [d, shards] : by_dir) {
    std::set<std::string> counts;
    for (const Shard& s : shards) {
      if (!s.of.empty()) { counts.insert(s.of); }
    }
    std::set<std::string> named;   // file names the index names
    if (counts.size() > 1) {
      for (const auto& e : fs::directory_iterator(d, ec)) {
        const std::string nm = e.path().filename().string();
        constexpr std::string_view kIndex = ".safetensors.index.json";
        if (nm.size() < kIndex.size() ||
            nm.compare(nm.size() - kIndex.size(), kIndex.size(), kIndex) !=
                0) {
          continue;
        }
        try {
          std::ifstream f(e.path());
          const std::string text((std::istreambuf_iterator<char>(f)),
                                 std::istreambuf_iterator<char>());
          const FlexData j = FlexData::from_json(text);
          if (!j.is_object() || !j.as_object().contains("weight_map")) {
            continue;
          }
          const FlexData wm = j.as_object().at("weight_map");
          if (!wm.is_object()) { continue; }
          for (const auto& kv : wm.as_object()) {
            if (kv.second.is_string()) {
              named.insert(std::string(kv.second.as_string("")));
            }
          }
        } catch (...) {
        }
      }
    }
    std::set<std::string> kept;    // the counts the index names, on disk
    for (const Shard& s : shards) {
      if (!s.of.empty() && named.count(s.path.filename().string()) != 0) {
        kept.insert(s.of);
      }
    }
    for (const Shard& s : shards) {
      if (!kept.empty() && !s.of.empty() && kept.count(s.of) == 0) {
        continue;
      }
      total += s.bytes;
    }
  }
  if (total == 0 && gguf) { return gguf_served_bytes_(dir); }
  // An NVFP4 (ModelOpt) language model weighs what its load holds.
  return total > 0 ? total + nvfp4_growth_(dir, false) : total;
}

std::size_t
streaming_floor_bytes(const std::string&                   dir,
                      const std::vector<std::string_view>& stems,
                      std::string_view                     exclude)
{
  if (dir.empty()) { return 0; }
  auto wts = genai::MetalLlamaWeights::open_model(dir);
  if (!wts.has_value()) { return 0; }
  // ALL the stems at once, not the first that matches. A model with two
  // block stacks streams both and keeps a slot pair for each, so
  // measuring it against one stem and letting the other stack fall into
  // the trunk over-states the floor by most of the checkpoint.
  return genai::stream_floor_bytes(*wts, stems, exclude);
}

std::size_t
weight_footprint(const SessionContextIntf*       session,
                 const std::vector<std::string>& dirs,
                 std::string_view                phase)
{
  namespace fs = std::filesystem;
  auto* mgr = session != nullptr ? session->services()->generative_model_manager()
                                 : nullptr;
  // Everything already open, counted once per checkpoint by the manager
  // -- narrowed to what will be resident during `phase` when the caller
  // named one.
  std::size_t total =
      mgr != nullptr ? mgr->phase_footprint(std::string(phase)) : 0;

  // Then the declared directories the manager does NOT already hold --
  // the ones this graph is about to load. Deduped against each other
  // too, so a component named by two stages is added once.
  std::vector<std::string> seen;
  seen.reserve(dirs.size());
  for (const std::string& d : dirs) {
    if (d.empty()) { continue; }
    std::string key = d;
    std::error_code ec;
    const fs::path c = fs::canonical(fs::path(d), ec);
    if (!ec) { key = c.string(); }
    bool dup = false;
    for (const std::string& s2 : seen) {
      if (s2 == key) { dup = true; break; }
    }
    if (dup) { continue; }
    seen.push_back(key);
    // Already accounted for -- open, or declared before launch. Adding
    // its on-disk size here would count the same checkpoint twice.
    if (mgr != nullptr && mgr->accounts_for(d)) { continue; }
    total += dir_weights_bytes(d);
  }
  return total;
}

bool
bounded(const SessionContextIntf*       session,
        const std::vector<std::string>& dirs,
        std::size_t                     headroom)
{
  const std::size_t ram = phys_ram();
  if (ram == 0) { return false; }
  return ram < weight_footprint(session, dirs) + headroom;
}

std::size_t
moe_expert_cache(const SessionContextIntf* session, const std::string& dir,
                 std::size_t preload, std::size_t experts,
                 std::size_t layer_experts, std::size_t scratch,
                 std::size_t headroom)
{
  const std::size_t ram = phys_ram();
  if (ram == 0 || experts == 0) { return 0; }   // unknown: keep them all
  // Peers and this model at its full preload, as plan_streaming counts.
  // Before it loads, the footprint carries this directory at about its
  // on-disk size (declared or not); what it would hold is the preload.
  std::size_t footprint = weight_footprint(session, {dir});
  const std::size_t disk = dir_weights_bytes(dir);
  footprint = footprint - std::min(footprint, disk) + preload;
  const std::size_t need = footprint + scratch + headroom;
  if (need <= ram) { return 0; }
  const std::size_t short_by = need - ram;
  const std::size_t cache = experts > short_by ? experts - short_by : 0;
  return std::max(cache, layer_experts);
}

StreamPlan
plan_streaming(const SessionContextIntf* session, const std::string& dit_dir,
               const std::string& enc_dir, std::size_t headroom,
               std::size_t dit_retires, std::string_view phase)
{
  StreamPlan p;
  const std::size_t ram = phys_ram();
  if (ram == 0) { return p; }              // unknown: keep the roomy path
  // Asked in the DENOISE phase: peers that will have let go before this
  // model needs the room are not what it has to coexist with. That has
  // to come from a DECLARATION rather than from an event at unload
  // time, because this decision is taken on the first conditioning beat
  // -- after the encoder has produced its output and before it has been
  // dropped, so an announcement at unload arrives one decision too late.
  //
  // MEASURED on a 64 GB box with the bf16 MiniMax-H3: 57 GB of
  // footprint, of which 20 GB was an encoder that no longer existed by
  // the first denoise step, and the verdict turned on 1 GB.
  p.footprint = weight_footprint(session, {dit_dir, enc_dir}, phase);
  // OTHERS INCLUDES THIS DIT, AND THAT IS DELIBERATE.
  //
  // The field reads like it should not -- and it was "corrected" once to
  // subtract this checkpoint, which makes pin_frac large for any DiT
  // bigger than RAM - 5 GB. That is the wrong lever. A precomputed
  // fraction cannot sense the machine: another process holding wired
  // memory, a peer that has not loaded yet, a box that is busy. Sizing a
  // big STATIC prefix from it pins memory nothing can give back, and
  // MEASURED on a 16 GB box it took a run that used no swap at all to
  // 11 GB resident with 3 GB of swap moving continuously.
  //
  // The prefix is deliberately the CONSERVATIVE half of the policy. What
  // adapts is BlockResidency, which grows the resident set by measuring
  // -- admitting against the live budget, and shedding when it finds its
  // own pages have left RAM. Feedback is what belongs on a shared
  // machine; a number computed before the run is not.
  //
  // So `others` stays inclusive, pin_frac stays small on a bounded box,
  // and growth does the work. A model that wants more resident blocks
  // should make growth converge better -- see
  // BlockResidency::note_landscape_changed, which is how MiniMax-H3
  // recovers the ratchet after its AdaLN bake frees 13.2 GB.
  p.others    = weight_footprint(session, {enc_dir}, phase);
  // What the phase actually removed, for the caller's log line. The
  // unphased view is the no-release worst case, so the difference is
  // exactly the bytes some peer promised to have dropped.
  {
    const std::size_t unphased = weight_footprint(session, {dit_dir, enc_dir});
    p.transient = unphased > p.footprint ? unphased - p.footprint : 0;
  }
  // Weights the DiT reads once and drops never have to coexist with
  // anything, so they are not what this decision is about. Clamped
  // rather than trusted: a caller that over-states cannot drive the
  // footprint below what remains.
  // WHAT THE VERDICT WAS COMPUTED FROM, at debug level.
  //
  // The decision below is irreversible and the number behind it is a
  // sum over things this caller cannot see, so a wrong verdict is
  // otherwise a bare "STREAM" with nothing to check it against. That is
  // not hypothetical: an LTX-2.5 DiT read 43868 MB where the truth was
  // 18821 MB, because it named a peer's encoder that the peer had not
  // loaded -- and the only visible symptom was a model streaming a pack
  // that fitted four times over.
  //
  // `dirs` are what this caller is ABOUT TO HOLD. Naming a peer's
  // component here adds its on-disk size on top of whatever the peer
  // really declared, so the two figures below diverging by roughly a
  // checkpoint is the signature of that mistake.
  if (session != nullptr) {
    const auto* mgr = session->services() != nullptr
                          ? session->services()->generative_model_manager()
                          : nullptr;
    session->log_debug(fmt(
        "plan_streaming: {} MB RAM; this caller holds dit '{}' ({} MB) + "
        "enc '{}' ({} MB); footprint in '{}' {} MB, of which the manager "
        "already accounts {} MB; unphased {} MB",
        ram >> 20, dit_dir, dir_weights_bytes(dit_dir) >> 20,
        enc_dir, dir_weights_bytes(enc_dir) >> 20,
        phase, p.footprint >> 20,
        mgr != nullptr
            ? mgr->phase_footprint(std::string(phase)) >> 20 : 0,
        weight_footprint(session, {dit_dir, enc_dir}) >> 20));
  }
  p.retires   = std::min(dit_retires, p.footprint);
  p.footprint -= p.retires;
  // STREAM UNLESS THE MODEL IS SMALL AGAINST THE BOX.
  //
  // The two paths used to be near-equals, chosen by whether the
  // checkpoint fit with headroom to spare. They are not equals. Preload
  // is the fragile one: it is decided once, before the run, from an
  // estimate, and it cannot be walked back -- a model that declines to
  // stream and then holds more than predicted thrashes, and nothing
  // later can undo it. Streaming has a floor it can always fall to, and
  // BlockResidency grows the resident set back up as the box allows, so
  // on a machine with room the streamed path CONVERGES on what preload
  // would have held anyway. MEASURED on the M4 Pro 64 GB with the bf16
  // MiniMax-H3: growth reached 50 of 50 blocks and forwards 2-5 read
  // nothing at all.
  //
  // So preload is kept only where it is obviously safe -- a checkpoint
  // that is a small fraction of the box -- and streaming is the default
  // everywhere else. `headroom` still has to be there on top: a third of
  // a 16 GB box is 5.3 GB, which is small as a fraction and not small
  // beside everything else running.
  //
  // Against TOTAL ram rather than what is free right now, deliberately
  // and for the reason bounded() gives: every stage in a graph must
  // answer this the same way and it has to be reproducible, so the
  // figure cannot move underfoot between the first stage to ask and the
  // last.
  const bool small_against_box =
      p.footprint > 0 && p.footprint <= ram / 3 &&
      ram >= p.footprint + headroom;
  p.stream    = !small_against_box;
  // Record the decision where peers can see it. Deliberately here and
  // not at the five call sites: this is the single streaming rule for
  // every DiT family, so it is also the only place that cannot drift
  // out of step with what was actually decided. That makes this a
  // decision function rather than a pure query -- every caller acts on
  // what it returns.
  if (p.stream && session != nullptr &&
      session->services() != nullptr &&
      session->services()->generative_model_manager() != nullptr) {
    session->services()->generative_model_manager()->note_streaming(dit_dir);
  }
  // Pin as many leading blocks as fit beside everything else that stays
  // resident. 5 GB covers activation scratch plus the in-flight block
  // and its double-buffer margin; 0.60 is the ceiling stream-sizing.h
  // budgets against.
  //
  // Computed WHATEVER `stream` came out as, because the two answers are
  // independent and only prefill-only text encoders with no residency
  // policy read this field -- no DiT does, nor an encoder the raw-source
  // path streams (see StreamPlan::pin_frac). Those encoders now stream
  // unconditionally, so gating the prefix on the verdict gave exactly
  // the wrong shape: on a ROOMY box the verdict is "preload", pin_frac
  // stayed 0, and an encoder that streams anyway then streamed with
  // nothing pinned -- the worst of both paths, on the machine with the
  // most room to spare.
  if (ram > p.others + (5ull << 30)) {
    p.pin_frac = std::min(0.60,
                          double(ram - p.others - (5ull << 30)) / double(ram));
  }
  return p;
}

bool
peer_streams(const SessionContextIntf* session)
{
  if (session == nullptr || session->services() == nullptr) { return false; }
  const auto* mgr = session->services()->generative_model_manager();
  return mgr != nullptr && mgr->any_streaming();
}

UnloadPolicy
parse_unload_policy(const std::string& s, bool* bad)
{
  if (bad != nullptr) { *bad = false; }
  if (s.empty() || s == "auto") { return UnloadPolicy::kAuto; }
  // Legacy spellings first, since they are what existing pipeline JSON
  // says: "always" meant destroy and "never" meant keep, back when park
  // had no name.
  if (s == "always" || s == "destroy") { return UnloadPolicy::kDestroy; }
  if (s == "never"  || s == "keep")    { return UnloadPolicy::kKeep; }
  if (s == "park") { return UnloadPolicy::kPark; }
  if (bad != nullptr) { *bad = true; }
  return UnloadPolicy::kAuto;
}

const char*
unload_policy_name(UnloadPolicy p)
{
  switch (p) {
    case UnloadPolicy::kDestroy: return "destroy";
    case UnloadPolicy::kPark:    return "park";
    case UnloadPolicy::kKeep:    return "keep";
    default:                     return "auto";
  }
}

std::size_t
vae_decode_scratch_bytes(const std::string& root, int width, int height)
{
  namespace fs = std::filesystem;
  if (root.empty() || width <= 0 || height <= 0) { return 0; }
  // WHERE THE DECODER FINDS ITS VAE, not only `vae/`: VOSR ships its
  // autoencoder as `Qwen-Image-vae-2d/` under the model's root, and read
  // from `vae/` alone its decode was declared as nothing -- a picture
  // decoded at 2K and more that the plan never heard of. And a
  // MiniMax-H3 checkout holding both layouts decodes its released copy,
  // not the `vae/` beside it, so that is the config to size.
  std::ifstream in;
  {
    const fs::path dir = resolve_vae_dir(root);
    std::error_code ec;
    if (!dir.empty() && fs::is_directory(dir, ec)) {
      in = std::ifstream(dir / "config.json");
    }
  }
  // A STANDALONE VAE checkpoint IS its own root -- there is no model
  // around it to hold a `vae/` subdirectory. Without this fallback the
  // read returns 0, the decode arena goes undeclared, and the
  // idle-unload decision silently falls back to the flat kHeadroom
  // guess the declared arena exists to replace.
  if (!in) { in = std::ifstream(fs::path(root) / "config.json"); }
  if (!in) { return 0; }
  FlexData fd = FlexData::from_json(in);
  if (!fd.is_object()) { return 0; }
  auto o = fd.as_object();

  const std::string cls =
      o.contains("_class_name") && o.at("_class_name").is_string()
          ? std::string(FlexData(o.at("_class_name")).get_string())
          : std::string();

  // The Qwen-Image VAE spells its width `base_dim` and ships NO
  // block_out_channels at all -- every quantized Krea-2 and
  // Qwen-Image-Edit pack has the key absent. Read as block_out it fell
  // to the 128 default against a real 96, over-declaring 1.33x: the
  // safe direction, but not a number anybody computed, and it made an
  // "exact" claim for Krea-2 that was not.
  // The 2-D one (VOSR's) is the same network over pictures alone: the
  // same widths, the same peak.
  if (cls == "AutoencoderKLQwenImage" || cls == "AutoencoderKLQwenImage2D") {
    int base = 96;                        // the stock default
    if (o.contains("base_dim")) {
      const int b = (int)FlexData(o.at("base_dim")).as_real(0.0);
      if (b > 0) { base = b; }
    }
    // im2col h*w*9*base*2, plus ~50% for the level's I/O.
    return (std::size_t)height * (std::size_t)width * (std::size_t)base * 27;
  }

  // Base channels: max(block_out[0], block_out[1]), the width the 2K
  // overflow fix settled on -- block_out[0] alone under-modelled the
  // peak 2x. 128 is the stock AutoencoderKL default when unreadable.
  // The DECODER's widths where the checkpoint states them apart (the
  // FLUX.2 small decoder: [96, 192, 384, 384] beside an encoder of
  // [128, 256, 512, 512]) -- this is a decode's arena.
  // A `null` there (FLUX.3's VAE) is diffusers' "as the encoder's": the
  // key present and no widths. Taken as widths it threw, and the throw
  // refused every FLUX.3 graph at its launch.
  int base = 128;
  const char* bkey = o.contains("decoder_block_out_channels") &&
                             o.at("decoder_block_out_channels").is_array()
                         ? "decoder_block_out_channels"
                         : "block_out_channels";
  if (o.contains(bkey) && o.at(bkey).is_array()) {
    FlexData bo = o.at(bkey);
    auto arr = bo.as_array();          // owner `bo` outlives this view
    if (arr.size() >= 2) {
      const int b0 = (int)arr[0].as_real(0.0);
      const int b1 = (int)arr[1].as_real(0.0);
      if (b0 > 0 && b1 > 0) { base = std::max(b0, b1); }
    } else if (arr.size() >= 1) {
      const int b0 = (int)arr[0].as_real(0.0);
      if (b0 > 0) { base = b0; }
    }
  }

  // Multipliers on (h * w * base), each mirroring that VAE class's own
  // decode_peak_bytes:
  //   AutoencoderKLFlux2      ~7 full-res base buffers at 2 B/elt  -> 14
  //   AutoencoderKLQwenImage  im2col h*w*9*base*2, +50% for I/O     -> 27
  // Unknown gets 27: over-declaring an arena costs caution, under-
  // declaring reads as room that is not there.
  // Boogu ships the plain `AutoencoderKL`, and this tree decodes it
  // through MetalFlux2Vae -- the same code, so the same peak. Left at
  // the conservative 27 it over-declared Boogu 1.93x, which is the safe
  // direction but is still a number nobody computed.
  const bool flux2_class =
      cls == "AutoencoderKLFlux2" || cls == "AutoencoderKL";
  const std::size_t hwb =
      (std::size_t)height * (std::size_t)width * (std::size_t)base;
  if (flux2_class) {
    // ...plus the im2col band MetalFlux2Vae allocates on EVERY decode,
    // gathering or not (decode_peak_bytes adds it on both paths): its
    // whole-image size, capped at 128 MB. Left out, the plan sat up to
    // 128 MB under the runtime's own figure.
    const std::size_t band =
        std::min(hwb * 9 * 2, (std::size_t)(128u << 20));
    return hwb * 14 + band;
  }
  return hwb * 27;
}

bool
resolve_idle_unload(std::size_t ram, std::size_t peers, std::size_t arena,
                    bool current)
{
  if (ram == 0) { return current; }        // unknown box: do not churn
  const std::size_t need = peers + arena;
  if (ram < need) { return true; }                    // does not fit
  if (ram >= need + arena / 8) { return false; }      // fits comfortably
  return current;                                     // inside the band
}

std::size_t
video_decode_scratch_bytes(int width, int height, int frames)
{
  if (width <= 0 || height <= 0 || frames <= 0) { return 0; }
  const std::size_t px =
      (std::size_t)height * (std::size_t)width * (std::size_t)frames;
  return px * 3 * 2      // the decode's own output, bf16
       + px * 3;         // the planar-U8 clip the stage buffers behind it
}

std::size_t
video_vae_working_bytes(const std::string& root, int width, int height)
{
  namespace fs = std::filesystem;
  if (root.empty() || width <= 0 || height <= 0) { return 0; }
  // MAGI-2-preview's turbo decoder: its windows' work buffers, the f32
  // clip it builds and the latent, at the model's one length (10 s).
  {
    genai::magi2::Layout l;
    if (genai::magi2::resolve_layout(root, &l)) {
      std::size_t scratch = 0;
      const int T = genai::magi2::latent_frames(
          genai::magi2::kTrainedFrames);
      if (genai::MetalMagi2Turbo::plan(l.turbo, T, height / 16, width / 16,
                                       nullptr, &scratch)) {
        return scratch;
      }
      return 0;
    }
  }
  const std::string vae = resolve_vae_dir(root);
  if (vae.empty()) { return 0; }
  // A file is a natively-named checkpoint (FlashVSR's Wan2.1_VAE.pth); a
  // directory has a diffusers config that says which class it is.
  genai::MetalWanVae::Config cfg;
  std::error_code ec;
  const bool wan =
      fs::is_regular_file(fs::path(vae), ec) && !ec
          ? genai::MetalWanVae::config_for_native_checkpoint(vae, cfg)
          : genai::MetalWanVae::config_from_json(vae, cfg);
  if (!wan) { return 0; }
  return genai::MetalWanVae::decode_peak_bytes(cfg, height / 8, width / 8);
}

std::vector<ResourceClaim>
scratch_claims(std::string label, std::size_t bytes, std::string_view phase)
{
  if (label.empty() || bytes == 0) { return {}; }
  // The key carries both, because a ResourceClaim has no byte field and
  // the planner cannot derive an arena's size from its name the way it
  // derives a checkpoint's from its directory. Formatted here so no
  // stage ever spells the encoding itself.
  return {ResourceClaim{std::string(kScratchKind),
                        label + "|" + std::to_string(bytes),
                        std::string(phase)}};
}

bool
scratch_key_parts(std::string_view key, std::string* label,
                  std::size_t* bytes)
{
  const std::size_t bar = key.rfind('|');
  if (bar == std::string_view::npos) { return false; }
  std::size_t b = 0;
  try {
    b = (std::size_t)std::stoull(std::string(key.substr(bar + 1)));
  } catch (const std::exception&) {
    b = 0;
  }
  if (label != nullptr) { *label = std::string(key.substr(0, bar)); }
  if (bytes != nullptr) { *bytes = b; }
  return true;
}

namespace {

// One CoreML claim as the plan recorded it, and what it was granted.
struct CoreMLRec {
  std::string label, phase, last_phase;
  std::size_t unit_bytes = 0;
  int         units      = 0;
  int         granted    = 0;
};

// Process-wide, launch-scoped: begin_plan clears it, end_plan fills the
// grants, and coreml_grant() reads them back at load. Kept here rather
// than on the planner so the read-back is a free function like every
// other query in this file.
struct CoreMLLedger {
  std::mutex              mu;
  std::vector<CoreMLRec>  recs;

  static CoreMLLedger& get()
  {
    static CoreMLLedger g;
    return g;
  }
};

// The cushion a CoreML grant keeps back from believed RAM: a quarter of
// it, up to kStreamHeadroom. A flat 8 GB is right on a 64 GB box and
// absurd on a 16 GB one, where it reserves half the machine and leaves no
// graph with a real model anything to grant into.
std::size_t
coreml_headroom_(std::size_t ram)
{
  return std::min(ram / 4, kStreamHeadroom);
}

// What the plan already holds DURING a claim's lifetime, and at the
// graph's worst moment -- both with every streamable component at its
// floor and the activation scratch included.
struct CoreMLLoad {
  std::size_t in_phase = 0;
  std::size_t peak     = 0;
};

CoreMLLoad
coreml_load_(genai::GenerativeModelManager* mgr, const std::string& phase,
             const std::string& last_phase)
{
  std::vector<std::pair<std::string, std::size_t>> by;
  const std::size_t peak = mgr->phase_peak(&by);
  if (peak > 0 && !by.empty()) {
    CoreMLLoad l;
    l.peak = peak;
    const int a = phase.empty() ? -1 : phase_order(phase);
    if (a < 0) {
      // Unphased -- or a phase the vocabulary does not know -- is alive
      // throughout, so it is judged against the worst moment.
      l.in_phase = peak;
      return l;
    }
    int b = last_phase.empty() ? a : phase_order(last_phase);
    if (b < a) { b = a; }
    for (const auto& ph : by) {
      const int o = phase_order(ph.first);
      if (o >= a && o <= b && ph.second > l.in_phase) {
        l.in_phase = ph.second;
      }
    }
    return l;
  }
  // No phase order yet -- a caller outside a launch. One flat reading, at
  // FLOORS: the full-size reading counts a streaming DiT at its on-disk
  // size, which for Krea-2 is 36 GB against a 14.6 GB floor and refused
  // the module on every box below ~44 GB.
  const std::size_t flat = mgr->phase_footprint_floor(std::string()) +
                           mgr->scratch_bytes(std::string());
  return CoreMLLoad{flat, flat};
}

// How many units fit, by the PER-PHASE rule.
//
// A unit is alive only in its claim's phases, so it is judged there: grant
// what keeps that phase within max(the graph's current peak, RAM less the
// headroom). The first term is what makes this right rather than merely
// generous -- a graph that already has to survive its peak somewhere
// (Krea-2 at 1024^2 peaks at 14.6 GB in the DECODE) is made no tighter by
// a module that lifts its denoise from 12.0 to 13.4 GB, and refusing that
// module on a 16 GB box would be refusing memory the run already needs to
// have. The second term is the ordinary rule for a unit that does raise
// the peak.
//
// Not reversible within a run -- a module is held until its model goes --
// which is why it keeps a headroom at all.
int
coreml_units_for_(const SessionContextIntf* session, const std::string& phase,
                  const std::string& last_phase, std::size_t unit_bytes,
                  int requested)
{
  if (unit_bytes == 0 || requested <= 0) { return 0; }
  const std::size_t ram = phys_ram();
  if (ram == 0) { return 0; }       // RAM unknown -> grant nothing
  auto* mgr = session != nullptr
                  ? session->services()->generative_model_manager()
                  : nullptr;
  if (mgr == nullptr) { return 0; }
  const CoreMLLoad l = coreml_load_(mgr, phase, last_phase);
  const std::size_t head = coreml_headroom_(ram);
  const std::size_t cap = std::max(l.peak, ram > head ? ram - head : 0);
  if (l.in_phase >= cap) { return 0; }
  const std::size_t n = (cap - l.in_phase) / unit_bytes;
  return n >= (std::size_t)requested ? requested : (int)n;
}

}  // namespace

std::vector<ResourceClaim>
coreml_claims(std::string label, std::size_t unit_bytes, int units,
              std::string_view phase)
{
  if (label.empty() || unit_bytes == 0 || units <= 0) { return {}; }
  // Same encoding rationale as scratch_claims: a ResourceClaim has no
  // byte field, and here there are two numbers rather than one, because
  // the divisibility is the whole point of the kind.
  return {ResourceClaim{std::string(kCoreMLKind),
                        label + "|" + std::to_string(unit_bytes) + "|" +
                            std::to_string(units),
                        std::string(phase)}};
}

bool
parse_coreml_claim(const ResourceClaim& c, std::string* label,
                   std::size_t* unit_bytes, int* units)
{
  if (c.kind != kCoreMLKind) { return false; }
  // label|unit_bytes|units, and a label may itself contain '|' -- so the
  // two numbers are read from the right.
  const std::size_t p2 = c.key.rfind('|');
  if (p2 == std::string::npos || p2 == 0) { return false; }
  const std::size_t p1 = c.key.rfind('|', p2 - 1);
  if (p1 == std::string::npos || p1 == 0) { return false; }
  char* end = nullptr;
  const std::string ub = c.key.substr(p1 + 1, p2 - p1 - 1);
  const std::string un = c.key.substr(p2 + 1);
  const unsigned long long b = std::strtoull(ub.c_str(), &end, 10);
  if (ub.empty() || *end != '\0' || b == 0) { return false; }
  const long n = std::strtol(un.c_str(), &end, 10);
  if (un.empty() || *end != '\0' || n <= 0) { return false; }
  if (label != nullptr) { *label = c.key.substr(0, p1); }
  if (unit_bytes != nullptr) { *unit_bytes = (std::size_t)b; }
  if (units != nullptr) { *units = (int)n; }
  return true;
}

int
coreml_grant(const SessionContextIntf* session, std::string_view label,
             std::size_t unit_bytes, int requested)
{
  if (unit_bytes == 0 || requested <= 0) { return 0; }
  {
    CoreMLLedger& L = CoreMLLedger::get();
    std::lock_guard<std::mutex> g(L.mu);
    for (const CoreMLRec& r : L.recs) {
      if (r.label == label) {
        return r.granted < requested ? r.granted : requested;
      }
    }
  }
  // No plan on record. Bound it anyway rather than handing over the
  // whole box: the caller is a test or a tool, and the failure mode
  // this exists to prevent does not care which.
  return coreml_units_for_(session, std::string(), std::string(), unit_bytes,
                           requested);
}

std::vector<ResourceClaim>
payload_claims(std::string label, std::size_t bytes,
               std::string_view first_phase, std::string_view last_phase)
{
  if (bytes == 0) { return {}; }
  ResourceClaim c;
  c.kind = std::string(kScratchKind);
  c.key = std::move(label) + "|" + std::to_string(bytes);
  c.phase = std::string(first_phase);
  c.last_phase = std::string(last_phase);
  return {std::move(c)};
}


std::vector<ResourceClaim>
lm_claims(const SessionContextIntf* session, const std::string& dir,
          const std::string& label, const genai::LmRunShape& run,
          std::int64_t picture_pixels, int picture_tokens,
          std::size_t memory_limit, std::size_t expert_cache,
          bool ngram_resident, const std::string& vision_dir_in)
{
  const bool draft_head = run.draft_head;
  std::vector<ResourceClaim> out = weight_claims({dir});
  // what it runs in, a claim per checkpoint
  const std::size_t run_bytes = genai::lm_run_bytes(session, dir, run);
  for (auto& c : scratch_claims(genai::lm_run_label(dir), run_bytes, {})) {
    out.push_back(std::move(c));
  }
  // Under the host's limit a cached MoE holds what its cache, sized
  // within the limit, leaves it: the limit less its run and `beside` (the
  // working memory its loader counts in the limit with the run); with a
  // cache asked for, `rest` (the model as held but its routed experts)
  // and that cache at most -- `experts` at most, every one resident -- at
  // least its floor either way (the planner clamps it to the checkpoint).
  auto held_under_limit = [&](ResourceClaim* c, std::size_t beside,
                              std::size_t rest, std::size_t experts) {
    if (memory_limit == 0 && expert_cache == 0) { return; }
    std::size_t held = SIZE_MAX;
    if (memory_limit > 0) {
      const std::size_t used = run_bytes + beside;
      held = memory_limit > used ? memory_limit - used : 0;
    }
    if (expert_cache > 0) {
      held = std::min(held, rest + std::min(expert_cache, experts));
    }
    bag::set_integer(c->extra, kClaimHeldBytes,
                     (std::int64_t)std::max(held, c->floor_bytes));
  };
  genai::ModelLoader loader(session);
  const auto mcfg = loader.load_config(dir);
  if (!mcfg.has_value() || mcfg->hidden <= 0) { return out; }
  // A Mixture-of-Experts LM is STREAMABLE: on a box too small for it the
  // loader keeps its routed experts in a cache (MetalQwenModel::
  // lm_expert_cache_bytes), so the least it holds is the rest of the
  // model and one layer of experts.
  // DeepSeek-V4.1-Flash: the same, from its own layout -- the rest of the
  // model as it is held (the FP8 projections as their codes and scales), a
  // layer's experts resident and a layer's transient, the cache's least.
  if (mcfg->architecture == "DeepseekV41ForCausalLM") {
    // its tower where the checkpoint carries none (a GGUF's): as the
    // stage resolved it for the load, else beside it
    const std::string vision_dir =
        !vision_dir_in.empty() ? vision_dir_in
                               : genai::DeepseekV41Config::vision_dir(dir);
    std::size_t ex = 0, rest = 0, vis = 0;
    if (genai::MetalDeepseekV41ModelExec::expert_bytes(
            dir, &ex, &rest, &vis, nullptr, vision_dir) &&
        ex > 0) {
      const int layers = std::max(1, mcfg->n_layers);
      const std::size_t head =
          draft_head ? genai::MetalDeepseekV41Model::dspark_bytes(dir) : 0;
      out[0] = weight_claim_streamable(
          dir, rest + vis + head + 2 * (ex / (std::size_t)layers));
    }
    // its vision tower's encode at the largest picture it admits -- which
    // the cache's sizing counts in a limit beside the run
    genai::DeepseekV41Config dc;
    std::string err;
    const std::size_t vis_scratch =
        vis > 0 && genai::DeepseekV41Config::from_dir(
                       vision_dir.empty() ? dir : vision_dir, &dc, &err)
            ? genai::MetalDeepseekV41Vision::encode_scratch_bytes(dc)
            : 0;
    if (ex > 0) {
      // the rest held beside the cache: its encode's scratch is a claim
      // of its own (below)
      held_under_limit(&out[0], vis_scratch,
                       rest + vis +
                           (draft_head ? genai::MetalDeepseekV41Model::
                                             dspark_bytes(dir)
                                       : 0),
                       ex);
    }
    if (picture_pixels >= 0) {
      for (auto& c : scratch_claims("vision:" + label, vis_scratch, {})) {
        out.push_back(std::move(c));
      }
    }
    return out;
  }
  // Inkling 2: the tower of the mmproj beside its GGUF -- its weights in
  // the model's claim (gguf_served_bytes_ counts an mmproj beside a GGUF),
  // its encode at the largest picture or a frame's budget -- and, decoding
  // with it, the DSpark drafter beside it (its weights; what it runs in is
  // in the run above).
  if (mcfg->architecture == "Inkling2LoopForConditionalGeneration") {
    const std::string gguf = genai::find_gguf_in_dir(dir);
    const std::string mmp =
        genai::MetalInkling2VisionEncoder::find_mmproj(gguf);
    if (!mmp.empty()) {
      genai::MetalInkling2VisionEncoder::Config vc;
      auto g = genai::GgufFile::open(mmp);
      if (picture_pixels >= 0 && g &&
          genai::MetalInkling2VisionEncoder::Config::from_gguf(*g, &vc,
                                                               nullptr)) {
        if (picture_tokens > 0) {
          const std::int64_t cell = vc.cell();
          picture_pixels = (std::int64_t)picture_tokens * cell * cell;
        }
        const std::size_t b =
            genai::MetalInkling2VisionEncoder::encode_scratch_bytes(
                vc, picture_pixels);
        for (auto& c : scratch_claims("vision:" + label, b, {})) {
          out.push_back(std::move(c));
        }
      }
    }
    if (draft_head) {
      const std::string dsp = genai::MetalInkling2Model::find_dspark(gguf);
      if (!dsp.empty()) {
        for (auto& c : weight_claims({dsp})) { out.push_back(std::move(c)); }
      }
    }
    return out;
  }
  // Muse Glimmer: the tower of the mmproj beside its GGUF -- its weights in
  // the model's claim (gguf_served_bytes_ counts an mmproj beside a GGUF),
  // its encode at the largest picture or a frame's budget -- and, decoding
  // with it, the DFlash 2 drafter beside it (its weights; its window-sized
  // caches are small).
  if (mcfg->architecture == "MuseGlimmerForConditionalGeneration") {
    const std::string gguf = genai::find_gguf_in_dir(dir);
    const std::string mmp =
        genai::MetalMuseGlimmerVisionEncoder::find_mmproj(gguf);
    if (!mmp.empty() && picture_pixels >= 0) {
      genai::MetalMuseGlimmerVisionEncoder::Config vc;
      auto g = genai::GgufFile::open(mmp);
      if (g && genai::MetalMuseGlimmerVisionEncoder::Config::from_gguf(
                   *g, &vc, nullptr)) {
        const std::int64_t cell = (std::int64_t)vc.cell() * vc.cell();
        const std::int64_t tokens = picture_tokens > 0
            ? (std::int64_t)picture_tokens
            : (picture_pixels > 0 ? std::max<std::int64_t>(
                                        1, picture_pixels / cell)
                                  : 0);
        const std::size_t b =
            genai::MetalMuseGlimmerVisionEncoder::encode_scratch_bytes(
                vc, tokens);
        for (auto& c : scratch_claims("vision:" + label, b, {})) {
          out.push_back(std::move(c));
        }
      }
    }
    if (draft_head) {
      const std::string dfl = genai::MetalMuseGlimmerModel::find_drafter(
          genai::find_gguf_in_dir(dir));
      if (!dfl.empty()) {
        for (auto& c : weight_claims({dfl})) { out.push_back(std::move(c)); }
      }
    }
    return out;
  }
  // LFM3-VL: its own tower's encode at the largest picture (or a frame's
  // budget), a token a merge x merge block of patches.
  if (mcfg->architecture == "Lfm3VlForConditionalGeneration") {
    genai::MetalLfm3VisionEncoder::Config vc;
    if (picture_pixels >= 0 &&
        genai::MetalLfm3VisionEncoder::Config::from_dir(dir, &vc,
                                                        nullptr)) {
      if (picture_tokens > 0) {
        const std::int64_t cell = (std::int64_t)vc.patch * vc.merge;
        picture_pixels = (std::int64_t)picture_tokens * cell * cell;
      }
      const std::size_t b =
          genai::MetalLfm3VisionEncoder::encode_scratch_bytes(
              vc, picture_pixels);
      for (auto& c : scratch_claims("vision:" + label, b, {})) {
        out.push_back(std::move(c));
      }
    }
    return out;
  }
  const auto qc = genai::MetalQwenModel::config_from(*mcfg);
  if (qc.is_moe()) {
    if (auto w = genai::MetalLlamaWeights::open_model(dir)) {
      const std::size_t ex = genai::MetalQwenModel::routed_expert_bytes(*w, qc);
      const std::size_t un = genai::MetalQwenModel::unheld_bytes(*w, qc);
      const std::size_t gr = genai::MetalQwenModel::held_growth_bytes(*w, qc);
      const std::size_t disk = dir_weights_bytes(dir);
      // the experts as held: a GGUF's in their own blocks where they run so
      // (the checkpoint's own head's: a standalone MTP head laid over it
      // -- text-chat's mtp_model, MetalQwenModel::Config::gguf_head -- is
      // not seen here. Its experts set every slot's width only where they
      // are a wider format than the stack's -- a Q8_0 head over a Q4_K
      // stack, by up to ~1.9x of the expert cache; the load sizes its
      // cache with the head. unsloth's own GGUFs carry the head already.)
      const std::size_t nat =
          w->is_gguf()
              ? genai::MetalQwenModel::gguf_native_expert_bytes(dir, qc)
              : 0;
      const std::size_t held = nat > 0 ? nat : ex;
      if (ex > 0 && disk > ex + un) {
        out[0] = weight_claim_streamable(
            dir, disk - ex - un + gr +
                     held / (std::size_t)std::max(1, qc.n_layers));
        // The table asked for in memory is held with the rest where it
        // fits (the loader's lm_ngram_resident): booked as if it will be,
        // but not under a cache asked for that cannot hold every expert
        // -- the loader never takes it there.
        // (A GGUF's table is a file of its own the view leaves out of
        // `disk`: held, it is added, where a pack's is not taken off.)
        const bool table = ngram_resident &&
                           (expert_cache == 0 || expert_cache >= held);
        const std::size_t gtab =
            table && w->is_gguf() && qc.hc()
                ? genai::MetalQwenModel::gguf_ngram_table_bytes(dir)
                : 0;
        held_under_limit(&out[0], 0,
                         disk - ex - (table ? 0 : un) + gtab + gr, held);
        // Unbounded, the claim weighs `disk` -- a pack's table in it, a
        // GGUF's not: the table it holds added.
        if (gtab > 0 && memory_limit == 0 && expert_cache == 0) {
          bag::set_integer(out[0].extra, kClaimHeldBytes,
                           (std::int64_t)(disk + gtab));
        }
      }
    }
  }
  // The Qwen vision tower's encode at its largest picture (not Pixtral's
  // or Gemma's: their towers budget a picture on their own terms).
  const std::string& arch = mcfg->architecture;
  if (picture_pixels >= 0 && mcfg->vision.present &&
      arch != "Mistral3ForConditionalGeneration" &&
      arch.rfind("Gemma", 0) != 0) {
    const auto vc = genai::MetalQwenVisionEncoder::config_from(*mcfg);
    if (picture_tokens > 0) {
      const std::int64_t cell =
          (std::int64_t)vc.patch_size * vc.spatial_merge;
      picture_pixels = (std::int64_t)picture_tokens * cell * cell;
    }
    const std::size_t b =
        genai::MetalQwenVisionEncoder::encode_scratch_bytes(vc,
                                                            picture_pixels);
    for (auto& c : scratch_claims("vision:" + label, b, {})) {
      out.push_back(std::move(c));
    }
  }
  return out;
}

std::size_t
residency_reserve_beside(const SessionContextIntf* session,
                         std::string_view phase)
{
  std::size_t widest = 0;
  for (int i = 0; i < phase_count(); ++i) {
    const std::string_view p = phase_name(i);
    if (p == phase) { continue; }
    widest = std::max(widest, scratch_footprint(session, p));
  }
  return widest;
}

std::size_t
kept_beside_every_phase(const SessionContextIntf* session,
                        const std::string& dir, std::string_view phase,
                        std::size_t need, std::size_t beside,
                        std::size_t headroom)
{
  auto* mgr = session != nullptr
                  ? session->services()->generative_model_manager()
                  : nullptr;
  const std::vector<std::string> self = {dir};
  // A phase's weights with `dir` in them: weight_footprint adds a
  // checkpoint the plan has not heard of, and skips one it has whatever
  // the phase -- so one claimed for another phase is added here.
  auto weights = [&](std::string_view p) {
    std::size_t w = weight_footprint(session, self, p);
    if (mgr != nullptr && mgr->accounts_for(dir) &&
        !mgr->counts_in_phase(dir, std::string(p))) {
      w += mgr->planned_weight_bytes(dir);
    }
    return w;
  };
  std::size_t fp = weights(phase) + beside;
  for (int i = 0; i < phase_count(); ++i) {
    const std::string_view p = phase_name(i);
    if (p == phase) { continue; }
    const std::size_t sc = scratch_footprint(session, p);
    const std::size_t total = weights(p) + beside + (sc > 0 ? sc : headroom);
    if (total > need) { fp = std::max(fp, total - need); }
  }
  return fp;
}

std::size_t
scratch_footprint(const SessionContextIntf* session, std::string_view phase)
{
  auto* mgr = session != nullptr
                  ? session->services()->generative_model_manager()
                  : nullptr;
  return mgr != nullptr ? mgr->scratch_bytes(std::string(phase)) : 0;
}

std::vector<ResourceClaim>
weight_claims(std::vector<std::string> dirs)
{
  std::vector<ResourceClaim> out;
  out.reserve(dirs.size());
  for (std::string& d : dirs) {
    if (d.empty()) { continue; }
    out.push_back(ResourceClaim{std::string(kWeightsKind), std::move(d)});
  }
  return out;
}

void
claims_at_holdings(std::vector<ResourceClaim>* claims,
                   const std::vector<StageHolding>& holdings)
{
  if (claims == nullptr) { return; }
  namespace fs = std::filesystem;
  auto canon = [](const std::string& p) {
    std::error_code ec;
    const fs::path c = fs::weakly_canonical(fs::path(p), ec);
    return ec ? p : c.string();
  };
  for (const StageHolding& h : holdings) {
    if (h.preload == 0 || h.source.empty()) { continue; }
    const std::string hs = canon(h.source);
    for (ResourceClaim& c : *claims) {
      if (c.kind != kWeightsKind || canon(c.key) != hs) { continue; }
      bag::set_integer(c.extra, kClaimHeldBytes, (std::int64_t)h.preload);
    }
  }
}

ResourceClaim
weight_claim_streamable(std::string dir, std::size_t floor)
{
  ResourceClaim c;
  c.kind = std::string(kWeightsKind);
  c.key = std::move(dir);
  c.floor_bytes = floor;
  return c;
}

std::vector<ResourceClaim>
weight_claims_in_phase(std::vector<std::string> dirs,
                       std::string_view         phase)
{
  std::vector<ResourceClaim> out;
  out.reserve(dirs.size());
  for (std::string& d : dirs) {
    if (d.empty()) { continue; }
    out.push_back(ResourceClaim{std::string(kWeightsKind), std::move(d),
                                std::string(phase)});
  }
  return out;
}

namespace {

// A language model kept warm (text-chat's `keep_loaded`) -- and the
// conversations parked on it -- that a launch has not claimed, and a
// model a stage built and keeps warm (keep_model_warm): released when
// the launch does not FIT beside them, kept when it does.
//
// Releasing unconditionally cost the next turn of a conversation its
// model's whole load and its context's read back (or prefill) after
// every picture, on a box that held both with tens of GB to spare. Kept
// unconditionally, a graph that needs the room would size itself
// against a box already full of a model it is not using. So the test
// every irreversible decision here makes, against TOTAL RAM
// (VPIPE_RAM_LIMIT_MB simulates a smaller box): what the box is asked
// to hold besides the warm models --
//   * every open checkpoint and every claim so far, once each, at the
//     box's peak phase (phase_footprint), which counts other running
//     graphs' cached weights and a claimed warm model at its full size;
//   * the activation scratch declared so far (its widest phase);
//   * the K/V of every live language model, the warm ones' included --
// plus the warm models' weights where none of that counts them (a warm
// model this launch does not claim: its set holds little in cache, an
// LM reading its weights into its own buffers) -- each at what it holds,
// a Mixture of Experts its cache, not the experts it reads from disk --
// and what a warm language model's runs hold beside them (the forward's
// scratch, kept at the largest piece a turn needed), plus the headroom.
// AND THE WIRED POOL: a warm language model's load stays wired, charged
// to the pool, so beside it the launch's weights may fit the RAM and
// still find no room to be kept resident -- a DeepSeek-V4.1-Flash under
// the box's own cache, 185 GB wired of the Ultra's 192 GB pool, kept
// beside a Krea-2 picture, ran the picture 2.4x slower. Released where
// their wired bytes and the launch's weights do not fit the pool.
// Asked at each claim, so the claim that tips it releases -- still
// before any stage's decide_resources() sizes the box -- and again at
// the end, when the scratch and every claim are in.
void
release_warm_unless_it_fits_(const SessionContextIntf* session,
                             genai::GenerativeModelManager* mgr)
{
  if (mgr == nullptr) { return; }
  const std::vector<std::string> dirs = mgr->warm_dirs();
  if (dirs.empty()) { return; }
  const std::size_t weights = mgr->phase_footprint(std::string());
  const std::size_t held = weights + mgr->scratch_bytes(std::string())
      + mgr->resident_kv_bytes();
  std::size_t warm = 0, wired = 0;
  for (const auto& d : dirs) {
    if (mgr->declares(d)) { continue; }
    // A model a stage built and keeps warm says what it holds (a DiT's
    // int8 layout, a VAE's converted convs); a language model, what its
    // load left live -- DeepSeek-V4.1-Flash under a 32 GB expert cache
    // 41 GB, not its 432 GB checkpoint, which no box under it would ever
    // have kept beside a picture -- else its directory's weights; and a
    // language model's runs beside them.
    const std::size_t built = mgr->warm_model_bytes(d);
    const std::size_t lm = built > 0 ? 0 : mgr->warm_held_bytes(d);
    warm += (built > 0 ? built : lm > 0 ? lm : dir_weights_bytes(d)) +
            mgr->warm_run_bytes(d);
    wired += mgr->warm_wired_bytes(d);
  }
  const std::size_t ram = phys_ram();
  const std::size_t pool = mgr->wired_pool_limit();
  const bool fits = ram != 0 && held + warm + kHeadroom <= ram;
  const bool pooled = pool == 0 || wired == 0 || wired + weights <= pool;
  if (fits && pooled) {
    if (session != nullptr) {
      session->log_debug(fmt(
          "resource-plan: kept warm beside this launch: {} MB warm + {} MB "
          "held or declared + {} MB headroom within {} MB RAM", warm >> 20,
          held >> 20, kHeadroom >> 20, ram >> 20));
    }
    return;
  }
  if (fits && session != nullptr) {
    session->info(fmt(
        "resource-plan: the warm language models' {} MB wired leave this "
        "launch's {} MB of weights no room in the {} MB wired pool",
        wired >> 20, weights >> 20, pool >> 20));
  }
  mgr->release_warm_unclaimed();
}

// The planner behind kWeightsKind: every checkpoint the graph is about
// to open, on the manager's books before the first stage loads one.
//
// This is the whole of what PipelineRuntime used to do inline, and it
// is deliberately the only place that knows a claim key is a directory
// and that a directory has a size.
class ModelWeightPlanner final : public ResourcePlanner {
public:
  std::string_view
  kind() const noexcept override
  {
    return kWeightsKind;
  }

  void
  begin_plan(const SessionContextIntf* session) override
  {
    // Drop the previous launch's estimates so one run's declarations
    // never leak into the next. Unconditional -- a graph with no
    // weight claims at all still has to clear what the last one left.
    if (auto* mgr = manager(session)) {
      mgr->clear_declarations();
      // The vocabulary lives here; the manager evaluates intervals over
      // it. Set every plan, so a manager reused across launches cannot
      // be left ordering by a stale list.
      std::vector<std::string> order;
      for (int i = 0; i < phase_count(); ++i) {
        order.push_back(std::string(
            i == 0   ? kPhaseCondition
            : i == 1 ? kPhaseDenoise
            : i == 2 ? kPhaseDecodeAudio
                     : kPhaseDecode));
      }
      mgr->set_phase_order(std::move(order));
    }
    report_landscape_(session);
    _declared.store(0, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lk(_mu);
    _pending.clear();
  }

  // WHAT THE BOX LOOKS LIKE BEFORE ANYTHING LOADS.
  //
  // Every figure the planning phase reports afterwards is a claim about
  // what a graph will take; none of them says what was already there.
  // That is the missing half whenever a run turns out badly: a graph
  // sized correctly against a machine that was already holding 30 GB of
  // somebody else's memory reads, in the log, exactly like one sized
  // wrongly against an empty one.
  //
  // At INFO and once per launch. Deliberately a SNAPSHOT and labelled as
  // one -- these numbers move under the run, and the decisions below are
  // taken against total RAM precisely so they do not depend on them.
  static void
  report_landscape_(const SessionContextIntf* session)
  {
    if (session == nullptr || session->services() == nullptr) { return; }
    auto* mc = session->services()->metal_compute();
    if (mc == nullptr || !mc->valid()) { return; }
    const auto mb = mc->memory_budget();
    if (mb.total_physical == 0) { return; }
    const auto m = [](std::size_t b) { return b >> 20; };
    session->info(fmt(
        "memory landscape at launch: {} MB RAM -- {} MB idle, {} MB file "
        "cache, {} MB wired system-wide, {} MB compressed, {} MB swap; this "
        "process holds {} MB",
        m(mb.total_physical), m(mb.free_physical), m(mb.file_cache),
        m(mb.wired), m(mb.compressed), m(mb.swap_used),
        m(mb.self_footprint)));
    // The pool's own starting point, beside the ceiling the GPU sets. A
    // limit reported without the device maximum cannot be read: 48 GB is
    // roomy or already clamped depending on a number that is not there.
    if (auto* mgr = manager(session)) {
      const std::size_t lim = mgr->wired_pool_limit();
      if (lim == 0) {
        session->info(fmt(
            "memory landscape: the wired pool is OFF (wired_pool_pct=0), so "
            "nothing this run holds is protected from the compressor"));
      } else {
        const std::size_t dev = mgr->wired_pool_device_max();
        session->info(fmt(
            "memory landscape: wired pool {} MB{}, {} MB of it already in "
            "use{}",
            m(lim),
            dev > 0 ? fmt(" of {} MB the GPU can keep resident", m(dev))()
                    : std::string(),
            m(mgr->wired_pool_used()),
            mb.paging() ? " -- and the box is ALREADY paging, so growth "
                          "will be refused until that clears"
                        : ""));
      }
    }
  }

  void
  claim(const SessionContextIntf* session, const std::string& dir,
        const std::string& phase, const std::string& last_phase,
        std::size_t floor) override
  {
    auto* mgr = manager(session);
    if (mgr == nullptr) { return; }
    std::size_t b = dir_weights_bytes(dir);
    if (b == 0) { return; }        // absent component: nothing to hold
    const std::size_t whole = b;
    // What it will HOLD, when the claim says it is less than the
    // checkpoint (kClaimHeldBytes: a MoE's cache sized within a host's
    // limit, or the cache it asks for) -- booked at that, never under its
    // floor.
    if (const ResourceClaim* c = DeliveringResourceClaim::current();
        c != nullptr && c->key == dir) {
      const std::int64_t held = bag::integer(c->extra, kClaimHeldBytes, 0);
      if (held > 0 && (std::size_t)held < b) {
        b = std::min(b, std::max((std::size_t)held, floor));
      }
    }
    // A language model already loaded for it and kept warm is handed
    // over at the size it LOADED at -- neither the limit nor the cache
    // asked for is in the manager's cache key -- so it holds what it
    // holds, whatever this claim's figure says: a relaunch asking a
    // 30,517 MB cache of a DeepSeek loaded under the box's own would book
    // 41 GB beside 185 held. Never above the checkpoint, as below.
    const std::size_t warm = mgr->warm_held_bytes(dir);
    if (warm > b) { b = std::min(warm, whole); }
    // A floor bigger than the checkpoint is a caller mistake, and taking
    // it would report a streamed total ABOVE the preloaded one. Clamp
    // rather than trust: this figure decides whether a graph is refused.
    // A phase on a DECLARATION is HONOURED, and passing it here is the
    // normal way to state one -- ResourceClaim::phase is a declaration
    // field, and every VAE stage sets it to `decode`.
    //
    // This used to WARN that a declared phase was ignored and tell the
    // caller to move it to decide_resources. That was true of the commit
    // that added the warning and stopped being true three days later,
    // when this call started forwarding `phase`; the warning outlived
    // its subject and fired on every graph holding a vae-decode.
    // Pinned by model_memory.a_declared_phase_survives_the_planner.
    //
    // The two-pass split it appealed to is about READS, not lifetimes: a
    // stage must not size itself against manager state that accumulates
    // during the sweep. Describing how long its own claim lives reads
    // nothing, so it is order-independent and belongs here. Only a
    // decide-pass REFINEMENT has to be buffered -- see decide().
    mgr->declare_weights(dir, b, phase, last_phase,
                         floor > 0 && floor < b ? floor : 0);
    // VPIPE_PLAN_LOG: every checkpoint as the plan received it.
    if (session != nullptr && std::getenv("VPIPE_PLAN_LOG") != nullptr) {
      session->info(fmt("resource-plan: weights '{}' {} MB{} in {}", dir,
                        b >> 20,
                        floor > 0 && floor < b
                            ? fmt(" (floor {} MB)", floor >> 20)()
                            : std::string(),
                        phase.empty() ? std::string("every phase") : phase));
    }
    _declared.fetch_add(b, std::memory_order_relaxed);
    // A language model kept warm (text-chat's `keep_loaded`) that this
    // launch has not claimed goes NOW, at the claim that leaves no room
    // for it (release_warm_unless_it_fits_): before any stage's
    // decide_resources() sizes the box with it still counted -- a DiT's
    // streaming, an encoder's release -- and before anything of this
    // launch loads. A graph that claims it as well as others keeps it if
    // it claims it first; else it is loaded again.
    release_warm_unless_it_fits_(session, mgr);
  }

  void
  decide(const SessionContextIntf* session, const std::string& dir,
         const std::string& phase) override
  {
    if (phase.empty()) { return; }
    // An unrecognised phase is dropped, and says so. Silently honouring
    // it would put the claim in a phase of its own, counted apart from
    // the claims it really coexists with -- an UNDER-count, which is the
    // direction that thrashes. See kPhaseCondition.
    //
    // Asked of phase_order(), which reads kPhasesInOrder -- the ONE list
    // the comment above it says exists so nothing can disagree about
    // what a phase is. This used to hand-list three of the four and so
    // rejected `decode-audio`, a first-class phase since the two decodes
    // were split: an audio VAE that correctly decided its own phase was
    // told it was unknown and counted resident for the WHOLE RUN, which
    // is the over-count that then reads as a graph too big for the box.
    // A fourth phase could be added and this could not desync again.
    if (phase_order(phase) < 0) {
      if (session != nullptr) {
        session->warn(fmt(
            "resource-plan: '{}' decides unknown phase '{}'; counting it as "
            "resident for the whole run", dir, phase));
      }
      return;
    }
    // BUFFERED, not applied. Applying it here would let this stage's
    // refinement change the box the NEXT stage's decide_resources sizes
    // against, which is exactly the ordering effect this pass exists to
    // remove. end_plan applies them together.
    std::lock_guard<std::mutex> lk(_mu);
    _pending.push_back({dir, phase});
  }

  bool
  end_plan(const SessionContextIntf* session) override
  {
    auto* mgr = manager(session);
    // (A language model kept warm was weighed at this launch's claims;
    // again here for one that claimed nothing the planner weighed.)
    release_warm_unless_it_fits_(session, mgr);
    // Apply the buffered refinements, now that every stage has both
    // declared and decided against the same complete picture.
    std::size_t phased = 0;
    {
      std::vector<Pending> pending;
      {
        std::lock_guard<std::mutex> lk(_mu);
        pending.swap(_pending);
      }
      for (const Pending& p : pending) {
        if (mgr == nullptr) { break; }
        mgr->set_declaration_phase(p.dir, p.phase);
        phased += dir_weights_bytes(p.dir);
      }
    }

    const std::size_t d = _declared.load(std::memory_order_relaxed);
    if (d == 0 || session == nullptr) { return true; }
    // `d` sums CLAIMS and a checkpoint two stages name is claimed
    // twice, so it is always the larger, cruder number. What the box
    // has to hold is the manager's deduped view.
    const std::size_t total = mgr != nullptr ? mgr->resident_weight_bytes() : d;
    const std::size_t fl =
        mgr != nullptr ? mgr->phase_footprint_floor({}) : 0;
    session->info(fmt(
        "resource-plan: {} MB of model weights declared before init ({} MB "
        "of claims, before shared checkpoints are counted once)",
        total >> 20, d >> 20));
    // BOTH numbers, because they answer different questions and a graph
    // can fit one and not the other. The preloaded figure is what the
    // box must hold if nothing streams; the streamed one is the sum of
    // what each component says it can be reduced to. A graph above the
    // first and below the second does not need refusing -- it needs its
    // streamable components told to stream.
    //
    // Both figures come from the manager's deduped, phase-narrowed view,
    // so they are comparable and their DIFFERENCE is what streaming is
    // worth on this graph. A floor summed beside a deduped total is not
    // comparable to it -- it reads larger, and the smaller of the two is
    // then always the total, which makes the floor do nothing at all.
    const std::size_t peak_full =
        mgr != nullptr ? mgr->phase_footprint({}) : d;
    if (fl > 0 && fl != peak_full) {
      session->info(fmt(
          "resource-plan: {} MB preloaded / {} MB if every streamable "
          "component streams", peak_full >> 20, fl >> 20));
    }

    if (phased != 0) { report_phases_(session, mgr, total, phased); }

    // ---- THE POOL CHECK, and the only place a graph is refused -------
    //
    // Refused only when the OPTIMISTIC reading does not fit: every
    // streamable component at its floor, weights counted once and
    // narrowed to their widest phase, plus the activation scratch. A
    // refusal has to be a fact, not an estimate -- this accounting has
    // been wrong before (a root-dir claim double-counting its own
    // subdirectories reported 230781 MB against a true 118452), and a
    // confident refusal computed from a number like that turns a working
    // run into a support ticket. Erring toward admitting leaves the
    // existing behaviour, which is merely slow.
    if (mgr == nullptr) { return true; }
    const std::size_t pool = mgr->wired_pool_limit();
    if (pool == 0) { return true; }        // wiring off: nothing to refuse
    // The PEAK -- the largest sum of everything alive at once, walking
    // the phases in order -- rather than weights-plus-widest-scratch.
    // The two differ by exactly the terms that outlive their producer:
    // the conditioning, the latent, the decoded audio and frames. On a
    // constrained box those are frequently the largest thing in the
    // moment they are live, and the old shape had nowhere to put them.
    std::vector<std::pair<std::string, std::size_t>> per_phase;
    const std::size_t need = mgr->phase_peak(&per_phase);
    if (need == 0) { return true; }
    std::string tight;
    std::size_t tight_b = 0;
    std::string breakdown;
    for (const auto& [p, b] : per_phase) {
      if (b > tight_b) { tight_b = b; tight = p; }
      if (!breakdown.empty()) { breakdown += ", "; }
      breakdown += fmt("{} {} MB", p, b >> 20)();
    }
    session->info(fmt(
        "resource-plan: peak {} MB in phase '{}' ({})",
        need >> 20, tight, breakdown));
    // The same, for the host to show beside a refusal later in the run
    // (common/host-report.h): what the graph asked for, phase by phase.
    {
      FlexData phases = FlexData::make_array();
      for (const auto& [p, b] : per_phase) {
        FlexData e = FlexData::make_object();
        e.as_object().insert("name", FlexData::make_string(p));
        e.as_object().insert("bytes", FlexData::make_uint(b));
        phases.as_array().push_back(std::move(e));
      }
      FlexData d = FlexData::make_object();
      auto o = d.as_object();
      o.insert("peak", FlexData::make_uint(need));
      o.insert("phase", FlexData::make_string(tight));
      o.insert("phases", std::move(phases));
      o.insert("ram", FlexData::make_uint(phys_ram()));
      o.insert("pool", FlexData::make_uint(pool));
      host_report(session, "memory-plan", std::move(d));
    }
    if (need <= pool) { return true; }

    // OVER THE POOL IS NOT OVER THE BOX, and only one of the two is a
    // problem the operator did not ask for.
    //
    // The pool is a ceiling on what this process WIRES, never on what it
    // may hold: bytes above it are pageable, which costs throughput and
    // not correctness. So a deliberately small pool on a large machine
    // -- `--wired-pool-mb 12000` on a 64 GB box -- is a setting being
    // honoured, and "it does not fit this machine" is then simply false.
    // MEASURED on the bf16 MiniMax-H3 FL2VA graph, which was told
    // exactly that and ran to completion.
    //
    // What genuinely cannot fit is a peak above believed RAM with every
    // streamable component already at its floor, and that is the only
    // reading this WARNS about. The pool shortfall is worth saying --
    // part of the run is exposed to the compressor -- so it is said at
    // INFO, where a number nobody has to act on belongs.
    //
    // 0 from phys_ram() is UNKNOWN, not small: the roomier reading is
    // the one that does not invent a refusal out of a failed sysctl.
    const std::size_t ram = phys_ram();
    const bool over_box = ram > 0 && need > ram;
    // Reported either way; refused only when asked to be, and then at
    // the POOL rather than the box -- that is what wired_pool_enforce
    // buys. An incompletely declared graph reads as too big, and a veto
    // on that basis blocks runs that work -- see
    // parse_wired_pool_enforce_config.
    const bool enforce = mgr->wired_pool_enforced();

    if (!over_box) {
      if (!enforce) {
        session->info(fmt(
            "resource-plan: peak {} MB in phase '{}' is beyond the {} MB "
            "wired pool, so {} MB of it stays pageable{}. {}",
            need >> 20, tight, pool >> 20, (need - pool) >> 20,
            ram > 0 ? fmt(" -- this machine's {} MB holds the graph",
                          ram >> 20)()
                    : std::string(),
            pool_advice_(mgr, need, ram)));
        return true;
      }
      // The opt-in veto, and it says which setting turned a report into
      // a refusal -- the same numbers reach INFO without it.
      session->error(fmt(
          "resource-plan: peak {} MB in phase '{}' is beyond the {} MB "
          "wired pool and wired_pool_enforce is on, so the graph is "
          "refused rather than run with {} MB of it pageable. {}",
          need >> 20, tight, pool >> 20, (need - pool) >> 20,
          pool_advice_(mgr, need, ram)));
      return false;
    }
    // OVER BELIEVED RAM IS NOT "CANNOT RUN", and the message used to say
    // it was: "it does not fit at any setting" reads as a verdict on the
    // graph when it is a reading of an ESTIMATE. The estimate is built
    // from what stages DECLARE and is conservative on purpose -- a
    // declaration is an upper bound a component may never reach, an
    // activation-scratch claim is a bound revised DOWN per beat, and two
    // components charged to one phase need not peak together inside it.
    // Graphs reported here do complete, routinely.
    //
    // THE IDLE-UNLOAD POLICY IS THE FIRST FIX, and the advice has to say
    // so rather than listing three knobs of equal weight. `need` is the
    // WIDEST PHASE, so the usual way a graph lands here is a model still
    // charged to phases it does not run in -- which is a declaration
    // problem, not a size problem, and the cheapest thing in this list
    // to change. `destroy` is what shortens a lifetime; `park` does not
    // (park_weights() walks CACHED entries, so an uncached-reading model
    // parks 0 and stays entirely resident -- see the phase-claim rules).
    // Geometry and a coarser quant are real but they trade output for
    // room, so they come after the free fix.
    //
    // WHAT GOING OVER ACTUALLY COSTS, which is not thrash. These models
    // hold their weights in mlock-WIRED buffers, and the pool has a
    // ceiling: past it wire_into_pool() refuses, and WiredPool::wirable()
    // then gates ADMISSION rather than merely wiring -- a block nothing
    // can protect is not kept at all. So the resident set collapses
    // toward the streaming floor and every forward RE-READS its weights
    // from storage. The run stays correct -- streamed is bit-identical to
    // preloaded -- and runs at streamed speed.
    //
    // Nothing fails to ALLOCATE: a refused buffer is still allocated,
    // just unwired, and the log calls that "stays reclaimable". That is
    // the exposure worth naming -- an unwired resident block is the
    // coldest memory in the process, so the compressor takes it first,
    // and the run loses exactly the protection it was configured for.
    // Streaming is already inside `need` (it is the floor reading), so
    // "turn on streaming" is never the advice here.
    // One remedy sentence, in the order they should be tried.
    const std::string fix = fmt(
        "START WITH unload_when_idle: this is the widest PHASE, so a model "
        "still charged to phases it does not run in is the usual cause, and "
        "'destroy' is what shortens it ('park' does not -- a parked model is "
        "still resident). Only once the phases are as tight as they go is it "
        "worth a smaller geometry or a more heavily quantized checkpoint.")();
    if (enforce) {
      session->error(fmt(
          "resource-plan: estimated peak {} MB -- phase '{}', with every "
          "streamable component already at its floor -- against {} MB of "
          "RAM, and wired_pool_enforce is on, so the graph is refused "
          "rather than run. {}",
          need >> 20, tight, ram >> 20, fix));
      return false;
    }
    // The FIX comes before the explanation: an operator reads the first
    // sentence and acts, so burying the actionable half behind the
    // mechanism is how advice goes unread.
    session->warn(fmt(
        "resource-plan: estimated peak {} MB -- phase '{}', with every "
        "streamable component already at its floor -- is above this "
        "machine's {} MB. {} The estimate is what stages DECLARE and is "
        "deliberately conservative, so this often still completes, and what "
        "going over costs is SPEED rather than correctness: past the wired "
        "pool's ceiling a block nothing can protect is not kept at all, so "
        "the resident set falls back toward its streaming floor and every "
        "forward re-reads its weights from storage -- with whatever is "
        "still allocated left unwired and reclaimable rather than "
        "protected.",
        need >> 20, tight, ram >> 20, fix));
    return true;
  }

private:
  // WHICH KNOB, and only when turning it would do something.
  //
  // An absolute `wired_pool_mb` REPLACES the percentage rather than
  // combining with it, so naming `wired_pool_pct` to an operator who
  // typed the absolute form recommends a setting that changes nothing.
  // Worse, a percentage recovered by dividing the pool by a pct it did
  // not come from invents a machine: 12000 MB "at 75%" reads as a 16 GB
  // box on a 64 GB one, and every figure derived from it is then wrong
  // in the same direction. Ask phys_ram(), never the pool.
  //
  // The device cap comes first because it outranks both forms -- the
  // pool is clamped to what the GPU can keep resident before anything is
  // wired, so an ask above it is not a setting, it is a wish.
  static std::string
  pool_advice_(genai::GenerativeModelManager* mgr, std::size_t need,
               std::size_t ram)
  {
    const std::size_t devmax = mgr->wired_pool_device_max();
    if (devmax > 0 && need > devmax) {
      return fmt("The GPU can keep {} MB resident, so no pool setting "
                 "protects all of it.", devmax >> 20)();
    }
    if (mgr->wired_pool_bytes() > 0) {
      return fmt("Set wired_pool_mb to {} or more to protect all of it.",
                 need >> 20)();
    }
    const int want = ram > 0 ? (int)((need * 100 + ram - 1) / ram) : 0;
    // Above 95 there is no such percentage -- saying "raise it to 723%"
    // is worse than saying nothing, because it reads like a setting.
    if (want > 0 && want <= 95) {
      return fmt("Set wired_pool_pct to {} or more to protect all of it.",
                 want)();
    }
    return "No wired_pool_pct covers all of it on this box.";
  }

  void
  report_phases_(const SessionContextIntf* session,
                 genai::GenerativeModelManager* mgr, std::size_t total,
                 std::size_t phased) const
  {
    const std::size_t peak = mgr != nullptr ? mgr->phase_footprint({}) : total;
    // The peak differs from the total only once TWO phases are
    // declared -- with one, its maximum and its sum are the same
    // number. Said plainly rather than dressed up, because the value of
    // a single phase is elsewhere: peers in a DIFFERENT phase stop
    // counting these bytes at all, which is what plan_streaming asks
    // for and what no total can express.
    session->info(fmt(
        "resource-plan: {} MB of that is phase-limited; peak across phases "
        "{} MB", phased >> 20, peak >> 20));
  }

  static genai::GenerativeModelManager*
  manager(const SessionContextIntf* session)
  {
    return session != nullptr ? session->services()->generative_model_manager()
                              : nullptr;
  }

  // Atomic only because the planner is a process-wide singleton and two
  // pipelines can launch at once. It feeds a debug line, so a garbled
  // total across concurrent launches is acceptable; a data race is not.
  std::atomic<std::size_t> _declared{0};

  // Refinements from the decide pass, held until end_plan applies them
  // together. See decide() for why they cannot be applied on arrival.
  struct Pending { std::string dir; std::string phase; };
  mutable std::mutex   _mu;
  std::vector<Pending> _pending;
};

}

namespace {

// The planner behind kScratchKind. Unlike a checkpoint, an arena has no
// size on disk to look up, so the claim carries it: "<label>|<bytes>".
class ScratchPlanner final : public ResourcePlanner {
public:
  std::string_view
  kind() const noexcept override
  {
    return kScratchKind;
  }

  void
  begin_plan(const SessionContextIntf* session) override
  {
    if (auto* mgr = manager(session)) { mgr->clear_scratch(); }
    _total.store(0, std::memory_order_relaxed);
    _arenas.store(0, std::memory_order_relaxed);
  }

  void
  claim(const SessionContextIntf* session, const std::string& key,
        const std::string& phase, const std::string& last_phase,
        std::size_t /*floor*/) override
  {
    // No floor: an activation arena has no smaller form to fall back
    // to. It is the size the geometry makes it or the forward does not
    // run, which is why vae-decode revises the figure rather than
    // offering a range.
    auto* mgr = manager(session);
    if (mgr == nullptr) { return; }
    std::string label;
    std::size_t bytes = 0;
    if (!scratch_key_parts(key, &label, &bytes)) {
      if (session != nullptr) {
        session->warn(fmt(
            "resource-plan: scratch claim '{}' is not '<label>|<bytes>'; "
            "ignored", key));
      }
      return;
    }
    if (bytes == 0) { return; }
    mgr->declare_scratch(label, bytes, phase, last_phase);
    // VPIPE_PLAN_LOG: every arena as the plan received it.
    if (session != nullptr && std::getenv("VPIPE_PLAN_LOG") != nullptr) {
      session->info(fmt("resource-plan: arena '{}' {} MB in {}{}",
                        label, bytes >> 20,
                        phase.empty() ? std::string("every phase") : phase,
                        last_phase.empty() || last_phase == phase
                            ? std::string()
                            : " .. " + last_phase));
    }
    _total.fetch_add(bytes, std::memory_order_relaxed);
    _arenas.fetch_add(1, std::memory_order_relaxed);
  }

  bool
  end_plan(const SessionContextIntf* session) override
  {
    const unsigned n = _arenas.load(std::memory_order_relaxed);
    if (n == 0 || session == nullptr) { return true; }
    const std::size_t t = _total.load(std::memory_order_relaxed);
    auto* mgr = manager(session);
    const std::size_t peak = mgr != nullptr ? mgr->scratch_bytes({}) : t;
    // The COUNT, not just the bytes. An arena whose size is not knowable
    // until the first beat is declared at kUnknownArena and rounds to
    // 0 MB, and a line reading "0 MB declared" would say the opposite of
    // what happened.
    session->info(fmt(
        "resource-plan: {} activation arena(s) declared, {} MB; peak across "
        "phases {} MB", n, t >> 20, peak >> 20));
    return true;
  }

private:
  static genai::GenerativeModelManager*
  manager(const SessionContextIntf* session)
  {
    return session != nullptr ? session->services()->generative_model_manager()
                              : nullptr;
  }

  std::atomic<std::size_t> _total{0};
  std::atomic<unsigned>    _arenas{0};
};

// Grants CoreML/ANE residency, in units, out of what the rest of the
// plan leaves.
//
// It never refuses a launch, and that is deliberate: an accelerator is
// the one claim whose shortfall has a correct answer other than "no".
// Fewer units means proportionally less speed, so a box that cannot
// hold the tier runs without it instead of not running.
//
// Grants are first-come in claim order, which is graph order. With one
// claimant -- the only case today -- that is no policy at all; with
// several it favours the stage declared first, which is at least
// deterministic. A fairer split wants a reason to prefer one, and there
// is none yet.
class CoreMLPlanner final : public ResourcePlanner {
public:
  std::string_view
  kind() const noexcept override
  {
    return kCoreMLKind;
  }

  void
  begin_plan(const SessionContextIntf* /*session*/) override
  {
    CoreMLLedger& L = CoreMLLedger::get();
    std::lock_guard<std::mutex> g(L.mu);
    L.recs.clear();
  }

  void
  claim(const SessionContextIntf* session, const std::string& key,
        const std::string& phase, const std::string& last_phase,
        std::size_t /*floor*/) override
  {
    // No floor, because the UNITS are the floor: a claim that can hold
    // less says so by being divisible, and one that cannot claims a
    // single unit.
    CoreMLRec r;
    const std::size_t b2 = key.rfind('|');
    const std::size_t b1 =
        b2 == std::string::npos ? std::string::npos : key.rfind('|', b2 - 1);
    if (b1 == std::string::npos || b2 == std::string::npos) {
      if (session != nullptr) {
        session->warn(fmt("resource-plan: CoreML claim '{}' is not "
                          "'<label>|<unit_bytes>|<units>'; ignored", key));
      }
      return;
    }
    try {
      r.unit_bytes = (std::size_t)std::stoull(key.substr(b1 + 1, b2 - b1 - 1));
      r.units      = std::stoi(key.substr(b2 + 1));
    } catch (const std::exception&) {
      return;
    }
    if (r.unit_bytes == 0 || r.units <= 0) { return; }
    r.label      = key.substr(0, b1);
    r.phase      = phase;
    r.last_phase = last_phase;
    CoreMLLedger& L = CoreMLLedger::get();
    std::lock_guard<std::mutex> g(L.mu);
    L.recs.push_back(std::move(r));
  }

  bool
  end_plan(const SessionContextIntf* session) override
  {
    CoreMLLedger& L = CoreMLLedger::get();
    {
      std::lock_guard<std::mutex> g(L.mu);
      if (L.recs.empty()) { return true; }
    }
    auto* mgr = session != nullptr
                    ? session->services()->generative_model_manager()
                    : nullptr;
    std::lock_guard<std::mutex> g(L.mu);
    for (CoreMLRec& r : L.recs) {
      // Judged in turn: each grant is declared below before the next is
      // judged, so a later claimant sees what an earlier one took.
      r.granted = coreml_units_for_(session, r.phase, r.last_phase,
                                    r.unit_bytes, r.units);
      const std::size_t took = (std::size_t)r.granted * r.unit_bytes;
      // DECLARED INTO THE SCRATCH LEDGER, which is what makes the grant
      // visible to phase_peak() and so to every peer that sizes after
      // this. A grant nobody can see would be the same bug this kind
      // was added to close, one layer further in.
      if (mgr != nullptr && took > 0) {
        mgr->declare_scratch("coreml:" + r.label, took, r.phase,
                             r.last_phase);
      }
      if (session != nullptr) {
        session->info(fmt(
            "resource-plan: CoreML '{}' granted {} of {} unit(s), {} MB "
            "of {} MB asked ({} MB per unit)", r.label, r.granted, r.units,
            took >> 20, ((std::size_t)r.units * r.unit_bytes) >> 20,
            r.unit_bytes >> 20));
      }
    }
    return true;
  }
};

}

VPIPE_REGISTER_RESOURCE_PLANNER(ScratchPlanner)
VPIPE_REGISTER_RESOURCE_PLANNER(ModelWeightPlanner)
VPIPE_REGISTER_RESOURCE_PLANNER(CoreMLPlanner)

std::size_t
widened_weight_bytes(const std::string& dit_dir, bool affine)
{
  namespace fs = std::filesystem;
  auto w = genai::MetalLlamaWeights::open_model(dit_dir);
  if (!w.has_value()) { return 0; }
  int group = 64;
  if (affine) {
    // The pack's group, from its config (a directory checkpoint's).
    std::ifstream in(fs::path(dit_dir) / "config.json");
    if (in) {
      const FlexData fd = FlexData::from_json(in);
      const FlexData q = fd.is_object() && fd.as_object().contains(
                                               "quantization")
                             ? fd.as_object().at("quantization")
                             : FlexData();
      if (q.is_object() && q.as_object().contains("group_size")) {
        group = (int)q.as_object().at("group_size").as_int(64);
      }
    }
  }
  std::size_t widest = 0;
  for (const std::string& nm : w->tensor_names()) {
    constexpr std::string_view kW = ".weight";
    if (nm.size() <= kW.size() ||
        nm.compare(nm.size() - kW.size(), kW.size(), kW) != 0) {
      continue;
    }
    const auto* ti = w->info(nm);
    if (ti == nullptr || ti->shape.size() != 2) { continue; }
    std::size_t n = 0;
    genai::fp8::Weight x;
    if (genai::fp8::resolve(*w, nm, &x, nullptr, /*int8=*/false,
                            /*nvfp4=*/true) &&
        x.format != genai::fp8::Format::kNone) {
      n = (std::size_t)ti->shape[0] *
          (std::size_t)genai::fp8::logical_cols(x, ti->shape[1]);
    } else if (affine && ti->dtype == "U32" && group > 0) {
      const auto* si = w->info(nm.substr(0, nm.size() - kW.size()) +
                               ".scales");
      if (si != nullptr && si->shape.size() == 2) {
        n = (std::size_t)ti->shape[0] * (std::size_t)si->shape[1] *
            (std::size_t)group;
      }
    }
    widest = std::max(widest, n * 2);
  }
  return widest;
}

}  // namespace model_memory
}  // namespace vpipe
