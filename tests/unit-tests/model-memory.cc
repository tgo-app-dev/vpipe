// Host-memory sizing shared by the model-holding diffusion stages
// (stages/model-memory.h) plus the `unload_when_idle` config surface it backs.
//
// The point of these is that the three stages that hold a big chunk of weights
// -- diffusion-conditioner (text encoder + vision tower), generate-image (DiT)
// and vae-encode/vae-decode -- must agree about whether the box is
// memory-bounded. They each read the SAME two numbers (physical RAM, the
// .safetensors bytes of a component dir), so a wrong answer in one of them is a
// pipeline that either thrashes or refuses to unload.

#include "minitest.h"
#include "interfaces/session-services-intf.h"
#include "interfaces/ui-delegate-intf.h"

#include "common/flex-data.h"
#include "common/session.h"
#include "stages/diffusion-conditioner-stage.h"
#include "generative-models/generative-model-manager.h"
#include "generative-models/shared/wired-pool.h"
#include "generative-models/weight-set.h"
#include "apple-silicon/metal-compute/metal-compute.h"
#include "pipeline/pipeline-runtime.h"
#include "pipeline/resource-plan.h"
#include "pipeline/pipeline.h"
#include "pipeline/runtime-context.h"
#include "common/thread-pool.h"
#include "pipeline/typed-stage.h"
#include "stages/model-memory.h"
#include "stages/model-memory-host.h"
#include "generative-models/lm-run-memory.h"
#include "stages/model-registry.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "stages/vae-decode-stage.h"
#include "generative-models/vae-model-registry.h"
#include "stages/generate-video-stage.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/shared/accel-settings.h"
#include "stages/vae-encode-stage.h"
#include "stages/audio-vae-decode-stage.h"
#include "stages/model-select-stage.h"
#include "stages/video-ref-encoder-stage.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "pipeline/resource-claim-delivery.h"
#include "common/memory-owner.h"
#include "common/vertex.h"

#include <cstdlib>
#include <functional>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

using namespace vpipe;
using vpipe::model_memory::UnloadPolicy;

// A scratch claim's key read back: the label and bytes scratch_claims
// wrote, a label holding '|' itself, a key with no bytes refused.
TEST(model_memory, a_scratch_key_reads_back_its_label_and_bytes)
{
  using model_memory::scratch_claims;
  using model_memory::scratch_key_parts;
  std::string label;
  std::size_t bytes = 0;
  const auto c = scratch_claims("vidu-s3:v:denoise", 123456789,
                                model_memory::kPhaseDenoise);
  ASSERT_TRUE(c.size() == 1);
  if (c.size() != 1) { return; }
  EXPECT_TRUE(c[0].kind == model_memory::kScratchKind);
  EXPECT_TRUE(scratch_key_parts(c[0].key, &label, &bytes));
  EXPECT_TRUE(label == "vidu-s3:v:denoise" && bytes == 123456789);
  const auto p = scratch_claims("a|b", 42, model_memory::kPhaseDecode);
  ASSERT_TRUE(p.size() == 1);
  if (p.size() != 1) { return; }
  EXPECT_TRUE(scratch_key_parts(p[0].key, &label, &bytes));
  EXPECT_TRUE(label == "a|b" && bytes == 42);
  EXPECT_FALSE(scratch_key_parts("no-bytes", &label, &bytes));
  EXPECT_TRUE(scratch_key_parts("x|many", &label, &bytes));
  EXPECT_TRUE(label == "x" && bytes == 0);
}

TEST(model_memory, phys_ram_is_plausible)
{
  const std::size_t ram = model_memory::phys_ram();
  // Any Mac that can build this tree has at least 4 GB and less than 4 TB.
  EXPECT_TRUE(ram >= (4ull << 30));
  EXPECT_TRUE(ram < (4096ull << 30));
}

TEST(model_memory, weight_bytes_counts_only_safetensors)
{
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / "vpipe-model-memory-test" / "sub";
  std::error_code ec;
  fs::create_directories(dir, ec);
  auto write = [](const fs::path& p, std::size_t n) {
    std::ofstream f(p, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  write(dir.parent_path() / "a.safetensors", 1000);
  write(dir / "b.safetensors", 2000);        // recursive
  write(dir / "notes.json", 5000);           // ignored
  const std::size_t got =
      model_memory::dir_weights_bytes(dir.parent_path().string());
  EXPECT_TRUE(got == 3000);
  // A missing dir is 0, not an error -- callers treat it as "component absent"
  // (e.g. a pipeline with mllm/ but no text_encoder/).
  EXPECT_TRUE(model_memory::dir_weights_bytes(
                  (dir / "nope" / "nope").string()) == 0);
  EXPECT_TRUE(model_memory::dir_weights_bytes("") == 0);
  fs::remove_all(dir.parent_path(), ec);
}

// A RE-SHARDED REPO fetched over an older copy (fishaudio/drama-3: eight
// shards became fifteen of the same tensors) leaves the old shards
// beside the new. The loader reads what the index names, so the plan
// weighs those -- all of them where the index names none on disk (an
// index from another repo: the loader globs), and every shard where a
// directory holds one count only.
TEST(model_memory, weight_bytes_skip_shards_the_index_left)
{
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "vpipe-model-memory-shards";
  std::error_code ec;
  fs::remove_all(dir, ec);
  fs::create_directories(dir / "vae", ec);
  auto write = [](const fs::path& p, std::size_t n) {
    std::ofstream f(p, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  auto index = [](const fs::path& p, const std::vector<std::string>& files) {
    std::ofstream f(p);
    f << "{\"metadata\": {}, \"weight_map\": {";
    for (std::size_t i = 0; i < files.size(); ++i) {
      f << (i ? ", " : "") << "\"t" << i << "\": \"" << files[i] << "\"";
    }
    f << "}}";
  };
  write(dir / "model-00001-of-00002.safetensors", 700);   // the old pair
  write(dir / "model-00002-of-00002.safetensors", 700);
  write(dir / "model-00001-of-00003.safetensors", 500);   // the new three
  write(dir / "model-00002-of-00003.safetensors", 500);
  write(dir / "model-00003-of-00003.safetensors", 400);
  write(dir / "vae" / "diffusion_pytorch_model.safetensors", 90);
  // No index: everything, as before.
  EXPECT_TRUE(model_memory::dir_weights_bytes(dir.string()) == 2890);
  index(dir / "model.safetensors.index.json",
        {"model-00001-of-00003.safetensors",
         "model-00002-of-00003.safetensors",
         "model-00003-of-00003.safetensors",
         "model-00001-of-00003.safetensors"});
  EXPECT_TRUE(model_memory::dir_weights_bytes(dir.string()) == 1490);
  // An index naming no shard on disk: the loader globs, so all count.
  index(dir / "model.safetensors.index.json",
        {"model-00001-of-00004.safetensors"});
  EXPECT_TRUE(model_memory::dir_weights_bytes(dir.string()) == 2890);
  // One count only: an index is not even read.
  fs::remove(dir / "model-00001-of-00002.safetensors", ec);
  fs::remove(dir / "model-00002-of-00002.safetensors", ec);
  EXPECT_TRUE(model_memory::dir_weights_bytes(dir.string()) == 1490);
  fs::remove_all(dir, ec);
}

TEST(model_memory, bounded_compares_against_physical_ram)
{
  const std::size_t ram = model_memory::phys_ram();
  ASSERT_TRUE(ram > 0);
  Session s;
  // Nothing always fits; more than RAM never does.
  EXPECT_TRUE(!model_memory::bounded(&s, {}, 0));
  EXPECT_TRUE(model_memory::bounded(&s, {}, ram + 1));
  // The real Boogu question: a 4-bit DiT (~5.6 GB) beside a 4-bit Qwen3-VL
  // mllm (~4.7 GB) plus 6 GB of working set is 16.3 GB -- bounded on a 16 GB
  // box, roomy on a 32 GB one. Assert the arithmetic, not this box's answer.
  const std::size_t dit = 5600ull << 20, enc = 4700ull << 20;
  const std::size_t need = dit + enc + (6ull << 30);
  EXPECT_TRUE(need > (16ull << 30));
  EXPECT_TRUE(need < (32ull << 30));
}

// The footprint is a UNION over checkpoints, not a sum over directory
// names. This is the case the old per-directory sum got wrong: a
// component named twice -- by two stages of one graph, or by two
// pipelines sharing a model -- is loaded once, so counting it twice
// over-estimates and pushes a box into streaming it does not need.
TEST(model_memory, footprint_counts_a_shared_directory_once)
{
  namespace fs = std::filesystem;
  const fs::path root =
      fs::temp_directory_path() / "vpipe-mm-union-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "a", ec);
  fs::create_directories(root / "b", ec);
  auto write = [](const fs::path& p, std::size_t n) {
    std::ofstream f(p, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  write(root / "a" / "w.safetensors", 4000);
  write(root / "b" / "w.safetensors", 1000);

  Session s;
  const std::string a = (root / "a").string();
  const std::string b = (root / "b").string();

  EXPECT_TRUE(model_memory::weight_footprint(&s, {a}) == 4000u);
  EXPECT_TRUE(model_memory::weight_footprint(&s, {a, b}) == 5000u);
  // Named twice -> still counted once.
  EXPECT_TRUE(model_memory::weight_footprint(&s, {a, a}) == 4000u);
  EXPECT_TRUE(model_memory::weight_footprint(&s, {a, b, a, b}) == 5000u);
  // A checkpoint named by FILE, not by directory -- a Comfy-Org repack
  // is one .safetensors per component, so the claim a stage declares IS
  // a file path. It has to be SIZED: a directory walk over a file
  // silently yields 0, and a 66 GB DiT that reports as free is worse
  // than no accounting, because every peer then sizes against a box
  // that does not exist.
  const std::string af = (root / "a" / "w.safetensors").string();
  EXPECT_TRUE(model_memory::weight_footprint(&s, {af}) == 4000u);
  // Only a weight file counts; a config or a README beside it does not.
  write(root / "a" / "notes.txt", 777);
  EXPECT_TRUE(model_memory::weight_footprint(
                  &s, {(root / "a" / "notes.txt").string()}) == 0u);
  // Empty and missing directories contribute nothing rather than failing.
  EXPECT_TRUE(model_memory::weight_footprint(&s, {a, "", (root / "z")
                                                          .string()})
              == 4000u);
  fs::remove_all(root, ec);
}

// With no session there is no manager to ask, and the footprint has to
// degrade to the old on-disk sum rather than reporting zero -- an
// offline tool must not conclude the box is empty.
TEST(model_memory, footprint_without_a_session_is_the_on_disk_sum)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-nosess-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "a", ec);
  std::ofstream f(root / "a" / "w.safetensors", std::ios::binary);
  std::string blob(2048, 'x');
  f.write(blob.data(), (std::streamsize)blob.size());
  f.close();
  const std::string a = (root / "a").string();
  EXPECT_TRUE(model_memory::weight_footprint(nullptr, {a}) == 2048u);
  EXPECT_TRUE(model_memory::weight_footprint(nullptr, {a, a}) == 2048u);
  fs::remove_all(root, ec);
}

// A checkpoint the manager already holds contributes what it is REALLY
// holding, not what its files weigh. That is the second half of the
// union: the on-disk size of an open checkpoint would double-count it
// against the manager's own resident total.
TEST(model_memory, an_open_checkpoint_is_not_counted_from_disk)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  auto* mc  = s.metal_compute();
  if (mgr == nullptr || mc == nullptr || !mc->valid()) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-open-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  // A real (tiny) checkpoint the manager can actually open.
  const std::string hdr =
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],"
      "\"data_offsets\":[0,16]}}";
  std::string padded = hdr;
  while (((8 + padded.size()) % 16) != 0) { padded.push_back(' '); }
  {
    std::ofstream f(root / "model.safetensors", std::ios::binary);
    const std::uint64_t n = padded.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(padded.data(), (std::streamsize)padded.size());
    const float v[4] = {1, 2, 3, 4};
    f.write(reinterpret_cast<const char*>(v), 16);
  }
  const std::string dir = root.string();
  const std::size_t on_disk = model_memory::dir_weights_bytes(dir);
  EXPECT_TRUE(on_disk > 0u);
  EXPECT_TRUE(!mgr->holds_weights(dir));
  EXPECT_TRUE(model_memory::weight_footprint(&s, {dir}) == on_disk);

  auto ws = mgr->weight_set(dir);
  ASSERT_TRUE(ws != nullptr);
  EXPECT_TRUE(mgr->holds_weights(dir));
  // Open but nothing materialised yet: it holds 0 bytes, so the
  // footprint drops to 0 -- an open checkpoint reports what it HOLDS.
  EXPECT_TRUE(mgr->resident_weight_bytes() == 0u);
  EXPECT_TRUE(model_memory::weight_footprint(&s, {dir}) == 0u);

  // Materialise the tensor and the footprint follows the real bytes.
  ASSERT_TRUE(!ws->tensor("w", mc, genai::WeightSet::Residency::Copied)
                   .empty());
  EXPECT_TRUE(mgr->resident_weight_bytes() == 16u);
  EXPECT_TRUE(model_memory::weight_footprint(&s, {dir}) == 16u);
  fs::remove_all(root, ec);
}

TEST(model_memory, unload_policy_parses)
{
  bool bad = true;
  EXPECT_TRUE(model_memory::parse_unload_policy("", &bad) == UnloadPolicy::kAuto);
  EXPECT_TRUE(!bad);
  EXPECT_TRUE(model_memory::parse_unload_policy("auto", &bad) ==
              UnloadPolicy::kAuto);
  EXPECT_TRUE(model_memory::parse_unload_policy("always", &bad) ==
              UnloadPolicy::kAlways);
  EXPECT_TRUE(model_memory::parse_unload_policy("never", &bad) ==
              UnloadPolicy::kNever);
  EXPECT_TRUE(!bad);
  // Unknown values fall back to auto and REPORT it -- stage config is
  // deferred-validated, so the stage warns instead of throwing.
  EXPECT_TRUE(model_memory::parse_unload_policy("sometimes", &bad) ==
              UnloadPolicy::kAuto);
  EXPECT_TRUE(bad);
  // The canonical vocabulary is destroy/park/keep. "always" and "never"
  // are still ACCEPTED (existing pipeline JSON says them) but they are
  // aliases, so they no longer name themselves back.
  EXPECT_TRUE(model_memory::parse_unload_policy("destroy", &bad) ==
              UnloadPolicy::kDestroy);
  EXPECT_TRUE(model_memory::parse_unload_policy("park", &bad) ==
              UnloadPolicy::kPark);
  EXPECT_TRUE(model_memory::parse_unload_policy("keep", &bad) ==
              UnloadPolicy::kKeep);
  EXPECT_TRUE(!bad);
  // The legacy spellings are the SAME states, not neighbouring ones --
  // an alias that drifted would silently change what a shipped pipeline
  // does to its weights.
  EXPECT_TRUE(model_memory::parse_unload_policy("always", &bad) ==
              UnloadPolicy::kDestroy);
  EXPECT_TRUE(model_memory::parse_unload_policy("never", &bad) ==
              UnloadPolicy::kKeep);
  EXPECT_TRUE(std::string(model_memory::unload_policy_name(
                  UnloadPolicy::kDestroy)) == "destroy");
  EXPECT_TRUE(std::string(model_memory::unload_policy_name(
                  UnloadPolicy::kPark)) == "park");
  EXPECT_TRUE(std::string(model_memory::unload_policy_name(
                  UnloadPolicy::kKeep)) == "keep");
  EXPECT_TRUE(std::string(model_memory::unload_policy_name(
                  UnloadPolicy::kAuto)) == "auto");
  EXPECT_TRUE(std::string(model_memory::unload_policy_name(
                  UnloadPolicy::kAuto)) == "auto");
}

// Every stage that holds weights takes the key, and a bad value is a WARNING
// (config_error stays empty) rather than an inert stage -- the stage still runs,
// just with the default policy.
TEST(model_memory, stages_accept_unload_when_idle)
{
  Session sess;
  auto cfg_with = [](const char* v) {
    FlexData c = FlexData::make_object();
    c.as_object().insert("hf_dir", FlexData::make_string("/nonexistent"));
    c.as_object().insert("unload_when_idle", FlexData::make_string(v));
    return c;
  };
  for (const char* v : {"auto", "always", "never", "bogus"}) {
    DiffusionConditionerStage c(&sess, "cond", std::vector<InEdge>{},
                               cfg_with(v));
    EXPECT_TRUE(c.config_error().empty());
    VaeDecodeStage d(&sess, "dec", std::vector<InEdge>{}, cfg_with(v));
    EXPECT_TRUE(d.config_error().empty());
    VaeEncodeStage e(&sess, "enc", std::vector<InEdge>{}, cfg_with(v));
    EXPECT_TRUE(e.config_error().empty());
  }
  // And it is documented, so the web-ui / --help surface it.
  auto documented = [](const StageSpec& sp) {
    for (const auto& a : sp.attrs) {
      if (std::string(a.key) == "unload_when_idle") { return true; }
    }
    return false;
  };
  DiffusionConditionerStage c(&sess, "cond", std::vector<InEdge>{},
                             cfg_with("auto"));
  VaeDecodeStage d(&sess, "dec", std::vector<InEdge>{}, cfg_with("auto"));
  VaeEncodeStage e(&sess, "enc", std::vector<InEdge>{}, cfg_with("auto"));
  EXPECT_TRUE(documented(c.spec()));
  EXPECT_TRUE(documented(d.spec()));
  EXPECT_TRUE(documented(e.spec()));
}

// Declarations exist to make a decision taken DURING initialize()
// correct. Every driver runs initialize() concurrently, so without them
// a stage sizing the box sees whichever peers happen to have loaded
// already -- a race, not an ordering.
TEST(model_memory, a_declared_model_counts_before_it_loads)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-declare-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "peer", ec);
  {
    std::ofstream f(root / "peer" / "w.safetensors", std::ios::binary);
    std::string blob(8192, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  }
  const std::string peer = (root / "peer").string();

  // Nothing declared: a stage that does not name this dir cannot see it.
  EXPECT_TRUE(mgr->resident_weight_bytes() == 0u);
  EXPECT_TRUE(!mgr->accounts_for(peer));

  mgr->declare_weights(peer, model_memory::dir_weights_bytes(peer));
  EXPECT_TRUE(mgr->accounts_for(peer));
  EXPECT_TRUE(mgr->resident_weight_bytes() == 8192u);

  // And a stage that DOES name it must not add it a second time.
  EXPECT_TRUE(model_memory::weight_footprint(&s, {peer}) == 8192u);

  // Two stages declaring one checkpoint describe the same bytes.
  mgr->declare_weights(peer, 8192);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 8192u);

  // Revised down by a model that knows it keeps less -- the streaming
  // DiT case. Only a DECLARED checkpoint can be revised.
  mgr->revise_declaration(peer, 1024);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 1024u);
  mgr->revise_declaration((root / "absent").string(), 99);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 1024u);

  mgr->clear_declarations();
  EXPECT_TRUE(mgr->resident_weight_bytes() == 0u);
  EXPECT_TRUE(!mgr->accounts_for(peer));
  fs::remove_all(root, ec);
}

// A revision below the DECLARED FLOOR is raised to it. Revisions come
// from a model that has just loaded, and a block-streaming one builds its
// slot pair on the first forward -- so what it reports then is below the
// least it will run on, and taken as said it under-counts.
TEST(model_memory, a_revision_is_held_at_the_declared_floor)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-floor-revise";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "dit", ec);
  {
    std::ofstream f(root / "dit" / "w.safetensors", std::ios::binary);
    std::string blob(8192, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  }
  const std::string dit = (root / "dit").string();

  // Streamable: 8192 on disk, 4096 at its floor (trunk + slot pair).
  mgr->declare_weights(dit, 8192, std::string(), std::string(), 4096);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 8192u);

  // Straight after load: the trunk alone. Raised to the floor -- in the
  // floor ledger too, which takes the smaller of this and the floor and
  // so read 1024 before.
  mgr->revise_declaration(dit, 1024);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 4096u);
  EXPECT_TRUE(mgr->phase_footprint_floor(std::string()) == 4096u);

  // Above the floor -- blocks promoted into free RAM: taken as said.
  mgr->revise_declaration(dit, 6144);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 6144u);

  // 0 is a withdrawal, not a report, and still withdraws.
  mgr->revise_declaration(dit, 0);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 0u);

  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

// A claim on a directory that CONTAINS another claim is counted ONCE.
//
// dir_weights_bytes() is recursive but the manager keys declarations by
// exact path, so a stage claiming a repo ROOT and a peer claiming the
// DiT inside it described the same bytes twice. MEASURED on a Comfy-Org
// MiniMax-H3 repack: 230781 MB declared against a true 118452 MB, which
// every peer then sized itself against.
TEST(model_memory, a_claim_inside_another_claim_counts_once)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-nested-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto put = [&](const fs::path& rel, std::size_t n) {
    fs::create_directories((root / rel).parent_path(), ec);
    std::ofstream f(root / rel, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  // The repack shape: components in siblings, no weights at the root.
  put("diffusion_models/dit.safetensors", 6000);
  put("text_encoders/enc.safetensors", 3000);
  put("vae/vae.safetensors", 1000);

  const std::string r   = root.string();
  const std::string dit = (root / "diffusion_models").string();
  const std::string enc = (root / "text_encoders").string();

  // The root's own recursive scan already IS the sum of the three.
  EXPECT_TRUE(model_memory::dir_weights_bytes(r) == 10000u);

  mgr->declare_weights(r, model_memory::dir_weights_bytes(r));
  EXPECT_TRUE(mgr->resident_weight_bytes() == 10000u);

  // Two peers naming components inside it must not add their bytes again.
  mgr->declare_weights(dit, model_memory::dir_weights_bytes(dit));
  mgr->declare_weights(enc, model_memory::dir_weights_bytes(enc));
  EXPECT_TRUE(mgr->resident_weight_bytes() == 10000u);

  // The inner claim is the one kept, so a PHASE on it still applies --
  // folding it into an unphased root would hold the encoder through a
  // denoise it is not resident for.
  mgr->set_declaration_phase(enc,
                             std::string(model_memory::kPhaseCondition));
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDenoise)) == 7000u);

  // Nested three deep -- root, component dir, and the file named inside
  // it, all legal claims on a repack. The file's bytes are inside the
  // component, which is inside the root, so subtracting it from BOTH
  // would report less than the checkpoint weighs.
  const std::string dit_file =
      (root / "diffusion_models" / "dit.safetensors").string();
  mgr->declare_weights(dit_file, model_memory::dir_weights_bytes(dit_file));
  EXPECT_TRUE(mgr->resident_weight_bytes() == 10000u);

  // A sibling that merely shares a prefix is NOT inside it.
  const fs::path other = fs::temp_directory_path() /
                         "vpipe-mm-nested-test-sibling";
  fs::remove_all(other, ec);
  fs::create_directories(other, ec);
  {
    std::ofstream f(other / "w.safetensors", std::ios::binary);
    std::string blob(500, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  }
  mgr->declare_weights(other.string(),
                       model_memory::dir_weights_bytes(other.string()));
  EXPECT_TRUE(mgr->resident_weight_bytes() == 10500u);

  mgr->clear_declarations();
  fs::remove_all(root, ec);
  fs::remove_all(other, ec);
}

// The declaration is an upper bound while a load is in flight, and the
// real bytes win once they exceed it. A peer 30% through loading a big
// checkpoint genuinely holds 30% of it -- sizing against that number
// would find room that is not there.
TEST(model_memory, a_declaration_is_a_floor_not_a_replacement)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  auto* mc  = s.metal_compute();
  if (mgr == nullptr || mc == nullptr || !mc->valid()) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-floor-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  const std::string hdr =
      "{\"w\":{\"dtype\":\"F32\",\"shape\":[4],"
      "\"data_offsets\":[0,16]}}";
  std::string padded = hdr;
  while (((8 + padded.size()) % 16) != 0) { padded.push_back(' '); }
  {
    std::ofstream f(root / "model.safetensors", std::ios::binary);
    const std::uint64_t n = padded.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(padded.data(), (std::streamsize)padded.size());
    const float v[4] = {1, 2, 3, 4};
    f.write(reinterpret_cast<const char*>(v), 16);
  }
  const std::string dir = root.string();

  // Declared big, holding nothing yet -> the declaration governs.
  mgr->declare_weights(dir, 1u << 20);
  EXPECT_TRUE(mgr->resident_weight_bytes() == (1u << 20));

  // Open it and materialise the tensor: still under the declaration, so
  // the declaration still governs -- mid-load must not read as "cheap".
  auto ws = mgr->weight_set(dir);
  ASSERT_TRUE(ws != nullptr);
  ASSERT_TRUE(!ws->tensor("w", mc, genai::WeightSet::Residency::Copied)
                   .empty());
  EXPECT_TRUE(mgr->resident_weight_bytes() == (1u << 20));

  // And it KEEPS governing after the load finishes. This is the case
  // that makes clearing-at-the-barrier wrong: a weight set only accounts
  // for what it cached, and a model reading uncached (every LM) holds
  // its weights in its own members. Dropping the estimate here would
  // report a multi-GB checkpoint as 16 bytes.
  EXPECT_TRUE(mgr->resident_weight_bytes() == (1u << 20));

  // A model that genuinely keeps less says so, and then the smaller
  // number governs.
  mgr->revise_declaration(dir, 16);
  EXPECT_TRUE(mgr->resident_weight_bytes() == 16u);
  fs::remove_all(root, ec);
}

// The headroom for an irreversible decision is wider than for a
// revisable one, deliberately: failing to stream means thrash or an OOM
// kill, streaming needlessly costs ~2-3x per step.
TEST(model_memory, the_irreversible_decision_gets_more_headroom)
{
  EXPECT_TRUE(model_memory::kStreamHeadroom > model_memory::kHeadroom);
}

namespace {

// A stage that declares a model directory and records what the manager
// knew at two moments: inside initialize() (where the real stages size
// the box) and inside process() (which runs strictly after the init
// barrier). One stage is enough to prove the wiring -- what matters is
// that the runtime asked BEFORE initialize and cleared AFTER the
// barrier, neither of which the stage itself controls.
class DeclaringStage : public TypedStage<DeclaringStage> {
public:
  static constexpr const char* kTypeName = "ut-declaring-stage";
  using TypedStage::TypedStage;

  std::string dir;
  std::size_t saw_in_initialize = 0;
  std::size_t saw_in_process    = 0;
  bool        accounted_in_init = false;
  bool        ran_process       = false;

  std::vector<ResourceClaim> declare_resources() const override
  {
    return model_memory::weight_claims({dir});
  }

  Job initialize(RuntimeContext& ctx) override
  {
    (void)ctx;
    if (auto* m = session()->services()->generative_model_manager()) {
      saw_in_initialize = m->resident_weight_bytes();
      accounted_in_init = m->accounts_for(dir);
    }
    co_return;
  }

  Job process(RuntimeContext& ctx) override
  {
    if (!ran_process) {
      ran_process = true;
      if (auto* m = session()->services()->generative_model_manager()) {
        saw_in_process = m->resident_weight_bytes();
      }
    }
    ctx.signal_done();
    co_return;
  }
};

}  // namespace

// End-to-end: the runtime must collect declarations before any
// initialize() runs, and they must still stand afterwards. Collecting
// late reintroduces the race the declaration exists to remove; dropping
// them at the barrier would erase every uncached-reading model from the
// accounting (see GenerativeModelManager::declare_weights).
TEST(model_memory, the_runtime_declares_before_init_and_clears_after)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-runtime-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  {
    std::ofstream f(root / "w.safetensors", std::ios::binary);
    std::string blob(4096, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  }

  Session sess;
  if (sess.generative_model_manager() == nullptr) {
    fs::remove_all(root, ec);
    return;
  }
  Pipeline pl("declare-test", &sess);
  auto st = std::make_unique<DeclaringStage>(
      &sess, "decl", std::vector<InEdge>{}, FlexData::make_object());
  st->dir = root.string();
  st->allocate_oports(0);
  auto* stage = static_cast<DeclaringStage*>(pl.insert_stage(std::move(st)));

  PipelineRuntime rt(&pl, &sess);
  ASSERT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();

  // Declared before initialize(): the stage saw its own 4096 bytes
  // accounted for even though nothing had loaded.
  EXPECT_TRUE(stage->accounted_in_init);
  EXPECT_TRUE(stage->saw_in_initialize == 4096u);
  // And it STANDS after the barrier. Clearing there would have made
  // any model that reads uncached -- every LM -- disappear from the
  // accounting the moment it finished loading, which is exactly when
  // peers start sizing the box against it.
  EXPECT_TRUE(stage->ran_process);
  EXPECT_TRUE(stage->saw_in_process == 4096u);
  fs::remove_all(root, ec);
}

// WHOSE a buffer is (common/memory-owner.h): counted under the owner and
// use in force on its thread as it is made -- nested scopes their own,
// the outer's back after -- carried with the buffer through a move, and
// counted out where it was counted in when it goes. Made where nothing
// owns its thread, it is no one's.
TEST(model_memory, each_buffer_is_counted_as_its_owners)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  auto bytes = [](const std::string& dir, MemoryUse use) {
    std::uint64_t n = 0;
    for (const OwnedMemory& m : owned_memory()) {
      if (m.dir == dir && m.use == use) { n += m.bytes; }
    }
    return n;
  };
  const std::string dir = "/ut/owned-model";
  const std::string other = "/ut/other-model";
  constexpr std::size_t kMb = std::size_t{1} << 20;
  metal_compute::SharedBuffer kept;
  {
    MemoryOwnerScope own(dir, "ut-stage");
    metal_compute::SharedBuffer a = mc->make_shared_buffer(kMb);
    {
      MemoryUseScope use(MemoryUse::kBlocks);
      metal_compute::SharedBuffer b = mc->make_shared_buffer(2 * kMb);
      EXPECT_TRUE(bytes(dir, MemoryUse::kBlocks) == 2 * kMb);
    }
    // Gone, counted out.
    EXPECT_TRUE(bytes(dir, MemoryUse::kBlocks) == 0);
    {
      MemoryUseScope use(MemoryUse::kExperts);
      kept = mc->make_shared_buffer(3 * kMb);
      {
        // Another owner inside: its own scratch, then the outer's back.
        MemoryOwnerScope inner(other, "language-model");
        metal_compute::SharedBuffer c = mc->make_shared_buffer(kMb);
        EXPECT_TRUE(bytes(other, MemoryUse::kScratch) == kMb);
        EXPECT_TRUE(memory_use_now() == MemoryUse::kScratch);
      }
      EXPECT_TRUE(memory_owner_now() == memory_owner(dir, "ut-stage"));
      EXPECT_TRUE(memory_use_now() == MemoryUse::kExperts);
    }
    EXPECT_TRUE(bytes(dir, MemoryUse::kScratch) == kMb);
  }
  EXPECT_TRUE(memory_owner_now() == kNoMemoryOwner);
  EXPECT_TRUE(bytes(dir, MemoryUse::kScratch) == 0);
  EXPECT_TRUE(bytes(other, MemoryUse::kScratch) == 0);
  // Moved, still its owner's -- and the session says so.
  metal_compute::SharedBuffer moved = std::move(kept);
  EXPECT_TRUE(bytes(dir, MemoryUse::kExperts) == 3 * kMb);
  const vpipe::SessionIntf& host = sess;
  const std::string json = host.memory_report().to_json();
  EXPECT_TRUE(json.find("\"owned\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"/ut/owned-model\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"experts\"") != std::string::npos);
  EXPECT_TRUE(json.find("\"unowned_bytes\"") != std::string::npos);
  moved = metal_compute::SharedBuffer{};
  EXPECT_TRUE(bytes(dir, MemoryUse::kExperts) == 0);
  // Owned by no one.
  std::uint64_t before = 0, during = 0;
  (void)owned_memory(&before);
  {
    metal_compute::SharedBuffer z = mc->make_shared_buffer(kMb);
    (void)owned_memory(&during);
  }
  EXPECT_TRUE(during - before == kMb);
}

namespace {

// Parks the awaiting coroutine on the session's pool, as an edge's wake
// does (OportBuffer schedules its waiter there): what follows runs in a
// resume slice of its own, the pool's scope taken from THAT handle.
struct ParkOnPool {
  ThreadPool* pool;
  bool*       parked;

  bool await_ready() const noexcept { return false; }

  void
  await_suspend(std::coroutine_handle<> h) const noexcept
  {
    // Locals first: the pool may resume the handle at once.
    ThreadPool* p = pool;
    *parked = true;
    p->schedule(h);
  }

  void await_resume() const noexcept {}
};

// A stage that holds a checkpoint and allocates as it runs -- in its own
// process() and in a Job it awaits, after that Job has waited.
class OwningStage : public TypedStage<OwningStage> {
public:
  static constexpr const char* kTypeName = "ut-owning-stage";
  using TypedStage::TypedStage;

  std::string                   dir;
  metal_compute::MetalCompute*  mc = nullptr;
  metal_compute::SharedBuffer   made, made_inside;
  std::uint32_t                 tag = kNoPerfTag;
  bool                          parked = false;

  StageMemory declare_memory() const override
  {
    StageMemory m;
    m.hold(dir + "/lora", 1024);
    m.hold(dir, 8192);
    return m;
  }

  Job inside()
  {
    co_await ParkOnPool{session()->thread_pool(), &parked};
    made_inside = mc->make_shared_buffer(std::size_t{2} << 20);
    co_return;
  }

  Job process(RuntimeContext& ctx) override
  {
    if (made.empty()) {
      tag = VertexGraphAccess::gvid(this);
      made = mc->make_shared_buffer(std::size_t{1} << 20);
      co_await inside();
    }
    ctx.signal_done();
    co_return;
  }
};

}  // namespace

// A stage's memory is its model's: the pool puts on each of its resumes
// the owner the runtime registered for it -- its largest declared
// checkpoint and its type -- so what it allocates running, and what a
// Job it awaits allocates once the pool resumes that Job (its own
// handle, tagged by Job::Awaiter), is that checkpoint's; cleared as the
// launch ends.
TEST(model_memory, a_stage_allocates_as_its_models)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  Pipeline pl("owning-test", &sess);
  auto st = std::make_unique<OwningStage>(
      &sess, "own", std::vector<InEdge>{}, FlexData::make_object());
  st->dir = "/ut/owning-model";
  st->mc = mc;
  st->allocate_oports(0);
  auto* stage = static_cast<OwningStage*>(pl.insert_stage(std::move(st)));
  {
    PipelineRuntime rt(&pl, &sess);
    ASSERT_TRUE(rt.launch());
    rt.wait_idle();
    rt.stop();
  }
  ASSERT_TRUE(!stage->made.empty() && !stage->made_inside.empty());
  EXPECT_TRUE(stage->parked);
  std::uint64_t scratch = 0, lora = 0;
  std::string kind;
  for (const OwnedMemory& m : owned_memory()) {
    if (m.dir == "/ut/owning-model" && m.use == MemoryUse::kScratch) {
      scratch += m.bytes;
      kind = m.kind;
    }
    if (m.dir == "/ut/owning-model/lora") { lora += m.bytes; }
  }
  EXPECT_TRUE(scratch == (std::size_t{3} << 20));
  EXPECT_TRUE(kind == "ut-owning-stage");
  EXPECT_TRUE(lora == 0);
  // The launch over, its tag is no one's.
  EXPECT_TRUE(tag_memory_owner(stage->session(), stage->tag) ==
              kNoMemoryOwner);
  stage->made = metal_compute::SharedBuffer{};
  stage->made_inside = metal_compute::SharedBuffer{};
}

namespace {

// The two halves of a `model-select` graph, reduced to what the
// planning phase cares about.
//
// A constant source: no iports, one oport, a beat that is a pure
// function of configuration -- so it is knowable before anything runs.
class ConstModelSource : public TypedStage<ConstModelSource> {
public:
  static constexpr const char* kTypeName = "ut-const-model-source";
  using TypedStage::TypedStage;

  std::string dir;
  // The negative control's switch. With this false the stage behaves
  // exactly as every source did before folding existed: it emits the
  // same beat at run time and answers nothing before.
  bool        constant = true;
  bool        emitted  = false;

  FlexData beat() const
  {
    FlexData fd = FlexData::make_object();
    auto     o  = fd.as_object();
    o.insert_or_assign("hf_dir", FlexData::make_string(dir));
    return fd;
  }

  std::optional<FlexData> constant_output(unsigned oport) const override
  {
    if (oport != 0 || !constant) { return std::nullopt; }
    return beat();
  }

  Job process(RuntimeContext& ctx) override
  {
    if (emitted) { ctx.signal_done(); co_return; }
    emitted = true;
    co_await ctx.write(0, make_payload<FlexDataPayload>(beat()));
    ctx.signal_done();
  }
};

// The consumer: takes its model from an iport, as the diffusion stages
// take theirs, and records what it knew when the runtime asked it to
// declare. That question is the whole test -- a stage asked before the
// constant arrives has nothing to declare and is invisible to every
// peer sizing the box.
class LatchingDeclarer : public TypedStage<LatchingDeclarer> {
public:
  static constexpr const char* kTypeName = "ut-latching-declarer";
  using TypedStage::TypedStage;

  std::string         dir;              // empty until a constant lands
  mutable std::string dir_at_declare;
  mutable unsigned    declares          = 0;
  unsigned            applied           = 0;
  bool                accounted_in_init = false;

  void apply_constant(unsigned iport, const FlexData& b) override
  {
    if (iport != 0) { return; }
    ++applied;
    apply_model_select_beat(b, dir);
  }

  std::vector<ResourceClaim> declare_resources() const override
  {
    ++declares;
    dir_at_declare = dir;
    if (dir.empty()) { return {}; }     // the shipped stages' guard
    return model_memory::weight_claims({dir});
  }

  Job initialize(RuntimeContext& ctx) override
  {
    (void)ctx;
    if (auto* m = session()->services()->generative_model_manager()) {
      accounted_in_init = !dir.empty() && m->accounts_for(dir);
    }
    co_return;
  }

  Job process(RuntimeContext& ctx) override
  {
    auto t = co_await ctx.read(0);
    if (!t) { ctx.signal_done(); }
  }
};

struct FoldFixture {
  std::filesystem::path       root;
  std::unique_ptr<Session>    sess;
  std::unique_ptr<Pipeline>   pl;
  ConstModelSource*           src  = nullptr;
  LatchingDeclarer*           cons = nullptr;
};

// src -> consumer, with a real 4096-byte checkpoint on disk so the
// planner has something to size.
FoldFixture
build_fold_graph(const char* tag, bool constant)
{
  namespace fs = std::filesystem;
  FoldFixture f;
  f.root = fs::temp_directory_path() / (std::string("vpipe-fold-") + tag);
  std::error_code ec;
  fs::remove_all(f.root, ec);
  fs::create_directories(f.root, ec);
  {
    std::ofstream o(f.root / "w.safetensors", std::ios::binary);
    std::string   blob(4096, 'x');
    o.write(blob.data(), (std::streamsize)blob.size());
  }
  f.sess = std::make_unique<Session>();
  f.pl   = std::make_unique<Pipeline>(tag, f.sess.get());

  auto s = std::make_unique<ConstModelSource>(
      f.sess.get(), "sel", std::vector<InEdge>{}, FlexData::make_object());
  s->dir      = f.root.string();
  s->constant = constant;
  s->allocate_oports(1);
  f.src = static_cast<ConstModelSource*>(f.pl->insert_stage(std::move(s)));

  auto c = std::make_unique<LatchingDeclarer>(
      f.sess.get(), "dit", std::vector<InEdge>{{f.src, 0}},
      FlexData::make_object());
  c->allocate_oports(0);
  f.cons = static_cast<LatchingDeclarer*>(f.pl->insert_stage(std::move(c)));
  return f;
}

}  // namespace

// The point of the whole mechanism: a graph that names its model once,
// in a source, must still have that model on the manager's books before
// any stage initializes.
//
// Before folding this failed on every shipped video pipeline. The four
// model-holding stages of docs/pipelines/minimax-h3-text-to-video.vpipeline
// carry no hf_dir of their own -- `model-select` holds the only copy --
// so each of them hit its `if (_hf_dir.empty()) { return {}; }` guard and
// declared NOTHING. The planning phase ran, bracketed every planner, and
// put zero bytes on the books, which is the sizing race it exists to
// prevent.
TEST(model_memory, a_constant_source_reaches_the_planning_phase)
{
  namespace fs = std::filesystem;
  FoldFixture f = build_fold_graph("reaches", /*constant=*/true);
  std::error_code ec;
  if (f.sess->generative_model_manager() == nullptr) {
    fs::remove_all(f.root, ec);
    return;
  }
  PipelineRuntime rt(f.pl.get(), f.sess.get());
  ASSERT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();

  // Delivered exactly once, and BEFORE the runtime asked what this
  // stage intended to acquire.
  EXPECT_TRUE(f.cons->applied == 1u);
  EXPECT_TRUE(f.cons->declares >= 1u);
  EXPECT_TRUE(f.cons->dir_at_declare == f.root.string());
  // ...and the claim it could then make actually landed on the books,
  // which is what a peer sizing the box reads.
  EXPECT_TRUE(f.cons->accounted_in_init);
  fs::remove_all(f.root, ec);
}

// The negative control, and the reason the test above means anything.
//
// Same graph, same beat at run time, same everything -- except the
// source declines to answer constant_output. This is the pre-folding
// behaviour, and it must still produce an empty declaration: if this
// passed too, the assertions above would be measuring the beat that
// arrives in process(), not the fold.
TEST(model_memory, without_a_constant_the_planning_phase_sees_nothing)
{
  namespace fs = std::filesystem;
  FoldFixture f = build_fold_graph("nofold", /*constant=*/false);
  std::error_code ec;
  if (f.sess->generative_model_manager() == nullptr) {
    fs::remove_all(f.root, ec);
    return;
  }
  PipelineRuntime rt(f.pl.get(), f.sess.get());
  ASSERT_TRUE(rt.launch());
  rt.wait_idle();
  rt.stop();

  EXPECT_TRUE(f.cons->applied == 0u);
  EXPECT_TRUE(f.cons->dir_at_declare.empty());
  EXPECT_TRUE(!f.cons->accounted_in_init);
  // The beat still arrives at run time -- folding is an analysis, not a
  // rewrite, so the data path is identical either way.
  EXPECT_TRUE(f.src->emitted);
  fs::remove_all(f.root, ec);
}

namespace {

// A checkpoint of a known size, so the phase arithmetic below is
// exact rather than approximate.
std::string
make_ckpt(const std::filesystem::path& p, std::size_t bytes)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::create_directories(p, ec);
  std::ofstream f(p / "w.safetensors", std::ios::binary);
  std::string   blob(bytes, 'x');
  f.write(blob.data(), (std::streamsize)blob.size());
  return p.string();
}

// Records every warning, so the release audit can be asserted on rather
// than described. It is the UI delegate and not the log delegate
// because Session::warn routes there -- a warning is something the user
// is meant to see.
struct CapturingUi : public UiDelegateIntf {
  std::vector<std::string> lines;
  void error(const VpipeFormat& f) override { lines.push_back(f()); }
  void warn (const VpipeFormat& f) override { lines.push_back(f()); }
  void info (const VpipeFormat&) override {}
  UiInputStatus getline(const VpipeFormat&, std::string&,
                        const std::function<bool()>&) override
  {
    return UiInputStatus::Eof;
  }
  std::unique_ptr<UiTextStream> open_text_stream() override
  {
    return std::make_unique<NullUiTextStream>();
  }
  bool contains(std::string_view needle) const
  {
    for (const std::string& l : lines) {
      if (l.find(needle) != std::string::npos) { return true; }
    }
    return false;
  }
};

}  // namespace

// The arithmetic that makes phases worth having: claims in different
// phases are never resident together, so the box has to survive their
// MAXIMUM, not their sum.
//
// The numbers are the shape of a real video graph -- a text encoder
// that is done before the DiT starts, a DiT that runs for minutes, and
// a VAE that only matters after -- scaled down. On MiniMax-H3 the same
// shape is 94 GB summed against 78 GB peaked, which is the difference
// between streaming a 33B DiT and holding it.
// plan_streaming()'s `phase` is the CALLER'S phase, and getting it wrong
// drops the caller's own bytes out of its own verdict.
//
// weight_footprint() narrows its total to the phase but deduplicates
// with a phase-BLIND test, so a dir claimed in another phase contributes
// 0 to the total AND is skipped from the sum. A component that asks
// about a phase it does not run in therefore sizes itself against a box
// its own checkpoint is absent from.
//
// MEASURED on the M5 16 GB with Qwen-Image-2.1: the text encoder runs in
// `condition` and is claimed there, but asked with the denoise default
// and read 1288 MB for a 16722 MB checkpoint -- so it preloaded and put
// 9 GB into swap. Sibling families escaped it only because their DiT
// floors happen to clear the threshold, which is luck, not design.
//
// The geometry below is that bug scaled down: a BIG encoder in
// `condition` and a SMALL DiT floor in `denoise`.
// pin_frac is sized WHATEVER the stream verdict is, because the prefix
// and the verdict are independent questions and only prefill-only text
// encoders read the prefix.
//
// Those encoders stream unconditionally (see StreamPlan::stream), so
// gating pin_frac on `stream` had exactly the wrong shape: on a ROOMY
// box the verdict is "preload", the prefix stayed 0, and an encoder
// that streams anyway then streamed with NOTHING pinned -- the worst of
// both paths, on the machine with the most room to spare.
TEST(model_memory, pin_frac_is_sized_even_when_the_verdict_is_preload)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-pin-frac";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string enc = make_ckpt(root / "enc", 4u << 20);

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }
  mgr->clear_declarations();

  // A 128 GB box against a 4 MB checkpoint: as roomy as it gets, so the
  // verdict is unambiguously PRELOAD and pin_frac must still be sized.
  ::setenv("VPIPE_RAM_LIMIT_MB", "131072", 1);
  const auto roomy = model_memory::plan_streaming(
      &sess, enc, std::string(), model_memory::kStreamHeadroom);
  EXPECT_FALSE(roomy.stream);            // the DiT answer: preload
  EXPECT_TRUE(roomy.pin_frac > 0.0);     // the encoder answer: pin it
  std::printf("[model_memory] roomy: stream=%d pin_frac=%.2f\n",
              (int)roomy.stream, roomy.pin_frac);

  // And the ceiling stream-sizing.h budgets against still holds.
  EXPECT_TRUE(roomy.pin_frac <= 0.60);

  ::unsetenv("VPIPE_RAM_LIMIT_MB");
  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

TEST(model_memory, plan_streaming_counts_the_caller_in_its_own_phase)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-plan-phase";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string enc = make_ckpt(root / "enc", 16000);
  const std::string dit = make_ckpt(root / "dit", 1200);

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }
  mgr->clear_declarations();
  mgr->declare_weights(enc, 16000, std::string(model_memory::kPhaseCondition));
  mgr->declare_weights(dit, 1200, std::string(model_memory::kPhaseDenoise));

  // THE ENCODER, asking about the phase it is actually resident in: its
  // own 16000 bytes are in the verdict.
  const auto cond = model_memory::plan_streaming(
      &sess, enc, std::string(), 0, 0, model_memory::kPhaseCondition);
  EXPECT_TRUE(cond.footprint == 16000u);

  // The same call with the DENOISE default -- what it used to do -- sees
  // a box holding only the DiT floor and none of itself. This is the
  // defect, asserted so the two cannot silently converge again.
  const auto den = model_memory::plan_streaming(
      &sess, enc, std::string(), 0);
  EXPECT_TRUE(den.footprint == 1200u);
  EXPECT_TRUE(cond.footprint > den.footprint);

  // And the DEFAULT still does the job it exists for: a DiT asking in
  // `denoise` while naming a peer's encoder must NOT be charged for an
  // encoder that stops existing before the first step. This is H3's
  // case, where the verdict once turned on 1 GB.
  const auto dit_plan = model_memory::plan_streaming(&sess, dit, enc, 0);
  EXPECT_TRUE(dit_plan.footprint == 1200u);

  fs::remove_all(root, ec);
}

TEST(model_memory, phases_peak_rather_than_sum)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-phase-arith";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string enc = make_ckpt(root / "enc", 3000);
  const std::string dit = make_ckpt(root / "dit", 9000);
  const std::string vae = make_ckpt(root / "vae", 1000);

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }

  mgr->clear_declarations();
  mgr->declare_weights(enc, 3000, std::string(model_memory::kPhaseCondition));
  mgr->declare_weights(dit, 9000, std::string(model_memory::kPhaseDenoise));
  mgr->declare_weights(vae, 1000);          // persistent: no phase

  // Each phase sees the persistent weights plus only its own.
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseCondition))
              == 4000u);
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseDenoise))
              == 10000u);
  // A phase nobody claimed gets the persistent weights and nothing else.
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseDecode))
              == 1000u);
  // Unnamed: the box-level peak -- persistent plus the WIDEST phase.
  EXPECT_TRUE(mgr->phase_footprint(std::string()) == 10000u);
  // And the unphased total is untouched, because that is the number
  // bounded() asks and it must stay the no-release worst case. If this
  // ever equals the peak above, a stage deciding whether to release is
  // reading a figure that already assumes it did.
  EXPECT_TRUE(mgr->resident_weight_bytes() == 13000u);

  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

// A CoreML hold is bytes nothing else in the process can see -- not a
// weight set, not a SharedBuffer, not even a Metal allocation -- so the
// only thing that can keep it honest is that it is CLAIMED. These check
// the two halves that make the claim worth making: that a grant is
// bounded by what the rest of the plan left, and that the granted bytes
// then show up in the peak like everything else.
// A stage books a plugin family's CoreML claim under its own label, which
// only works if the claim reads back exactly -- including a label that
// itself contains the separator.
TEST(model_memory, a_coreml_claim_parses_back_under_any_label)
{
  const auto cs = model_memory::coreml_claims("fam|ane-ffn", 650u << 20, 3,
                                              model_memory::kPhaseDenoise);
  ASSERT_TRUE(cs.size() == 1u);
  std::string label;
  std::size_t ub = 0;
  int un = 0;
  EXPECT_TRUE(model_memory::parse_coreml_claim(cs[0], &label, &ub, &un));
  EXPECT_TRUE(label == "fam|ane-ffn");
  EXPECT_TRUE(ub == (650u << 20));
  EXPECT_TRUE(un == 3);
  EXPECT_TRUE(cs[0].phase == std::string(model_memory::kPhaseDenoise));

  // Not CoreML, or not well formed: refused, outputs untouched.
  ResourceClaim w = cs[0];
  w.kind = std::string(model_memory::kWeightsKind);
  EXPECT_FALSE(model_memory::parse_coreml_claim(w, nullptr, &ub, &un));
  for (const char* key : {"x", "x|1", "x|0|1", "x|12|0", "x|12|y", "|12|1",
                          "x||1"}) {
    ResourceClaim b = cs[0];
    b.key = key;
    EXPECT_FALSE(model_memory::parse_coreml_claim(b, nullptr, nullptr,
                                                  nullptr));
  }
}

TEST(model_memory, a_coreml_grant_is_bounded_by_what_the_plan_left)
{
  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* p =
      ResourcePlannerRegistry::get().find(model_memory::kCoreMLKind);
  ASSERT_TRUE(p != nullptr);
  if (p == nullptr) { return; }

  // A 32 GB box, so the arithmetic is stated rather than whatever this
  // machine happens to have.
  ::setenv("VPIPE_RAM_LIMIT_MB", "32768", 1);
  mgr->clear_declarations();
  mgr->clear_scratch();
  mgr->set_phase_order({std::string(model_memory::kPhaseCondition),
                        std::string(model_memory::kPhaseDenoise),
                        std::string(model_memory::kPhaseDecode)});

  // 4 GB already planned. With kStreamHeadroom (8 GB) reserved that
  // leaves 20 GB, so 10 units of 2 GB fit and the 28 asked for do not.
  mgr->declare_weights("/nonexistent/dit", 4ull << 30);
  const std::size_t unit = 2ull << 30;
  p->begin_plan(&sess);
  for (auto& c : model_memory::coreml_claims("ane-ffn/t", unit, 28,
                                             model_memory::kPhaseDenoise)) {
    p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
  }
  // It must never REFUSE: an accelerator that does not fit is an
  // accelerator that stays off, not a graph that will not run.
  EXPECT_TRUE(p->end_plan(&sess));

  const int got = model_memory::coreml_grant(&sess, "ane-ffn/t", unit, 28);
  std::printf("[model_memory] coreml grant %d of 28 units\n", got);
  EXPECT_TRUE(got == 10);
  // And the grant is VISIBLE: declared into the scratch ledger, so the
  // peak a peer sizes against includes it. 4 GB of weights + 20 GB
  // granted, all in the denoise.
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDenoise))
              == (std::size_t)got * unit);
  EXPECT_TRUE(mgr->phase_peak() == (4ull << 30) + (std::size_t)got * unit);

  // A caller asking for less than it was granted gets what it asked.
  EXPECT_TRUE(model_memory::coreml_grant(&sess, "ane-ffn/t", unit, 4) == 4);

  mgr->clear_scratch();
  mgr->clear_declarations();
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
}

// THE PER-PHASE RULE. A unit lives only in its claim's phase, so a graph
// that already peaks higher somewhere else is made no tighter by it. 16 GB,
// a quarter kept back: RAM alone leaves 12 GB. The denoise holds 11 GB and
// the decode peaks at 14 GB, so a 1.4 GB module in the denoise (12.4 GB)
// must be granted -- refusing it would refuse memory the run already has
// to have -- and must not move the peak.
TEST(model_memory, a_coreml_grant_is_judged_in_its_own_phase)
{
  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* p =
      ResourcePlannerRegistry::get().find(model_memory::kCoreMLKind);
  ASSERT_TRUE(p != nullptr);
  if (p == nullptr) { return; }
  ::setenv("VPIPE_RAM_LIMIT_MB", "16384", 1);
  mgr->clear_declarations();
  mgr->clear_scratch();
  mgr->set_phase_order({std::string(model_memory::kPhaseCondition),
                        std::string(model_memory::kPhaseDenoise),
                        std::string(model_memory::kPhaseDecode)});
  mgr->declare_weights("/nonexistent/dit", 11ull << 30,
                       std::string(model_memory::kPhaseDenoise));
  mgr->declare_scratch("arena", 14ull << 30,
                       std::string(model_memory::kPhaseDecode));
  const std::size_t peak0 = mgr->phase_peak();
  const std::size_t unit = 1411ull << 20;
  p->begin_plan(&sess);
  for (auto& c : model_memory::coreml_claims("ane-ffn/t", unit, 1,
                                             model_memory::kPhaseDenoise)) {
    p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
  }
  EXPECT_TRUE(p->end_plan(&sess));
  EXPECT_TRUE(model_memory::coreml_grant(&sess, "ane-ffn/t", unit, 1) == 1);
  EXPECT_TRUE(mgr->phase_peak() == peak0);
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDenoise)) ==
              unit);

  // ...and the same module where the denoise is ALREADY the peak and RAM
  // has no room either: 11 GB denoise, no other phase, 12 GB usable -- a
  // 1.4 GB module would raise the peak past what the box allows.
  mgr->clear_scratch();
  p->begin_plan(&sess);
  for (auto& c : model_memory::coreml_claims("ane-ffn/t", unit, 1,
                                             model_memory::kPhaseDenoise)) {
    p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
  }
  EXPECT_TRUE(p->end_plan(&sess));
  EXPECT_TRUE(model_memory::coreml_grant(&sess, "ane-ffn/t", unit, 1) == 0);

  mgr->clear_scratch();
  mgr->clear_declarations();
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
}

// The box too small to hold even one unit. The tier has to come back
// zero rather than a fraction or a refusal -- zero IS the fallback, and
// the caller reads it as "keep the GPU path".
TEST(model_memory, a_coreml_grant_can_be_nothing)
{
  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* p =
      ResourcePlannerRegistry::get().find(model_memory::kCoreMLKind);
  ASSERT_TRUE(p != nullptr);
  if (p == nullptr) { return; }

  // No phase order set here, on purpose: outside a launch phase_peak()
  // has nothing to walk and answers 0, and a budget that believed it
  // would hand out the whole box.
  ::setenv("VPIPE_RAM_LIMIT_MB", "16384", 1);
  mgr->clear_declarations();
  mgr->clear_scratch();
  // 11 of 16, with a quarter of the box (4 GB) kept back: 1 GB left.
  mgr->declare_weights("/nonexistent/dit", 11ull << 30);
  const std::size_t unit = 2ull << 30;
  p->begin_plan(&sess);
  for (auto& c : model_memory::coreml_claims("ane-ffn/t", unit, 28, {})) {
    p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
  }
  EXPECT_TRUE(p->end_plan(&sess));
  EXPECT_TRUE(model_memory::coreml_grant(&sess, "ane-ffn/t", unit, 28) == 0);
  // Nothing granted, nothing declared -- a zero-byte arena in the
  // ledger would read as an allocation that exists.
  EXPECT_TRUE(mgr->scratch_bytes(std::string()) == 0u);

  mgr->clear_scratch();
  mgr->clear_declarations();
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
}

// Two stages disagreeing about one checkpoint's lifetime: the WIDER
// answer has to win. Believing the shorter one subtracts bytes that the
// other stage is still holding.
TEST(model_memory, the_wider_lifetime_wins)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-phase-widen";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string d = make_ckpt(root / "m", 5000);

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }

  // Phase first, then persistent: the persistent claim must widen it.
  mgr->clear_declarations();
  mgr->declare_weights(d, 5000, std::string(model_memory::kPhaseCondition));
  mgr->declare_weights(d, 5000);
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseDenoise))
              == 5000u);

  // And the other order, which must reach the same answer -- otherwise
  // the result depends on which stage the runtime happened to ask first.
  mgr->clear_declarations();
  mgr->declare_weights(d, 5000);
  mgr->declare_weights(d, 5000, std::string(model_memory::kPhaseCondition));
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseDenoise))
              == 5000u);

  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

namespace {

// A family whose decoder loads, and decodes nothing, at any root that
// holds "ut-decode-release".
class NoDecoder : public genai::VaeDecoder {
public:
  int latent_channels() const override { return 4; }
  int spatial_compression() const override { return 8; }
  bool
  decode(const genai::VaeDecodeRequest&, const genai::VaeFrameSink&,
         std::string*) override
  {
    return false;
  }
};

class NoDecoderFamily : public genai::VaeModelFamily {
public:
  std::string_view tag() const noexcept override { return "ut-dec-release"; }
  bool
  claims(const std::string& root, const std::string&,
         const std::string&) const override
  {
    return std::filesystem::exists(std::filesystem::path(root) /
                                   "ut-decode-release");
  }
  std::unique_ptr<genai::VaeDecoder>
  load_decoder(const genai::VaeModelCreateArgs&) override
  {
    return std::make_unique<NoDecoder>();
  }
  std::string
  vae_path(const std::string& root, std::string_view) const override
  {
    return (std::filesystem::path(root) / "w.safetensors").string();
  }
  std::vector<ResourceClaim>
  declare_resources(const std::string& root,
                    const std::string&) const override
  {
    return model_memory::weight_claims_in_phase(
        {vae_path(root, kRoleVideo)}, model_memory::kPhaseDecode);
  }
};

// `n` beats vae-decode reads and cannot decode, then the end of stream --
// or, as a model source, the end at once.
class UndecodableSource : public TypedStage<UndecodableSource> {
public:
  static constexpr const char* kTypeName = "ut-undecodable-source";
  using TypedStage::TypedStage;
  int beats = 0, sent = 0;

  void reset_run_state() override { sent = 0; }
  Job
  process(RuntimeContext& ctx) override
  {
    if (sent >= beats) { ctx.signal_done(); co_return; }
    ++sent;
    auto b = std::make_unique<TensorBeatPayload>();
    b->dtype = TensorBeat::DType::F32;
    b->shape = {4};
    b->resize_contiguous(4);
    co_await ctx.write(0, std::move(b));
  }
  const StageSpec&
  spec() const noexcept override
  {
    static const PortSpec op[] = {
      {.name = "out", .doc = "", .type = nullptr}};
    static const StageSpec s = {.type_name = "ut-undecodable-source",
                                .doc = "", .display_name = "", .oports = op};
    return s;
  }
};

}  // namespace

// A DECODER'S PHASE CLAIM is kept as its stream ends, where no prompt ran
// after the one it decoded -- said then, so a graph LAUNCHED AGAIN, its
// stages never torn down, is not told of a broken promise; nor one torn
// down before the next. A run that decoded twice held it through a second
// prompt, and is still named.
TEST(model_memory, a_decoder_reports_its_release_as_its_stream_ends)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-decode-release";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string d = make_ckpt(root / "ckpt", 2000);
  std::ofstream(root / "ckpt" / "ut-decode-release") << "x";
  static const bool once = genai::VaeModelRegistry::get().add(
      std::make_unique<NoDecoderFamily>());
  (void)once;
  for (const int latents : {0, 1, 2}) {
    Session sess;
    auto  ui_owned = std::make_unique<CapturingUi>();
    auto* log      = ui_owned.get();
    sess.set_ui_delegate(std::move(ui_owned));
    if (sess.generative_model_manager() == nullptr) { break; }
    Pipeline pl("p", &sess);
    auto source = [&](const char* id, int n) {
      auto u = std::make_unique<UndecodableSource>(
          &sess, id, std::vector<InEdge>{}, FlexData::make_object());
      u->beats = n;
      u->allocate_oports(1);
      return pl.insert_stage(std::move(u));
    };
    auto* lat = source("lat", latents);
    auto* model = source("model", 0);
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(d));
    pl.insert_stage(std::make_unique<VaeDecodeStage>(
        &sess, "vae", std::vector<InEdge>{{lat, 0}, {model, 0}},
        std::move(cfg)));
    for (int run = 0; run < 2; ++run) {
      PipelineRuntime rt(&pl, &sess);
      ASSERT_TRUE(rt.launch());
      rt.wait_idle();
      rt.stop();
    }
    // Launched twice: the second launch audited the first.
    EXPECT_TRUE(log->contains("never reported being released") ==
                (latents > 1));
  }
  fs::remove_all(root, ec);
}

// A phase claim is a promise, and nothing else in the system can
// falsify it: if the encoder is never dropped the run just thrashes,
// with no line in the log connecting the thrash to the claim that
// caused it. So the promise is audited at the end of the run.
TEST(model_memory, an_unkept_phase_promise_is_reported)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-phase-audit";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string kept   = make_ckpt(root / "kept", 2000);
  const std::string broken = make_ckpt(root / "broken", 2000);

  Session sess;
  auto    ui_owned = std::make_unique<CapturingUi>();
  auto*   log      = ui_owned.get();
  sess.set_ui_delegate(std::move(ui_owned));
  auto* mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }

  mgr->clear_declarations();
  log->lines.clear();
  mgr->declare_weights(kept, 2000, std::string(model_memory::kPhaseCondition));
  mgr->declare_weights(broken, 2000,
                       std::string(model_memory::kPhaseCondition));
  mgr->note_phase_released(kept);          // this one kept its word
  mgr->clear_declarations();               // end of run: audit here

  EXPECT_TRUE(log->contains("broken"));
  EXPECT_TRUE(log->contains("never reported being released"));
  // The one that released is NOT named -- an audit that warns about
  // every phase claim is one nobody reads.
  EXPECT_FALSE(log->contains("kept'"));

  fs::remove_all(root, ec);
}

namespace {

// A stage that DECLARES a checkpoint and, in the second pass, DECIDES
// whether to phase-limit it by asking how big the graph is. That
// question is the one the two passes exist to make order-free: asked
// mid-declaration it gets a different answer depending on where the
// flattener put this stage.
class DecidingStage : public TypedStage<DecidingStage> {
public:
  static constexpr const char* kTypeName = "ut-deciding-stage";
  using TypedStage::TypedStage;

  std::string dir;
  std::string phase;                       // empty => decide nothing
  // What the whole graph weighed when this stage was asked to decide.
  mutable std::size_t saw_at_decide = 0;

  std::vector<ResourceClaim> declare_resources() const override
  {
    return model_memory::weight_claims({dir});
  }

  std::vector<ResourceClaim> decide_resources() const override
  {
    saw_at_decide = model_memory::weight_footprint(session(), {});
    if (phase.empty()) { return {}; }
    return model_memory::weight_claims_in_phase({dir}, phase);
  }

  Job process(RuntimeContext& ctx) override
  {
    ctx.signal_done();
    co_return;
  }
};
VPIPE_REGISTER_STAGE(DecidingStage)

// Build a graph of N unconnected declaring/deciding stages, in the
// given insertion order, and launch it.
//
// `pl` is the CALLER's, because the Pipeline owns the stages: built on
// this frame it would take them with it on return and leave the
// returned pointers dangling.
std::vector<DecidingStage*>
run_deciding_graph(Session& sess, std::unique_ptr<Pipeline>& pl,
                   const char* id,
                   const std::vector<std::pair<std::string, std::string>>& spec)
{
  pl = std::make_unique<Pipeline>(id, &sess);
  std::vector<DecidingStage*> out;
  for (std::size_t i = 0; i < spec.size(); ++i) {
    auto s = std::make_unique<DecidingStage>(
        &sess, "s" + std::to_string(i), std::vector<InEdge>{},
        FlexData::make_object());
    s->dir   = spec[i].first;
    s->phase = spec[i].second;
    s->allocate_oports(0);
    out.push_back(static_cast<DecidingStage*>(pl->insert_stage(std::move(s))));
  }
  PipelineRuntime rt(pl.get(), &sess);
  if (rt.launch()) {
    rt.wait_idle();
    rt.stop();
  }
  return out;
}

}  // namespace

// THE PROPERTY THE SPLIT EXISTS FOR: every stage deciding sees the same
// box, whatever order the runtime visits them in.
//
// With declaration and decision in one pass this is false by
// construction -- the first stage asked sees an empty graph and the last
// sees all of it, so the same graph sizes itself differently depending
// on where the flattener happened to emit each stage. That is the exact
// race the planning phase was built to remove, reintroduced inside it.
TEST(model_memory, every_stage_decides_against_the_same_box)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-decide-order";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string a = make_ckpt(root / "a", 4000);
  const std::string b = make_ckpt(root / "b", 8000);
  const std::string c = make_ckpt(root / "c", 2000);

  Session sess;
  if (sess.generative_model_manager() == nullptr) {
    fs::remove_all(root, ec);
    return;
  }
  std::unique_ptr<Pipeline> pl;
  auto st = run_deciding_graph(sess, pl, "order",
                               {{a, ""}, {b, ""}, {c, ""}});
  ASSERT_TRUE(st.size() == 3);
  // All three saw the FULL 14000, including the stages asked first.
  EXPECT_TRUE(st[0]->saw_at_decide == 14000u);
  EXPECT_TRUE(st[1]->saw_at_decide == 14000u);
  EXPECT_TRUE(st[2]->saw_at_decide == 14000u);
  fs::remove_all(root, ec);
}

// And a refinement one stage makes must not be visible to another's
// decision -- otherwise the second pass has merely moved the ordering
// problem rather than removed it.
//
// It takes TWO phase claimants and an observer ordered after both to
// see this. The peak is persistent + the widest single phase, so moving
// one checkpoint out of persistent and into a phase where it is the
// widest changes nothing; only the SECOND phase, overlapping the first,
// makes the total drop. An earlier version of this test used one
// claimant, could not tell buffered from immediate, and passed against
// a planner that applied refinements on arrival.
TEST(model_memory, a_refinement_is_invisible_to_other_decisions)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-decide-buffer";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string a = make_ckpt(root / "a", 4000);   // persistent
  const std::string b = make_ckpt(root / "b", 8000);   // condition
  const std::string c = make_ckpt(root / "c", 8000);   // decode
  const std::string d = make_ckpt(root / "d", 1000);   // persistent, LAST

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }

  std::unique_ptr<Pipeline> pl;
  auto st = run_deciding_graph(
      sess, pl, "buffer",
      {{a, ""},
       {b, std::string(model_memory::kPhaseCondition)},
       {c, std::string(model_memory::kPhaseDecode)},
       {d, ""}});
  ASSERT_TRUE(st.size() == 4);
  // Every stage saw the whole 21000, including `d`, which decides after
  // both refinements. Applied on arrival it would have seen persistent
  // (a + d = 5000) plus the widest phase (8000) = 13000 -- a smaller
  // box than its peers were given, decided by position alone.
  EXPECT_TRUE(st[0]->saw_at_decide == 21000u);
  EXPECT_TRUE(st[3]->saw_at_decide == 21000u);
  // The refinements DID land once the pass was over: the two phases now
  // overlap, so the peak is persistent (5000) + the widest (8000).
  EXPECT_TRUE(mgr->phase_footprint(std::string()) == 13000u);
  fs::remove_all(root, ec);
}

// The second thing that has to fit, and until now the one nothing
// declared. A VAE's WEIGHTS are small -- FLUX.2's are 160 MB on disk --
// and its decode ARENA is gigabytes, so a graph accounted purely by
// weights reads as roomy right up to the allocation that does not fit.
TEST(model_memory, a_decode_arena_is_estimated_from_the_vae_config)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-scratch-est";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "vae", ec);
  auto write_vae = [&](const char* cls, const char* blocks) {
    std::ofstream f(root / "vae" / "config.json");
    f << "{\"_class_name\": \"" << cls
      << "\", \"block_out_channels\": " << blocks << "}";
  };

  // FLUX.2: ~7 full-res base-channel buffers at 2 B/elt -> h*w*base*14.
  // base is max(block_out[0], block_out[1]) -- block_out[0] alone
  // under-modelled the peak 2x, which is what the 2K overflow fix found.
  // ...plus the im2col band MetalFlux2Vae allocates on every decode,
  // capped at 128 MB.
  write_vae("AutoencoderKLFlux2", "[128, 256, 512, 512]");
  const std::size_t flux = model_memory::vae_decode_scratch_bytes(
      root.string(), 1024, 1024);
  EXPECT_TRUE(flux == (std::size_t)1024 * 1024 * 256 * 14 + (128u << 20));
  // FLUX.3's VAE states its decoder's widths as `null` -- diffusers' "as
  // the encoder's" -- which threw, refusing every FLUX.3 graph at launch.
  {
    std::ofstream f(root / "vae" / "config.json");
    f << "{\"_class_name\": \"AutoencoderKLFlux2\", "
         "\"block_out_channels\": [128, 256, 512, 512], "
         "\"decoder_block_out_channels\": null}";
  }
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1024, 1024)
              == flux);

  // Qwen-Image / Krea-2 spell their width `base_dim` and ship NO
  // block_out_channels -- every quantized Krea-2 and Qwen-Image-Edit
  // pack has the key absent. Read as block_out it fell to the 128
  // default against a real 96, over-declaring 1.33x.
  {
    std::ofstream f(root / "vae" / "config.json");
    f << "{\"_class_name\": \"AutoencoderKLQwenImage\", "
         "\"base_dim\": 96}";
  }
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1024, 1024)
              == (std::size_t)1024 * 1024 * 96 * 27);
  // ...and the default when even base_dim is absent is 96, not the
  // AutoencoderKL 128: a pack with neither key is still a Qwen-Image
  // VAE, and its width is not the other family's.
  write_vae("AutoencoderKLQwenImage", "[128, 256, 512, 512]");
  const std::size_t qwen = model_memory::vae_decode_scratch_bytes(
      root.string(), 1024, 1024);
  EXPECT_TRUE(qwen == (std::size_t)1024 * 1024 * 96 * 27);

  // Boogu ships the plain AutoencoderKL and this tree decodes it through
  // MetalFlux2Vae -- same code, same peak. Left at the conservative
  // default it over-declared Boogu 1.93x.
  write_vae("AutoencoderKL", "[128, 256, 512, 512]");
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1024, 1024)
              == flux);

  // An UNRECOGNISED VAE gets the LARGER multiplier on the block_out
  // width it does carry. Under-declaring an arena reads as room that is
  // not there, and the stage that believed it has already decided
  // something it cannot undo.
  write_vae("AutoencoderKLSomethingNew", "[128, 256, 512, 512]");
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1024, 1024)
              == (std::size_t)1024 * 1024 * 256 * 27);

  // VOSR's autoencoder is `Qwen-Image-vae-2d/` under the model's root
  // (where the decoder finds it, resolve_vae_dir), the 2-D class of the
  // same network: the same peak -- not the nothing a `vae/`-only read
  // declared.
  fs::remove_all(root / "vae", ec);
  fs::create_directories(root / "Qwen-Image-vae-2d", ec);
  {
    std::ofstream f(root / "Qwen-Image-vae-2d" / "config.json");
    f << "{\"_class_name\": \"AutoencoderKLQwenImage2D\", "
         "\"base_dim\": 96}";
  }
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1280, 704)
              == (std::size_t)1280 * 704 * 96 * 27);
  fs::remove_all(root / "Qwen-Image-vae-2d", ec);

  // No readable config at all is 0, not a guess: a caller that gets 0
  // falls back to its old behaviour rather than to a number nobody
  // computed.
  fs::remove_all(root / "vae", ec);
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 1024, 1024)
              == 0u);
  EXPECT_TRUE(model_memory::vae_decode_scratch_bytes(root.string(), 0, 1024)
              == 0u);
  fs::remove_all(root, ec);
}

// The accounting has to use the geometry the model will actually
// produce, not the one config asked for.
//
// Every video model constrains its latent shape and rounds UP, so an
// estimate over the requested numbers describes a clip nobody will
// make. H3 is the sharpest case: its VAE takes 17-frame chunks and
// keeps 5 latents from each, so a 9-frame request becomes 22 and an
// unrounded arena is 2.4x short -- and under-declaring reads as room
// that is not there.
TEST(model_memory, the_arena_is_sized_from_the_rounded_geometry)
{
  // The rule the estimate depends on. If this ever stops being 22,
  // GenerateVideoStage::planned_geometry_ is describing a different
  // clip from the one MiniMax-H3 produces.
  EXPECT_TRUE(genai::minimax_h3::align_num_frames(9, 17, 5) == 22);

  const std::size_t asked =
      model_memory::video_decode_scratch_bytes(256, 256, 9);
  const std::size_t made =
      model_memory::video_decode_scratch_bytes(256, 256, 22);
  // 9 bytes per output pixel, so the ratio is exactly the frame ratio.
  EXPECT_TRUE(asked == (std::size_t)256 * 256 * 9 * 9);
  EXPECT_TRUE(made  == (std::size_t)256 * 256 * 22 * 9);
  EXPECT_TRUE(made > asked * 2);        // the 2.4x, in one assertion
}

// Scratch is phased like weights, and for the same reason: an arena
// exists only while its stage runs, so a decode's does not belong in the
// DiT's sizing -- but it does belong in the box-level peak.
TEST(model_memory, scratch_is_phased_and_kept_apart_from_weights)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-scratch-ledger";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string w = make_ckpt(root / "w", 4000);

  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }

  mgr->clear_declarations();
  mgr->clear_scratch();
  mgr->declare_weights(w, 4000);
  mgr->declare_scratch("vae-decode", 9000,
                       std::string(model_memory::kPhaseDecode));
  mgr->declare_scratch("cond-arena", 1000,
                       std::string(model_memory::kPhaseCondition));

  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == 9000u);
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseCondition))
              == 1000u);
  // The denoise sees NEITHER arena -- that is the whole point.
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDenoise))
              == 0u);
  // Unnamed: the peak, which is the widest single phase.
  EXPECT_TRUE(mgr->scratch_bytes(std::string()) == 9000u);
  // And it stays OUT of the weight ledger. Folding the two together
  // would make resident_weight_bytes() stop meaning what it says, and
  // every existing caller of it is asking about checkpoints.
  EXPECT_TRUE(mgr->resident_weight_bytes() == 4000u);
  EXPECT_TRUE(mgr->phase_footprint(std::string(model_memory::kPhaseDecode))
              == 4000u);

  // Two claims under one label are one arena named twice: counted once,
  // at the larger.
  mgr->declare_scratch("vae-decode", 5000,
                       std::string(model_memory::kPhaseDecode));
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == 9000u);

  mgr->clear_scratch();
  EXPECT_TRUE(mgr->scratch_bytes(std::string()) == 0u);
  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

// An arena's size is a function of the BEAT, not of configuration.
//
// This is what the plan cannot hold: a video decode's transient scales
// with the pixel frame count, which is the VAE's expansion of the
// latent, and an image EDIT's geometry comes from the reference image
// and is in no config at all. So the plan declares what it can compute
// -- or kUnknownArena when it can compute nothing -- and the first beat
// supplies the truth.
TEST(model_memory, a_declared_arena_is_revised_to_the_beats_real_size)
{
  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }

  mgr->clear_scratch();
  mgr->declare_scratch("vae-decode", 1000,
                       std::string(model_memory::kPhaseDecode));

  // Up for a longer clip...
  mgr->revise_scratch("vae-decode", 9000);
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == 9000u);
  // ...and back DOWN for a short one. SET, not max: a ledger that only
  // grew would describe the largest beat of the run forever, which for
  // a mixed-size edit sequence is wrong for every frame after the big
  // one.
  mgr->revise_scratch("vae-decode", 200);
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == 200u);
  // The phase survives revision: a corrected arena is still a decode
  // arena, so the denoise still does not pay for it.
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDenoise))
              == 0u);

  // A label nobody declared cannot be revised into existence -- the same
  // rule revise_declaration follows for weights. The plan stays
  // authoritative about WHAT exists; runtime only supplies magnitudes,
  // and a mistyped label is a no-op rather than a phantom entry.
  mgr->revise_scratch("never-declared", 5000);
  EXPECT_TRUE(mgr->scratch_bytes(std::string()) == 200u);
  mgr->clear_scratch();
}

// THE EDIT CASE, which is what kUnknownArena exists for. A graph with no
// config geometry declares a presence marker, and the first beat's real
// figure replaces it. Declaring nothing instead would leave the runtime
// truth with no entry to correct, and the ledger reporting 0 for an
// allocation about to happen.
TEST(model_memory, an_unsized_arena_is_declared_then_replaced)
{
  Session sess;
  auto*   mgr = sess.generative_model_manager();
  if (mgr == nullptr) { return; }

  mgr->clear_scratch();
  // The marker is negligible by construction: it cannot move a sizing
  // decision on any box this runs on.
  EXPECT_TRUE(model_memory::kUnknownArena < (1u << 20));
  mgr->declare_scratch("vae-decode", model_memory::kUnknownArena,
                       std::string(model_memory::kPhaseDecode));
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == model_memory::kUnknownArena);

  // The first beat replaces it outright -- the marker is not a floor.
  mgr->revise_scratch("vae-decode", 234881024);
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDecode))
              == 234881024u);
  // And it is still phase-limited, so the denoise never pays for it.
  EXPECT_TRUE(mgr->scratch_bytes(std::string(model_memory::kPhaseDenoise))
              == 0u);
  mgr->clear_scratch();
}

// The idle-unload rule, re-asked per beat in BOTH directions.
//
// The case that settles the direction: a run of image edits at mixed
// sizes. Frame 2 is large and forces the VAE out; frames 3-5 are small
// and must be allowed to bring it back, or every one of them pays a
// reload it did not need. Nothing here is on the critical path -- the
// answer decides only whether to hold the weights until the next beat.
TEST(model_memory, the_idle_rule_follows_the_beat_both_ways)
{
  const std::size_t ram   = 16000;
  const std::size_t peers = 10000;

  // Small beat on a roomy box: keep, whatever we were doing before.
  EXPECT_TRUE(!model_memory::resolve_idle_unload(ram, peers, 1000, false));
  EXPECT_TRUE(!model_memory::resolve_idle_unload(ram, peers, 1000, true));
  // Large beat that does not fit: unload, whatever we were doing before.
  EXPECT_TRUE(model_memory::resolve_idle_unload(ram, peers, 9000, false));
  EXPECT_TRUE(model_memory::resolve_idle_unload(ram, peers, 9000, true));

  // The five-frame edit run, in order. The large frame tightens; the
  // small ones after it must loosen again.
  bool unloading = false;
  const std::size_t sizes[5] = {1000, 9000, 1200, 800, 1000};
  bool seen[5] = {};
  for (int i = 0; i < 5; ++i) {
    unloading = model_memory::resolve_idle_unload(ram, peers, sizes[i],
                                                  unloading);
    seen[i] = unloading;
  }
  EXPECT_TRUE(!seen[0]);
  EXPECT_TRUE(seen[1]);           // the big frame forces the VAE out
  EXPECT_TRUE(!seen[2]);          // ...and the small ones bring it back
  EXPECT_TRUE(!seen[3]);
  EXPECT_TRUE(!seen[4]);

  // THE BAND. An arena sitting on the threshold holds its current
  // answer rather than flipping every beat -- a flip is a real reload
  // (MiniMax-H3's video VAE is 10.4 GB), so churn there is not free.
  // ram == peers + arena exactly: fits, but with no room to spare.
  EXPECT_TRUE(model_memory::resolve_idle_unload(ram, peers, 6000, true));
  EXPECT_TRUE(!model_memory::resolve_idle_unload(ram, peers, 6000, false));
  // Comfortably under (arena/8 = 625 of slack needed): decides `keep`
  // even from `unload`.
  EXPECT_TRUE(!model_memory::resolve_idle_unload(ram, peers, 5000, true));

  // An unknown box never churns: whatever was in force stays.
  EXPECT_TRUE(model_memory::resolve_idle_unload(0, peers, 9000, true));
  EXPECT_TRUE(!model_memory::resolve_idle_unload(0, peers, 9000, false));
}

// THE REMOVABLE POOL, which outlives a launch.
//
// A checkpoint a stage is finished with is kept alive and purgeable
// rather than dropped, so a relaunch over the same model pays no reload
// -- and under pressure it goes first, because it is spare capacity by
// construction where a live model's weights are not.
// THE LIMIT IS A COMPOSITION, and each layer has to be able to bind.
//
// ask (absolute, or pct% of RAM) -> capped by what the GPU can keep
// resident -> capped by whatever the box turned out to grant. Reported
// as one number, which is why the pieces are worth pinning separately:
// a run that streams because its pool is small has no other way to say
// WHICH of the three decided that.
TEST(model_memory, the_wired_pool_limit_composes_ask_and_device_cap)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }

  // The absolute form REPLACES the percentage rather than combining
  // with it, so a tiny ask wins over a large share of a large box.
  mgr->set_wired_pool_pct(75);
  mgr->set_wired_pool_bytes(64ull << 20);
  EXPECT_TRUE(mgr->wired_pool_bytes() == (64ull << 20));
  EXPECT_TRUE(mgr->wired_pool_limit() == (64ull << 20));

  // ...and setting the percentage clears it again, so which one is in
  // force never depends on the order they were set in.
  mgr->set_wired_pool_pct(50);
  EXPECT_TRUE(mgr->wired_pool_bytes() == 0u);
  EXPECT_TRUE(mgr->wired_pool_limit() > (64ull << 20));

  // 0 turns wiring off outright -- a setting, not a failure.
  mgr->set_wired_pool_pct(0);
  EXPECT_TRUE(mgr->wired_pool_limit() == 0u);

  // THE DEVICE CAP. An ask far above what the GPU can keep resident is
  // clamped rather than attempted: wiring past that point does not buy
  // residency, it buys a working set the driver pages against. Skipped
  // where there is no device to ask, which is every headless build.
  const std::size_t devmax = mgr->wired_pool_device_max();
  if (devmax > 0) {
    mgr->set_wired_pool_bytes(devmax * 4);
    EXPECT_TRUE(mgr->wired_pool_limit() == devmax);
    // And an ask BELOW the cap is left alone -- the cap is a ceiling,
    // not a target.
    mgr->set_wired_pool_bytes(devmax / 2);
    EXPECT_TRUE(mgr->wired_pool_limit() == devmax / 2);
  }
  mgr->set_wired_pool_pct(0);
}

// THE POOL IS A HARD CEILING, AND THE RETRY MUST NOT LIFT IT.
//
// Wired memory is the one allocation the kernel cannot take back, so an
// accounting bug here does not degrade throughput -- it panics the box.
// reopen_wired_pool() exists so a momentarily busy machine gets asked
// again, and the thing to prove about it is that it restores the
// CONFIGURED ask and nothing more.
TEST(model_memory, reopening_the_wired_pool_never_lifts_the_ceiling)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  // Small enough to sit under RLIMIT_MEMLOCK on any box, and under the
  // device maximum so the ask is what binds.
  const std::size_t kAsk = 8ull << 20;
  mgr->set_wired_pool_bytes(kAsk);
  const std::size_t lim0 = mgr->wired_pool_limit();
  EXPECT_TRUE(lim0 == kAsk);

  // Fill it. Each buffer is charged, and the total never passes the ask.
  std::vector<metal_compute::SharedBuffer> held;
  for (int i = 0; i < 16; ++i) {
    auto b = mc->make_shared_buffer(1ull << 20);
    if (b.empty()) { break; }
    mgr->wire_into_pool(b);
    held.push_back(std::move(b));
    EXPECT_TRUE(mgr->wired_pool_used() <= mgr->wired_pool_limit());
  }
  const std::size_t used = mgr->wired_pool_used();
  EXPECT_TRUE(used <= kAsk);

  // Whatever happened above -- the pool filling, or the box refusing and
  // collapsing the ceiling to what it granted -- reopening restores the
  // ASK and never more than it.
  mgr->reopen_wired_pool();
  EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);
  EXPECT_TRUE(mgr->wired_pool_used() == used);   // reopen wires nothing

  // And the gate still holds afterwards: nothing may be taken past the
  // ceiling, which is what stops a retry loop from growing without
  // bound.
  const std::size_t room = kAsk > used ? kAsk - used : 0;
  EXPECT_FALSE(mgr->wired_pool_can_take(room + (1ull << 20)));

  // Repeated reopens are idempotent -- a per-forward retry on a box that
  // never frees anything must not accumulate.
  for (int i = 0; i < 8; ++i) {
    mgr->reopen_wired_pool();
    EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);
    EXPECT_TRUE(mgr->wired_pool_used() == used);
  }

  for (auto& b : held) { mgr->unwire_from_pool(b); }
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);
  mgr->set_wired_pool_pct(0);
}

// A REFUSAL IS THE LAST LAUNCH'S ANSWER. The box said no under memory that
// launch held; the next one asks afresh, and so does whoever runs after a
// language model's worth of wired memory goes back. A small release is no
// new answer. (Reported: clips and prompts in turn on a 24 GB Mac, the
// ceiling 18186 -> 14376 -> 6 MB and never back.)
TEST(model_memory, a_collapsed_pool_does_not_outlive_its_launch)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  const std::size_t kAsk = 2ull << 30, kHelper = 1ull << 30;
  mgr->set_wired_pool_bytes(kAsk);
  if (mgr->wired_pool_limit() != kAsk) { return; }   // a smaller device

  // A helper held, a little more, and the box refuses.
  mgr->charge_external_wired(kHelper);
  mgr->charge_external_wired(6ull << 20);
  mgr->note_wired_pool_refused();
  EXPECT_TRUE(mgr->wired_pool_limit() == kHelper + (6ull << 20));
  EXPECT_FALSE(mgr->wired_pool_can_take(1ull << 20));

  // A few megabytes back: still collapsed.
  mgr->release_external_wired(2ull << 20);
  EXPECT_TRUE(mgr->wired_pool_limit() == kHelper + (6ull << 20));
  // The helper evicted: the whole ask again, what is left still charged.
  mgr->release_external_wired(kHelper);
  EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);
  EXPECT_TRUE(mgr->wired_pool_used() == (4ull << 20));

  // Refused with next to nothing held, and the launch ends: the next one
  // is not held to 4 MB.
  mgr->note_wired_pool_refused();
  EXPECT_TRUE(mgr->wired_pool_limit() == (4ull << 20));
  mgr->clear_declarations();
  EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);
  mgr->release_external_wired(4ull << 20);
  mgr->set_wired_pool_pct(0);
}

// A BUFFER THAT IS FREED WHILE WIRED LEAKS THE POOL'S BUDGET.
//
// Destroying a wired SharedBuffer unwires it in the kernel, so the
// machine recovers -- but `_pool_used` is decremented only by
// unwire_from_pool(), so the pool goes on believing those bytes are
// held. It then wires less of whatever comes next, and the resident set
// shrinks for a reason nothing in the log names.
//
// This pins the property so the accounting cannot drift back: the two
// models that reallocate wired scratch on a geometry change
// (MiniMax-H3's ensure_scratch_, LTX-2.5's set_geometry) both unwire
// first, and this is what says why they must.
TEST(model_memory, freeing_a_wired_buffer_without_unwiring_leaks_the_pool)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  mgr->set_wired_pool_bytes(8ull << 20);
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);

  // THE CORRECT ORDER: unwire, then drop. The pool comes back.
  {
    auto b = mc->make_shared_buffer(1ull << 20);
    if (b.empty() || mgr->wire_into_pool(b) == 0) {
      mgr->set_wired_pool_pct(0);
      return;                       // RLIMIT_MEMLOCK: self-skip
    }
    EXPECT_TRUE(mgr->wired_pool_used() == (1ull << 20));
    mgr->unwire_from_pool(b);
  }
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);

  // THE MISTAKE: dropped while still wired. The counter does NOT come
  // back, which is the leak -- asserted rather than wished away, because
  // a test that pretended otherwise would pass on a fix that never
  // happened.
  {
    auto b = mc->make_shared_buffer(1ull << 20);
    if (b.empty() || mgr->wire_into_pool(b) == 0) {
      mgr->set_wired_pool_pct(0);
      return;
    }
    EXPECT_TRUE(mgr->wired_pool_used() == (1ull << 20));
  }
  EXPECT_TRUE(mgr->wired_pool_used() == (1ull << 20));   // still charged

  // And the budget really is gone: what is left is the pool minus the
  // phantom, so a caller sizing against it gets less than it asked for.
  EXPECT_FALSE(mgr->wired_pool_can_take(8ull << 20));
  mgr->set_wired_pool_pct(0);
}

// The device maximum outranks the ask, and reopening does not escape it
// either. Wiring past what the GPU can keep resident is the case that
// takes the machine down rather than merely slowing it.
TEST(model_memory, reopening_still_respects_the_device_cap)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  const std::size_t devmax = mgr->wired_pool_device_max();
  if (devmax == 0) { return; }              // no device to ask

  mgr->set_wired_pool_bytes(devmax * 4);
  EXPECT_TRUE(mgr->wired_pool_limit() == devmax);
  mgr->reopen_wired_pool();
  EXPECT_TRUE(mgr->wired_pool_limit() == devmax);
  EXPECT_FALSE(mgr->wired_pool_can_take(devmax + 1));
  mgr->set_wired_pool_pct(0);
}

TEST(model_memory, a_pooled_checkpoint_survives_its_last_model)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-pool-test";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  {
    std::ofstream f(root / "w.safetensors", std::ios::binary);
    // A minimal safetensors: 8-byte header length, then the header.
    const std::string hdr = "{\"__metadata__\":{}}";
    std::uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
  }
  const std::string dir = root.string();

  auto ws = mgr->weight_set(dir);
  if (!ws) { fs::remove_all(root, ec); return; }
  const genai::WeightSet* raw = ws.get();

  // Dropped by its last holder, WITHOUT being handed over first: the
  // manager owns every checkpoint it opened, so there is nothing to hand
  // over. This is the case the old weak-reference cache re-read from
  // disk, however comfortably the model fitted in RAM.
  ws.reset();
  auto again = mgr->weight_set(dir);
  EXPECT_TRUE(again != nullptr);
  EXPECT_TRUE(again.get() == raw);        // the SAME set, not a reopen

  // And a BORROWED set is not spare capacity: an eviction must not drop
  // pages a model is reading.
  EXPECT_TRUE(mgr->pooled_bytes() == 0u);

  fs::remove_all(root, ec);
}

namespace {

// A checkpoint of one F32 tensor `w`, written at <tmp>/<name>, for the
// parking tests below. 128 KB ON PURPOSE: under MetalCompute's 64 KB
// threshold a buffer is a heap sub-allocation, which parks nothing --
// and the set's `parked` flag is set all the same, so a small tensor
// passes every flag check while proving nothing. The bytes the registry
// holds parked are the evidence.
constexpr std::size_t kParkTestElems = 32768;
constexpr std::size_t kParkTestBytes = kParkTestElems * sizeof(float);

std::filesystem::path
write_park_test_checkpoint_(const char* name)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path root = fs::temp_directory_path() / name;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  std::string hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[" +
                    std::to_string(kParkTestElems) +
                    "],\"data_offsets\":[0," +
                    std::to_string(kParkTestBytes) + "]}}";
  while (((8 + hdr.size()) % 16) != 0) { hdr.push_back(' '); }
  std::ofstream f(root / "model.safetensors", std::ios::binary);
  const std::uint64_t n = hdr.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  const std::vector<float> v(kParkTestElems, 1.0f);
  f.write(reinterpret_cast<const char*>(v.data()),
          (std::streamsize)kParkTestBytes);
  return root;
}

// The weight report's row for the checkpoint whose directory contains
// `name`; none once the manager no longer holds it.
std::optional<genai::GenerativeModelManager::WeightUsage>
usage_of_(const genai::GenerativeModelManager* mgr, const char* name)
{
  for (const auto& u : mgr->weight_report()) {
    if (u.dir.find(name) != std::string::npos) { return u; }
  }
  return std::nullopt;
}

}  // namespace

// What a pipeline's unload does with the checkpoints its graph let go,
// and what a host that wants the memory back asks for: an idle checkpoint
// SETTLED by the unload -- parked, not left resident -- and then
// RELEASED, its bytes given back (release_idle_models). One a model
// still borrows is left alone by both. (A finished graph's DiT and VAE
// stayed resident and unparked: nothing settled them once the pipeline
// was gone.)
TEST(model_memory, idle_checkpoints_are_settled_and_released)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  auto* mc  = s.metal_compute();
  if (mgr == nullptr || mc == nullptr || !mc->valid()) { return; }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path idle_root =
      write_park_test_checkpoint_("vpipe-idle-released");
  const fs::path busy_root =
      write_park_test_checkpoint_("vpipe-idle-borrowed");
  // The graph whose unload settles them. It has no stages, so all its
  // unload does here is reach the settle.
  PipelineHandle h = s.create_pipeline("idle-settle");
  ASSERT_TRUE(h.valid());
  auto idle = mgr->weight_set(idle_root.string());
  auto busy = mgr->weight_set(busy_root.string());
  ASSERT_TRUE(idle != nullptr && busy != nullptr);
  ASSERT_TRUE(!idle->tensor("w", mc, genai::WeightSet::Residency::Copied)
                   .empty());
  ASSERT_TRUE(!busy->tensor("w", mc, genai::WeightSet::Residency::Copied)
                   .empty());
  idle.reset();   // its model gone; `busy` is still borrowed

  // Let go and not yet settled: nothing parks a set on its own.
  const std::size_t parked0 = mgr->weights().stats().parked_bytes;
  auto u = usage_of_(mgr, "vpipe-idle-released");
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(!u->parked);

  // Settled by the unload: the idle one parked, its bytes purgeable;
  // the borrowed one as it was.
  EXPECT_TRUE(s.unload_pipeline(h).code == 0u);
  EXPECT_TRUE(mgr->weights().stats().parked_bytes >=
              parked0 + kParkTestBytes);
  u = usage_of_(mgr, "vpipe-idle-released");
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(u->parked);
  EXPECT_TRUE(u->holders == 0);
  u = usage_of_(mgr, "vpipe-idle-borrowed");
  ASSERT_TRUE(u.has_value());
  EXPECT_TRUE(!u->parked);
  // Nothing left to settle.
  EXPECT_TRUE(mgr->settle_unborrowed() == 0u);

  // Released: the idle one dropped, its bytes given back; the borrowed
  // one kept.
  SessionIntf& host = s;
  EXPECT_TRUE(host.release_idle_models() >= kParkTestBytes);
  EXPECT_TRUE(!usage_of_(mgr, "vpipe-idle-released").has_value());
  EXPECT_TRUE(!mgr->holds_weights(idle_root.string()));
  EXPECT_TRUE(usage_of_(mgr, "vpipe-idle-borrowed").has_value());
  EXPECT_TRUE(mgr->holds_weights(busy_root.string()));
  // Nothing idle left: a second ask gives nothing back.
  EXPECT_TRUE(host.release_idle_models() == 0u);

  busy.reset();
  fs::remove_all(idle_root, ec);
  fs::remove_all(busy_root, ec);
}

// THE PARK/BORROW RACE. A settle chooses what to park under the
// manager's lock and parks after letting go of it, so a weight_set() in
// between can hand a chosen set to a model that reads its tensors before
// the park lands -- and the park then made that model's buffers
// purgeable, under a model that never asks the set again. The hook runs
// in exactly that window, and takes one of the two chosen sets. The
// other, which nobody takes, is the control: it IS parked, so the settle
// did reach its parks and stood down for the taken one alone.
TEST(model_memory, a_set_handed_out_mid_settle_is_not_parked)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  auto* mc  = s.metal_compute();
  if (mgr == nullptr || mc == nullptr || !mc->valid()) { return; }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path taken_root =
      write_park_test_checkpoint_("vpipe-park-race-taken");
  const fs::path spare_root =
      write_park_test_checkpoint_("vpipe-park-race-spare");
  {
    // Both read once and let go: idle and unparked, what a settle parks.
    auto a = mgr->weight_set(taken_root.string());
    auto b = mgr->weight_set(spare_root.string());
    ASSERT_TRUE(a != nullptr && b != nullptr);
    ASSERT_TRUE(!a->tensor("w", mc, genai::WeightSet::Residency::Copied)
                     .empty());
    ASSERT_TRUE(!b->tensor("w", mc, genai::WeightSet::Residency::Copied)
                     .empty());
  }
  const std::size_t parked0 = mgr->weights().stats().parked_bytes;

  // A model borrowing the set mid-settle and reading its tensor, as a
  // concurrent stage's load would.
  std::shared_ptr<genai::WeightSet> held;
  metal_compute::SharedBuffer       alias;
  bool                              ran = false;
  mgr->set_before_park_for_test([&] {
    ran  = true;
    held = mgr->weight_set(taken_root.string());
    if (held != nullptr) {
      alias = held->tensor("w", mc, genai::WeightSet::Residency::Copied);
    }
  });
  (void)mgr->settle_unborrowed();
  ASSERT_TRUE(ran);
  ASSERT_TRUE(held != nullptr && !alias.empty());

  // The taken one is left alone -- the model's buffers stay resident;
  // the spare one is parked. One set's bytes, not two.
  EXPECT_TRUE(!held->parked());
  const auto spare = usage_of_(mgr, "vpipe-park-race-spare");
  ASSERT_TRUE(spare.has_value());
  EXPECT_TRUE(spare->parked);
  const std::size_t parked = mgr->weights().stats().parked_bytes - parked0;
  EXPECT_TRUE(parked >= kParkTestBytes);
  EXPECT_TRUE(parked < 2 * kParkTestBytes);

  alias = {};
  held.reset();
  fs::remove_all(taken_root, ec);
  fs::remove_all(spare_root, ec);
}

// A set specialised to a run's parameters is DROPPED rather than pooled:
// handing it to a launch that does not share them would give that launch
// weights which are silently wrong for it.
TEST(model_memory, an_unrecyclable_checkpoint_is_not_pooled)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-pool-norecycle";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  {
    std::ofstream f(root / "w.safetensors", std::ios::binary);
    const std::string hdr = "{\"__metadata__\":{}}";
    std::uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
  }
  const std::string dir = root.string();

  auto ws = mgr->weight_set(dir);
  if (!ws) { fs::remove_all(root, ec); return; }
  EXPECT_TRUE(ws->recyclable());          // a plain checkpoint is
  ws->set_not_recyclable("AdaLN baked for a 5-step schedule");
  EXPECT_TRUE(!ws->recyclable());
  EXPECT_TRUE(!ws->unrecyclable_reason().empty());

  // The manager keeps what nobody is borrowing -- EXCEPT this. Dropped
  // outright, so the next launch opens the checkpoint afresh rather than
  // inheriting a set baked for a run it knows nothing about.
  ws.reset();
  mgr->pool_weights(dir);                   // settle it now
  EXPECT_TRUE(mgr->weight_set_count() == 0u);

  // Re-opening gives a FRESH set, which is what "not recyclable" has to
  // mean: the specialisation did not come back with it. Checked by the
  // flag rather than by address, since a new allocation may reuse the
  // old one's.
  auto again = mgr->weight_set(dir);
  ASSERT_TRUE(again != nullptr);
  if (again != nullptr) {
    EXPECT_TRUE(again->recyclable());
    EXPECT_TRUE(again->unrecyclable_reason().empty());
  }
  fs::remove_all(root, ec);
}

// EITHER ORDER WORKS, which it did not used to.
//
// pool_weights() found the set through a WEAK reference, so a caller
// that dropped its model first had nothing left to pool -- the call
// returned having done neither the pooling nor the "not recyclable"
// report. That shipped once: generate-video reset its DiT and then
// pooled, and the silence looked exactly like a checkpoint the pool had
// refused. The manager owns the set now, so the order is free; what the
// call still does is ask for the checkpoint to be settled NOW rather
// than whenever the manager is next doing work.
TEST(model_memory, pooling_after_the_last_holder_is_a_no_op)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-pool-order";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);
  {
    std::ofstream f(root / "w.safetensors", std::ios::binary);
    const std::string hdr = "{\"__metadata__\":{}}";
    std::uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), (std::streamsize)hdr.size());
  }
  const std::string dir = root.string();

  // DROP, THEN POOL: settles immediately, and the set is still there.
  {
    auto ws = mgr->weight_set(dir);
    if (!ws) { fs::remove_all(root, ec); return; }
    const genai::WeightSet* raw = ws.get();
    ws.reset();
    mgr->pool_weights(dir);
    auto again = mgr->weight_set(dir);
    EXPECT_TRUE(again != nullptr);
    EXPECT_TRUE(again != nullptr && again.get() == raw);
  }
  // POOL, THEN DROP: the caller is still borrowing at the call, so
  // nothing settles there; the set is kept regardless and settles on the
  // next manager call.
  {
    auto ws = mgr->weight_set(dir);
    if (!ws) { fs::remove_all(root, ec); return; }
    const genai::WeightSet* raw = ws.get();
    mgr->pool_weights(dir);
    ws.reset();
    auto again = mgr->weight_set(dir);
    EXPECT_TRUE(again != nullptr);
    EXPECT_TRUE(again.get() == raw);   // recycled, not reopened
  }
  fs::remove_all(root, ec);
}


// ---- WiredPool: the per-model window onto the pool -----------------------
//
// The state machine every streamed DiT now shares (MiniMax-H3, LTX-2.5,
// FLUX.2, Krea-2, Qwen-Image-Edit, Boogu-Image). What it
// decides is whether a block may be KEPT at all, so the properties worth
// pinning are the ones that bound memory rather than the ones that make
// it fast: the budget is never exceeded, a refusal STOPS admission, and
// the counter can neither underflow nor drift upward on its own.
//
// Wired memory is the one allocation the kernel cannot reclaim, so
// "uncapped growth" here is not a slow run, it is a panicked box.
TEST(model_memory, the_wire_budget_bounds_what_a_model_will_keep)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  const std::size_t kAsk = 8ull << 20;
  mgr->set_wired_pool_bytes(kAsk);

  genai::WiredPool w;
  w.open(mc);
  if (!w.on()) { mgr->set_wired_pool_pct(0); return; }   // pool unavailable
  EXPECT_TRUE(w.budget() <= mgr->wired_pool_limit());

  // A block that fits is admissible; one that does not is refused BEFORE
  // it is kept -- which is the whole point. Growth that outruns the pool
  // leaves blocks resident but unprotected, and those are exactly the
  // pages the compressor takes first.
  const std::size_t budget = w.budget();
  EXPECT_TRUE(w.wirable(budget));
  EXPECT_FALSE(w.wirable(budget + 1));

  // Wire real buffers through it, one "block" at a time, and check the
  // two invariants after every one: this model never claims more than
  // its budget, and the process never passes the pool's ceiling.
  std::vector<metal_compute::SharedBuffer> held;
  for (int i = 0; i < 24; ++i) {
    const std::size_t nb = 1ull << 20;
    if (!w.wirable(nb)) { break; }
    auto b = mc->make_shared_buffer(nb);
    if (b.empty()) { break; }
    const std::size_t got = w.wire_one(mc, b, true);
    w.note_wired(mc, got, nb);
    held.push_back(std::move(b));
    EXPECT_TRUE(w.wired_bytes() <= w.budget());
    EXPECT_TRUE(mgr->wired_pool_used() <= mgr->wired_pool_limit());
  }
  EXPECT_TRUE(w.wired_bytes() <= kAsk);

  // Giving blocks back is what an eviction does, and it must land on
  // zero rather than wrapping: note_unwired takes a byte count, and a
  // count larger than what is held is the ordinary case when a partly
  // wired block is dropped whole.
  for (auto& b : held) { w.note_unwired(w.wire_one(mc, b, false)); }
  w.note_unwired(1ull << 40);                    // deliberate over-give
  EXPECT_TRUE(w.wired_bytes() == 0u);
  held.clear();
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);

  mgr->set_wired_pool_pct(0);
}

// A REFUSAL COLLAPSES THE BUDGET, and the retry cannot raise it past the
// pool. The first half is what stops a run admitting blocks nothing can
// protect; the second is what stops the retry becoming a way around the
// ceiling.
TEST(model_memory, a_refused_wiring_stops_growth_and_the_retry_is_capped)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  mgr->set_wired_pool_bytes(8ull << 20);
  genai::WiredPool w;
  w.open(mc);
  if (!w.on() || w.budget() == 0) { mgr->set_wired_pool_pct(0); return; }

  const std::size_t want = 4ull << 20, got = 1ull << 20;

  // A SHORTFALL WITH ROOM LEFT IS NOT A REFUSAL. Every block carries
  // buffers below GenerativeModelManager::kMinWiredBytes, which the pool
  // never wires, so a fully wired block always reports less than its
  // resident size. Collapsing on that stopped growth after one block.
  {
    genai::WiredPool v;
    v.open(mc);
    v.note_wired(mc, got, want);
    EXPECT_TRUE(v.wired_bytes() == got);
    EXPECT_TRUE(v.budget() > got);
    EXPECT_TRUE(v.wirable(1));
  }

  // A REAL partial grant: the box gave less than the block asked for AND
  // the pool cannot take the rest -- here because memory wired on the
  // process's behalf fills it, and the box collapsed the ceiling there.
  mgr->charge_external_wired(6ull << 20);
  mgr->note_wired_pool_refused();                 // collapsed at 6 of 8 MB
  w.note_wired(mc, got, want);
  EXPECT_TRUE(w.wired_bytes() == got);
  // Nothing further is admissible: growth stops on the spot rather than
  // one failed mlock per block for the rest of the schedule.
  EXPECT_TRUE(w.budget() == got);
  EXPECT_FALSE(w.wirable(1));

  // The retry of THIS model's refusal is gated on the box having freed a
  // block's worth SINCE, so asking with a huge block never fires -- a
  // genuinely full box is never asked, because reopening the ceiling would
  // let the mlock behind it fail and leave a block resident but unwired.
  EXPECT_FALSE(w.retry(mc, (std::size_t)1 << 60));
  EXPECT_TRUE(mgr->wired_pool_limit() < mgr->wired_pool_ask());
  EXPECT_FALSE(w.wirable(1));

  // And however it goes, the budget never passes the pool's own limit.
  w.retry(mc, 0);
  EXPECT_TRUE(w.budget() <= mgr->wired_pool_limit() + w.wired_bytes());
  EXPECT_TRUE(mgr->wired_pool_limit() <= mgr->wired_pool_ask());

  mgr->release_external_wired(6ull << 20);
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);
  mgr->set_wired_pool_pct(0);
}

// THE GATE READS THE POOL AS IT IS NOW. A budget snapshotted at load kept
// whatever a peer held at that moment out of the model's reach for its
// whole life -- a model loaded while its predecessor was still being torn
// down stayed capped by bytes that were already gone.
TEST(model_memory, the_wire_gate_follows_the_pool_live)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  const std::size_t kAsk = 8ull << 20;
  mgr->set_wired_pool_bytes(kAsk);
  // A peer holds most of the pool when this model loads.
  mgr->charge_external_wired(6ull << 20);
  genai::WiredPool w;
  w.open(mc);
  if (!w.on()) {
    mgr->release_external_wired(6ull << 20);
    mgr->set_wired_pool_pct(0);
    return;
  }
  EXPECT_FALSE(w.wirable(4ull << 20));
  // The peer lets go: the room is this model's at once.
  mgr->release_external_wired(6ull << 20);
  EXPECT_TRUE(w.wirable(4ull << 20));
  EXPECT_TRUE(w.budget() == kAsk);
  // And a peer arriving later takes it back.
  mgr->charge_external_wired(kAsk);
  EXPECT_FALSE(w.wirable(1));
  mgr->release_external_wired(kAsk);
  mgr->set_wired_pool_pct(0);
}

// THE SET API, THE REPORT, AND THE OPAQUE HANDLE. wire_set() is the loop
// every model used to write for itself -- wire in order, skip what is too
// small to be a pool question, STOP at a real refusal and keep what is
// wired -- and info() is how a plugin reads the pool without reaching past
// this class. WiredPool is one pointer, so a moved-from handle must stay
// callable and an `enabled: false` option must keep it closed.
TEST(model_memory, a_wire_set_stops_at_the_refusal_and_reports_it)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  namespace acc = genai::accel;
  namespace wp = genai::wired_pool;

  const std::size_t kAsk = 4ull << 20;
  mgr->set_wired_pool_bytes(kAsk);
  genai::WiredPool w;
  FlexData opts = FlexData::make_object();
  acc::set_text(&opts, wp::kTag, "test-pool");
  w.open(mc, opts);
  if (!w.on()) { mgr->set_wired_pool_pct(0); return; }

  // 3 MB fits, the next 3 MB does not, and the tiny one after it is never a
  // pool question either way.
  auto a = mc->make_shared_buffer(3ull << 20);
  auto b = mc->make_shared_buffer(3ull << 20);
  auto t = mc->make_shared_buffer(64);
  metal_compute::SharedBuffer* set[] = {&a, nullptr, &b, &t};
  const std::size_t got = w.wire_set(set, true);
  // An mlock the box refuses outright (a tight RLIMIT_MEMLOCK) wires
  // nothing and says nothing about the set logic; only check what did wire.
  if (got > 0) {
    EXPECT_TRUE(got == (3ull << 20));
    EXPECT_TRUE(a.is_wired());
    EXPECT_FALSE(b.is_wired());
    const FlexData inf = w.info();
    EXPECT_TRUE(acc::flag(&inf, wp::kInfoOn));
    EXPECT_TRUE(acc::integer(&inf, wp::kInfoLastRefused, 0) ==
                (long long)(3ull << 20));
    EXPECT_TRUE(acc::flag(&inf, wp::kInfoRetryArmed));
    EXPECT_TRUE(acc::integer(&inf, wp::kInfoRefusals, 0) >= 1);
    EXPECT_TRUE(acc::integer(&inf, wp::kInfoPoolAsk, 0) == (long long)kAsk);
    EXPECT_TRUE(acc::integer(&inf, wp::kInfoPoolUsed, 0) ==
                (long long)(3ull << 20));
  }
  // wire_set does not book: that is note_wired's decision.
  EXPECT_TRUE(w.wired_bytes() == 0u);
  // Unwiring the set gives the pool back everything it took.
  EXPECT_TRUE(w.wire_set(set, false) == got);
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);

  // A moved-from handle stays callable and inert; the moved-to one works.
  genai::WiredPool v(std::move(w));
  EXPECT_FALSE(w.on());
  EXPECT_TRUE(w.wirable(1));
  EXPECT_FALSE(w.retry(mc, 0));
  EXPECT_TRUE(w.wire_set(set, true) == 0u);
  EXPECT_TRUE(v.on());

  // Asked to stay out, it stays out even with the manager's pool on.
  genai::WiredPool off;
  FlexData no = FlexData::make_object();
  acc::set_flag(&no, wp::kEnabled, false);
  if (std::getenv("VPIPE_WIRE_RESIDENT") == nullptr) {
    off.open(mc, no);
    EXPECT_FALSE(off.on());
    EXPECT_TRUE(off.wirable((std::size_t)1 << 60));
  }
  mgr->set_wired_pool_pct(0);
}

// A CEILING SOMEONE ELSE COLLAPSED IS ASKED ABOUT ONCE PER RUN. The model
// that met the refusal is the only one with a retry armed, so a model
// loaded afterwards used to live inside that cap for its whole life -- and
// so did every model after it, since none of them had refused anything.
TEST(model_memory, an_inherited_pool_cap_is_reopened_once_per_run)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  const std::size_t kAsk = 8ull << 20;
  mgr->set_wired_pool_bytes(kAsk);
  mgr->charge_external_wired(2ull << 20);
  mgr->note_wired_pool_refused();                 // an earlier refusal
  genai::WiredPool w;
  w.open(mc);
  if (!w.on()) {
    mgr->release_external_wired(2ull << 20);
    mgr->set_wired_pool_pct(0);
    return;
  }
  EXPECT_TRUE(mgr->wired_pool_limit() == (2ull << 20));
  EXPECT_FALSE(w.wirable(1ull << 20));

  // First forward of a run: reopened, whatever the box's free reading.
  w.new_run();
  EXPECT_TRUE(w.retry(mc, (std::size_t)1 << 60));
  EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);
  EXPECT_TRUE(w.wirable(1ull << 20));

  // Collapsed again within the same run: not asked again until the next.
  mgr->note_wired_pool_refused();
  EXPECT_FALSE(w.retry(mc, 0));
  EXPECT_TRUE(mgr->wired_pool_limit() == (2ull << 20));
  w.new_run();
  EXPECT_TRUE(w.retry(mc, 0));
  EXPECT_TRUE(mgr->wired_pool_limit() == kAsk);

  // Nothing collapsed: nothing to reopen, and no reopen reported.
  w.new_run();
  EXPECT_FALSE(w.retry(mc, 0));

  mgr->release_external_wired(2ull << 20);
  EXPECT_TRUE(mgr->wired_pool_used() == 0u);
  mgr->set_wired_pool_pct(0);
}

// WITH THE POOL OFF, NOTHING CHANGES. The gate has to be transparent:
// wirable() is what sits in front of every admission, so a false here
// would turn the pool being unavailable into a model that streams
// everything.
TEST(model_memory, a_closed_pool_gates_nothing)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  auto* mc = s.services()->metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }

  mgr->set_wired_pool_pct(0);
  genai::WiredPool w;
  w.open(mc);
  EXPECT_FALSE(w.on());
  EXPECT_TRUE(w.wirable((std::size_t)1 << 60));   // admission unaffected
  EXPECT_FALSE(w.retry(mc, 0));
  EXPECT_TRUE(w.wired_bytes() == 0u);
}

// A MAPPED WEIGHT CAN BE NEITHER WIRED NOR PARKED, so the residency
// choice and the pool are one decision, not two. This is the rule every
// DiT loader now shares; getting it backwards is silent (the load
// succeeds, the mlock refuses, and the run reads as merely slow).
TEST(model_memory, mapping_is_off_whenever_streaming_or_wiring)
{
  EXPECT_TRUE(genai::weights_may_be_mapped(false, false));
  EXPECT_FALSE(genai::weights_may_be_mapped(true, false));    // streaming
  EXPECT_FALSE(genai::weights_may_be_mapped(false, true));    // pool on
  EXPECT_FALSE(genai::weights_may_be_mapped(true, true));
}

// A PHASE ON A DECLARATION IS HONOURED, and the planner must not say
// otherwise.
//
// `ResourceClaim::phase` is a declaration-time field -- "Optional
// LIFETIME", empty meaning the whole run -- and every VAE stage sets it
// to `decode`, because a VAE is loaded when a latent arrives and dropped
// after: charging its whole weight to the conditioning and denoise
// columns is what turns a graph that runs into a graph that reads as too
// big.
//
// The weights planner warned that a declared phase was "ignored" and
// told callers to move it to decide_resources. That was true of the
// commit that added the warning and stopped being true three days later,
// when claim() started forwarding `phase` to declare_weights -- so the
// warning outlived its subject and fired on every graph with a
// vae-decode in it, advising a move that was never needed. The two-pass
// split exists to stop a stage READING accumulating manager state in
// declare_resources; it was never about describing a lifetime.
//
// This goes through the PLANNER rather than declare_weights directly,
// because the planner is the part that was dropping it, and a test that
// called the manager would have passed throughout.
TEST(model_memory, a_declared_phase_survives_the_planner)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-declphase";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto put = [&](const fs::path& rel, std::size_t n) {
    fs::create_directories((root / rel).parent_path(), ec);
    std::ofstream f(root / rel, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  put("diffusion_models/dit.safetensors", 8000);
  put("vae/vae.safetensors", 2000);
  const std::string dit = (root / "diffusion_models").string();
  const std::string vae = (root / "vae").string();

  // Exactly what the runtime does: begin, every stage's claims, end.
  // The DiT is unphased (held throughout); the VAE names `decode` the
  // way VaeDecodeStage::declare_resources does.
  pl->begin_plan(&s);
  pl->claim(&s, dit, "", "", 0);
  pl->claim(&s, vae, std::string(model_memory::kPhaseDecode), "", 0);
  pl->end_plan(&s);

  // The denoise does not carry the VAE; the decode carries both.
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDenoise)) == 8000u);
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDecode)) == 10000u);
  // And the peak is the widest phase, not the sum of every claim ever
  // made -- which is the number an ignored phase would have produced.
  EXPECT_TRUE(mgr->phase_peak(nullptr) == 10000u);

  fs::remove_all(root, ec);
}

// ONE STORE, TWO COMPONENTS, TWO PHASES. A Draw Things .ckpt can hold
// both MiniMax-H3 VAEs: vae-decode claims it for `decode`, audio-vae-
// decode claims it unphased and -- under `destroy` -- refines it to
// `decode-audio`. The refinement used to REPLACE the decode claim, so the
// video VAE was absent from the phase that runs it; now it widens to
// cover both, and only the denoise (and condition) go without it.
TEST(model_memory, a_refinement_widens_to_another_stage_s_phase)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-twophase";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "vaes", ec);
  {
    std::ofstream f(root / "vaes" / "both.safetensors", std::ios::binary);
    std::string blob(3000, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  }
  const std::string vae = (root / "vaes").string();
  pl->begin_plan(&s);
  pl->claim(&s, vae, std::string(model_memory::kPhaseDecode), "", 0);
  pl->claim(&s, vae, "", "", 0);
  pl->decide(&s, vae, std::string(model_memory::kPhaseDecodeAudio));
  pl->end_plan(&s);
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDecode)) == 3000u);
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDecodeAudio)) == 3000u);
  EXPECT_TRUE(mgr->phase_footprint(
                  std::string(model_memory::kPhaseDenoise)) == 0u);
  fs::remove_all(root, ec);
}

// TWO HOLDERS APART: one checkpoint held in the condition by one stage
// and in the decode by another, and by neither between. MiniMax-H3's video
// VAE: video-ref-encoder encodes references through it and drops it
// (decide: condition), vae-decode loads it at its first latent (claim:
// decode). Counted over the HULL, condition..decode, the 5 GB VAE sat in
// a denoise neither holds it in, and on a 16 GB M4 that left the DiT's
// ANE module (1.9 GB) no room: granted 0 of 1 where it had run.
// A MODEL KEPT BETWEEN ITS USES SITS BESIDE EVERY PHASE.
// MiniMax-H3's video decoder kept resident after the decode
// (kept_beside_every_phase, vae-decode's idle rule) is beside the next
// clip's denoise too -- where its claim, decode-phased in a model-select
// graph, told the plan it is absent. With the DiT phased to the denoise
// (`destroy`), the decode phase alone reads roomy: its peers are the
// decoder itself, and a box short by the DiT, its scratch and the decoder
// together kept it. The figure is the worst phase's less the decode's
// working set: the denoise's here, under `destroy` and under `auto` alike.
TEST(model_memory, a_kept_model_sits_beside_every_phase)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-kept";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto put = [&](const fs::path& rel, std::size_t n) {
    fs::create_directories((root / rel).parent_path(), ec);
    std::ofstream f(root / rel, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  put("transformer/dit.safetensors", 8000);
  put("video_vae/source/model.safetensors", 3000);
  const std::string dit = (root / "transformer").string();
  const std::string vae = (root / "video_vae" / "source").string();
  const std::string den(model_memory::kPhaseDenoise);
  const std::string dec(model_memory::kPhaseDecode);
  constexpr std::size_t kNeed = 500, kHead = 100;

  // `destroy`: the DiT phased to the denoise, its scratch there.
  pl->begin_plan(&s);
  pl->claim(&s, dit, den, "", 0);
  pl->claim(&s, vae, dec, "", 0);
  pl->end_plan(&s);
  mgr->declare_scratch("dit", 2000, den);
  const std::size_t decode_only =
      model_memory::weight_footprint(&s, {vae}, dec);
  const std::size_t kept =
      model_memory::kept_beside_every_phase(&s, vae, dec, kNeed, 0, kHead);
  std::printf("  destroy: the decode phase alone %zu, every phase %zu "
              "(the denoise: 8000 + 2000 + 3000 - %zu)\n", decode_only,
              kept, kNeed);
  EXPECT_TRUE(decode_only == 3000u);
  EXPECT_TRUE(kept == 8000u + 2000u + 3000u - kNeed);
  // ...and what is held through every phase is added to every phase.
  EXPECT_TRUE(model_memory::kept_beside_every_phase(&s, vae, dec, kNeed, 700,
                                                    kHead) ==
              kept + 700u);

  // `auto`: the DiT unphased -- in the decode phase too.
  pl->begin_plan(&s);
  pl->claim(&s, dit, "", "", 0);
  pl->claim(&s, vae, dec, "", 0);
  pl->end_plan(&s);
  mgr->declare_scratch("dit", 2000, den);
  EXPECT_TRUE(model_memory::kept_beside_every_phase(&s, vae, dec, kNeed, 0,
                                                    kHead) ==
              8000u + 2000u + 3000u - kNeed);
  // The decode's own figure (weights, the decoder with them) wins once
  // its working set makes the decode the larger phase.
  EXPECT_TRUE(model_memory::kept_beside_every_phase(&s, vae, dec, 5000, 0,
                                                    kHead) == 11000u);
  fs::remove_all(root, ec);
}

TEST(model_memory, two_holders_apart_leave_the_phase_between_free)
{
  Session s;
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-apart";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto put = [&](const fs::path& rel, std::size_t n) {
    fs::create_directories((root / rel).parent_path(), ec);
    std::ofstream f(root / rel, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  put("transformer/dit.safetensors", 8000);
  put("video_vae/source/model.safetensors", 3000);
  const std::string dit = (root / "transformer").string();
  const std::string vae = (root / "video_vae" / "source").string();
  const std::string den(model_memory::kPhaseDenoise);
  const std::string cond(model_memory::kPhaseCondition);
  const std::string dec(model_memory::kPhaseDecode);
  const std::string deca(model_memory::kPhaseDecodeAudio);

  // Released after the condition: the gap is free.
  pl->begin_plan(&s);
  pl->claim(&s, dit, "", "", 0);
  pl->claim(&s, vae, dec, "", 0);        // vae-decode
  pl->claim(&s, vae, "", "", 0);         // video-ref-encoder, pass one
  pl->decide(&s, vae, cond);             // ...and it lets go
  pl->end_plan(&s);
  EXPECT_TRUE(mgr->phase_footprint(cond) == 11000u);
  EXPECT_TRUE(mgr->phase_footprint(den) == 8000u);
  EXPECT_TRUE(mgr->phase_footprint(deca) == 8000u);
  EXPECT_TRUE(mgr->phase_footprint(dec) == 11000u);
  std::vector<std::pair<std::string, std::size_t>> by;
  EXPECT_TRUE(mgr->phase_peak(&by) == 11000u);
  bool saw = false;
  for (const auto& [p, b] : by) {
    if (p == den) {
      saw = true;
      EXPECT_TRUE(b == 8000u);
    }
  }
  EXPECT_TRUE(saw);

  // Kept by the encoder (no refinement): held the whole run, as before.
  pl->begin_plan(&s);
  pl->claim(&s, dit, "", "", 0);
  pl->claim(&s, vae, dec, "", 0);
  pl->claim(&s, vae, "", "", 0);
  pl->end_plan(&s);
  EXPECT_TRUE(mgr->phase_footprint(den) == 11000u);
  EXPECT_TRUE(mgr->phase_peak(nullptr) == 11000u);

  // One claim's interval still reads as one interval -- and a relaunch
  // does not inherit the last one's END: the second launch claims the
  // condition alone, and the decode must not carry it.
  pl->begin_plan(&s);
  pl->claim(&s, vae, cond, dec, 0);
  pl->end_plan(&s);
  EXPECT_TRUE(mgr->phase_footprint(den) == 3000u);
  pl->begin_plan(&s);
  pl->claim(&s, vae, cond, "", 0);
  pl->end_plan(&s);
  EXPECT_TRUE(mgr->phase_footprint(cond) == 3000u);
  EXPECT_TRUE(mgr->phase_footprint(dec) == 0u);
  fs::remove_all(root, ec);
}

namespace {

// RAII for VPIPE_RAM_LIMIT_MB, which every memory decision reads to
// decide what it BELIEVES the box has.
class RamLimit {
public:
  explicit RamLimit(const char* mb) { ::setenv("VPIPE_RAM_LIMIT_MB", mb, 1); }
  ~RamLimit()                       { ::unsetenv("VPIPE_RAM_LIMIT_MB"); }
};

}   // namespace

// A PEAK OVER BELIEVED RAM REPORTS; IT DOES NOT REFUSE -- and the advice
// it gives names the free fix first.
//
// The message used to end "It does not fit at any setting", which is a
// verdict, and the graph it was aimed at ran to completion. These models
// hold their weights in mlock-WIRED buffers and the pool has a ceiling:
// past it WiredPool::wirable() gates ADMISSION rather than merely
// wiring, so a block nothing can protect is not kept at all and the
// resident set falls back toward its streaming floor. That costs a
// re-read per forward -- speed -- not correctness, and nothing fails to
// allocate: a refused buffer is still allocated, just unwired.
//
// So the contract this pins is (a) end_plan does NOT refuse, and (b) the
// remedy an operator reads first is `unload_when_idle`, ahead of the two
// that trade output for room. Asserting the ORDER rather than the
// wording, so the prose can be edited without breaking the test but the
// priority cannot be silently inverted.
TEST(model_memory, over_believed_ram_reports_and_advises_unload_first)
{
  // The UI delegate, not the log delegate: Session::warn routes there.
  auto  ui_owner = std::make_unique<CapturingUi>();
  auto* ui       = ui_owner.get();
  Session s;
  s.set_ui_delegate(std::move(ui_owner));
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-overram";
  std::error_code ec;
  fs::remove_all(root, ec);
  auto put = [&](const fs::path& rel, std::size_t n) {
    fs::create_directories((root / rel).parent_path(), ec);
    std::ofstream f(root / rel, std::ios::binary);
    std::string blob(n, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
  };
  // Comfortably over the 1 MB box below, so `need` clears it after the
  // >> 20 the message prints in.
  put("diffusion_models/dit.safetensors", 6u << 20);
  put("vae/vae.safetensors", 3u << 20);

  RamLimit tiny("1");
  pl->begin_plan(&s);
  pl->claim(&s, (root / "diffusion_models").string(), "", "", 0);
  pl->claim(&s, (root / "vae").string(),
            std::string(model_memory::kPhaseDecode), "", 0);
  // REPORTED, NOT REFUSED. wired_pool_enforce is off by default, and a
  // graph over believed RAM is exactly the case that still runs.
  EXPECT_TRUE(pl->end_plan(&s));

  std::string msg;
  for (const std::string& l : ui->lines) {
    if (l.find("estimated peak") != std::string::npos) { msg = l; break; }
  }
  EXPECT_TRUE(!msg.empty());
  if (msg.empty()) { fs::remove_all(root, ec); return; }
  // The old verdict is gone.
  EXPECT_TRUE(msg.find("does not fit at any setting") == std::string::npos);
  // Streaming is already inside the number, so recommending it would be
  // advice that cannot be taken.
  const std::size_t unload = msg.find("unload_when_idle");
  const std::size_t geom   = msg.find("geometry");
  const std::size_t quant  = msg.find("quantized");
  EXPECT_TRUE(unload != std::string::npos);
  EXPECT_TRUE(geom != std::string::npos);
  EXPECT_TRUE(quant != std::string::npos);
  // The free fix is offered BEFORE the two that cost output quality.
  EXPECT_TRUE(unload < geom && unload < quant);
  // And it names the policy that actually shortens a lifetime.
  EXPECT_TRUE(msg.find("destroy") != std::string::npos);
  EXPECT_TRUE(msg.find("park") != std::string::npos);

  fs::remove_all(root, ec);
}

// EVERY PHASE IN THE RUNNING ORDER IS DECIDABLE.
//
// The planner's decide() hand-listed condition/denoise/decode and so
// rejected `decode-audio`, which has been a first-class phase since the
// two decodes were split apart ("an audio VAE and a video VAE are loaded
// and dropped independently, and summing them sizes a moment that does
// not happen"). A stage deciding it correctly was told its phase was
// unknown and had its claim counted resident for the WHOLE RUN -- an
// over-count that lands in every other phase's column, which is how a
// graph starts reading as too big for its box.
//
// Driven from kPhasesInOrder rather than from a list written here, so
// the test cannot desync the way the code did: adding a phase adds a
// case automatically.
TEST(model_memory, every_phase_in_the_order_can_be_decided)
{
  auto  ui_owner = std::make_unique<CapturingUi>();
  auto* ui       = ui_owner.get();
  Session s;
  s.set_ui_delegate(std::move(ui_owner));
  auto* mgr = s.generative_model_manager();
  if (mgr == nullptr) { return; }
  ResourcePlanner* pl =
      ResourcePlannerRegistry::get().find(model_memory::kWeightsKind);
  ASSERT_TRUE(pl != nullptr);
  if (pl == nullptr) { return; }

  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-mm-allphases";
  std::error_code ec;
  fs::remove_all(root, ec);
  const int n = model_memory::phase_count();
  EXPECT_TRUE(n > 0);
  std::vector<std::string> dirs;
  for (int i = 0; i < n; ++i) {
    const fs::path d = root / ("c" + std::to_string(i));
    fs::create_directories(d, ec);
    std::ofstream f(d / "w.safetensors", std::ios::binary);
    std::string blob(1000, 'x');
    f.write(blob.data(), (std::streamsize)blob.size());
    dirs.push_back(d.string());
  }

  pl->begin_plan(&s);
  for (const std::string& d : dirs) { pl->claim(&s, d, "", "", 0); }
  // One component per phase, each deciding the phase it really runs in.
  for (int i = 0; i < n; ++i) {
    pl->decide(&s, dirs[(std::size_t)i],
               std::string(model_memory::phase_name(i)));
  }
  pl->end_plan(&s);

  // Not one of them may be called unknown.
  const bool any_unknown = ui->contains("decides unknown phase");
  if (any_unknown) {
    for (const std::string& l : ui->lines) {
      std::printf("[all-phases] %s\n", l.c_str());
    }
  }
  EXPECT_FALSE(any_unknown);
  // And each really landed in its own phase: every phase carries its own
  // 1000 bytes and nothing else, so the peak is one component, not four.
  for (int i = 0; i < n; ++i) {
    EXPECT_TRUE(mgr->phase_footprint(
                    std::string(model_memory::phase_name(i))) == 1000u);
  }
  EXPECT_TRUE(mgr->phase_peak(nullptr) == 1000u);

  fs::remove_all(root, ec);
}

// THE ANE MODULES ARE CLAIMED BY THE STAGES THAT BUILD THEM, AND ONLY THERE.
//
// A CoreML claim is the only ledger that can see a module's bytes, so a
// stage that builds one without claiming it hides memory from every peer,
// and a stage that claims one it never builds books memory nobody holds --
// both of which the plan then sizes irreversible decisions against. The
// vae-decode claim is gated on the VAE family for exactly the second
// reason: the H3 VAE's config reader accepts other families' config.json.
//
// Loads nothing. Env: VPIPE_MINIMAX_H3_TEST_MODEL_PATH (an H3 root or pack),
// optionally VPIPE_KREA2_TEST_MODEL_PATH (a model whose VAE is not H3's).
// generate-video BOOKS MiniMax-H3's ACTIVATIONS in the denoise phase --
// ~200 KB a row, which only the runtime preflight had known -- in both
// ledgers, sized at the graph's geometry; and on matrix cores with an
// int8 tier a dense checkpoint's floor carries the layout each streamed
// slot keeps beside its bf16 (h3_int8_slot_bytes_).
//
// Env: VPIPE_MINIMAX_H3_TEST_MODEL_PATH. Loads no weights.
TEST(model_memory, generate_video_books_h3_s_activations)
{
  const char* h3 = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (h3 == nullptr || *h3 == '\0') { return; }
  Session sess;
  auto* mc = sess.metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  struct Plan {
    std::size_t scratch = 0, reported = 0, floor = 0;
  };
  auto plan = [&](bool geometry, const char* tier) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(h3));
    if (geometry) {
      cfg.as_object().insert("width", FlexData::make_int(960));
      cfg.as_object().insert("height", FlexData::make_int(544));
      cfg.as_object().insert("frames", FlexData::make_int(61));
      cfg.as_object().insert("fps", FlexData::make_real(24.0));
    }
    if (tier != nullptr) {
      cfg.as_object().insert("i8_gemm", FlexData::make_bool(true));
      cfg.as_object().insert("i8_gemm_tier", FlexData::make_string(tier));
    }
    GenerateVideoStage st(&sess, "gen", std::vector<InEdge>{},
                          std::move(cfg));
    Plan p;
    for (const ResourceClaim& c : st.declare_resources()) {
      if (c.kind == model_memory::kScratchKind &&
          c.phase == model_memory::kPhaseDenoise &&
          c.key.find("-h3-dit|") != std::string::npos) {
        p.scratch = std::strtoull(
            c.key.substr(c.key.rfind('|') + 1).c_str(), nullptr, 10);
      }
      if (c.kind == model_memory::kWeightsKind && c.floor_bytes > 0) {
        p.floor = std::max(p.floor, c.floor_bytes);
      }
    }
    p.reported = st.declare_memory().scratch;
    return p;
  };
  const Plan none = plan(false, nullptr);
  const Plan base = plan(true, nullptr);
  const Plan acc = plan(true, "accurate");
  const Plan tok = plan(true, "token");
  std::printf("[model_memory] generate-video H3 denoise scratch: %zu MB "
              "(default geometry %zu MB), reported %zu MB; i8 accurate %zu MB, "
              "token %zu MB; DiT floor %zu MB, token %zu MB%s\n",
              base.scratch >> 20, none.scratch >> 20, base.reported >> 20,
              acc.scratch >> 20, tok.scratch >> 20, acc.floor >> 20,
              tok.floor >> 20, mx ? "" : " (no matrix cores)");
  // 960x544 x 61 frames is ~10k rows: over a gigabyte at ~200 KB a row.
  EXPECT_TRUE(base.scratch > (1ull << 30) && base.reported == base.scratch);
  // Without one in the graph, the checkpoint's default geometry is
  // planned (planned_geometry_), so a real bound still lands.
  EXPECT_TRUE(none.scratch > (1ull << 30));
  if (mx) {
    EXPECT_TRUE(acc.scratch > base.scratch);
    // The slot layout is sized from block 0's shapes, so a root whose
    // DiT weights live elsewhere (a config-only transformer/ beside a
    // Draw Things file) has nothing to size it from.
    if (acc.floor > (1ull << 30)) { EXPECT_TRUE(tok.floor > acc.floor); }
  } else {
    EXPECT_TRUE(acc.scratch == base.scratch && tok.floor == acc.floor);
  }
}

// A VIDEO TOKEN ATTENTION MAP IS IN THE LAUNCH PLAN, and so is Sol's or
// Spark's composition with it: the model config's `video_attention`
// (delivered before launch, as a constant) adds the map's block list and
// frame table to the denoise phase's `-h3-dit` arena, exactly; with
// `sol_attn` / `spark_attn` beside it the per-run calls' gathered
// operands and scratch take the place of the whole-sequence method's.
//
// Env: VPIPE_MINIMAX_H3_TEST_MODEL_PATH. Loads no weights.
TEST(model_memory, generate_video_books_a_video_attention_map)
{
  const char* h3 = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (h3 == nullptr || *h3 == '\0') { return; }
  Session sess;
  auto* mc = sess.metal_compute();
  const bool mx = mc != nullptr && mc->supports_matrix_cores();
  struct Plan {
    std::size_t scratch = 0;
    int rows = 0;
  };
  auto plan = [&](bool map, const char* method) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(h3));
    cfg.as_object().insert("width", FlexData::make_int(960));
    cfg.as_object().insert("height", FlexData::make_int(544));
    cfg.as_object().insert("frames", FlexData::make_int(61));
    cfg.as_object().insert("fps", FlexData::make_real(24.0));
    if (method != nullptr) {
      cfg.as_object().insert(std::string(method) + "_attn",
                             FlexData::make_bool(true));
      cfg.as_object().insert(std::string(method) + "_dense_layers",
                             FlexData::make_int(0));
    }
    if (method != nullptr && std::string(method) == "spark") {
      cfg.as_object().insert("spark_min_tokens", FlexData::make_int(0));
    }
    GenerateVideoStage st(&sess, "gen", std::vector<InEdge>{},
                          std::move(cfg));
    if (map) {
      FlexData mcfg = FlexData::make_object();
      FlexData va = FlexData::make_object();
      va.as_object().insert("chunks", FlexData::make_int(2));
      va.as_object().insert("guide", FlexData::make_int(2));
      mcfg.as_object().insert("video_attention", std::move(va));
      st.apply_constant(9, mcfg);   // model_config
    }
    Plan p;
    p.rows = st.planned_h3_rows();
    for (const ResourceClaim& c : st.declare_resources()) {
      if (c.kind == model_memory::kScratchKind &&
          c.phase == model_memory::kPhaseDenoise &&
          c.key.find("-h3-dit|") != std::string::npos) {
        p.scratch = std::strtoull(
            c.key.substr(c.key.rfind('|') + 1).c_str(), nullptr, 10);
      }
    }
    return p;
  };
  const Plan base = plan(false, nullptr), with = plan(true, nullptr);
  const Plan sol = plan(false, "sol"), sol_map = plan(true, "sol");
  const Plan spark = plan(false, "spark"), spark_map = plan(true, "spark");
  // The planned clip (the checkpoint's frame rule), the video last.
  int tpf = 0, video = 0;
  {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(h3));
    cfg.as_object().insert("width", FlexData::make_int(960));
    cfg.as_object().insert("height", FlexData::make_int(544));
    cfg.as_object().insert("frames", FlexData::make_int(61));
    cfg.as_object().insert("fps", FlexData::make_real(24.0));
    GenerateVideoStage st(&sess, "gen", std::vector<InEdge>{},
                          std::move(cfg));
    video = st.planned_h3_video_rows(&tpf);
  }
  ASSERT_TRUE(tpf == 17 * 30 && video > 0 && video % tpf == 0);
  std::vector<std::uint8_t> table;
  genai::minimax_h3::VideoAttention va;
  va.chunks = 2;
  va.guide = 2;
  std::string why;
  ASSERT_TRUE(va.expand(video / tpf, &table, &why));
  const std::size_t map_bytes =
      genai::MetalMiniMaxH3Transformer::video_map_bytes(
          base.rows, base.rows - video, tpf, table, mx);
  std::printf("[model_memory] H3 denoise scratch at %d rows: %zu MB; with a "
              "map +%zu KB (the map's %zu KB); sol %zu -> %zu MB under the "
              "map; spark %zu -> %zu MB under the map\n",
              base.rows, base.scratch >> 20,
              (with.scratch - base.scratch) >> 10, map_bytes >> 10,
              sol.scratch >> 20, sol_map.scratch >> 20, spark.scratch >> 20,
              spark_map.scratch >> 20);
  EXPECT_TRUE(base.scratch > 0 && with.rows == base.rows);
  EXPECT_TRUE(map_bytes > 0 && with.scratch == base.scratch + map_bytes);
  // The composition books its own operands and scratch beside the map's.
  EXPECT_TRUE(sol_map.scratch > with.scratch + 4 * (std::size_t)video);
  EXPECT_TRUE(spark_map.scratch > with.scratch + 4 * (std::size_t)video);
}

// MiniMax-H3's DiT asks its two memory questions of the manager and names
// no peer's directory (GenerateVideoStage::h3_stream_plan,
// ::h3_box_bounded). The geometry is a split's rank on a 64 GB box: its
// share of the DiT declared at 13 GB, the root's text encoder on disk at
// 50 GB. In a graph handed its conditioning nothing declares the
// encoder, and naming it tipped both questions on its own. Through the
// manager it counts where a stage declares it, in that stage's phase.
TEST(model_memory, h3_counts_an_encoder_only_where_a_stage_holds_it)
{
  namespace fs = std::filesystem;
  constexpr std::size_t kGB = 1ull << 30;
  const fs::path root = fs::temp_directory_path() / "vpipe-h3-peers";
  std::error_code ec;
  fs::remove_all(root, ec);
  const std::string enc = (root / "text_encoder").string();
  const std::string dit = (root / "transformer").string();
  // Laid out as a root's encoder is, where its resolver finds it. The
  // shard is SPARSE: dir_weights_bytes reads its size, and none of the
  // 50 GB is written.
  fs::create_directories(enc, ec);
  const fs::path shard = fs::path(enc) / "model.safetensors";
  { std::ofstream f(shard, std::ios::binary); }
  std::ofstream(fs::path(enc) / "config.json") << "{}";
  fs::resize_file(shard, 50 * kGB, ec);
  if (ec) {
    fs::remove_all(root, ec);
    ASSERT_TRUE(false);
    return;
  }
  ASSERT_TRUE(model_memory::dir_weights_bytes(enc) == 50 * kGB);

  RamLimit ram("65536");
  Session sess;
  auto* mgr = sess.generative_model_manager();
  if (mgr == nullptr) { fs::remove_all(root, ec); return; }
  mgr->clear_declarations();
  mgr->declare_weights(dit, 13 * kGB);

  // NO STAGE HOLDS THE ENCODER. The DiT's share alone fits: its blocks
  // are kept, and it stays between clips.
  const auto alone = GenerateVideoStage::h3_stream_plan(&sess, dit, 0);
  EXPECT_TRUE(alone.footprint == 13 * kGB);
  EXPECT_FALSE(alone.stream);
  EXPECT_FALSE(GenerateVideoStage::h3_box_bounded(&sess));
  // ...where naming the encoder, as both questions once did, tips each
  // of them: the geometry tells the two apart.
  EXPECT_TRUE(model_memory::plan_streaming(&sess, dit, enc,
                                           model_memory::kStreamHeadroom)
                  .stream);
  EXPECT_TRUE(model_memory::bounded(&sess, {enc}, model_memory::kHeadroom));

  // A STAGE HOLDS IT ALL RUN: both questions see it.
  mgr->declare_weights(enc, 50 * kGB);
  const auto held = GenerateVideoStage::h3_stream_plan(&sess, dit, 0);
  EXPECT_TRUE(held.footprint == 63 * kGB);
  EXPECT_TRUE(held.stream);
  EXPECT_TRUE(GenerateVideoStage::h3_box_bounded(&sess));

  // A STAGE HOLDS IT ONLY TO CONDITION: gone before the denoise the
  // streaming question is asked in, still in the launch's peak.
  mgr->clear_declarations();
  mgr->declare_weights(dit, 13 * kGB);
  mgr->declare_weights(enc, 50 * kGB,
                       std::string(model_memory::kPhaseCondition));
  const auto cond = GenerateVideoStage::h3_stream_plan(&sess, dit, 0);
  EXPECT_TRUE(cond.footprint == 13 * kGB);
  EXPECT_FALSE(cond.stream);
  EXPECT_TRUE(GenerateVideoStage::h3_box_bounded(&sess));
  std::printf("[model_memory] H3 at 64 GB, DiT 13 GB: encoder unheld %zu GB "
              "stream %d; held %zu GB stream %d; conditioning only %zu GB "
              "stream %d\n", alone.footprint / kGB, (int)alone.stream,
              held.footprint / kGB, (int)held.stream,
              cond.footprint / kGB, (int)cond.stream);

  mgr->note_phase_released(enc);
  mgr->clear_declarations();
  fs::remove_all(root, ec);
}

TEST(model_memory, ane_modules_are_claimed_by_the_stages_that_build_them)
{
  const char* h3 = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (h3 == nullptr || *h3 == '\0') { return; }
  Session sess;

  struct Claim {
    std::size_t bytes = 0;
    int         units = 0;
    std::string phase;
  };
  auto coreml = [](const std::vector<ResourceClaim>& cs) {
    Claim out;
    for (const ResourceClaim& c : cs) {
      if (c.kind != model_memory::kCoreMLKind) { continue; }
      const std::size_t b2 = c.key.rfind('|');
      const std::size_t b1 = c.key.rfind('|', b2 - 1);
      out.bytes = (std::size_t)std::stoull(c.key.substr(b1 + 1, b2 - b1 - 1));
      out.units += std::stoi(c.key.substr(b2 + 1));
      out.phase = c.phase;
    }
    return out;
  };
  auto cfg_of = [](const char* root, bool ane) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    if (ane) { cfg.as_object().insert("ane_ffn", FlexData::make_bool(true)); }
    return cfg;
  };

  // vae-decode over H3: one unit, sized from the VAE's own tile, in the
  // decode -- and nothing without the key.
  {
    VaeDecodeStage off(&sess, "dec", std::vector<InEdge>{},
                       cfg_of(h3, false));
    EXPECT_TRUE(coreml(off.declare_resources()).units == 0);
    VaeDecodeStage on(&sess, "dec", std::vector<InEdge>{}, cfg_of(h3, true));
    const Claim c = coreml(on.declare_resources());
    genai::MetalMiniMaxH3VideoVae::Config vc;
    std::string err;
    const bool have = genai::MetalMiniMaxH3VideoVae::config_from_json(
        genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(h3), vc, &err);
    std::printf("[model_memory] vae-decode ANE claim: %d unit(s) x %zu MB "
                "in '%s'\n", c.units, c.bytes >> 20, c.phase.c_str());
    EXPECT_TRUE(have);
    EXPECT_TRUE(c.units == 1);
    EXPECT_TRUE(c.phase == model_memory::kPhaseDecode);
    EXPECT_TRUE(have && c.bytes ==
                genai::MetalMiniMaxH3VideoVae::ane_runtime_bytes(vc));
  }
  // generate-video over H3: one unit in the denoise.
  {
    GenerateVideoStage off(&sess, "gen", std::vector<InEdge>{},
                           cfg_of(h3, false));
    EXPECT_TRUE(coreml(off.declare_resources()).units == 0);
    GenerateVideoStage on(&sess, "gen", std::vector<InEdge>{},
                          cfg_of(h3, true));
    const Claim c = coreml(on.declare_resources());
    std::printf("[model_memory] generate-video ANE claim: %d unit(s) x %zu "
                "MB in '%s'\n", c.units, c.bytes >> 20, c.phase.c_str());
    EXPECT_TRUE(c.units == 1);
    EXPECT_TRUE(c.phase == model_memory::kPhaseDenoise);
    const genai::MetalMiniMaxH3Transformer::Config tc;
    const std::size_t slots =
        3ull * (std::size_t)tc.hidden * (std::size_t)tc.ffn * 2ull;
    EXPECT_TRUE(c.bytes > slots);
  }
  // vae-decode over a VAE that is not H3's claims nothing, key or not.
  if (const char* k = std::getenv("VPIPE_KREA2_TEST_MODEL_PATH")) {
    if (*k != '\0') {
      VaeDecodeStage on(&sess, "dec", std::vector<InEdge>{}, cfg_of(k, true));
      EXPECT_TRUE(coreml(on.declare_resources()).units == 0);
    }
  }
}

// THE GRAPH OF A REPORT, planned as the runtime plans it: MiniMax-H3
// Ref2VA at 896x832 with ane_ffn + ane_qkv on a 16 GB box
// (VPIPE_RAM_LIMIT_MB). Since the denoise booked the DiT's activations
// (3.5-3.8 GB there) the video VAE -- counted through the denoise though
// video-ref-encoder drops it after the condition and vae-decode loads it
// at its first latent -- left the ANE module no room: "granted 0 of 1",
// where the release before had run it on a 16 GB M4 Mac mini. With the
// encoder letting go, the denoise must carry neither it nor the VAE (the
// difference against the encoder KEPT is exactly the two), the decode
// must still carry the VAE, and the module is granted. Env:
// VPIPE_MINIMAX_H3_TEST_MODEL_PATH (a repo holding Ref2VA/, or the
// partition itself) and / or VPIPE_MINIMAX_H3_REPACK_PATH (Comfy-Org's
// single-file repack -- the report's layout: there the plan before this
// granted 0, denoise 12460 MB against 7493); configs and sizes only,
// nothing loads.
TEST(model_memory, h3_ref2va_leaves_the_denoise_room_for_its_ane_module)
{
  namespace fs = std::filesystem;
  auto plan_on_16gb = [&](const std::string& root) {
    Session sess;
    auto* mgr = sess.generative_model_manager();
    if (mgr == nullptr) { return; }
    ::setenv("VPIPE_RAM_LIMIT_MB", "16384", 1);

    using KV = std::vector<std::pair<std::string, FlexData>>;
    auto cfg = [&](const KV& kv) {
      FlexData c = FlexData::make_object();
      c.as_object().insert("hf_dir", FlexData::make_string(root));
      for (const auto& [k, v] : kv) { c.as_object().insert(k, v); }
      return c;
    };
    // What PipelineRuntime does: every planner bracketed, every claim
    // delivered, then every decision. Returns {denoise, decode}.
    auto plan = [&](const std::vector<Stage*>& stages) {
      const auto planners = ResourcePlannerRegistry::get().all();
      for (ResourcePlanner* p : planners) { p->begin_plan(&sess); }
      for (Stage* st : stages) {
        for (const ResourceClaim& c : st->declare_resources()) {
          ResourcePlanner* p = ResourcePlannerRegistry::get().find(c.kind);
          if (c.key.empty() || p == nullptr) { continue; }
          DeliveringResourceClaim delivering(c);
          p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
        }
      }
      for (Stage* st : stages) {
        for (const ResourceClaim& c : st->decide_resources()) {
          ResourcePlanner* p = ResourcePlannerRegistry::get().find(c.kind);
          if (c.key.empty() || p == nullptr) { continue; }
          p->decide(&sess, c.key, c.phase);
        }
      }
      for (ResourcePlanner* p : planners) { p->end_plan(&sess); }
      std::vector<std::pair<std::string, std::size_t>> by;
      mgr->phase_peak(&by);
      std::size_t den = 0, dec = 0;
      for (const auto& [ph, b] : by) {
        if (ph == model_memory::kPhaseDenoise) { den = b; }
        if (ph == model_memory::kPhaseDecode) { dec = b; }
      }
      return std::pair<std::size_t, std::size_t>{den, dec};
    };
    struct Run {
      std::size_t den = 0, dec = 0, unit = 0;
      int granted = -1;
    };
    auto run = [&](const char* unload) {
      ModelSelectStage sel(&sess, "sel", std::vector<InEdge>{}, cfg({}));
      VideoRefEncoderStage enc(
          &sess, "enc", std::vector<InEdge>{},
          cfg({{"frames", FlexData::make_int(121)},
               {"unload_when_idle", FlexData::make_string(unload)}}));
      GenerateVideoStage gen(
          &sess, "gen", std::vector<InEdge>{},
          cfg({{"width", FlexData::make_int(896)},
               {"height", FlexData::make_int(832)},
               {"frames", FlexData::make_int(121)},
               {"fps", FlexData::make_real(24.0)},
               {"ane_ffn", FlexData::make_bool(true)},
               {"ane_qkv", FlexData::make_bool(true)}}));
      // A model-select on the model iport, as every shipped graph has: the
      // VAE then loads at the first latent.
      VaeDecodeStage dec(&sess, "dec",
                         std::vector<InEdge>{{nullptr, 0}, {&sel, 0}}, cfg({}));
      AudioVaeDecodeStage adec(&sess, "adec", std::vector<InEdge>{}, cfg({}));
      Run r;
      std::tie(r.den, r.dec) = plan({&sel, &enc, &gen, &dec, &adec});
      for (const ResourceClaim& c : gen.declare_resources()) {
        int units = 0;
        if (model_memory::parse_coreml_claim(c, nullptr, &r.unit, &units)) {
          break;
        }
      }
      if (r.unit > 0) {
        r.granted = model_memory::coreml_grant(&sess, "ane-ffn/gen", r.unit, 1);
      }
      return r;
    };
    const Run rel = run("auto");
    const Run keep = run("keep");
    ::unsetenv("VPIPE_RAM_LIMIT_MB");

    const std::string enc_dir =
        genai::MiniMaxH3TextEncoder::resolve_encoder_dir(root);
    const std::size_t enc_floor =
        genai::MiniMaxH3TextEncoder::streaming_floor_bytes(enc_dir);
    // The VAE at what its holders hold: video-ref-encoder its encoder
    // half, vae-decode its decoder half -- each half loads at its first
    // use -- and the manager keeps one figure a checkpoint, the larger.
    using Half = genai::MetalMiniMaxH3VideoVae::Half;
    const std::string vdir =
        genai::MetalMiniMaxH3VideoVae::resolve_vae_dir(root);
    const std::size_t vae = std::max(
        genai::MetalMiniMaxH3VideoVae::held_bytes(vdir, Half::kEncoder),
        genai::MetalMiniMaxH3VideoVae::held_bytes(vdir, Half::kDecoder));
    std::printf("[model_memory] H3 Ref2VA at 16 GB: denoise %zu MB (encoder "
                "kept %zu MB), decode %zu MB; VAE %zu MB, encoder floor %zu "
                "MB; ANE module %zu MB granted %d (encoder kept: %d)\n",
                rel.den >> 20, keep.den >> 20, rel.dec >> 20, vae >> 20,
                enc_floor >> 20, rel.unit >> 20, rel.granted, keep.granted);
    EXPECT_TRUE(vae > 0 && enc_floor > 0 && rel.unit > 0);
    // The grant is booked into the denoise too (end_plan's `coreml:`
    // scratch), so it is taken back out before the weights are compared.
    EXPECT_TRUE(rel.granted == 1 && keep.granted == 0);
    EXPECT_TRUE(keep.den + rel.unit == rel.den + enc_floor + vae);
    // The decode holds the VAE either way; kept, the encoder as well.
    EXPECT_TRUE(rel.dec >= vae && keep.dec == rel.dec + enc_floor);
  };
  if (const char* h3 = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
      h3 != nullptr && *h3 != '\0') {
    std::string root = h3;
    if (fs::exists(fs::path(h3) / "Ref2VA" / "video_vae")) {
      root = (fs::path(h3) / "Ref2VA").string();
    }
    if (fs::exists(fs::path(root) / "video_vae")) {
      plan_on_16gb(root);
    }
  }
  if (const char* r = std::getenv("VPIPE_MINIMAX_H3_REPACK_PATH");
      r != nullptr && *r != '\0') {
    plan_on_16gb(r);
  }
}

// A LANGUAGE-MODEL stage's claims, one rule for text-chat, visual-qa and
// realtime-vqa (model_memory::lm_claims): a Mixture-of-Experts model held
// at its streamable floor (Qwen3.8-Flash-Next: the rest of the model and a
// layer of experts, its n-gram table no part of it), a dense one whole,
// and a Qwen vision tower's scratch at the largest picture it admits --
// ~5 GB at the 16.7 MP a Qwen3-VL repo states -- or at a live frame's
// budget, or not at all. Env: VPIPE_QWEN4_EXP_TEST_MODEL_PATH and / or
// VPIPE_QWEN35_TEST_MODEL_PATH (their configs only; nothing loads).
TEST(model_memory, a_language_model_claims_its_floor_and_its_tower)
{
  const char* dirs[] = {std::getenv("VPIPE_QWEN4_EXP_TEST_MODEL_PATH"),
                        std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH")};
  Session sess;
  // the scratch claims whose label starts `prefix`
  auto scratch = [](const std::vector<ResourceClaim>& cs,
                    const std::string& prefix = "vision:") {
    std::size_t b = 0;
    for (const auto& c : cs) {
      if (c.kind != model_memory::kScratchKind ||
          c.key.rfind(prefix, 0) != 0) {
        continue;
      }
      const std::size_t bar = c.key.rfind('|');
      if (bar != std::string::npos) {
        b += (std::size_t)std::stoull(c.key.substr(bar + 1));
      }
    }
    return b;
  };
  genai::LmRunShape run;
  run.page_tokens = 512;
  run.max_pages = 64;
  run.kv_tokens = 512 * 64;
  for (int i = 0; i < 2; ++i) {
    if (dirs[i] == nullptr) { continue; }
    const std::string d = dirs[i];
    const auto all = model_memory::lm_claims(&sess, d, "t", run);
    const auto frame =
        model_memory::lm_claims(&sess, d, "t", run, 28LL * 28 * 1280);
    const auto none = model_memory::lm_claims(&sess, d, "t", run, -1);
    // what it runs in: one claim, per checkpoint, at the family's figure
    const std::size_t want = genai::lm_run_bytes(&sess, d, run);
    std::printf("[lm-claims] %s: runs in %zu MB at a 32K-token pool\n",
                d.c_str(), want >> 20);
    EXPECT_TRUE(want > ((std::size_t)64 << 20));
    EXPECT_TRUE(scratch(all, "lm:") == want &&
                scratch(none, "lm:") == want);
    ASSERT_TRUE(!all.empty() && all[0].kind == model_memory::kWeightsKind);
    if (all.empty()) { continue; }
    const std::size_t disk = model_memory::dir_weights_bytes(d);
    std::printf("[lm-claims] %s: weights %zu MB, floor %zu MB; vision "
                "scratch %zu MB (largest picture), %zu MB (~1 MP frame)\n",
                d.c_str(), disk >> 20, all[0].floor_bytes >> 20,
                scratch(all) >> 20, scratch(frame) >> 20);
    EXPECT_TRUE(scratch(none) == 0);
    EXPECT_TRUE(scratch(frame) > 0 && scratch(frame) < scratch(all));
    if (i == 0) {
      // Flash-Next: streamable, under a tenth of its 128 GB; a 16.7 MP
      // picture's tower (27 x 1152) ~5 GB.
      EXPECT_TRUE(all[0].floor_bytes > 0 && all[0].floor_bytes < disk / 10);
      EXPECT_TRUE(scratch(all) > ((std::size_t)4 << 30) &&
                  scratch(all) < ((std::size_t)6 << 30));
    } else {
      EXPECT_TRUE(all[0].floor_bytes == 0);   // dense: held whole
    }
  }
}

