// Does a streaming image DiT declare a floor the RESOURCE PHASE can see?
//
// There are two ledgers and they take the same number for different
// purposes. StageMemory::hold(source, preload, floor) is what a run
// REPORTS; ResourceClaim::floor_bytes is what phase_footprint_floor()
// and phase_peak() read, and those are the only place a graph is turned
// away. A DiT claimed without one is judged at its full on-disk size
// however carefully the plan describes its floor.
//
// Gated on VPIPE_FLUX2_TEST_MODEL_PATH because it needs a real
// checkpoint's tensor table, but nothing here is FLUX.2-specific: point
// it at any generate-image family and the same assertions hold. It
// loads no weights.
//
// Env: VPIPE_FLUX2_TEST_MODEL_PATH = an image model root (a directory
// holding transformer/).

#include "minitest.h"

// MiniMax-H3 is a VIDEO family and this file is the image plan's, but the
// ANE claim is one contract and it broke the same way in both: the qkv
// tier's module booked at zero. The arithmetic for both lives beside the
// image family's here rather than in the H3 suite, whose tests are gated
// on a 33B checkpoint and skip on most boxes -- which is how the gap
// survived in the first place.
#include "generative-models/minimax-h3/metal-minimax-h3-transformer.h"
#include "generative-models/flux3/metal-flux3-transformer.h"
#include "generative-models/ideogram46/metal-ideogram46-transformer.h"
#include "generative-models/shared/metal-sage-attention.h"
#include "generative-models/shared/metal-sol-attention.h"
#include <iterator>
#include "pipeline/resource-plan.h"
#include "generative-models/generative-model-manager.h"

#include "common/flex-data.h"
#include "common/session.h"
#include "pipeline/pipeline.h"
#include "generative-models/image-model-registry.h"
#include "generative-models/vosr/metal-vosr-transformer.h"
#include "stages/generate-image-stage.h"
#include "stages/model-memory.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vpipe;

// THE DiT'S STREAMING FLOOR HAS TO REACH THE LEDGER THAT REFUSES.
//
// There are two, and they take the same number for different purposes.
// declare_memory()'s floor is what a run REPORTS. The floor on a
// ResourceClaim is what phase_footprint_floor() and phase_peak() read,
// and those are the only place a graph is turned away. A DiT claimed
// without one is judged at its full on-disk size -- so "everything
// streamable at its floor" reads identically to "everything preloaded",
// and a 17 GB checkpoint that runs on a couple of blocks is weighed as
// 17 GB against the box.
//
// Both are asserted here, and asserted EQUAL, because two ledgers fed
// from two copies of a block-stem list is exactly how they drift.
// Neither loads anything: both are answered from the tensor table.
TEST(image_memory_plan, the_dit_is_claimed_at_its_streaming_floor)
{
  const char* root = std::getenv("VPIPE_FLUX2_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  Session sess;
  namespace fs = std::filesystem;
  const std::string dit = (fs::path(root) / "transformer").string();
  const std::size_t whole = model_memory::dir_weights_bytes(dit);
  if (whole == 0) { return; }

  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert("hf_dir", FlexData::make_string(root));
  GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                           std::move(cfg));
  ASSERT_TRUE(stage.config_error().empty());

  std::size_t claim_floor = 0;
  bool found = false;
  for (const ResourceClaim& c : stage.declare_resources()) {
    if (c.key == dit) { claim_floor = c.floor_bytes; found = true; }
  }
  ASSERT_TRUE(found);
  std::printf("[image_memory_plan] DiT %zu MB on disk, claimed floor %zu MB\n",
              whole >> 20, claim_floor >> 20);
  // A floor of zero is not "unknown" to the planner -- it is "this
  // cannot be reduced", which is the whole bug.
  EXPECT_TRUE(claim_floor > 0);
  EXPECT_TRUE(claim_floor < whole);

  std::size_t plan_floor = 0;
  for (const auto& h : stage.declare_memory().holdings) {
    if (h.source == dit) { plan_floor = h.floor; }
  }
  EXPECT_TRUE(plan_floor == claim_floor);
}

// THE INT8 LAYOUTS ARE BOOKED. On the fast and token tiers a w4 pack's
// block projections are either HELD at int8 -- twice their bytes, where
// the box has room (the engine's call at load) -- or kept as stored and
// converted, before each GEMM, into one int8 scratch the size of the
// largest -- memory the pack's bytes on disk do not show either way, so
// a plan that booked only those would admit a DiT holding more than it
// said. Booked: the held layout in the preload figure (a preloaded
// model may hold it), the scratch in the floor (a streamed one converts
// per GEMM), and the two ledgers' floors equal. Only where the tiers
// engage: the accurate tier and a box without matrix cores book the
// bytes on disk.
//
// Env: any of VPIPE_{Z_IMAGE,QWEN_IMAGE21,KREA2,FLUX2,MOSS_IMAGE}
// _MIXED_DIT -- a mixed (or w4) pack's transformer/, whose parent is the
// root model-quantize wrote. Loads no weights.
TEST(image_memory_plan, the_int8_tiers_book_a_w4_pack_s_scratch)
{
  namespace fs = std::filesystem;
  Session sess;
  auto* mc = sess.metal_compute();
  const bool engages = mc != nullptr && mc->supports_matrix_cores();
  int ran = 0;
  for (const char* var :
       {"VPIPE_Z_IMAGE_MIXED_DIT", "VPIPE_QWEN_IMAGE21_MIXED_DIT",
        "VPIPE_KREA2_MIXED_DIT", "VPIPE_FLUX2_MIXED_DIT",
        "VPIPE_MOSS_IMAGE_MIXED_DIT"}) {
    const char* e = std::getenv(var);
    if (e == nullptr || *e == '\0') { continue; }
    const std::string dit = fs::path(e).lexically_normal().string();
    const std::string root = fs::path(dit).parent_path().string();
    struct Plan {
      std::size_t preload = 0, floor = 0, claim = 0, scratch = 0;
    };
    auto plan = [&](const char* tier) {
      FlexData cfg = FlexData::make_object();
      cfg.as_object().insert("hf_dir", FlexData::make_string(root));
      cfg.as_object().insert("i8_gemm", FlexData::make_bool(tier != nullptr));
      if (tier != nullptr) {
        cfg.as_object().insert("i8_gemm_tier", FlexData::make_string(tier));
      }
      // A picture to size the activations at: without one the denoise
      // books only the presence marker.
      cfg.as_object().insert("width", FlexData::make_int(1024));
      cfg.as_object().insert("height", FlexData::make_int(1024));
      GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                               std::move(cfg));
      Plan p;
      for (const ResourceClaim& c : stage.declare_resources()) {
        if (fs::path(c.key).lexically_normal() == fs::path(dit)) {
          p.claim = c.floor_bytes;
        }
        // The DiT's activations, "<family>-dit:<id>|<bytes>": where the
        // int8 context's scratch -- a w4 pack's per-GEMM conversion
        // among it -- is booked.
        if (c.kind == model_memory::kScratchKind &&
            c.phase == model_memory::kPhaseDenoise &&
            c.key.find("-dit:t2i|") != std::string::npos) {
          p.scratch = std::strtoull(
              c.key.substr(c.key.rfind('|') + 1).c_str(), nullptr, 10);
        }
      }
      for (const auto& h : stage.declare_memory().holdings) {
        if (fs::path(h.source).lexically_normal() == fs::path(dit)) {
          p.preload = h.preload;
          p.floor = h.floor;
        }
      }
      return p;
    };
    const Plan acc = plan("accurate"), tok = plan("token"),
               fast = plan("fast"), none = plan(nullptr);
    std::printf("[image_memory_plan] %s: preload %zu -> %zu MB, floor %zu "
                "MB, denoise scratch %zu (no i8) / %zu (accurate) / %zu MB "
                "(token)%s\n",
                var, acc.preload >> 20, tok.preload >> 20, acc.floor >> 20,
                none.scratch >> 20, acc.scratch >> 20, tok.scratch >> 20,
                engages ? "" : " (no matrix cores: not engaged)");
    ASSERT_TRUE(acc.preload > 0 && acc.floor > 0);
    EXPECT_TRUE(acc.claim == acc.floor && tok.claim == tok.floor);
    EXPECT_TRUE(fast.preload == tok.preload && fast.floor == tok.floor);
    // The floor is the weights' alone on every tier: the conversion
    // scratch is the forward's, booked with its activations.
    EXPECT_TRUE(tok.floor == acc.floor);
    if (engages) {
      // The held layout (every w4 projection again) over the preload; the
      // int8 context, w4 conversion scratch included, in the denoise.
      EXPECT_TRUE(tok.preload > acc.preload);
      EXPECT_TRUE(none.scratch > 0 && tok.scratch > none.scratch &&
                  acc.scratch > none.scratch);
    } else {
      EXPECT_TRUE(tok.preload == acc.preload);
      EXPECT_TRUE(tok.scratch == none.scratch);
    }
    ++ran;
  }
  if (ran == 0) {
    std::printf("[image_memory_plan] no *_MIXED_DIT set, skipped\n");
  }
}

// A DENSE checkpoint STREAMED on the int8 layouts keeps, in each slot,
// its bf16 source as the refill target AND the layout quantized from it,
// so the floor -- trunk plus slot pairs -- carries that layout too
// (int8_slot_bytes_). On matrix cores the token tier's floor sits above
// the accurate tier's by it, and by much less than the preload; where the
// tiers do not engage the two floors are one.
//
// Env: any of VPIPE_{QWEN_IMAGE21,KREA2,Z_IMAGE,FLUX2,MOSS_IMAGE}
// _TEST_MODEL_PATH -- a release root (bf16 or F32 DiT). Loads no weights.
TEST(image_memory_plan, a_dense_checkpoint_s_slots_book_their_int8_layout)
{
  namespace fs = std::filesystem;
  Session sess;
  auto* mc = sess.metal_compute();
  const bool engages = mc != nullptr && mc->supports_matrix_cores();
  int ran = 0;
  for (const char* var :
       {"VPIPE_QWEN_IMAGE21_TEST_MODEL_PATH", "VPIPE_KREA2_TEST_MODEL_PATH",
        "VPIPE_Z_IMAGE_TEST_MODEL_PATH", "VPIPE_FLUX2_TEST_MODEL_PATH",
        "VPIPE_MOSS_IMAGE_TEST_MODEL_PATH"}) {
    const char* e = std::getenv(var);
    if (e == nullptr || *e == '\0') { continue; }
    const std::string root = fs::path(e).lexically_normal().string();
    const std::string dit = (fs::path(root) / "transformer").string();
    auto floor_of = [&](const char* tier, std::size_t* preload) {
      FlexData cfg = FlexData::make_object();
      cfg.as_object().insert("hf_dir", FlexData::make_string(root));
      cfg.as_object().insert("i8_gemm", FlexData::make_bool(true));
      cfg.as_object().insert("i8_gemm_tier", FlexData::make_string(tier));
      GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                               std::move(cfg));
      std::size_t floor = 0;
      for (const ResourceClaim& c : stage.declare_resources()) {
        if (fs::path(c.key).lexically_normal() == fs::path(dit)) {
          floor = c.floor_bytes;
        }
      }
      for (const auto& h : stage.declare_memory().holdings) {
        if (fs::path(h.source).lexically_normal() == fs::path(dit)) {
          *preload = h.preload;
        }
      }
      return floor;
    };
    std::size_t pre = 0, pre_tok = 0;
    const std::size_t acc = floor_of("accurate", &pre);
    const std::size_t tok = floor_of("token", &pre_tok);
    std::printf("[image_memory_plan] %s: floor %zu MB accurate, %zu MB "
                "token (preload %zu MB)%s\n", var, acc >> 20, tok >> 20,
                pre >> 20, engages ? "" : " (no matrix cores: not engaged)");
    ASSERT_TRUE(acc > 0 && pre > acc);
    if (engages) {
      EXPECT_TRUE(tok > acc && tok - acc < pre / 4);
    } else {
      EXPECT_TRUE(tok == acc);
    }
    ++ran;
  }
  if (ran == 0) {
    std::printf("[image_memory_plan] no *_TEST_MODEL_PATH set, skipped\n");
  }
}

// The ANE tier's memory is CoreML's, so the only thing that can keep it
// honest is the claim. Two halves, and both have to hold: the stage
// claims when the tier is on, and does NOT when it is off -- a claim for
// bytes nothing allocates is the same lie pointing the other way.
TEST(image_memory_plan, the_ane_tier_claims_coreml_residency)
{
  const char* root = std::getenv("VPIPE_KREA2_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  Session sess;

  auto claims_of = [&](bool ane) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    if (ane) {
      cfg.as_object().insert("ane_ffn", FlexData::make_bool(true));
    }
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    std::size_t bytes = 0;
    int units = 0;
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.kind != model_memory::kCoreMLKind) { continue; }
      // "<label>|<unit_bytes>|<units>"
      const std::size_t b2 = c.key.rfind('|');
      const std::size_t b1 = c.key.rfind('|', b2 - 1);
      bytes = (std::size_t)std::stoull(c.key.substr(b1 + 1, b2 - b1 - 1));
      units = std::stoi(c.key.substr(b2 + 1));
      // Charged to the denoise: the modules go when the DiT does, so a
      // claim held through the decode would put them in a moment they
      // are not in.
      EXPECT_TRUE(c.phase == model_memory::kPhaseDenoise);
    }
    return std::make_pair(bytes, units);
  };

  const auto off = claims_of(false);
  EXPECT_TRUE(off.second == 0);

  const auto on = claims_of(true);
  std::printf("[image_memory_plan] ANE claim: %d unit(s) x %zu MB\n",
              on.second, on.first >> 20);
  // ONE unit: the feed-forward runs on a single shared runtime-weight
  // module, so its cost does not scale with the number of blocks.
  EXPECT_TRUE(on.second == 1);
  const genai::MetalKrea2Transformer::Config kc;
  EXPECT_TRUE(on.first ==
              genai::MetalKrea2Transformer::ane_runtime_bytes(
                  kc, genai::MetalKrea2Transformer::ane_plan_seq(0, 0)));
  // At least the IOSurface weight slots themselves, which hold a full
  // fp16 copy of one block's feed-forward.
  const std::size_t slots =
      3ull * (std::size_t)kc.hidden * (std::size_t)kc.ffn * 2ull;
  EXPECT_TRUE(on.first > slots);
}

// THE ARITHMETIC, with no checkpoint in sight.
//
// ane_runtime_bytes() is static and takes a Config, so the accounting
// can be checked on any box -- which matters here more than usual: the
// stage-level test below needs a Krea-2 checkpoint and skips without
// one, and this bug (the qkv module booked at zero) survived precisely
// because nothing exercised the path. A test that runs everywhere is
// what keeps it fixed.
TEST(image_memory_plan, ane_runtime_bytes_counts_both_modules) {
  // The env form ORs into the booking and would make both arms equal.
  if (std::getenv("VPIPE_KREA2_ANE_QKV") != nullptr) { return; }
  namespace k = genai;
  k::MetalKrea2Transformer::Config ff;
  k::MetalKrea2Transformer::Config both;
  both.ane_qkv = true;
  const int seq = k::MetalKrea2Transformer::ane_plan_seq(0, 0);
  const std::size_t a = k::MetalKrea2Transformer::ane_runtime_bytes(ff, seq);
  const std::size_t b = k::MetalKrea2Transformer::ane_runtime_bytes(both, seq);
  std::printf("[image_memory_plan] krea2 ane bytes: ff %zu MB, ff+qkv %zu MB\n",
              a >> 20, b >> 20);
  EXPECT_TRUE(a > 0);
  // The qkv module is not free, and before this it was booked as if it
  // were: the two figures were identical.
  EXPECT_TRUE(b > a);

  // MiniMax-H3 had the same gap, and from the same cause -- the video
  // preflight charged for the qkv tier while the CLAIM did not, so the
  // gate refused against memory the plan had never granted.
  k::MetalMiniMaxH3Transformer::Config h3ff;
  k::MetalMiniMaxH3Transformer::Config h3both;
  h3both.ane_qkv = true;
  if (std::getenv("VPIPE_H3_ANE_QKV") == nullptr) {
    const std::size_t c =
        k::MetalMiniMaxH3Transformer::ane_runtime_bytes(h3ff, 19456);
    const std::size_t d =
        k::MetalMiniMaxH3Transformer::ane_runtime_bytes(h3both, 19456);
    std::printf("[image_memory_plan] h3 ane bytes: ff %zu MB, ff+qkv %zu MB\n",
                c >> 20, d >> 20);
    EXPECT_TRUE(c > 0);
    EXPECT_TRUE(d > c);
  }
}

// `ane_qkv` is a SECOND module, and the claim has to say so.
//
// It did not. ane_runtime_bytes() booked the feed-forward alone, so a
// graph that turned the qkv tier on allocated a module no ledger knew
// about -- on a box where the plan had already promised that memory to
// something else. The tier was reachable only through
// VPIPE_KREA2_ANE_QKV at the time, which is why it went unnoticed: no
// pipeline spec could ask for it, so nothing exercised the path.
TEST(image_memory_plan, ane_qkv_is_claimed_beside_the_feed_forward) {
  const char* root = std::getenv("VPIPE_KREA2_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  // The env form ORs into the booking, so it would make the two arms
  // below identical and the test vacuous rather than failing.
  if (std::getenv("VPIPE_KREA2_ANE_QKV") != nullptr) { return; }
  Session sess;

  auto claim_bytes = [&](bool qkv) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    cfg.as_object().insert("ane_ffn", FlexData::make_bool(true));
    if (qkv) { cfg.as_object().insert("ane_qkv", FlexData::make_bool(true)); }
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    std::size_t bytes = 0;
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.kind != model_memory::kCoreMLKind) { continue; }
      const std::size_t b2 = c.key.rfind('|');
      const std::size_t b1 = c.key.rfind('|', b2 - 1);
      bytes = (std::size_t)std::stoull(c.key.substr(b1 + 1, b2 - b1 - 1));
    }
    return bytes;
  };

  const std::size_t ff_only  = claim_bytes(false);
  const std::size_t with_qkv = claim_bytes(true);
  std::printf("[image_memory_plan] ANE claim: ff %zu MB, ff+qkv %zu MB\n",
              ff_only >> 20, with_qkv >> 20);
  // STRICTLY more, which is the whole point: the qkv module's weight
  // slots and staging are not free, and a claim that did not grow is a
  // claim that is not covering them.
  EXPECT_TRUE(ff_only > 0);
  EXPECT_TRUE(with_qkv > ff_only);

  // And exactly what the family will build, so the plan grants the same
  // shape the model allocates.
  genai::MetalKrea2Transformer::Config kq;
  kq.ane_qkv = true;
  EXPECT_TRUE(with_qkv ==
              genai::MetalKrea2Transformer::ane_runtime_bytes(
                  kq, genai::MetalKrea2Transformer::ane_plan_seq(0, 0)));
}

// A QUANTIZED checkpoint claims the ANE module exactly as a dense one does:
// its feed-forward is dequantized into the module's fp16 inputs per block,
// so the module costs the same. Built as a copy of the real checkpoint's
// layout that differs only in transformer/config.json carrying a
// quantization block -- what the loader keys on -- so the claim is checked
// against the same geometry either way.
TEST(image_memory_plan, a_quantized_checkpoint_claims_the_ane_module)
{
  const char* root = std::getenv("VPIPE_KREA2_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  namespace fs = std::filesystem;
  const fs::path src(root);
  const fs::path q = fs::temp_directory_path() / "vpipe-krea2-quantized-plan";
  std::error_code ec;
  fs::remove_all(q, ec);
  fs::create_directories(q / "transformer", ec);
  for (const auto& e : fs::directory_iterator(src, ec)) {
    if (e.path().filename() == "transformer") { continue; }
    fs::create_symlink(e.path(), q / e.path().filename(), ec);
  }
  for (const auto& e : fs::directory_iterator(src / "transformer", ec)) {
    if (e.path().filename() == "config.json") { continue; }
    fs::create_symlink(e.path(), q / "transformer" / e.path().filename(), ec);
  }
  {
    std::ifstream in(src / "transformer" / "config.json");
    std::string j((std::istreambuf_iterator<char>(in)),
                  std::istreambuf_iterator<char>());
    const std::size_t brace = j.find('{');
    ASSERT_TRUE(brace != std::string::npos);
    j.insert(brace + 1,
             "\n  \"quantization\": {\"bits\": 4, \"group_size\": 64},");
    std::ofstream out(q / "transformer" / "config.json");
    out << j;
  }

  Session sess;
  auto ane_units = [&](const std::string& r) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(r));
    cfg.as_object().insert("ane_ffn", FlexData::make_bool(true));
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    int n = 0;
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.kind == model_memory::kCoreMLKind) { ++n; }
    }
    return n;
  };
  EXPECT_TRUE(ane_units(src.string()) == 1);
  EXPECT_TRUE(ane_units(q.string()) == 1);
  fs::remove_all(q, ec);
}

namespace {

// A real safetensors file of F32 zeros: an 8-byte little-endian header
// length, the JSON table, the data. Enough for the tensor table the
// planner reads, and nothing is ever loaded from it.
void
write_safetensors_(const std::filesystem::path& p,
                   const std::vector<std::pair<std::string, std::size_t>>& t)
{
  std::string hdr = "{";
  std::size_t off = 0;
  for (std::size_t i = 0; i < t.size(); ++i) {
    if (i != 0) { hdr += ","; }
    hdr += "\"" + t[i].first + "\":{\"dtype\":\"F32\",\"shape\":[" +
           std::to_string(t[i].second) + "],\"data_offsets\":[" +
           std::to_string(off * 4) + "," +
           std::to_string((off + t[i].second) * 4) + "]}";
    off += t[i].second;
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) { hdr += ' '; }
  std::ofstream f(p, std::ios::binary);
  const std::uint64_t len = hdr.size();
  f.write(reinterpret_cast<const char*>(&len), sizeof(len));
  f.write(hdr.data(), (std::streamsize)hdr.size());
  const std::vector<float> zeros(off, 0.0f);
  f.write(reinterpret_cast<const char*>(zeros.data()),
          (std::streamsize)(zeros.size() * sizeof(float)));
}

}  // namespace

// VOSR IS NOT CLAIMED STREAMABLE, because it cannot stream.
//
// Its checkpoint names its blocks `blocks.N.`, which the image stage's
// single-stack stem matches, so a floor measured from the names says
// "trunk plus two blocks" -- 417 MB for VOSR 2.0 -- while
// MetalVosrTransformer copies all 36 blocks in, ~2659 MB. A floor is a
// promise, and that one would admit graphs the box could not hold. The
// published `ema_model.safetensors` escaped by accident (the directory
// opens nothing, so the floor measured 0 -- see the real-checkpoint arm
// below); a checkpoint named `model.safetensors`, which the loader also
// accepts, did not. Both ledgers must read "cannot be reduced": a claim
// floor of zero and a holding floor of zero, the holding at full size.
//
// No model needed: a two-block VOSR-shaped root in a temp directory is
// enough, and the test first proves the stem WOULD have matched it.
TEST(image_memory_plan, vosr_is_not_claimed_streamable)
{
  namespace fs = std::filesystem;
  const fs::path root = fs::temp_directory_path() / "vpipe-vosr-floor";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root / "checkpoints", ec);
  {
    std::ofstream a(root / "args.json");
    a << "{\"ae_type\": \"qwen\", \"distill_type\": \"onestep\"}";
  }
  // Named model.safetensors so the tensor table opens: open_model() does
  // not open a directory holding only a freely-named file (the published
  // `ema_model.safetensors`), which is why the real checkpoint measures a
  // floor of 0 today by accident rather than by declaration.
  write_safetensors_(root / "checkpoints" / "model.safetensors",
                     {{"blocks.0.attn.weight", 4096},
                      {"blocks.1.attn.weight", 4096},
                      {"x_embedder.weight", 1024}});
  const std::string dit = (root / "checkpoints").string();
  const std::size_t whole = model_memory::dir_weights_bytes(dit);
  ASSERT_TRUE(whole > 0);
  // Not vacuous: measured by names alone, this checkpoint has a floor.
  const std::vector<std::string_view> stems = {"blocks."};
  EXPECT_TRUE(model_memory::streaming_floor_bytes(dit, stems) > 0);

  Session sess;
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert("hf_dir", FlexData::make_string(root.string()));
  GenerateImageStage stage(&sess, "restore", std::vector<InEdge>{},
                           std::move(cfg));

  bool claimed = false;
  std::size_t claim_floor = 1;
  for (const ResourceClaim& c : stage.declare_resources()) {
    if (c.key == dit) { claimed = true; claim_floor = c.floor_bytes; }
  }
  EXPECT_TRUE(claimed);
  EXPECT_TRUE(claim_floor == 0);

  bool held = false;
  std::size_t plan_floor = 1, plan_preload = 0;
  for (const auto& h : stage.declare_memory().holdings) {
    if (h.source == dit) {
      held = true;
      plan_floor = h.floor;
      plan_preload = h.preload;
    }
  }
  EXPECT_TRUE(held);
  EXPECT_TRUE(plan_floor == 0);
  EXPECT_TRUE(plan_preload == whole);
  std::printf("[image_memory_plan] VOSR-shaped root: %zu B on disk, claim "
              "floor %zu, holding floor %zu\n", whole, claim_floor,
              plan_floor);
  fs::remove_all(root, ec);
}

// The same question on the REAL checkpoint, printed rather than assumed.
// VPIPE_VOSR_TEST_MODEL_PATH = the VOSR root (holding VOSR2/).
TEST(image_memory_plan, vosr_real_checkpoint_floor)
{
  const char* root = std::getenv("VPIPE_VOSR_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  namespace fs = std::filesystem;
  std::string vroot = root;
  if (fs::is_directory(fs::path(root) / "VOSR2")) {
    vroot = (fs::path(root) / "VOSR2").string();
  }
  const std::string dit = genai::MetalVosrTransformer::weights_dir(vroot);
  ASSERT_TRUE(!dit.empty());
  if (dit.empty()) { return; }
  const std::vector<std::string_view> stems = {"blocks."};
  const std::size_t by_names = model_memory::streaming_floor_bytes(dit, stems);
  const std::size_t whole = model_memory::dir_weights_bytes(dit);

  Session sess;
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert("hf_dir", FlexData::make_string(vroot));
  GenerateImageStage stage(&sess, "restore", std::vector<InEdge>{},
                           std::move(cfg));
  std::size_t claim_floor = 1, plan_floor = 1;
  for (const ResourceClaim& c : stage.declare_resources()) {
    if (c.key == dit) { claim_floor = c.floor_bytes; }
  }
  for (const auto& h : stage.declare_memory().holdings) {
    if (h.source == dit) { plan_floor = h.floor; }
  }
  std::printf("[image_memory_plan] real VOSR %s: %zu MB on disk, floor by "
              "block names %zu MB, declared claim floor %zu, holding floor "
              "%zu\n", dit.c_str(), whole >> 20, by_names >> 20, claim_floor,
              plan_floor);
  EXPECT_TRUE(claim_floor == 0);
  EXPECT_TRUE(plan_floor == 0);
}


// Does a real Krea-2 graph get its ANE module, box by box?
//
// The claims come from the actual stage at 1024x1024 and go through the
// actual registered planners, with VPIPE_RAM_LIMIT_MB standing in for the
// box. The generate-image stage's claims are most of the graph -- the DiT
// floor, the text encoder, the decode arena and the ANE unit; a VAE
// decode stage would add its ~250 MB of weights -- so this is a slight
// UNDER-estimate of the peak, and a refusal here is a refusal for real.
TEST(image_memory_plan, ane_module_grant_by_box)
{
  const char* root = std::getenv("VPIPE_KREA2_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  for (int gb : {16, 24, 32, 64}) {
    ::setenv("VPIPE_RAM_LIMIT_MB", std::to_string(gb * 1024).c_str(), 1);
    Session sess;
    auto* mgr = sess.generative_model_manager();
    if (mgr == nullptr) { break; }
    mgr->clear_declarations();
    mgr->clear_scratch();
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    cfg.as_object().insert("ane_ffn", FlexData::make_bool(true));
    cfg.as_object().insert("width", FlexData::make_int(1024));
    cfg.as_object().insert("height", FlexData::make_int(1024));
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    const std::vector<ResourceClaim> claims = stage.declare_resources();
    const auto planners = ResourcePlannerRegistry::get().all();
    for (auto* p : planners) { p->begin_plan(&sess); }
    mgr->set_phase_order({std::string(model_memory::kPhaseCondition),
                          std::string(model_memory::kPhaseDenoise),
                          std::string(model_memory::kPhaseDecodeAudio),
                          std::string(model_memory::kPhaseDecode)});
    std::string label;
    std::size_t unit = 0;
    for (const ResourceClaim& c : claims) {
      if (auto* p = ResourcePlannerRegistry::get().find(c.kind)) {
        p->claim(&sess, c.key, c.phase, c.last_phase, c.floor_bytes);
      }
      if (c.kind == model_memory::kCoreMLKind) {
        const std::size_t b2 = c.key.rfind('|');
        const std::size_t b1 = c.key.rfind('|', b2 - 1);
        label = c.key.substr(0, b1);
        unit = (std::size_t)std::stoull(c.key.substr(b1 + 1, b2 - b1 - 1));
      }
    }
    const std::size_t peak = mgr->phase_peak();
    const std::size_t flat = mgr->phase_footprint(std::string()) +
                             mgr->scratch_bytes(std::string());
    for (auto* p : planners) { p->end_plan(&sess); }
    const int granted = model_memory::coreml_grant(&sess, label, unit, 1);
    std::vector<std::pair<std::string, std::size_t>> by;
    const std::size_t peak_after = mgr->phase_peak(&by);
    std::string phases;
    for (const auto& ph : by) {
      phases += " " + ph.first + "=" + std::to_string(ph.second >> 20);
    }
    std::printf("[image_memory_plan] %2d GB box: module %zu MB -> %s | "
                "per phase after grant%s | peak %zu -> %zu MB (full-size "
                "flat %zu)\n", gb,
                unit >> 20, granted > 0 ? "GRANTED" : "refused",
                phases.c_str(), peak >> 20, peak_after >> 20, flat >> 20);
    // The module lives in the DENOISE, and that phase books the DiT's
    // activations (forward_scratch_bytes) beside the weights -- so the
    // module can make it the box's peak, by at most its own size. A
    // 16 GB box at 1024^2 then has no room for it (the denoise reads
    // ~15.7 GB with it), which is the right answer: the tier is for the
    // M4 series, never judged on a 16 GB M5. Every larger box grants.
    if (gb >= 24) { EXPECT_TRUE(granted == 1); }
    if (granted == 1) {
      EXPECT_TRUE(peak_after >= peak && peak_after <= peak + unit);
    } else {
      EXPECT_TRUE(peak_after == peak);
    }
    mgr->clear_scratch();
    mgr->clear_declarations();
  }
  ::unsetenv("VPIPE_RAM_LIMIT_MB");
}

// A REGISTERED FAMILY THAT CLAIMS THE ENCODER ANSWERS FOR IT.
//
// generate-image books the conditioning encoder (`mllm/` or
// `text_encoder/`) on the conditioner's behalf, unphased -- the safe
// default, since a hole in the ledger reads as room. But a family whose
// conditioner is its OWN stage claims the encoder itself, phased to
// `condition` when that stage lets it go after the prompt, and the
// stage's unphased claim then booked it through the denoise anyway:
// MEASURED with a plugin family, a released 32 GB MLLM still pushed its
// 12 GB DiT into streaming on a 64 GB box. Both halves: a family that claims
// the encoder suppresses the stage's claim (in both ledgers), and one
// that does not still gets it.
namespace {

class EncoderClaimingFamily final : public genai::ImageModelFamily {
public:
  EncoderClaimingFamily(std::string tag, std::string root, bool claim_enc)
      : _tag(std::move(tag)), _root(std::move(root)), _claim(claim_enc) {}
  std::string_view tag() const noexcept override { return _tag; }
  bool claims(const std::string& root, const std::string&) const override
  {
    return root == _root;
  }
  std::vector<ResourceClaim>
  declare_resources(const std::string& root) const override
  {
    namespace fs = std::filesystem;
    std::vector<ResourceClaim> out = model_memory::weight_claims(
        {(fs::path(root) / "transformer").string()});
    if (_claim) {
      for (auto& c : model_memory::weight_claims_in_phase(
               {(fs::path(root) / "mllm").string()},
               model_memory::kPhaseCondition)) {
        out.push_back(std::move(c));
      }
    }
    return out;
  }
  std::unique_ptr<genai::ImageGenerator>
  load(const genai::ImageModelCreateArgs&) override
  {
    return nullptr;
  }

private:
  std::string _tag, _root;
  bool _claim;
};

}  // namespace

TEST(image_memory_plan, a_family_that_claims_the_encoder_answers_for_it)
{
  namespace fs = std::filesystem;
  Session sess;
  for (const bool claim : {true, false}) {
    const fs::path root = fs::temp_directory_path() /
        ("vpipe-encclaim-" + std::to_string((long)::getpid()) +
         (claim ? "-a" : "-b"));
    std::error_code ec;
    fs::create_directories(root / "mllm", ec);
    fs::create_directories(root / "transformer", ec);
    // Weight bytes for the encoder to weigh: a zero-byte holding is not
    // a holding at all, and would pass the second half vacuously.
    std::ofstream(root / "mllm" / "model.safetensors")
        << std::string(4096, 'x');
    const std::string enc = (root / "mllm").string();
    static int n = 0;
    ASSERT_TRUE(genai::ImageModelRegistry::get().add(
        std::make_unique<EncoderClaimingFamily>(
            "test-encclaim-" + std::to_string(++n), root.string(), claim)));
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root.string()));
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    int unphased = 0, phased = 0;
    bool arena = false;
    for (const ResourceClaim& c : stage.declare_resources()) {
      // A registered family's decode arena is declared too: without it
      // vae-decode's per-beat revision has no label to correct.
      if (c.kind == model_memory::kScratchKind &&
          c.key.rfind("vae-decode", 0) == 0) {
        arena = true;
      }
      if (c.key != enc) { continue; }
      if (c.phase.empty()) { ++unphased; } else { ++phased; }
    }
    EXPECT_TRUE(arena);
    bool held = false;
    for (const auto& h : stage.declare_memory().holdings) {
      if (h.source == enc) { held = true; }
    }
    if (claim) {
      // The family's condition-phase claim, and nothing unphased.
      EXPECT_TRUE(phased == 1 && unphased == 0);
      EXPECT_FALSE(held);
    } else {
      EXPECT_TRUE(unphased == 1 && phased == 0);
      EXPECT_TRUE(held);
    }
    fs::remove_all(root, ec);
  }
}

// A REGISTERED FAMILY'S CoreML CLAIM IS THE STAGE'S TO BOOK.
//
// A family implementing `ane_ffn` claims its ANE module unconditionally
// (it cannot see the graph's accel bag at plan time) under a label of
// its own. generate-image passed that through as-is: booked even when
// the graph did not ask for the tier -- peers then sized against a
// module that never exists -- and under a label two stages would share.
// Now it is kept only with `ane_ffn`, relabelled to the stage, as
// generate-video does.
namespace {

class CoreMLClaimingFamily final : public genai::ImageModelFamily {
public:
  CoreMLClaimingFamily(std::string tag, std::string root)
      : _tag(std::move(tag)), _root(std::move(root)) {}
  std::string_view tag() const noexcept override { return _tag; }
  bool claims(const std::string& root, const std::string&) const override
  {
    return root == _root;
  }
  std::vector<ResourceClaim>
  declare_resources(const std::string&) const override
  {
    return model_memory::coreml_claims("family-own-label", 640u << 20, 1,
                                       model_memory::kPhaseDenoise);
  }
  std::unique_ptr<genai::ImageGenerator>
  load(const genai::ImageModelCreateArgs&) override
  {
    return nullptr;
  }

private:
  std::string _tag, _root;
};

}  // namespace

TEST(image_memory_plan, a_family_coreml_claim_follows_the_stage)
{
  namespace fs = std::filesystem;
  Session sess;
  const fs::path root = fs::temp_directory_path() /
      ("vpipe-coreml-" + std::to_string((long)::getpid()));
  std::error_code ec;
  fs::create_directories(root / "transformer", ec);
  static int n = 0;
  ASSERT_TRUE(genai::ImageModelRegistry::get().add(
      std::make_unique<CoreMLClaimingFamily>(
          "test-coreml-" + std::to_string(++n), root.string())));
  for (const bool ane : {false, true}) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root.string()));
    if (ane) { cfg.as_object().insert("ane_ffn", FlexData::make_bool(true)); }
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    int coreml = 0;
    std::string label;
    for (const ResourceClaim& c : stage.declare_resources()) {
      std::string l;
      std::size_t ub = 0;
      int un = 0;
      if (model_memory::parse_coreml_claim(c, &l, &ub, &un)) {
        ++coreml;
        label = l;
      }
    }
    if (ane) {
      EXPECT_TRUE(coreml == 1);
      EXPECT_TRUE(label == "ane-ffn/t2i");
    } else {
      EXPECT_TRUE(coreml == 0);
    }
  }
  fs::remove_all(root, ec);
}

// FLUX.3'S ATTENTION TIERS ARE BOOKED. Its denoise claim counted the
// forward's planes and nothing of Sage's or Sol's own scratch -- both
// allocate privately there, at the joint stack's rows -- because the
// stage sized it from a config read off the checkpoint, which never
// carried the tiers. Booked now, each at its own estimate, and
// sage_pv8 adds V's uint8 copy and Q's per-token scales to Sage's.
//
// Env: VPIPE_FLUX3_TEST_MODEL_PATH (the repo root). Loads no weights.
TEST(image_memory_plan, flux3_books_its_attention_tiers)
{
  const char* root = std::getenv("VPIPE_FLUX3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  namespace fs = std::filesystem;
  genai::MetalFlux3Transformer::Config fc;
  if (!genai::MetalFlux3Transformer::Config::read_dims(
          (fs::path(root) / "transformer").string(), &fc)) {
    return;
  }
  Session sess;
  const int side = 1024;
  const std::string pre = "flux3-dit:t2i|";
  auto booked = [&](bool sage, bool pv8, bool sol) -> std::size_t {
    FlexData cfg = FlexData::make_object();
    auto o = cfg.as_object();
    o.insert("hf_dir", FlexData::make_string(root));
    o.insert("width", FlexData::make_int(side));
    o.insert("height", FlexData::make_int(side));
    o.insert("sage_attn", FlexData::make_bool(sage));
    o.insert("sage_pv8", FlexData::make_bool(pv8));
    o.insert("sol_attn", FlexData::make_bool(sol));
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    if (!stage.config_error().empty()) { return 0; }
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.kind == model_memory::kScratchKind &&
          c.key.rfind(pre, 0) == 0) {
        return (std::size_t)std::stoull(c.key.substr(pre.size()));
      }
    }
    return 0;
  };
  const std::size_t none = booked(false, false, false);
  const std::size_t sage = booked(true, false, false);
  const std::size_t pv8 = booked(true, true, false);
  const std::size_t sol = booked(false, false, true);
  const int rows = genai::MetalFlux3Transformer::ane_plan_seq(side, side);
  const std::size_t want_sage = genai::MetalSageAttention::scratch_bytes(
      fc.n_heads, fc.n_heads, rows, rows, fc.head_dim,
      genai::MetalSageAttention::nax_query_block(),
      genai::MetalSageAttention::nax_key_block(), false);
  const std::size_t want_pv8 = genai::MetalSageAttention::scratch_bytes(
      fc.n_heads, fc.n_heads, rows, rows, fc.head_dim,
      genai::MetalSageAttention::nax_query_block(),
      genai::MetalSageAttention::nax_key_block(), true);
  genai::sol::Config sc;
  const std::size_t want_sol = genai::MetalSolAttention::scratch_bytes(
      fc.n_heads, rows, fc.head_dim, sc.key_block, /*nax=*/true);
  std::printf("[image_memory_plan] FLUX.3 %d^2 (%d rows) denoise scratch: "
              "%zu MB; + sage %zu, + sage_pv8 %zu, + sol %zu MB\n", side,
              rows, none >> 20, (sage - none) >> 20, (pv8 - none) >> 20,
              (sol - none) >> 20);
  ASSERT_TRUE(none > 0);
  EXPECT_TRUE(sage - none == want_sage);
  EXPECT_TRUE(pv8 - none == want_pv8);
  EXPECT_TRUE(want_pv8 > want_sage);
  EXPECT_TRUE(sol - none == want_sol);
}

// IDEOGRAM 4.6's ANE tiers are claimed as one CoreML unit at what the
// family builds: the feed-forward module, and with ane_qkv the q / k / v
// module beside it (strictly more), at the joint sequence the picture
// implies -- and nothing without ane_ffn, or on a tensor-parallel rank,
// which runs no ANE tier. The activation booking with the ANE asked is
// the larger of the two arms (beside the ANE the int8 tiers' held layout
// is off). Configs only: VPIPE_IDEOGRAM46_TEST_MODEL_PATH, the repo root.
TEST(image_memory_plan, ideogram46_claims_its_ane_modules)
{
  const char* root = std::getenv("VPIPE_IDEOGRAM46_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  using Dit = genai::MetalIdeogram46Transformer;
  Dit::Config dims;
  const std::string dit =
      (std::filesystem::path(root) / "transformer").string();
  if (!Dit::Config::read_dims(dit, &dims)) { return; }
  Session sess;
  struct Got {
    std::size_t coreml = 0;
    int coreml_claims = 0;
    std::size_t scratch = 0;
  };
  auto claims = [&](bool ane, bool qkv, bool rank) {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    cfg.as_object().insert("width", FlexData::make_int(1024));
    cfg.as_object().insert("height", FlexData::make_int(768));
    if (ane) { cfg.as_object().insert("ane_ffn", FlexData::make_bool(true)); }
    if (qkv) { cfg.as_object().insert("ane_qkv", FlexData::make_bool(true)); }
    if (rank) {
      cfg.as_object().insert(
          "tensor_parallel",
          FlexData::from_json("{\"rank\": 0, \"ranks\": 2, \"heads\": "
                              "[0, 9], \"transport\": \"in-process\"}"));
    }
    GenerateImageStage stage(&sess, "t2i", std::vector<InEdge>{},
                             std::move(cfg));
    if (!stage.config_error().empty()) {
      std::printf("[image_memory_plan] config refused: %s\n",
                  stage.config_error().c_str());
    }
    Got g;
    for (const ResourceClaim& c : stage.declare_resources()) {
      std::string label;
      std::size_t ub = 0;
      int un = 0;
      if (model_memory::parse_coreml_claim(c, &label, &ub, &un)) {
        g.coreml += ub * (std::size_t)un;
        ++g.coreml_claims;
        continue;
      }
      const std::string pre = "ideogram46-dit:t2i|";
      if (c.kind == model_memory::kScratchKind &&
          c.key.rfind(pre, 0) == 0) {
        g.scratch = (std::size_t)std::stoull(c.key.substr(pre.size()));
      }
    }
    return g;
  };
  const Got none = claims(false, false, false);
  const Got ff = claims(true, false, false);
  const Got both = claims(true, true, false);
  const Got rank = claims(true, true, true);
  Dit::Config c = dims;
  c.ane_ffn = true;
  const std::size_t want_ff =
      Dit::ane_runtime_bytes(c, Dit::ane_plan_seq(1024, 768));
  c.ane_qkv = true;
  const std::size_t want_both =
      Dit::ane_runtime_bytes(c, Dit::ane_plan_seq(1024, 768));
  std::printf("[image_memory_plan] Ideogram 4.6 ANE claim at 1024x768: ff "
              "%.1f MB (want %.1f), ff+qkv %.1f MB (want %.1f), none %zu, "
              "a rank %zu claim(s); activations %.1f / %.1f MB (rank "
              "%.1f)\n", ff.coreml / 1048576.0, want_ff / 1048576.0,
              both.coreml / 1048576.0, want_both / 1048576.0,
              (std::size_t)none.coreml_claims,
              (std::size_t)rank.coreml_claims, none.scratch / 1048576.0,
              both.scratch / 1048576.0, rank.scratch / 1048576.0);
  EXPECT_TRUE(none.coreml_claims == 0);
  EXPECT_TRUE(ff.coreml_claims == 1 && ff.coreml == want_ff);
  EXPECT_TRUE(both.coreml_claims == 1 && both.coreml == want_both);
  EXPECT_TRUE(want_both > want_ff && want_ff > 0);
  EXPECT_TRUE(rank.coreml_claims == 0);
  // The rank's arm is not vacuous: its activations are its share's.
  EXPECT_TRUE(rank.scratch > 0 && rank.scratch < none.scratch);
  // Without int8 the two arms book alike.
  EXPECT_TRUE(both.scratch == none.scratch && none.scratch > 4096);
}

// An IDEOGRAM 4.6 EDIT is made at its first picture's size, with that
// picture beside it as reference tokens (32 x 32 pixels each). The
// launch cannot see the picture, but it can see the WIRING: a graph with
// a reference latent wired books the default canvas with its picture as
// a reference beside it -- more than the text-to-image graph by exactly
// those 4,096 rows. Configs only: VPIPE_IDEOGRAM46_TEST_MODEL_PATH.
TEST(image_memory_plan, an_ideogram46_edit_books_its_reference_rows)
{
  const char* root = std::getenv("VPIPE_IDEOGRAM46_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0') { return; }
  using Dit = genai::MetalIdeogram46Transformer;
  Dit::Config dims;
  const std::string dit =
      (std::filesystem::path(root) / "transformer").string();
  if (!Dit::Config::read_dims(dit, &dims)) { return; }
  Session sess;
  // Any vertex will do as the producer: the plan reads the edge alone.
  GenerateImageStage up(&sess, "up", std::vector<InEdge>{},
                        FlexData::make_object());
  auto booked = [&](int port) -> std::size_t {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir", FlexData::make_string(root));
    std::vector<InEdge> in(9, InEdge{nullptr, 0});
    if (port >= 0) { in[(std::size_t)port] = InEdge{&up, 0}; }
    GenerateImageStage stage(&sess, "ed", std::move(in), std::move(cfg));
    const std::string pre = "ideogram46-dit:ed|";
    for (const ResourceClaim& c : stage.declare_resources()) {
      if (c.kind == model_memory::kScratchKind &&
          c.key.rfind(pre, 0) == 0) {
        return (std::size_t)std::stoull(c.key.substr(pre.size()));
      }
    }
    return 0;
  };
  const std::size_t t2i = booked(-1);
  const std::size_t edit5 = booked(5);
  const std::size_t edit8 = booked(8);
  Session probe;
  auto* mc = probe.metal_compute();
  const bool nax = mc != nullptr && mc->supports_matrix_cores();
  const int img = 128 * 128;
  const std::size_t want_t2i =
      Dit::forward_scratch_bytes(dims, img + 512, 512, img, false, nax);
  const std::size_t want_edit = Dit::forward_scratch_bytes(
      dims, img + 4096 + 512, 512, img, false, nax);
  std::printf("[image_memory_plan] Ideogram 4.6 launch: text-to-image "
              "%.1f MB (want %.1f), an edit %.1f / %.1f MB (want %.1f)\n",
              t2i / 1048576.0, want_t2i / 1048576.0, edit5 / 1048576.0,
              edit8 / 1048576.0, want_edit / 1048576.0);
  EXPECT_TRUE(t2i == want_t2i);
  EXPECT_TRUE(edit5 == want_edit && edit8 == want_edit);
  EXPECT_TRUE(want_edit > want_t2i);
}
