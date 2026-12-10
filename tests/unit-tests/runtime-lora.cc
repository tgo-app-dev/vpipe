// shared/runtime-lora.h: the part of "attach an adapter" that every DiT
// family does the same way.
//
// Worth its own tests because it was EXTRACTED from a working
// implementation, and because the H3 LoRA suite -- which looks like it
// covers this -- does not: those tests either open the adapter file
// directly and check kernels against its shapes, or need a 33B base to
// reach bind_lora_ at all. Nothing exercised the binder cheaply, which
// is exactly the gap that lets an extraction regress silently.
//
// The fixtures are written here, in F32, so every assertion is about
// arithmetic this file can predict.

#include "minitest.h"

#include "apple-silicon/metal-compute/command-stream.h"
#include "common/session.h"
#include "generative-models/shared/runtime-lora.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <utility>
#include <fstream>
#include <string>
#include <vector>

using namespace vpipe;
namespace fs = std::filesystem;

namespace {

struct T {
  std::string               name;
  std::vector<std::int64_t> shape;
  std::vector<float>        v;
  // "F32", or "I64" for the integer alpha musubi-tuner's converter
  // writes -- the values are then rounded to int64 on the way out.
  std::string               dtype = "F32";
  // Any other dtype: the bytes as stored (ComfyUI's int8 codes, a U8
  // record), `v` unused.
  std::vector<std::uint8_t> raw = {};
};

// A minimal F32 safetensors: 8-byte header length, JSON header, data.
bool
write_st(const fs::path& p, const std::vector<T>& ts,
         const std::vector<std::pair<std::string, std::string>>& meta = {})
{
  std::string hdr = "{";
  std::size_t off = 0;
  if (!meta.empty()) {
    hdr += "\"__metadata__\":{";
    for (std::size_t i = 0; i < meta.size(); ++i) {
      if (i) { hdr += ","; }
      hdr += "\"" + meta[i].first + "\":\"" + meta[i].second + "\"";
    }
    hdr += "},";
  }
  for (std::size_t i = 0; i < ts.size(); ++i) {
    const std::size_t n =
        !ts[i].raw.empty() ? ts[i].raw.size()
                           : ts[i].v.size() * (ts[i].dtype == "I64" ? 8 : 4);
    if (i) { hdr += ","; }
    hdr += "\"" + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
           "\",\"shape\":[";
    for (std::size_t d = 0; d < ts[i].shape.size(); ++d) {
      if (d) { hdr += ","; }
      hdr += std::to_string(ts[i].shape[d]);
    }
    hdr += "],\"data_offsets\":[" + std::to_string(off) + "," +
           std::to_string(off + n) + "]}";
    off += n;
  }
  hdr += "}";
  while (hdr.size() % 8 != 0) { hdr += " "; }
  std::ofstream f(p, std::ios::binary);
  if (!f) { return false; }
  const std::uint64_t hl = hdr.size();
  f.write(reinterpret_cast<const char*>(&hl), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  for (const auto& t : ts) {
    if (!t.raw.empty()) {
      f.write(reinterpret_cast<const char*>(t.raw.data()),
              (std::streamsize)t.raw.size());
      continue;
    }
    if (t.dtype == "I64") {
      for (float x : t.v) {
        const std::int64_t q = (std::int64_t)std::lround(x);
        f.write(reinterpret_cast<const char*>(&q), 8);
      }
      continue;
    }
    f.write(reinterpret_cast<const char*>(t.v.data()),
            (std::streamsize)t.v.size() * 4);
  }
  return (bool)f;
}

std::vector<float>
ramp(std::size_t n, float base, float step)
{
  std::vector<float> v(n);
  for (std::size_t i = 0; i < n; ++i) { v[i] = base + step * (float)i; }
  return v;
}

float
bf16_at(const metal_compute::SharedBuffer& b, std::size_t i)
{
  const auto* p = static_cast<const std::uint16_t*>(b.contents());
  const std::uint32_t u = (std::uint32_t)p[i] << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

fs::path scratch() { return fs::temp_directory_path() / "vpipe-ut-lora"; }

}  // namespace

TEST(runtime_lora, binds_either_publisher_spelling)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "spellings.safetensors";

  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"attn.to_q.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"attn.to_q.lora_B.weight", {N, R}, ramp(N * R, 2.0f, 0.0f)},
      // The SAME module under the ComfyUI container prefix.
      {"diffusion_model.attn.to_k.lora_A.weight", {R, K},
       ramp(R * K, 3.0f, 0.0f)},
      {"diffusion_model.attn.to_k.lora_B.weight", {N, R},
       ramp(N * R, 4.0f, 0.0f)},
  }));

  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }

  genai::lora::Factors q, k, absent;
  EXPECT_TRUE(ad->bind("attn.to_q", N, K, &q));
  EXPECT_TRUE(ad->bind("attn.to_k", N, K, &k));   // via the prefix
  // A module the file does not carry is NOT an error and NOT a skip: an
  // adapter is free to touch some projections and not others.
  EXPECT_FALSE(ad->bind("attn.to_v", N, K, &absent));

  EXPECT_TRUE(q.rank == R && k.rank == R);
  EXPECT_TRUE(absent.empty());
  EXPECT_TRUE(ad->modules() == 2);
  EXPECT_TRUE(ad->skipped() == 0);
  EXPECT_TRUE(ad->max_rank() == R);
  fs::remove(p, ec);
}

// A file can carry WHOLE weights beside its factors -- a model's
// overwrites, which the model reads and decodes (DWD UltraFrame stores
// four blocks' projections as ComfyUI's int8). Those must not stop the
// adapter opening; a FACTOR stored as codes is a different matter: the
// factor reader takes float and FP8 alone, so it is refused by name
// rather than read as garbage.
TEST(runtime_lora, int8_overwrites_open_and_int8_factors_are_refused)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const int R = 4, K = 8, N = 6;
  const std::string rec = "{\"format\": \"int8_tensorwise\"}";
  const std::vector<std::uint8_t> recb(rec.begin(), rec.end());
  std::vector<std::uint8_t> codes((std::size_t)N * K);
  for (std::size_t i = 0; i < codes.size(); ++i) {
    codes[i] = (std::uint8_t)(std::int8_t)((int)(i % 15) - 7);
  }
  const T a{"attn.to_q.lora_A.weight", {R, K}, ramp(R * K, 0.5f, 0.01f)};
  const T b{"attn.to_q.lora_B.weight", {N, R}, ramp(N * R, 0.2f, 0.01f)};
  const T scale{"blocks.1.mlp.fc2.weight_scale", {N, 1}, ramp(N, 0.01f,
                                                              0.001f)};

  // Float factors beside an int8 whole weight: opens, binds the factors.
  const fs::path p = scratch() / "int8-overwrite.safetensors";
  ASSERT_TRUE(write_st(p, {
      a, b,
      {"blocks.1.mlp.fc2.weight", {N, K}, {}, "I8", codes},
      scale,
      {"blocks.1.mlp.fc2.comfy_quant", {(std::int64_t)recb.size()}, {},
       "U8", recb},
  }));
  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  std::printf("  float factors + an int8 whole weight: %s %s\n",
              ad != nullptr ? "opened" : "REFUSED", err.c_str());
  ASSERT_TRUE(ad != nullptr);
  if (ad != nullptr) {
    genai::lora::Factors q;
    EXPECT_TRUE(ad->bind("attn.to_q", N, K, &q));
    EXPECT_TRUE(q.rank == R && ad->modules() == 1);
  }

  // A factor as int8 codes: refused, naming it.
  const fs::path p2 = scratch() / "int8-factor.safetensors";
  std::vector<std::uint8_t> acodes((std::size_t)R * K, 3);
  ASSERT_TRUE(write_st(p2, {
      {"attn.to_q.lora_A.weight", {R, K}, {}, "I8", acodes},
      {"attn.to_q.lora_A.weight_scale", {R, 1}, ramp(R, 0.01f, 0.0f)},
      {"attn.to_q.lora_A.comfy_quant", {(std::int64_t)recb.size()}, {},
       "U8", recb},
      b,
  }));
  err.clear();
  auto ad2 = genai::lora::Adapter::open(p2.string(), mc, &err);
  std::printf("  an int8 factor: %s (%s)\n",
              ad2 != nullptr ? "OPENED" : "refused", err.c_str());
  EXPECT_TRUE(ad2 == nullptr);
  EXPECT_TRUE(err.find("attn.to_q.lora_A.weight") != std::string::npos &&
              err.find("codes") != std::string::npos);
  fs::remove(p, ec);
  fs::remove(p2, ec);
}

// alpha/rank is folded into A at bind, because it is a property of the
// FILE. Getting it wrong changes every output silently, so the values
// are checked rather than just the counts.
TEST(runtime_lora, alpha_folds_into_a_at_alpha_over_rank)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "alpha.safetensors";

  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},   // all 1.0
      {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
      {"m.alpha", {1}, {2.0f}},                        // alpha/rank = 0.5
      {"n.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"n.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},   // no alpha
  }));

  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }

  genai::lora::Factors withA, withoutA;
  ASSERT_TRUE(ad->bind("m", N, K, &withA));
  ASSERT_TRUE(ad->bind("n", N, K, &withoutA));

  // A is scaled by alpha/rank = 2/4; B is untouched either way.
  EXPECT_TRUE(bf16_at(withA.a, 0) == 0.5f);
  EXPECT_TRUE(bf16_at(withA.b, 0) == 1.0f);
  // Absent alpha means "already at strength", i.e. the same as
  // alpha == rank -- NOT zero, and not a skip.
  EXPECT_TRUE(bf16_at(withoutA.a, 0) == 1.0f);
  EXPECT_TRUE(bf16_at(withoutA.b, 0) == 1.0f);
  fs::remove(p, ec);
}

// A shape that does not fit means the adapter was trained against a
// DIFFERENT model. Counted separately from absence, and the factors are
// left empty rather than half-applied.
TEST(runtime_lora, a_wrong_shape_is_skipped_not_applied)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "shape.safetensors";

  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"bad_k.lora_A.weight", {R, K + 1}, ramp(R * (K + 1), 1.0f, 0.0f)},
      {"bad_k.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
      {"bad_n.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"bad_n.lora_B.weight", {N + 1, R}, ramp((N + 1) * R, 1.0f, 0.0f)},
      {"bad_r.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"bad_r.lora_B.weight", {N, R + 1}, ramp(N * (R + 1), 1.0f, 0.0f)},
      {"good.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"good.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
  }));

  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }

  genai::lora::Factors f;
  EXPECT_FALSE(ad->bind("bad_k", N, K, &f));   // A's K disagrees
  EXPECT_TRUE(f.empty());
  EXPECT_FALSE(ad->bind("bad_n", N, K, &f));   // B's N disagrees
  EXPECT_TRUE(f.empty());
  EXPECT_FALSE(ad->bind("bad_r", N, K, &f));   // A and B disagree on rank
  EXPECT_TRUE(f.empty());
  EXPECT_TRUE(ad->bind("good", N, K, &f));
  EXPECT_TRUE(ad->modules() == 1);
  EXPECT_TRUE(ad->skipped() == 3);
  fs::remove(p, ec);
}

// The header-only probe that decides how BLOCKS are built, before there
// is a model to bind to.
TEST(runtime_lora, file_touches_reads_only_the_header)
{
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "touch.safetensors";
  ASSERT_TRUE(write_st(p, {
      {"blocks.0.mlp.fc1.lora_A.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
      {"blocks.0.mlp.fc1.lora_B.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
  }));
  EXPECT_TRUE(genai::lora::Adapter::file_touches(p.string(),
                                                 ".mlp.fc1.lora_"));
  EXPECT_FALSE(genai::lora::Adapter::file_touches(p.string(), ".ff.gate."));
  // An unreadable file answers NO rather than throwing: the real error
  // belongs to the bind that follows, and refusing a fusion over a file
  // that turns out to be unreadable would be a slowdown chosen for a
  // reason that never materialized.
  EXPECT_FALSE(genai::lora::Adapter::file_touches(
      (scratch() / "nope.safetensors").string(), ".mlp.fc1.lora_"));
  fs::remove(p, ec);
}

// ---- the kohya / musubi-tuner names (issue #34) ---------------------

// What sd-scripts and musubi-tuner save, and what community MiniMax-H3
// LoRAs on Civitai ship in: `lora_unet_` plus the module path with its
// dots flattened to underscores, factors spelled `lora_down` /
// `lora_up`, and a per-module `alpha`. It named nothing a model has, so
// such a file bound ZERO modules -- the "adapts none of this model's
// modules" of the issue -- and the workaround in circulation renames
// the keys by hand, dropping `alpha` (a strength change) on the way.
//
// Values, not counts: the flattening and the factor spelling are two
// separate rewrites, and the alpha that travels with them is the one
// that changes every output silently when it is lost.
TEST(runtime_lora, binds_the_kohya_musubi_spelling)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "kohya.safetensors";

  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", {R, K},
       ramp(R * K, 1.0f, 0.0f)},
      {"lora_unet_blocks_0_attn_qkv_proj.lora_up.weight", {N, R},
       ramp(N * R, 3.0f, 0.0f)},
      {"lora_unet_blocks_0_attn_qkv_proj.alpha", {}, {2.0f}},  // 2/4
      // No alpha: already at strength, exactly as for any other file.
      {"lora_unet_token_refiner_blocks_1_mlp_fc1.lora_down.weight", {R, K},
       ramp(R * K, 1.0f, 0.0f)},
      {"lora_unet_token_refiner_blocks_1_mlp_fc1.lora_up.weight", {N, R},
       ramp(N * R, 1.0f, 0.0f)},
      // musubi's diffusers -> native converter writes alpha as INT64.
      {"lora_unet_blocks_2_mlp_fc2.lora_down.weight", {R, K},
       ramp(R * K, 1.0f, 0.0f)},
      {"lora_unet_blocks_2_mlp_fc2.lora_up.weight", {N, R},
       ramp(N * R, 1.0f, 0.0f)},
      {"lora_unet_blocks_2_mlp_fc2.alpha", {}, {1.0f}, "I64"},    // 1/4
  }));

  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }

  // Asked for by the MODEL's name, found under the flattened one.
  EXPECT_TRUE(ad->has("blocks.0.attn.qkv_proj"));
  genai::lora::Factors qkv, fc1, fc2, absent;
  ASSERT_TRUE(ad->bind("blocks.0.attn.qkv_proj", N, K, &qkv));
  ASSERT_TRUE(ad->bind("token_refiner.blocks.1.mlp.fc1", N, K, &fc1));
  ASSERT_TRUE(ad->bind("blocks.2.mlp.fc2", N, K, &fc2));
  EXPECT_FALSE(ad->bind("blocks.0.attn.out_proj", N, K, &absent));
  EXPECT_TRUE(qkv.rank == R && fc1.rank == R && fc2.rank == R);

  // lora_down is A and lora_up is B -- not the other way round, which
  // would still bind at a square shape and apply the transpose.
  EXPECT_TRUE(bf16_at(qkv.a, 0) == 0.5f);   // alpha/rank = 2/4 folded in
  EXPECT_TRUE(bf16_at(qkv.b, 0) == 3.0f);   // B untouched
  EXPECT_TRUE(bf16_at(fc1.a, 0) == 1.0f);   // no alpha: at strength
  EXPECT_TRUE(bf16_at(fc2.a, 0) == 0.25f);  // the integer alpha, read
  EXPECT_TRUE(ad->modules() == 3);
  EXPECT_TRUE(ad->skipped() == 0);
  EXPECT_TRUE(ad->renamed() == 0);          // not a family rename
  const std::string sum = ad->summary(p.string(), 1.0f);
  EXPECT_TRUE(sum.find("kohya") != std::string::npos);
  std::printf("[runtime_lora] %s\n", sum.c_str());
  fs::remove(p, ec);
}

// The same adapter in the two spellings binds to the SAME factors.
// Nothing about kohya's form is a different decomposition -- it is the
// peft file with its names rewritten -- so anything but byte equality
// would mean one of the two readers is wrong.
TEST(runtime_lora, kohya_and_peft_spellings_bind_identically)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path pk = scratch() / "same-kohya.safetensors";
  const fs::path pp = scratch() / "same-peft.safetensors";
  const int R = 4, K = 8, N = 6;
  const std::vector<float> a = ramp(R * K, -0.7f, 0.05f);
  const std::vector<float> b = ramp(N * R, 0.3f, -0.02f);
  ASSERT_TRUE(write_st(pk, {
      {"lora_unet_blocks_7_adaln_proj_linear.lora_down.weight", {R, K}, a},
      {"lora_unet_blocks_7_adaln_proj_linear.lora_up.weight", {N, R}, b},
      {"lora_unet_blocks_7_adaln_proj_linear.alpha", {}, {8.0f}},
  }));
  ASSERT_TRUE(write_st(pp, {
      {"diffusion_model.blocks.7.adaln_proj.linear.lora_A.weight", {R, K}, a},
      {"diffusion_model.blocks.7.adaln_proj.linear.lora_B.weight", {N, R}, b},
      {"diffusion_model.blocks.7.adaln_proj.linear.alpha", {}, {8.0f}},
  }));
  std::string err;
  auto ak = genai::lora::Adapter::open(pk.string(), mc, &err);
  auto ap = genai::lora::Adapter::open(pp.string(), mc, &err);
  ASSERT_TRUE(ak != nullptr && ap != nullptr);
  if (!ak || !ap) { return; }
  genai::lora::Factors fk, fp;
  ASSERT_TRUE(ak->bind("blocks.7.adaln_proj.linear", N, K, &fk));
  ASSERT_TRUE(ap->bind("blocks.7.adaln_proj.linear", N, K, &fp));
  bool same = fk.rank == fp.rank && !fk.a.empty() && !fp.a.empty() &&
              fk.a.byte_size() == fp.a.byte_size() &&
              fk.b.byte_size() == fp.b.byte_size();
  same = same &&
         std::memcmp(fk.a.contents(), fp.a.contents(), fk.a.byte_size()) ==
             0 &&
         std::memcmp(fk.b.contents(), fp.b.contents(), fk.b.byte_size()) ==
             0;
  EXPECT_TRUE(same);
  fs::remove(pk, ec);
  fs::remove(pp, ec);
}

// The pre-build question has to see kohya's names too. MiniMax-H3 asks
// "does any adapter touch mlp.fc1?" BEFORE loading a block, to turn the
// fused SwiGLU off -- a kohya file that bound its fc1 through the
// flattening but answered NO here would keep the fusion, whose epilogue
// has nowhere for a pre-activation delta, and drop fc1's half of the
// adapter with nothing said.
//
// And ONLY kohya's names are flattened: a file in another convention
// that happens to contain the flattened text is not a kohya file, and
// must not start matching needles it never matched.
TEST(runtime_lora, file_touches_sees_the_kohya_spelling)
{
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path k = scratch() / "touch-kohya.safetensors";
  const fs::path o = scratch() / "touch-other.safetensors";
  ASSERT_TRUE(write_st(k, {
      {"lora_unet_blocks_0_mlp_fc1.lora_down.weight", {2, 2},
       ramp(4, 1.0f, 0.0f)},
      {"lora_unet_blocks_0_mlp_fc1.lora_up.weight", {2, 2},
       ramp(4, 1.0f, 0.0f)},
  }));
  ASSERT_TRUE(write_st(o, {
      {"x_blocks_0_mlp_fc1.lora_A.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
      {"x_blocks_0_mlp_fc1.lora_B.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
  }));
  using A = genai::lora::Adapter;
  EXPECT_TRUE(A::file_touches(k.string(), ".mlp.fc1.lora_"));
  EXPECT_FALSE(A::file_touches(k.string(), ".mlp.fc2.lora_"));
  EXPECT_FALSE(A::file_touches(k.string(), ".attn.qkv_proj.lora_"));
  EXPECT_FALSE(A::file_touches(o.string(), ".mlp.fc1.lora_"));
  fs::remove(k, ec);
  fs::remove(o, ec);
}

// ---- the ai-toolkit / ComfyUI names ---------------------------------

// A stand-in for a family's name map: the same SHAPE as the real one in
// shared/lora-names.h -- gated on a container prefix, rewriting the
// container and the projection -- without dragging a model's topology
// into a test about the mechanism.
std::string
demo_rename(std::string m)
{
  const std::string pre = "vendor.";
  if (m.compare(0, pre.size(), pre) != 0) { return {}; }
  m = m.substr(pre.size());
  const std::size_t p = m.find(".wq");
  if (p != std::string::npos) { m.replace(p, 3, ".to_q"); }
  return "blk." + m;
}

// The whole point of the rename: an adapter published under another
// convention names NOTHING the model has, and a plain lookup then
// reports success while binding zero modules.
TEST(runtime_lora, binds_the_other_convention_through_a_rename)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "rename.safetensors";

  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"vendor.0.attn.wq.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
      {"vendor.0.attn.wq.lora_B.weight", {N, R}, ramp(N * R, 2.0f, 0.0f)},
  }));
  // The model's name for that module.
  const std::string mine = "blk.0.attn.to_q";

  std::string err;
  {   // WITHOUT the map: nothing binds, and nothing is an error either.
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      genai::lora::Factors f;
      EXPECT_FALSE(ad->bind(mine, N, K, &f));
      EXPECT_TRUE(ad->modules() == 0);
      EXPECT_TRUE(ad->skipped() == 0);
    }
  }
  {   // WITH it: bound, and counted as having come the other way.
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err, &demo_rename);
    ASSERT_TRUE(ad != nullptr);
    if (!ad) { return; }
    genai::lora::Factors f;
    EXPECT_TRUE(ad->bind(mine, N, K, &f));
    EXPECT_TRUE(f.rank == R);
    EXPECT_TRUE(ad->modules() == 1);
    EXPECT_TRUE(ad->renamed() == 1);
    // The factors are the ones the file holds, read through the file's
    // own name -- not a name the map invented.
    EXPECT_TRUE(bf16_at(f.a, 0) == 1.0f);
    EXPECT_TRUE(bf16_at(f.b, 0) == 2.0f);
    // A module neither spelling carries is still simply absent.
    genai::lora::Factors g;
    EXPECT_FALSE(ad->bind("blk.0.attn.to_k", N, K, &g));
    EXPECT_TRUE(ad->skipped() == 0);
  }
  fs::remove(p, ec);
}

// A file already in the model's own spelling must be unaffected: the
// direct lookup wins, and nothing is reported as renamed.
TEST(runtime_lora, a_native_file_is_untouched_by_the_rename)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "native.safetensors";
  const int R = 4, K = 8, N = 6;
  ASSERT_TRUE(write_st(p, {
      {"blk.0.attn.to_q.lora_A.weight", {R, K}, ramp(R * K, 5.0f, 0.0f)},
      {"blk.0.attn.to_q.lora_B.weight", {N, R}, ramp(N * R, 7.0f, 0.0f)},
  }));
  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err, &demo_rename);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }
  genai::lora::Factors f;
  EXPECT_TRUE(ad->bind("blk.0.attn.to_q", N, K, &f));
  EXPECT_TRUE(ad->modules() == 1);
  EXPECT_TRUE(ad->renamed() == 0);
  EXPECT_TRUE(bf16_at(f.a, 0) == 5.0f);
  fs::remove(p, ec);
}

// The fusion gate asks the FILE a question phrased in the MODEL's
// names, so it has to see through the rename as well. Without this an
// adapter would bind its pre-activation projections and then meet a
// fused kernel that drops the delta -- the exact failure the gate
// exists to prevent, reached by the other spelling.
TEST(runtime_lora, file_touches_sees_through_the_rename)
{
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "touch-rename.safetensors";
  ASSERT_TRUE(write_st(p, {
      {"vendor.0.attn.wq.lora_A.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
      {"vendor.0.attn.wq.lora_B.weight", {2, 2}, ramp(4, 1.0f, 0.0f)},
  }));
  // The model's spelling of what the file carries.
  EXPECT_FALSE(genai::lora::Adapter::file_touches(p.string(),
                                                  ".attn.to_q.lora_"));
  EXPECT_TRUE(genai::lora::Adapter::file_touches(p.string(),
                                                 ".attn.to_q.lora_",
                                                 &demo_rename));
  // And a needle NEITHER spelling carries still answers no, so the map
  // widens the question rather than blurring it.
  EXPECT_FALSE(genai::lora::Adapter::file_touches(p.string(),
                                                  ".attn.to_v.lora_",
                                                  &demo_rename));
  fs::remove(p, ec);
}

TEST(runtime_lora, an_unreadable_adapter_reports_rather_than_crashes)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::string err;
  auto ad = genai::lora::Adapter::open(
      (scratch() / "does-not-exist.safetensors").string(), mc, &err);
  EXPECT_TRUE(ad == nullptr);
  EXPECT_FALSE(err.empty());
}

// ---- the peft spelling, and the file-level alpha ---------------------

// peft writes `<module>.lora_A.<adapter>.weight`. The adapter name is
// usually "default" but is not fixed, so the spelling is DISCOVERED
// from the file rather than guessed at.
TEST(runtime_lora, binds_the_peft_adapter_name_spelling)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "peft.safetensors";
  const int R = 4, K = 8, N = 6;
  // Not "default": the point is that nothing is hard-coded.
  ASSERT_TRUE(write_st(p, {
      {"m.lora_A.turbo_v1.weight", {R, K}, ramp(R * K, 3.0f, 0.0f)},
      {"m.lora_B.turbo_v1.weight", {N, R}, ramp(N * R, 5.0f, 0.0f)},
  }));
  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }
  genai::lora::Factors f;
  EXPECT_TRUE(ad->has("m"));
  EXPECT_TRUE(ad->bind("m", N, K, &f));
  EXPECT_TRUE(f.rank == R);
  EXPECT_TRUE(bf16_at(f.a, 0) == 3.0f);
  EXPECT_TRUE(bf16_at(f.b, 0) == 5.0f);
  fs::remove(p, ec);
}

// A diffusers/peft export states its alpha ONCE, in __metadata__, and
// writes no per-module `.alpha`. Missing it is not a subtle error: the
// lightx2v adapters are alpha 8 at rank 128, so reading them as
// "already at strength" applies them 16x too hard, with every module
// bound and nothing in the log to say so.
TEST(runtime_lora, the_file_level_alpha_is_read_when_no_module_has_one)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const int R = 4, K = 8, N = 6;

  {   // metadata alpha alone: folds as alpha/rank = 2/4.
    const fs::path p = scratch() / "meta-alpha.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.default.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.default.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }, {{"alpha", "2"}, {"format", "pt"}}));
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 2.0f);
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 0.5f);   // 2/4
      EXPECT_TRUE(bf16_at(f.b, 0) == 1.0f);   // B is never rescaled
    }
    fs::remove(p, ec);
  }
  {   // A per-module alpha WINS: it is the more specific statement, and
      // a converted file carries both.
    const fs::path p = scratch() / "both-alpha.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
        {"m.alpha", {1}, {1.0f}},                     // 1/4
    }, {{"alpha", "2"}}));
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 0.25f);
    }
    fs::remove(p, ec);
  }
  {   // diffusers' `save_lora_weights` states the LoraConfig as ONE
      // JSON string, its keys prefixed by the component (Viggle's
      // Qwen-Image-2.1 turbo). A key that merely ENDS in the letters
      // is not the alpha; the prefixed one is.
    const fs::path p = scratch() / "adapter-meta-alpha.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }, {{"lora_adapter_metadata",
         "{\\\"transformer.xlora_alpha\\\": 8, "
         "\\\"transformer.lora_alpha\\\": 2, "
         "\\\"transformer.r\\\": 4}"}}));
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 2.0f);
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 0.5f);   // 2/4
    }
    fs::remove(p, ec);
  }
  {   // A top-level `alpha` beside it WINS, so no file that bound before
      // the JSON was read changes strength.
    const fs::path p = scratch() / "both-meta-alpha.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }, {{"alpha", "1"},
        {"lora_adapter_metadata",
         "{\\\"transformer.lora_alpha\\\": 2}"}}));
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 1.0f);
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 0.25f);  // 1/4
    }
    fs::remove(p, ec);
  }
  {   // NEITHER still means "already at strength" -- unchanged, and the
      // reason the metadata read is a fallback and not a default.
    const fs::path p = scratch() / "no-alpha.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }));
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 0.0f);
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 1.0f);
    }
    fs::remove(p, ec);
  }
}

// ---- TaoMate-H3's spelling, and the alpha beside the file -----------

namespace {

// One adapter per DIRECTORY: the json is read from beside the file, so
// two cases sharing a directory would read each other's.
fs::path
case_dir(const char* name)
{
  const fs::path d = scratch() / name;
  std::error_code ec;
  fs::remove_all(d, ec);
  fs::create_directories(d, ec);
  return d;
}

void
write_text(const fs::path& p, const std::string& s)
{
  std::ofstream f(p);
  f << s;
}

}  // namespace

// TaoMate-H3 names its factors `<module>.lora_a` / `.lora_b` -- lowercase,
// nothing after -- and states rank and alpha only in a config.json beside
// the safetensors. Before the spelling was known NOTHING bound, which
// makes MiniMax-H3's load fail outright rather than run without it.
TEST(runtime_lora, binds_the_taomate_spelling_and_its_sibling_alpha)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  const int R = 4, K = 8, N = 6;
  std::error_code ec;

  {   // The spelling, and `config.json`'s alpha: 2 / 4 folds into A.
    const fs::path d = case_dir("taomate");
    const fs::path p = d / "adapter_model.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"blocks.0.attn.qkv_proj.lora_a", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"blocks.0.attn.qkv_proj.lora_b", {N, R}, ramp(N * R, 3.0f, 0.0f)},
        {"token_refiner.blocks.1.mlp.fc1.lora_a", {R, K},
         ramp(R * K, 1.0f, 0.0f)},
        {"token_refiner.blocks.1.mlp.fc1.lora_b", {N, R},
         ramp(N * R, 1.0f, 0.0f)},
    }, {{"format", "pt"}, {"weight_source", "generator_ema"}}));
    write_text(d / "config.json",
               "{\"rank\": 4, \"alpha\": 2.0, "
               "\"weight_source\": \"generator_ema\"}");
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 2.0f);
      EXPECT_TRUE(ad->has("blocks.0.attn.qkv_proj"));
      genai::lora::Factors qkv, fc1, absent;
      EXPECT_TRUE(ad->bind("blocks.0.attn.qkv_proj", N, K, &qkv));
      EXPECT_TRUE(ad->bind("token_refiner.blocks.1.mlp.fc1", N, K, &fc1));
      EXPECT_FALSE(ad->bind("blocks.0.attn.out_proj", N, K, &absent));
      // lora_a is A, lora_b is B: a swap would still bind a square shape.
      EXPECT_TRUE(bf16_at(qkv.a, 0) == 0.5f);
      EXPECT_TRUE(bf16_at(qkv.b, 0) == 3.0f);
      EXPECT_TRUE(ad->modules() == 2);
      EXPECT_TRUE(ad->skipped() == 0);
      // And a directory resolves the same json.
      auto ad2 = genai::lora::Adapter::open(p.string(), mc, &err);
      EXPECT_TRUE(ad2 != nullptr && ad2->metadata_alpha() == 2.0f);
    }
    // The pre-build header question sees the spelling too: MiniMax-H3
    // turns its fused SwiGLU off for an adapted fc1.
    EXPECT_TRUE(genai::lora::Adapter::file_touches(p.string(),
                                                   ".mlp.fc1.lora_"));
    fs::remove_all(d, ec);
  }
  {   // A json stating a DIFFERENT rank describes something else: the
      // fallback (at strength) stands.
    const fs::path d = case_dir("taomate-wrong-rank");
    const fs::path p = d / "a.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_a", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_b", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }));
    write_text(d / "config.json", "{\"rank\": 8, \"alpha\": 2.0}");
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 0.0f);
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 1.0f);
    }
    fs::remove_all(d, ec);
  }
  {   // peft's own save: `adapter_config.json` with r / lora_alpha, and a
      // bare header. 8 / 4 = 2.
    const fs::path d = case_dir("peft-dir");
    const fs::path p = d / "adapter_model.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }));
    write_text(d / "adapter_config.json",
               "{\"r\": 4, \"lora_alpha\": 8, \"use_rslora\": false, "
               "\"rank_pattern\": {}, \"alpha_pattern\": {}}");
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      genai::lora::Factors f;
      EXPECT_TRUE(ad->bind("m", N, K, &f));
      EXPECT_TRUE(bf16_at(f.a, 0) == 2.0f);
    }
    fs::remove_all(d, ec);
  }
  {   // rsLoRA scales by alpha / sqrt(r), and a pattern overrides it per
      // module; neither is read, so both keep the fallback whole.
    for (const char* json :
         {"{\"r\": 4, \"lora_alpha\": 8, \"use_rslora\": true}",
          "{\"r\": 4, \"lora_alpha\": 8, "
          "\"alpha_pattern\": {\"m\": 16}}"}) {
      const fs::path d = case_dir("peft-unread");
      const fs::path p = d / "adapter_model.safetensors";
      ASSERT_TRUE(write_st(p, {
          {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
          {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
      }));
      write_text(d / "adapter_config.json", json);
      std::string err;
      auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
      ASSERT_TRUE(ad != nullptr);
      if (ad) {
        EXPECT_TRUE(ad->metadata_alpha() == 0.0f);
      }
      fs::remove_all(d, ec);
    }
  }
  {   // The header's own alpha WINS over the json beside it.
    const fs::path d = case_dir("header-wins");
    const fs::path p = d / "adapter_model.safetensors";
    ASSERT_TRUE(write_st(p, {
        {"m.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 0.0f)},
        {"m.lora_B.weight", {N, R}, ramp(N * R, 1.0f, 0.0f)},
    }, {{"alpha", "1"}}));
    write_text(d / "adapter_config.json",
               "{\"r\": 4, \"lora_alpha\": 8}");
    std::string err;
    auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
    ASSERT_TRUE(ad != nullptr);
    if (ad) {
      EXPECT_TRUE(ad->metadata_alpha() == 1.0f);
    }
    fs::remove_all(d, ec);
  }
}

// ---- fusing separate projections into one -------------------------

// A = the parts stacked on the rank axis; B = each part's rows
// scattered, everything else ZERO. The values are checked, not just the
// shapes: a B that came back with the parts in the wrong bands is a
// well-shaped adapter that adds one projection's delta to another's.
TEST(runtime_lora, bind_fused_stacks_a_and_block_diagonalises_b)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const fs::path p = scratch() / "fused.safetensors";
  const int R = 2, K = 3, NP = 4;          // per part
  ASSERT_TRUE(write_st(p, {
      {"q.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 1.0f)},   // 1..6
      {"q.lora_B.weight", {NP, R}, ramp(NP * R, 10.0f, 1.0f)},
      {"k.lora_A.weight", {R, K}, ramp(R * K, 100.0f, 1.0f)},
      {"k.lora_B.weight", {NP, R}, ramp(NP * R, 200.0f, 1.0f)},
  }));
  std::string err;
  auto ad = genai::lora::Adapter::open(p.string(), mc, &err);
  ASSERT_TRUE(ad != nullptr);
  if (!ad) { return; }
  genai::lora::Factors f;
  const int N = 2 * NP;
  // DIRTY THE ALLOCATOR FIRST. Two thirds of a block-diagonal B is
  // zero, and "is zero" is only an assertion about bind_fused if the
  // memory it gets was not already zero -- a fresh Metal buffer usually
  // is, so without this the off-band checks below pass whether or not
  // anything zero-filled them. Small buffers are heap sub-allocations,
  // which is where a released one comes back.
  {
    std::vector<metal_compute::SharedBuffer> dirt;
    for (int i = 0; i < 16; ++i) {
      metal_compute::SharedBuffer b =
          mc->make_shared_buffer((std::size_t)N * 2 * R * 2);
      if (!b.empty()) {
        std::memset(b.contents(), 0xFF, b.byte_size());
        dirt.push_back(std::move(b));
      }
    }
  }
  // Flat: part 0's rows first, then part 1's.
  ASSERT_TRUE(ad->bind_fused({"q", "k"}, N, K, &f,
                             [](int pt, int r) { return pt * NP + r; }));
  EXPECT_TRUE(f.rank == 2 * R);

  // A is [2R, K]: part 0's rows then part 1's, unchanged.
  bool a_ok = true;
  for (int i = 0; i < R * K; ++i) {
    a_ok = a_ok && bf16_at(f.a, (std::size_t)i) == 1.0f + (float)i;
    a_ok = a_ok && bf16_at(f.a, (std::size_t)(R * K + i)) == 100.0f + (float)i;
  }
  EXPECT_TRUE(a_ok);

  // B is [N, 2R]: part p's rows carry its values in columns
  // [p*R, (p+1)*R) and ZERO in the other part's columns.
  bool b_ok = true;
  int nonzero = 0;
  for (int row = 0; row < N; ++row) {
    const int part = row / NP, sub = row % NP;
    const float base = part == 0 ? 10.0f : 200.0f;
    for (int col = 0; col < 2 * R; ++col) {
      const float got = bf16_at(f.b, (std::size_t)row * 2 * R + col);
      const bool in_band = col / R == part;
      const float want = in_band ? base + (float)(sub * R + col % R) : 0.0f;
      if (got != want) { b_ok = false; }
      if (got != 0.0f) { ++nonzero; }
    }
  }
  EXPECT_TRUE(b_ok);
  // Exactly half of a two-part block-diagonal is populated.
  EXPECT_TRUE(nonzero == N * R);
  EXPECT_TRUE(ad->modules() == 1);   // ONE projection, from two files

  // A row map that reorders rather than concatenates -- the shape of
  // the SwiGLU half swap. One part, same rank, permuted rows.
  genai::lora::Factors g;
  ASSERT_TRUE(ad->bind_fused({"q"}, NP, K, &g,
                             [](int, int r) { return NP - 1 - r; }));
  bool g_ok = true;
  for (int row = 0; row < NP; ++row) {
    for (int col = 0; col < R; ++col) {
      const float want = 10.0f + (float)((NP - 1 - row) * R + col);
      g_ok = g_ok && bf16_at(g.b, (std::size_t)row * R + col) == want;
    }
  }
  EXPECT_TRUE(g_ok);

  // A part the file does not carry leaves the WHOLE projection unbound:
  // half a fused adapter is not a weaker one, it is a wrong one.
  genai::lora::Factors h;
  EXPECT_FALSE(ad->bind_fused({"q", "v"}, N, K, &h,
                              [](int pt, int r) { return pt * NP + r; }));
  EXPECT_TRUE(h.empty());
  fs::remove(p, ec);
}

// ---- the Applier: does the adapter reach the GPU at all? ------------

// Everything above tests the READER. This tests the half that computes,
// and it is the half that had no test: an Applier whose kernels do not
// load returns early from every apply(), so the adapter binds, reports
// its modules, and changes NOTHING -- which is indistinguishable, from
// the outside, from an adapter that was never configured.
//
// y += scale * (x A^T) B^T, against a CPU reference.
TEST(runtime_lora, applier_computes_x_a_b_on_the_gpu)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }

  const int M = 5, K = 6, R = 3, N = 4;
  const float scale = 0.5f;

  auto bf16 = [](float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  };
  auto buf = [&](const std::vector<float>& v) {
    metal_compute::SharedBuffer b = mc->make_shared_buffer(v.size() * 2);
    auto* d = static_cast<std::uint16_t*>(b.contents());
    for (std::size_t i = 0; i < v.size(); ++i) { d[i] = bf16(v[i]); }
    return b;
  };
  // Small, exactly-representable values: bf16 has 8 mantissa bits, so
  // the inputs are exact, and so is t at a power-of-two strength. What
  // separates the GPU from the reference is then y's bf16 store, and t's
  // where the strength rounds (-0.8 below): 0.4% at worst, well inside
  // the 1% bar.
  auto seq = [](std::size_t n, float step) {
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
      v[i] = 0.25f + step * (float)(i % 7);
    }
    return v;
  };
  const std::vector<float> xv = seq((std::size_t)M * K, 0.5f);
  const std::vector<float> av = seq((std::size_t)R * K, 0.25f);
  const std::vector<float> bv = seq((std::size_t)N * R, 0.5f);
  const std::vector<float> yv = seq((std::size_t)M * N, 1.0f);

  genai::lora::Factors f;
  f.rank = R;
  f.a = buf(av);
  f.b = buf(bv);
  metal_compute::SharedBuffer x = buf(xv);
  metal_compute::SharedBuffer y = buf(yv);
  ASSERT_TRUE(!f.a.empty() && !f.b.empty() && !x.empty() && !y.empty());

  genai::lora::Applier ap;
  // THE FIRST THING THIS ANSWERS: do the kernels load? A false here is
  // an adapter that can never apply, on every family that uses this.
  ASSERT_TRUE(ap.init(mc, /*allow_mma=*/false));
  EXPECT_TRUE(ap.valid());
  ASSERT_TRUE(ap.ensure_scratch((std::size_t)M * R));

  {
    metal_compute::CommandStream st = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = st.begin_compute();
    ap.apply(enc, x, 0, f, y, 0, M, N, K, scale, /*mma_min_m=*/1 << 30);
    enc.end();
    std::string gerr;
    ASSERT_TRUE(st.commit().wait_ok(&gerr));
  }

  // Reference in f32 over the bf16-rounded inputs.
  auto rd = [&](const metal_compute::SharedBuffer& b, std::size_t i) {
    const std::uint32_t u =
        (std::uint32_t)static_cast<const std::uint16_t*>(b.contents())[i] << 16;
    float o;
    std::memcpy(&o, &u, 4);
    return o;
  };
  // The cells of `out` that are not y + s (x A^T) B^T.
  auto wrong_cells = [&](const metal_compute::SharedBuffer& out, float s) {
    int wrong = 0;
    double worst = 0.0;
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int r = 0; r < R; ++r) {
          double t = 0.0;
          for (int k = 0; k < K; ++k) {
            t += (double)rd(x, (std::size_t)m * K + k) *
                 (double)rd(f.a, (std::size_t)r * K + k);
          }
          acc += t * (double)rd(f.b, (std::size_t)n * R + r);
        }
        const double want =
            (double)yv[(std::size_t)m * N + n] + (double)s * acc;
        const double got = rd(out, (std::size_t)m * N + n);
        const double rel =
            std::fabs(got - want) / std::max(1e-6, std::fabs(want));
        worst = std::max(worst, rel);
        if (rel > 1e-2) { ++wrong; }
      }
    }
    if (wrong != 0) {
      std::printf("[runtime_lora] applier at %.2f: %d of %d cells wrong, "
                  "worst rel %.4f\n", s, wrong, M * N, worst);
    }
    return wrong;
  };
  EXPECT_TRUE(wrong_cells(y, scale) == 0);

  // A NEGATIVE strength subtracts the adapter -- a slider LoRA turned the
  // other way, a style taken out. Nothing may read the strength as a
  // magnitude: it rides t, sign and all.
  //
  // And not a power of two: at +-0.5 the scaled tile's multiply below is
  // exact, so its rounding never ran. At -0.8 every one of t's 15 values
  // rounds there; the worst cell is then 0.33% from the reference, on
  // either route (the smallest |want| 12.4), against the 1% bar.
  const float neg = -0.8f;
  metal_compute::SharedBuffer yn = buf(yv);
  {
    metal_compute::CommandStream st = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = st.begin_compute();
    ap.apply(enc, x, 0, f, yn, 0, M, N, K, neg, /*mma_min_m=*/1 << 30);
    enc.end();
    std::string gerr;
    ASSERT_TRUE(st.commit().wait_ok(&gerr));
  }
  EXPECT_TRUE(wrong_cells(yn, neg) == 0);
  // And on the matrix cores, where the FIRST GEMM's tile carries it.
  // ENGAGEMENT FIRST: a tile that does not resolve sends apply() down
  // the steel pair without a word, and this arm would then pass having
  // run steel twice. At M = 5 >= mma_min_m and rank 3 <= 64, the tile
  // route_a_ takes is the 64-wide scaled one.
  if (mc->supports_matrix_cores()) {
    metal_compute::ComputeLibrary lmma =
        mc->load_library("dense_gemm_mma_bf16");
    ASSERT_TRUE(lmma.function("dense_gemm_mma_t_scaled_f16").valid());
    genai::lora::Applier mma;
    ASSERT_TRUE(mma.init(mc, /*allow_mma=*/true));
    ASSERT_TRUE(mma.ensure_scratch((std::size_t)M * R));
    metal_compute::SharedBuffer ym = buf(yv);
    metal_compute::CommandStream st = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = st.begin_compute();
    mma.apply(enc, x, 0, f, ym, 0, M, N, K, neg, /*mma_min_m=*/1);
    enc.end();
    std::string gerr;
    ASSERT_TRUE(st.commit().wait_ok(&gerr));
    EXPECT_TRUE(wrong_cells(ym, neg) == 0);
  }

  // Scale 0 must be EXACTLY off -- not a pair of roundings that cancel.
  metal_compute::SharedBuffer y2 = buf(yv);
  {
    metal_compute::CommandStream st = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = st.begin_compute();
    ap.apply(enc, x, 0, f, y2, 0, M, N, K, 0.0f, 1 << 30);
    enc.end();
    std::string gerr;
    ASSERT_TRUE(st.commit().wait_ok(&gerr));
  }
  bool untouched = true;
  for (int i = 0; i < M * N; ++i) {
    untouched = untouched &&
                rd(y2, (std::size_t)i) == rd(buf(yv), (std::size_t)i);
  }
  EXPECT_TRUE(untouched);
}

// ---- telling a CONVERTED fusion from a TRAINED one ------------------

// The structural question behind the qkv-grouping check.
//
// A fusion CONVERTED from separate q/k/v is block-diagonal by
// construction, and its bands are a claim about which rows of the base
// are q, k and v -- a claim that is wrong on a base grouped the other
// way. One trained DIRECTLY on the fused projection is dense and makes
// no claim at all. Asking the FACTORS is what tells them apart; asking
// "is it fused" cannot, and a check that did warned about correct
// pairings.
TEST(runtime_lora, block_diagonal_tells_a_converted_fusion_from_a_trained_one)
{
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  std::error_code ec;
  fs::create_directories(scratch(), ec);
  const int R = 2, K = 3, NP = 4, N = 3 * NP;   // 3 parts

  // CONVERTED: built by bind_fused, so block-diagonal by construction.
  const fs::path pc = scratch() / "converted.safetensors";
  ASSERT_TRUE(write_st(pc, {
      {"q.lora_A.weight", {R, K}, ramp(R * K, 1.0f, 1.0f)},
      {"q.lora_B.weight", {NP, R}, ramp(NP * R, 1.0f, 1.0f)},
      {"k.lora_A.weight", {R, K}, ramp(R * K, 2.0f, 1.0f)},
      {"k.lora_B.weight", {NP, R}, ramp(NP * R, 2.0f, 1.0f)},
      {"v.lora_A.weight", {R, K}, ramp(R * K, 3.0f, 1.0f)},
      {"v.lora_B.weight", {NP, R}, ramp(NP * R, 3.0f, 1.0f)},
  }));
  std::string err;
  auto ac = genai::lora::Adapter::open(pc.string(), mc, &err);
  ASSERT_TRUE(ac != nullptr);
  if (!ac) { return; }
  genai::lora::Factors conv;
  ASSERT_TRUE(ac->bind_fused({"q", "k", "v"}, N, K, &conv,
                             [](int pt, int r) { return pt * NP + r; }));
  EXPECT_TRUE(genai::lora::Adapter::block_diagonal_b(conv, 3, N));

  // TRAINED: one dense B over the whole fused width, which is what
  // larryvrh's Turbo adapter is. Same shape, different provenance.
  const fs::path pt = scratch() / "trained.safetensors";
  ASSERT_TRUE(write_st(pt, {
      {"qkv.lora_A.weight", {3 * R, K}, ramp(3 * R * K, 1.0f, 1.0f)},
      {"qkv.lora_B.weight", {N, 3 * R}, ramp(N * 3 * R, 1.0f, 1.0f)},
  }));
  auto at = genai::lora::Adapter::open(pt.string(), mc, &err);
  ASSERT_TRUE(at != nullptr);
  if (!at) { return; }
  genai::lora::Factors trained;
  // rank is 3R (A's rows); K is A's columns, as for any other module.
  ASSERT_TRUE(at->bind("qkv", N, K, &trained));
  EXPECT_FALSE(genai::lora::Adapter::block_diagonal_b(trained, 3, N));

  // A rank that does not divide by the part count is not one of these
  // either -- and must not be read as one.
  EXPECT_FALSE(genai::lora::Adapter::block_diagonal_b(conv, 4, N));

  // ---- and the repair -------------------------------------------
  // Reversing the flat band order is a permutation, so every row keeps
  // its values and only its position changes.
  std::vector<float> before;
  for (int i = 0; i < N * 3 * R; ++i) {
    before.push_back(bf16_at(conv.b, (std::size_t)i));
  }
  ASSERT_TRUE(genai::lora::Adapter::permute_b_rows(
      &conv, N, [](int, int r) { return N - 1 - r; }));
  bool moved = true;
  for (int row = 0; row < N; ++row) {
    for (int c = 0; c < 3 * R; ++c) {
      const float got = bf16_at(conv.b, (std::size_t)row * 3 * R + c);
      const float want = before[(std::size_t)(N - 1 - row) * 3 * R + c];
      if (got != want) { moved = false; }
    }
  }
  EXPECT_TRUE(moved);

  // A map that is NOT a permutation leaves the factors ALONE. A
  // half-scrambled B would be worse than the order already there.
  std::vector<float> now;
  for (int i = 0; i < N * 3 * R; ++i) {
    now.push_back(bf16_at(conv.b, (std::size_t)i));
  }
  EXPECT_FALSE(genai::lora::Adapter::permute_b_rows(
      &conv, N, [](int, int) { return 0; }));       // every row -> 0
  bool untouched = true;
  for (int i = 0; i < N * 3 * R; ++i) {
    if (bf16_at(conv.b, (std::size_t)i) != now[(std::size_t)i]) {
      untouched = false;
    }
  }
  EXPECT_TRUE(untouched);
  fs::remove(pc, ec); fs::remove(pt, ec);
}

// THE 2 GB LINE. The second GEMM accumulates scale * (x A^T) B^T INTO the
// projection's own output, and on the matrix-core route a tile past 2^31
// BYTES of any operand stores nothing -- with the stream reporting
// success. A 4096^2 FLUX.3 feed-forward's output is [65616, 18432] bf16,
// 2.42 GB: unbanded, every row past ~58254 kept the base result and lost
// the adapter. Rows on both sides of the line are checked against the
// arithmetic; on a GPU without matrix cores this runs the steel route,
// which has no such line, and passes for that reason.
TEST(runtime_lora, the_adapter_reaches_rows_past_the_2gb_line)
{
  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  // Rank 128: the accumulating second GEMM takes the matrix-core tile
  // only from there (route_b_); below it, steel -- which has no line,
  // and a rank-8 version of this test passed on the unbanded code.
  const int M = 65616, N = 18432, K = 3072, R = 128;
  auto bf = [](float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return (std::uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  };
  auto fl = [](std::uint16_t h) {
    const std::uint32_t u = (std::uint32_t)h << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  auto val = [](std::size_t i, unsigned s) {
    const std::uint32_t h = (std::uint32_t)(i * 2654435761u) ^ (s * 40503u);
    return ((float)(h % 2001u) - 1000.0f) / 1000.0f;
  };
  metal_compute::SharedBuffer x =
      mc->make_shared_buffer((std::size_t)M * K * 2);
  metal_compute::SharedBuffer y =
      mc->make_shared_buffer((std::size_t)M * N * 2);
  genai::lora::Factors f;
  f.rank = R;
  f.a = mc->make_shared_buffer((std::size_t)R * K * 2);
  f.b = mc->make_shared_buffer((std::size_t)N * R * 2);
  ASSERT_TRUE(!x.empty() && !y.empty() && !f.a.empty() && !f.b.empty());
  if (x.empty() || y.empty() || f.a.empty() || f.b.empty()) { return; }
  auto* xp = static_cast<std::uint16_t*>(x.contents());
  auto* ap = static_cast<std::uint16_t*>(f.a.contents());
  auto* bp = static_cast<std::uint16_t*>(f.b.contents());
  for (std::size_t i = 0; i < (std::size_t)M * K; ++i) {
    xp[i] = bf(val(i, 1));
  }
  for (std::size_t i = 0; i < (std::size_t)R * K; ++i) {
    ap[i] = bf(0.02f * val(i, 2));
  }
  for (std::size_t i = 0; i < (std::size_t)N * R; ++i) {
    bp[i] = bf(val(i, 3));
  }
  std::memset(y.contents(), 0, (std::size_t)M * N * 2);

  genai::lora::Applier app;
  ASSERT_TRUE(app.init(mc, /*allow_mma=*/true));
  ASSERT_TRUE(app.ensure_scratch((std::size_t)M * R));
  {
    metal_compute::CommandStream st = mc->make_command_stream();
    metal_compute::ComputeEncoder enc = st.begin_compute();
    app.apply(enc, x, 0, f, y, 0, M, N, K, 1.0f, 64, 0);
    enc.end();
    std::string err;
    ASSERT_TRUE(st.commit().wait_ok(&err));
  }
  const auto* yp = static_cast<const std::uint16_t*>(y.contents());
  // The line in ROWS of y: 2^31 bytes / (N * 2).
  const int line = (int)((((std::size_t)1 << 31) - 1) / ((std::size_t)N * 2));
  int checked = 0, past = 0, bad = 0;
  for (int m : {0, 1234, line - 1, line, line + 1, 60000, 63333, M - 1}) {
    double t[R];
    for (int j = 0; j < R; ++j) {
      double s = 0.0;
      for (int k = 0; k < K; ++k) {
        s += (double)fl(xp[(std::size_t)m * K + k]) *
             (double)fl(ap[(std::size_t)j * K + k]);
      }
      t[j] = fl(bf((float)s));                 // t is kept in bf16
    }
    for (int n : {0, 777, 9216, N - 1}) {
      double want = 0.0;
      for (int j = 0; j < R; ++j) {
        want += t[j] * (double)fl(bp[(std::size_t)n * R + j]);
      }
      const double got = fl(yp[(std::size_t)m * N + n]);
      ++checked;
      if (m >= line) { ++past; }
      if (std::fabs(got - want) > 0.02 * std::fabs(want) + 0.02) { ++bad; }
    }
  }
  std::printf("[runtime_lora] %s route, %d x %d output (%.2f GB): %d of %d "
              "sampled outputs wrong (%d past the 2 GB line at row %d)\n",
              mc->supports_matrix_cores() ? "matrix-core" : "steel", M, N,
              (double)M * N * 2 / 1e9, bad, checked, past, line);
  EXPECT_TRUE(past > 0);
  EXPECT_TRUE(bad == 0);
}
