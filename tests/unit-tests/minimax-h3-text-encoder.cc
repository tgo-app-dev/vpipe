// MiniMax-H3's text conditioning: the Qwen3-VL-32B tap.
//
// The checkpoint is 62 GB on a 64 GB box, so this runs at TRUNCATED
// depth -- the tap is overridden to a shallow layer and the reference is
// built to match. That is not a weaker test of the thing most likely to
// be wrong: what a depth-2 run pins is the tap CONVENTION, the verbatim
// tokenization and the rope, and every one of those is depth-independent.
// The production tap index (50) is a constant read from the reference's
// own `get_qwen3vl_prompt_embeds()` default, not something a golden can
// establish.
//
// What it checks:
//
//   * the prompt is tokenized VERBATIM -- no chat template, no BOS/EOS.
//     Every other diffusion text encoder here wraps the prompt in
//     something, so the wrong default is a live hazard rather than a
//     hypothetical one.
//   * HF's `output_hidden_states[k]` is the UN-NORMED residual after
//     layer k-1, so a tap of k maps to 0-indexed layer k-1 and the
//     model's own final norm is never applied.
//   * plain 1-D rope reproduces Qwen3-VL's interleaved mROPE on a
//     text-only prompt. With no vision block all three position axes
//     carry the sequence position, so channel c sees pos*inv_freq[c]
//     whichever mrope section owns it -- but that is an argument, and
//     this is the measurement.
//
// Env: VPIPE_MINIMAX_H3_TEXT_ENC_PATH, VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN;
// VPIPE_DRAWTHINGS_QWEN3VL_CKPT (Draw Things' qwen_3_vl_32b_50_i8x.ckpt)
// for the weights-from-a-.ckpt test.

#include "minitest.h"
#include "tests/unit-tests/residency-reserve.h"

#include "apple-silicon/metal-compute/metal-compute.h"
#include "apple-silicon/metal-compute/shared-buffer.h"
#include "common/flex-data.h"
#include "common/perf-flops.h"
#include "common/session.h"
#include "stages/model-quantize-stage.h"
#include "generative-models/minimax-h3/metal-minimax-h3-video-vae.h"
#include "generative-models/minimax-h3/minimax-h3-image.h"
#include "generative-models/minimax-h3/minimax-h3-layout.h"
#include "generative-models/minimax-h3/minimax-h3-reference-encoder.h"
#include "generative-models/minimax-h3/minimax-h3-text-encoder.h"
#include "generative-models/llama3/metal-llama-weights.h"
#include "generative-models/qwen3/metal-qwen-model.h"
#include "generative-models/shared/stream-sizing.h"
#include "stages/model-memory.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace vpipe;
using namespace vpipe::genai;
using metal_compute::MetalCompute;
using metal_compute::SharedBuffer;
namespace fs = std::filesystem;

namespace {

// gen_text_enc_golden.py's prompt, verbatim.
constexpr const char* kPrompt =
    "A red fox trots across a snowy field at dawn, breath steaming, "
    "while a distant church bell rings twice.";

std::vector<float>
read_f32_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::vector<float> out;
  if (!in) { return out; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  out.resize((std::size_t)n / 4);
  in.read(reinterpret_cast<char*>(out.data()), n);
  return out;
}

std::vector<std::int32_t>
read_i32_(const std::string& path)
{
  std::ifstream in(path, std::ios::binary);
  std::vector<std::int32_t> out;
  if (!in) { return out; }
  in.seekg(0, std::ios::end);
  const std::streamoff n = in.tellg();
  in.seekg(0, std::ios::beg);
  out.resize((std::size_t)n / 4);
  in.read(reinterpret_cast<char*>(out.data()), n);
  return out;
}

float
bf16_to_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// The vision tower emits its native compute element, which is f16 unless
// it was built bf16 -- both are two bytes, so guessing wrong reads
// plausible garbage rather than crashing. Ask the tower.
float
vis_elt_(std::uint16_t v, bool bf16)
{
  if (bf16) { return bf16_to_f32_(v); }
  _Float16 h;
  std::memcpy(&h, &v, 2);
  return (float)h;
}

// A safetensors file of NAMED, EMPTY-ish tensors. Only the header is
// read by the floor query -- it sums `nbytes` from the shapes -- so the
// bodies are zeros and the file stays small enough to write per run.
bool
write_named_st_(const fs::path& p,
                const std::vector<std::pair<std::string, int>>& ts)
{
  std::string hdr = "{";
  std::uint64_t off = 0;
  for (std::size_t i = 0; i < ts.size(); ++i) {
    const std::uint64_t n = (std::uint64_t)ts[i].second * 2;
    hdr += (i ? "," : "");
    hdr += "\"" + ts[i].first + "\":{\"dtype\":\"BF16\",\"shape\":[" +
           std::to_string(ts[i].second) + "],\"data_offsets\":[" +
           std::to_string(off) + "," + std::to_string(off + n) + "]}";
    off += n;
  }
  hdr += "}";
  std::ofstream f(p, std::ios::binary);
  if (!f) { return false; }
  const std::uint64_t hl = hdr.size();
  f.write(reinterpret_cast<const char*>(&hl), 8);
  f.write(hdr.data(), (std::streamsize)hdr.size());
  const std::vector<char> zero((std::size_t)off, 0);
  f.write(zero.data(), (std::streamsize)zero.size());
  return (bool)f;
}

// One synthetic encoder checkpoint under `stem`: a trunk, and four
// layers of which the last is the widest.
bool
write_encoder_(const fs::path& file, const std::string& stem)
{
  std::vector<std::pair<std::string, int>> ts = {
      {"model.visual.patch_embed.proj.weight", 64},
      {stem.rfind("model.language_model.", 0) == 0
           ? "model.language_model.embed_tokens.weight"
           : "model.embed_tokens.weight", 256},
  };
  for (int l = 0; l < 4; ++l) {
    const std::string p = stem + std::to_string(l) + ".";
    ts.push_back({p + "self_attn.q_proj.weight", 32 * (l + 1)});
    ts.push_back({p + "mlp.gate_proj.weight", 64 * (l + 1)});
  }
  return write_named_st_(file, ts);
}

}  // namespace

// ---- the streaming FLOOR, under both name spellings ------------------
//
// The floor is what the resource plan credits a streaming encoder with,
// and a floor of 0 does not mean "unknown" -- it means "this cannot be
// reduced", so the whole checkpoint is counted resident for the whole
// conditioning phase.
//
// The stem is therefore load-bearing, and there are TWO of them: the
// diffusers checkpoint nests the text stack under
// `model.language_model.`, Comfy-Org's conversion drops that segment.
// Measuring only the repack's spelling reported no floor for the
// RELEASED checkpoint -- MEASURED on MiniMaxAI/MiniMax-H3 FL2VA, 63624
// MB counted where the encoder streams to 5963, which put a graph that
// runs at a 64201 MB peak and warned it could not fit.
//
// No model and no GPU: the query reads a safetensors header.
TEST(minimax_h3_text_enc, streaming_floor_sees_both_layer_spellings)
{
  const fs::path root = fs::temp_directory_path() / "vpipe-h3-encfloor";
  std::error_code ec;
  fs::remove_all(root, ec);
  fs::create_directories(root, ec);

  for (const char* stem : {"model.language_model.layers.",
                           "model.layers."}) {
    const fs::path f = root / "model.safetensors";
    fs::remove(f, ec);
    ASSERT_TRUE(write_encoder_(f, stem));

    const std::size_t floor =
        MiniMaxH3TextEncoder::streaming_floor_bytes(f.string());
    const std::size_t total = (std::size_t)fs::file_size(f, ec);
    std::printf("[minimax_h3_text_enc] stem '%s': floor %zu of %zu bytes\n",
                stem, floor, total);
    // A floor at all -- this is what the diffusers spelling did not get.
    EXPECT_TRUE(floor > 0);
    // trunk (64+256 elems) + two widest layers (2 * 96 * 4 elems), in
    // bytes, and it must be strictly under the whole checkpoint or it
    // is not a reduction.
    EXPECT_TRUE(floor == (std::size_t)(64 + 256 + 2 * (32 * 4 + 64 * 4)) * 2);
    EXPECT_TRUE(floor < total);
  }
  fs::remove_all(root, ec);
}

// ---- the vision tower's VIDEO path (ref2va video references) ---------

TEST(minimax_h3_text_enc, vision_video_matches_golden)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* gd   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN");
  if (root == nullptr || *root == '\0' || gd == nullptr || *gd == '\0') {
    return;
  }
  std::ifstream in(std::string(gd) + "/vision_video_golden.json");
  if (!in) {
    std::printf("[minimax_h3_text_enc] no vision_video_golden.json\n");
    return;
  }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (...) {
    return;
  }
  if (!fd.is_object()) { return; }
  auto o = fd.as_object();
  auto geti = [&](const char* k) {
    return o.contains(k) ? (int)o.at(k).as_int(0) : 0;
  };
  const int frames = geti("frames"), Hh = geti("height"), Ww = geti("width");
  const int g_t = geti("grid_t"), g_h = geti("grid_h"), g_w = geti("grid_w");
  const int n_tok = geti("n_tokens"), outh = geti("out_hidden");
  std::vector<float> pix, emb;
  {
    FlexData p = o.at("pixels");
    for (auto v : p.as_real_span()) { pix.push_back((float)v); }
    FlexData e = o.at("embeddings");
    for (auto v : e.as_real_span()) { emb.push_back((float)v); }
  }
  if (frames <= 0 || pix.empty() || emb.empty()) { return; }

  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }

  genai::MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  if (!genai::MiniMaxH3TextEncoder::config_from_json(root, cfg, &err)) {
    std::printf("[minimax_h3_text_enc] config: %s\n", err.c_str());
    return;
  }
  auto tower = genai::MiniMaxH3TextEncoder::load_vision(root, mc, cfg, &err);
  if (!tower) {
    std::printf("[minimax_h3_text_enc] vision load failed: %s\n", err.c_str());
    return;
  }

  // The golden stores frames [f, H, W, 3]; the tower wants `frames`
  // consecutive [3, H, W] planes.
  std::vector<std::uint8_t> rgb((std::size_t)frames * 3 * Hh * Ww);
  for (int f = 0; f < frames; ++f) {
    for (int y = 0; y < Hh; ++y) {
      for (int x = 0; x < Ww; ++x) {
        for (int c = 0; c < 3; ++c) {
          rgb[((std::size_t)f * 3 + c) * Hh * Ww + (std::size_t)y * Ww + x] =
              (std::uint8_t)pix[(((std::size_t)f * Hh + y) * Ww + x) * 3 + c];
        }
      }
    }
  }

  genai::MetalQwenVisionEncoder::Result r =
      tower->encode_video(rgb.data(), frames, Hh, Ww);
  std::printf("[minimax_h3_text_enc] clip %dx%dx%d -> grid %dx%dx%d, "
              "%d tokens (golden %d)\n", frames, Hh, Ww, r.grid_t, r.grid_h,
              r.grid_w, r.n_tokens, n_tok);
  // The GRID is checked before the values: a clip resized by the image
  // rule instead of the video one lands on a different canvas, and then
  // every token is computed from the wrong pixels while still looking
  // like a plausible embedding.
  EXPECT_TRUE(r.grid_t == g_t);
  EXPECT_TRUE(r.grid_h == g_h);
  EXPECT_TRUE(r.grid_w == g_w);
  EXPECT_TRUE(r.n_tokens == n_tok);
  EXPECT_TRUE(r.out_hidden == outh);
  if (r.n_tokens != n_tok || r.out_hidden != outh) { return; }

  std::vector<float> got((std::size_t)n_tok * outh, 0.0f);
  const auto* src = static_cast<const std::uint16_t*>(r.embeddings.contents());
  for (std::size_t i = 0; i < got.size(); ++i) {
    got[i] = vis_elt_(src[i], tower->is_bf16());
  }

  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = (double)got[i] - (double)emb[i];
    num += d * d;
    den += (double)emb[i] * (double)emb[i];
  }
  const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
  std::printf("[minimax_h3_text_enc] video tower rel-L2 = %.4e\n", rel);
  // The bar is set by the STORAGE DTYPE, not by the arithmetic. Both
  // sides run bf16 here, because that is what the H3 pipeline runs (the
  // whole conditioner is bf16 and the tower is part of it), and bf16's
  // 8 mantissa bits over 27 blocks are worth a few percent on their own.
  //
  // MEASURED on this golden, same code, same weights:
  //   f16 tower vs an fp32 reference   0.0141
  //   bf16 tower vs an fp32 reference  0.0507
  //   bf16 tower vs this bf16 golden   0.0325
  // The 0.0141 is the one that says the LOGIC is right; a real defect
  // does not land anywhere near it. For scale, running the attention
  // across temporal cells instead of within each -- the bug this test
  // was written to catch -- measured 0.79.
  EXPECT_TRUE(rel < 6e-2);

  // A clip whose temporal cells all produced the SAME tokens would pass
  // a loose rel-L2 if the reference happened to be near-static, so check
  // the two cells actually differ: the patchify has to be reading a
  // different pair of frames per cell.
  if (r.grid_t >= 2) {
    const std::size_t per = (std::size_t)(n_tok / r.grid_t) * outh;
    double diff = 0.0, base = 0.0;
    for (std::size_t i = 0; i < per; ++i) {
      const double d = (double)got[i] - (double)got[per + i];
      diff += d * d;
      base += (double)got[i] * (double)got[i];
    }
    const double sep = base > 0.0 ? std::sqrt(diff / base) : 0.0;
    std::printf("[minimax_h3_text_enc] cell 0 vs cell 1 differ by %.4f\n", sep);
    EXPECT_TRUE(sep > 1e-3);
  }
}

// The IMAGE path, over the same tower.
//
// The video work refactored code the image path shares -- the per-cell
// attention loop runs once for an image, and the transposes gained
// offsets that are zero there -- so this exists to say that in a
// measurement rather than in an argument. Image references are also
// most of a `ref2va` request (up to 9 of them, against 3 clips).
//
// The geometry is chosen to land on the canvas UNCHANGED, so what is
// compared is the tower alone: an input the resize actually moves would
// fold in vpipe's bilinear against the processor's antialiased bicubic,
// which is a real difference but a different one.
TEST(minimax_h3_text_enc, vision_image_matches_golden)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* gd   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN");
  if (root == nullptr || *root == '\0' || gd == nullptr || *gd == '\0') {
    return;
  }
  std::ifstream in(std::string(gd) + "/vision_image_golden.json");
  if (!in) { return; }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (...) {
    return;
  }
  if (!fd.is_object()) { return; }
  auto o = fd.as_object();
  auto geti = [&](const char* k) {
    return o.contains(k) ? (int)o.at(k).as_int(0) : 0;
  };
  const int Hh = geti("height"), Ww = geti("width");
  const int g_h = geti("grid_h"), g_w = geti("grid_w");
  const int n_tok = geti("n_tokens"), outh = geti("out_hidden");
  std::vector<float> pix, emb;
  for (auto v : o.at("pixels").as_real_span()) { pix.push_back((float)v); }
  for (auto v : o.at("embeddings").as_real_span()) { emb.push_back((float)v); }
  if (pix.empty() || emb.empty()) { return; }

  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  genai::MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  if (!genai::MiniMaxH3TextEncoder::config_from_json(root, cfg, &err)) { return; }
  auto tower = genai::MiniMaxH3TextEncoder::load_vision(root, mc, cfg, &err);
  if (!tower) { return; }

  std::vector<std::uint8_t> rgb((std::size_t)3 * Hh * Ww);
  for (int y = 0; y < Hh; ++y) {
    for (int x = 0; x < Ww; ++x) {
      for (int c = 0; c < 3; ++c) {
        rgb[(std::size_t)c * Hh * Ww + (std::size_t)y * Ww + x] =
            (std::uint8_t)pix[((std::size_t)y * Ww + x) * 3 + c];
      }
    }
  }

  namespace pf = vpipe::perf_flops;
  const std::uint64_t f0 = tower->flops_counted();
  const pf::Totals g0 = pf::totals(pf::kGpu);
  genai::MetalQwenVisionEncoder::Result r = tower->encode(rgb.data(), Hh, Ww);
  std::printf("[minimax_h3_text_enc] image %dx%d -> grid %dx%dx%d, %d tokens "
              "(golden %d)\n", Hh, Ww, r.grid_t, r.grid_h, r.grid_w,
              r.n_tokens, n_tok);
  {
    // perf-flops: the tower's count against its shapes -- patch embed,
    // per block q|k|v, o, fc1, fc2 and the cell's attention, every
    // deepstack merger, the main merger -- and the meter credited it.
    const auto& vc = tower->config();
    const std::uint64_t np = (std::uint64_t)r.grid_t * r.grid_h * r.grid_w;
    const std::uint64_t S2 = (std::uint64_t)vc.spatial_merge *
                             vc.spatial_merge;
    const std::uint64_t ni = np / S2, h = vc.hidden, I = vc.intermediate;
    const std::uint64_t md = S2 * h, oh = vc.out_hidden;
    const std::uint64_t fd = (std::uint64_t)vc.temporal_patch *
                             vc.patch_size * vc.patch_size * 3;
    const std::uint64_t cell = (std::uint64_t)r.grid_h * r.grid_w;
    const std::uint64_t block =
        2 * np * (3 * h * h + h * h + 2 * h * I) +
        4ull * vc.n_heads * vc.head_dim() * cell * cell * r.grid_t;
    const std::uint64_t merger = 2 * ni * (md * md + oh * md);
    const std::uint64_t derived =
        2 * np * h * fd + block * (std::uint64_t)vc.depth +
        merger * (1 + vc.deepstack_indexes.size());
    const std::uint64_t counted = tower->flops_counted() - f0;
    std::uint64_t credited = 0;
    for (int i = 0; i < 400; ++i) {
      credited = pf::totals(pf::kGpu).flops - g0.flops;
      if (credited >= counted) { break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    std::printf("[minimax_h3_text_enc] tower: counted %.6f TFLOP, derived "
                "%.6f, credited %.6f\n", counted * 1e-12, derived * 1e-12,
                credited * 1e-12);
    EXPECT_TRUE(counted == derived);
    EXPECT_TRUE(credited == counted);
  }
  EXPECT_TRUE(r.grid_t == 1);
  EXPECT_TRUE(r.grid_h == g_h);
  EXPECT_TRUE(r.grid_w == g_w);
  EXPECT_TRUE(r.n_tokens == n_tok);
  if (r.n_tokens != n_tok || r.out_hidden != outh) {
    EXPECT_TRUE(false);
    return;
  }

  const auto* src = static_cast<const std::uint16_t*>(r.embeddings.contents());
  double num = 0.0, den = 0.0;
  for (std::size_t i = 0; i < emb.size(); ++i) {
    const double d = (double)vis_elt_(src[i], tower->is_bf16()) - (double)emb[i];
    num += d * d;
    den += (double)emb[i] * (double)emb[i];
  }
  const double rel = den > 0.0 ? std::sqrt(num / den) : 1.0;
  std::printf("[minimax_h3_text_enc] image tower rel-L2 = %.4e\n", rel);
  EXPECT_TRUE(rel < 6e-2);   // same bf16 bar as the video twin
}

// ---- the ref2va presentation -----------------------------------------
//
// Checked WITHOUT running the conditioner: the labels, their per-modality
// numbering, the audio-before-video ordering, the block timestamps, the
// pad counts, the modality tags and the rotary layout are all decided
// before a single layer runs, and every one of them fails silently -- the
// conditioner still returns a well-shaped hidden state, built from a
// different prompt than the model was trained to read.
//
// The tap is truncated to one layer so this costs a load rather than a
// 32B forward; nothing it checks depends on depth.
TEST(minimax_h3_text_enc, ref2va_presentation_matches_golden)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* gd   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN");
  if (root == nullptr || *root == '\0' || gd == nullptr || *gd == '\0') {
    return;
  }
  std::ifstream in(std::string(gd) + "/presentation_golden.json");
  if (!in) {
    std::printf("[minimax_h3_text_enc] no presentation_golden.json\n");
    return;
  }
  FlexData fd;
  try {
    fd = FlexData::from_json(in);
  } catch (...) {
    return;
  }
  if (!fd.is_object()) { return; }
  auto o = fd.as_object();
  auto geti = [&](const char* k) {
    return o.contains(k) ? (int)o.at(k).as_int(0) : 0;
  };
  const int ig_h = geti("image_grid_h"), ig_w = geti("image_grid_w");
  const int vg_h = geti("video_grid_h"), vg_w = geti("video_grid_w");
  const int blocks = geti("video_blocks"), sampled = geti("sampled_frames");
  std::string prompt;
  if (o.contains("prompt")) { prompt = std::string(o.at("prompt").as_string()); }
  // Each span is bound to an OWNING local first: as_int_span() returns a
  // view, so reading it straight off `o.at(...)` walks a destroyed
  // temporary -- which reads as a golden full of zeros rather than as a
  // crash.
  std::vector<int> want_ids, want_tags, want_mrope;
  std::vector<float> want_secs;
  {
    FlexData a = o.at("ids");
    for (auto v : a.as_int_span()) { want_ids.push_back((int)v); }
    FlexData b = o.at("tags");
    for (auto v : b.as_int_span()) { want_tags.push_back((int)v); }
    FlexData c = o.at("mrope");
    for (auto v : c.as_int_span()) { want_mrope.push_back((int)v); }
    FlexData d = o.at("block_seconds");
    for (auto v : d.as_real_span()) { want_secs.push_back((float)v); }
  }
  if (want_ids.empty() || prompt.empty()) { return; }

  Session sess;
  metal_compute::MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  genai::MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  if (!genai::MiniMaxH3TextEncoder::config_from_json(root, cfg, &err)) {
    std::printf("[minimax_h3_text_enc] config: %s\n", err.c_str());
    return;
  }
  cfg.tap = 1;                       // one layer: this test never runs it
  auto enc = genai::MiniMaxH3TextEncoder::load(root, mc, nullptr, cfg);
  if (!enc) {
    std::printf("[minimax_h3_text_enc] load failed\n");
    return;
  }

  // The timestamps are computed, not taken from the golden -- they are
  // part of what is under test. 5 sampled frames merge into 3 blocks,
  // the last repeating, and "%.1f" rounds 0.25 to "0.2" (half to even).
  const std::vector<float> secs =
      genai::MiniMaxH3TextEncoder::video_block_seconds(sampled);
  EXPECT_TRUE((int)secs.size() == blocks);
  bool secs_ok = secs.size() == want_secs.size();
  for (std::size_t i = 0; i < secs.size() && secs_ok; ++i) {
    secs_ok = std::fabs(secs[i] - want_secs[i]) < 1e-6f;
  }
  if (!secs_ok) {
    std::printf("[minimax_h3_text_enc] block seconds differ\n");
  }
  EXPECT_TRUE(secs_ok);

  // Only the GEOMETRY of a tower result is read here, so the buffers
  // stay empty -- the presentation is built before any pixels matter.
  genai::MetalQwenVisionEncoder::Result img;
  img.grid_h = ig_h; img.grid_w = ig_w; img.grid_t = 1;
  img.n_tokens = ig_h * ig_w / 4;
  img.out_hidden = cfg.text_dim;
  genai::MetalQwenVisionEncoder::Result vid;
  vid.grid_h = vg_h; vid.grid_w = vg_w; vid.grid_t = blocks;
  vid.n_tokens = blocks * vg_h * vg_w / 4;
  vid.out_hidden = cfg.text_dim;

  using Ref = genai::MiniMaxH3TextEncoder::Reference;
  std::vector<Ref> refs(3);
  refs[0].kind = Ref::Kind::kImage;
  refs[0].vision = &img;
  refs[1].kind = Ref::Kind::kVideo;
  refs[1].vision = &vid;
  refs[1].block_seconds = secs;
  refs[1].has_audio = true;
  refs[2].kind = Ref::Kind::kAudio;
  refs[2].has_audio = true;

  genai::MiniMaxH3TextEncoder::Presentation P;
  if (!enc->build_presentation(refs, prompt, &P, &err)) {
    std::printf("[minimax_h3_text_enc] presentation: %s\n", err.c_str());
    EXPECT_TRUE(false);
    return;
  }
  std::printf("[minimax_h3_text_enc] presentation %d tokens (golden %d), "
              "%d vision runs\n", P.size(), (int)want_ids.size(),
              (int)P.runs.size());
  EXPECT_TRUE(P.size() == (int)want_ids.size());
  if (P.size() != (int)want_ids.size()) { return; }

  int bad_id = -1, bad_tag = -1, bad_pos = -1;
  for (int i = 0; i < P.size(); ++i) {
    if (bad_id < 0 && P.ids[(std::size_t)i] != want_ids[(std::size_t)i]) {
      bad_id = i;
    }
    if (bad_tag < 0 && P.tags[(std::size_t)i] != want_tags[(std::size_t)i]) {
      bad_tag = i;
    }
  }
  for (std::size_t i = 0; i < want_mrope.size(); ++i) {
    if (bad_pos < 0 && P.mrope[i] != want_mrope[i]) { bad_pos = (int)i; }
  }
  if (bad_id >= 0) {
    std::printf("[minimax_h3_text_enc] first id mismatch at %d: %d vs %d\n",
                bad_id, P.ids[(std::size_t)bad_id], want_ids[(std::size_t)bad_id]);
  }
  if (bad_pos >= 0) {
    const int n = P.size();
    std::printf("[minimax_h3_text_enc] first mrope mismatch at axis %d row "
                "%d: %d vs %d\n", bad_pos / n, bad_pos % n,
                P.mrope[(std::size_t)bad_pos], want_mrope[(std::size_t)bad_pos]);
  }
  EXPECT_TRUE(bad_id < 0);
  EXPECT_TRUE(bad_tag < 0);
  EXPECT_TRUE((int)P.mrope.size() == (int)want_mrope.size());
  EXPECT_TRUE(bad_pos < 0);

  // The runs are what the vision splice and the deepstack segments both
  // address, so their shape matters as much as the ids: one run for the
  // image, one per video CELL.
  EXPECT_TRUE((int)P.runs.size() == 1 + blocks);
  if ((int)P.runs.size() == 1 + blocks) {
    EXPECT_TRUE(P.runs[0].rows == img.n_tokens);
    for (int i = 0; i < blocks; ++i) {
      EXPECT_TRUE(P.runs[(std::size_t)(1 + i)].rows == vg_h * vg_w / 4);
      EXPECT_TRUE(P.runs[(std::size_t)(1 + i)].cell == i);
    }
  }
  std::printf("[minimax_h3_text_enc] ids, tags, mrope and runs all match "
              "the reference\n");
}

TEST(minimax_h3_text_enc, config_from_json)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  if (root == nullptr || *root == '\0') { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  const bool ok = MiniMaxH3TextEncoder::config_from_json(root, cfg, &err);
  if (!ok) { std::printf("[minimax_h3_text_enc] config: %s\n", err.c_str()); }
  ASSERT_TRUE(ok);
  std::printf("[minimax_h3_text_enc] Qwen3-VL hidden %d, %d heads (%d kv) x "
              "%d, ffn %d, %d layers, tap %d -> %d loaded\n",
              cfg.lm.hidden, cfg.lm.n_heads, cfg.lm.n_kv_heads, cfg.lm.head_dim,
              cfg.lm.ffn_inner, cfg.total_layers, cfg.tap, cfg.lm.n_layers);
  // The 32B: 5120 wide, 64 query heads over 8 KV heads.
  EXPECT_TRUE(cfg.lm.hidden == 5120);
  EXPECT_TRUE(cfg.lm.n_heads == 64 && cfg.lm.n_kv_heads == 8);
  EXPECT_TRUE(cfg.lm.head_dim == 128 && cfg.lm.ffn_inner == 25600);
  EXPECT_TRUE(cfg.text_dim == 5120);
  // The DiT's text_dim, so the tap feeds it without a projection.
  EXPECT_TRUE(cfg.tap == 50);
  // Only as deep as the tap gets loaded. HOW MUCH that skips depends on
  // the publisher: MiniMaxAI ships all 64 layers, so 50..63 are simply
  // never read (~14 GB of the 62 GB checkpoint); Comfy-Org's repack is
  // already PRUNED to the tap, so it has 50 and there is nothing past
  // it. `total_layers` is what the checkpoint HAS, and the tap has to
  // fit inside it either way -- that, not the number 64, is the claim.
  EXPECT_TRUE(cfg.lm.n_layers == cfg.tap);
  EXPECT_TRUE(cfg.tap <= cfg.total_layers && cfg.total_layers >= 50);
  // Nothing past the tap runs, so there is no head to load.
  EXPECT_TRUE(cfg.lm.backbone_only);
}

// A `ref2va` request with NO references -- the prompt-only form -- is
// presented as the prompt alone and conditions BYTE-IDENTICALLY to
// the t2va path. That is what makes it the same request text-to-video
// makes, read by different DiT weights, rather than a near relative:
// diffusion-conditioner calls encode(), video-ref-encoder calls
// encode_references(), and for an empty list the two must agree to the
// bit or "prompt only" quietly means two different conditionings
// depending on which stage a graph used.
//
// Truncated depth like the rest of this file: two layers are enough to
// put the rotary layout, the tap and the embedding through the forward,
// and the claim is equality, not accuracy against a reference. Env:
// VPIPE_MINIMAX_H3_TEXT_ENC_PATH only -- no golden is involved.
TEST(minimax_h3_text_enc, prompt_only_presentation_is_the_prompt)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  if (root == nullptr || *root == '\0') { return; }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &cerr));
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  if (m == nullptr) { std::printf("[minimax_h3_text_enc] load failed\n"); }
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }

  // The presentation: the prompt verbatim, every row text, no vision
  // run, and a rotary layout whose three axes all carry the row index.
  MiniMaxH3TextEncoder::Presentation P;
  std::string perr;
  const bool built = m->build_presentation({}, kPrompt, &P, &perr);
  if (!built) { std::printf("[minimax_h3_text_enc] %s\n", perr.c_str()); }
  ASSERT_TRUE(built);
  if (!built) { return; }
  const std::vector<std::int32_t> ids = m->tokenize(kPrompt);
  const int n = P.size();
  ASSERT_TRUE(n > 0 && P.ids == ids);
  EXPECT_TRUE(P.runs.empty());
  bool all_text = (int)P.tags.size() == n;
  for (int t : P.tags) { all_text = all_text && t == minimax_h3::kTextTag; }
  EXPECT_TRUE(all_text);
  bool flat = (int)P.mrope.size() == 3 * n;
  for (int i = 0; flat && i < n; ++i) {
    flat = P.mrope[(std::size_t)i] == i &&
           P.mrope[(std::size_t)n + i] == i &&
           P.mrope[(std::size_t)2 * n + i] == i;
  }
  EXPECT_TRUE(flat);

  // The conditioning: the same bytes encode() returns.
  std::vector<int> tags;
  int rn = 0, tn = 0;
  std::string rerr, terr;
  namespace pf = vpipe::perf_flops;
  const pf::Totals g0 = pf::totals(pf::kGpu);
  SharedBuffer r = m->encode_references({}, kPrompt, &tags, &rn, &rerr);
  SharedBuffer t = m->encode(kPrompt, &tn, &terr);
  const std::uint64_t credited = pf::totals(pf::kGpu).flops - g0.flops;
  if (r.empty()) { std::printf("[minimax_h3_text_enc] %s\n", rerr.c_str()); }
  if (t.empty()) { std::printf("[minimax_h3_text_enc] %s\n", terr.c_str()); }
  ASSERT_TRUE(!r.empty() && !t.empty());
  if (r.empty() || t.empty()) { return; }
  EXPECT_TRUE(rn == tn && rn == n);
  EXPECT_TRUE(tags == P.tags);
  const std::size_t bytes = (std::size_t)n * cfg.text_dim * 2;
  ASSERT_TRUE(r.byte_size() >= bytes && t.byte_size() >= bytes);
  const bool same =
      r.byte_size() >= bytes && t.byte_size() >= bytes &&
      std::memcmp(r.contents(), t.contents(), bytes) == 0;
  EXPECT_TRUE(same);
  std::printf("[minimax_h3_text_enc] prompt-only ref2va: %d tokens, %s the "
              "t2va conditioning\n", n,
              same ? "byte-identical to" : "DIFFERS from");

  // perf-flops: each of the two prefills credited at its derived figure,
  // written out here from the shapes (2 layers of a dense stack, no
  // output gate), and the meter credited exactly that.
  const auto& lm = cfg.lm;
  const std::uint64_t H = lm.hidden, F = lm.ffn_inner, N = n;
  const std::uint64_t qd = (std::uint64_t)lm.n_heads * lm.head_dim;
  const std::uint64_t kd = (std::uint64_t)lm.n_kv_heads * lm.head_dim;
  const std::uint64_t layer =
      2 * N * (H * qd + 2 * H * kd + qd * H + 3 * H * F) +
      4ull * lm.n_heads * lm.head_dim * (N * (N + 1) / 2);
  const std::uint64_t derived = 2 * 2 * layer;
  std::printf("[minimax_h3_text_enc] two prefills: counted %.6f TFLOP, "
              "derived %.6f, credited %.6f\n", m->flops_counted() * 1e-12,
              derived * 1e-12, credited * 1e-12);
  EXPECT_TRUE(!lm.attn_output_gate);
  EXPECT_TRUE(m->flops_counted() == derived);
  EXPECT_TRUE(credited >= derived);
}

// A request of SOUNDTRACKS ALONE, no picture or clip: each is its
// "<Audio j>: " label ahead of the prompt, tokenized piece by piece as
// every label is, no vision run, every row text on a flat rotary
// layout -- and conditioned by the plain-text path over those ids, as
// ComfyUI's tokenizer presents it (audio never enters Qwen). Same
// truncated encoder as above; VPIPE_MINIMAX_H3_TEXT_ENC_PATH only.
TEST(minimax_h3_text_enc, soundtracks_alone_are_labels_and_the_prompt)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  if (root == nullptr || *root == '\0') { return; }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &cerr));
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }

  using Ref = MiniMaxH3TextEncoder::Reference;
  Ref sound;
  sound.kind = Ref::Kind::kAudio;
  sound.has_audio = true;        // as encode_references sets it
  for (int count = 1; count <= 2; ++count) {
    const std::vector<Ref> refs((std::size_t)count, sound);
    std::vector<std::int32_t> want;
    for (int j = 1; j <= count; ++j) {
      const std::vector<std::int32_t> l =
          m->tokenize("<Audio " + std::to_string(j) + ">: ");
      want.insert(want.end(), l.begin(), l.end());
    }
    const std::vector<std::int32_t> p = m->tokenize(kPrompt);
    want.insert(want.end(), p.begin(), p.end());

    MiniMaxH3TextEncoder::Presentation P;
    std::string perr;
    const bool built = m->build_presentation(refs, kPrompt, &P, &perr);
    if (!built) { std::printf("[minimax_h3_text_enc] %s\n", perr.c_str()); }
    ASSERT_TRUE(built);
    if (!built) { return; }
    const int n = P.size();
    EXPECT_TRUE(P.ids == want);
    EXPECT_TRUE(P.runs.empty());
    bool all_text = (int)P.tags.size() == n;
    for (int t : P.tags) {
      all_text = all_text && t == minimax_h3::kTextTag;
    }
    EXPECT_TRUE(all_text);
    bool flat = (int)P.mrope.size() == 3 * n;
    for (int i = 0; flat && i < n; ++i) {
      flat = P.mrope[(std::size_t)i] == i &&
             P.mrope[(std::size_t)n + i] == i &&
             P.mrope[(std::size_t)2 * n + i] == i;
    }
    EXPECT_TRUE(flat);

    std::vector<int> tags;
    int rn = 0;
    std::string rerr, ierr;
    SharedBuffer r = m->encode_references(refs, kPrompt, &tags, &rn, &rerr);
    SharedBuffer t = m->encode_ids(want, &ierr);
    if (r.empty()) { std::printf("[minimax_h3_text_enc] %s\n", rerr.c_str()); }
    if (t.empty()) { std::printf("[minimax_h3_text_enc] %s\n", ierr.c_str()); }
    ASSERT_TRUE(!r.empty() && !t.empty());
    if (r.empty() || t.empty()) { return; }
    EXPECT_TRUE(rn == n);
    EXPECT_TRUE(tags == P.tags);
    const std::size_t bytes = (std::size_t)n * cfg.text_dim * 2;
    const bool same =
        r.byte_size() >= bytes && t.byte_size() >= bytes &&
        std::memcmp(r.contents(), t.contents(), bytes) == 0;
    EXPECT_TRUE(same);
    std::printf("[minimax_h3_text_enc] %d soundtrack(s) alone: %d tokens "
                "(%d of labels), %s the labelled text's conditioning\n",
                count, n, n - (int)p.size(),
                same ? "byte-identical to" : "DIFFERS from");
  }
}

namespace {

// Whether the golden's reference was built ONE LAYER AT A TIME. The
// 62 GB encoder does not fit here whole, so the deep goldens had to be,
// and they carry a measurably different floor (see the bar below).
bool
golden_streamed_(const std::string& gdir)
{
  std::ifstream f(gdir + "/meta.json");
  if (!f.good()) { return false; }
  const std::string s((std::istreambuf_iterator<char>(f)),
                      std::istreambuf_iterator<char>());
  const std::size_t k = s.find("\"streamed\"");
  return k != std::string::npos && s.find("true", k) != std::string::npos &&
         s.find("true", k) - k < 16;
}

}  // namespace

TEST(minimax_h3_text_enc, tap_matches_golden)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* gd   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN");
  if (root == nullptr || *root == '\0' || gd == nullptr || *gd == '\0') {
    return;
  }
  const std::string gdir = gd;
  const std::vector<std::int32_t> ids = read_i32_(gdir + "/ids.i32");
  const std::vector<float> ref = read_f32_(gdir + "/hidden.f32");
  if (ids.empty() || ref.empty()) { return; }
  int gn = 0, gdim = 0, gtap = 0;
  {
    std::ifstream d(gdir + "/dims.txt");
    if (d) { d >> gn >> gdim >> gtap; }
  }
  if (gn != (int)ids.size() || gtap <= 0 ||
      ref.size() != (std::size_t)gn * gdim) {
    std::printf("[minimax_h3_text_enc] golden geometry %d x %d (tap %d) does "
                "not match its %zu ids / %zu floats\n", gn, gdim, gtap,
                ids.size(), ref.size());
    EXPECT_TRUE(false);
    return;
  }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }

  MiniMaxH3TextEncoder::Config cfg;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &cerr));
  // Depth override: the golden was built at this tap, and the whole
  // 64-layer stack does not fit here.
  cfg.tap = gtap;
  cfg.lm.n_layers = gtap;

  auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  if (m == nullptr) { std::printf("[minimax_h3_text_enc] load failed\n"); }
  ASSERT_TRUE(m != nullptr);

  // Verbatim tokenization: the reference calls the tokenizer with
  // `add_special_tokens=False` and no chat template, so these ids must
  // come back with no BOS, no EOS and no wrapper.
  const std::vector<std::int32_t> got_ids = m->tokenize(kPrompt);
  EXPECT_TRUE(got_ids == ids);
  if (got_ids != ids) {
    std::printf("[minimax_h3_text_enc] tokenized %zu ids, golden has %zu\n",
                got_ids.size(), ids.size());
  }

  std::string eerr;
  SharedBuffer h = m->encode_ids(ids, &eerr);
  if (h.empty()) { std::printf("[minimax_h3_text_enc] %s\n", eerr.c_str()); }
  ASSERT_TRUE(!h.empty());
  if (h.byte_size() < ref.size() * 2) { EXPECT_TRUE(false); return; }

  const auto* g = static_cast<const std::uint16_t*>(h.contents());
  double num = 0.0, den = 0.0, worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double d = (double)bf16_to_f32_(g[i]) - (double)ref[i];
    num += d * d;
    den += (double)ref[i] * (double)ref[i];
    worst = std::max(worst, std::fabs(d));
  }
  const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
  std::printf("[minimax_h3_text_enc] %d tokens -> [%d, %d] at tap %d: rel-L2 "
              "%.6f, max abs %.4f\n", gn, gn, gdim, gtap, rel, worst);
  // bf16 against an fp32 reference. The bar is calibrated against how
  // far the WRONG answers sit, which matters here because a residual
  // stream can change slowly enough that neighbouring layers look alike.
  // MEASURED on this prompt: hidden_states[2] differs from [1] by 0.821
  // and from [3] by 0.419, and applying the model's final RMS norm
  // moves it by 3.179. So an off-by-one layer lands ~120x above this
  // bar and a stray norm ~950x -- the two failure modes this convention
  // invites are both nowhere near passing.
  // A QUANTIZED checkpoint is a different measurement: 4-bit costs
  // MEASURED 0.0427 here against the same fp32 golden, 12x the bf16
  // floor, with the rms landing on the reference's (0.6034 vs 0.6045)
  // so there is no scale drift -- just weight noise. The dense bar
  // would reject that, and widening one bar to cover both would stop
  // either from meaning anything.
  //
  // The bar depends on WHICH reference dumped the golden, and that is a
  // property of the harness rather than of the depth. Two families are
  // on disk:
  //   * built whole (h3-text-enc, tap 2): MEASURED 0.0034.
  //   * STREAMED one layer at a time (h3-text-enc-t8/-t24/-t50, which is
  //     the only way the 62 GB reference fits this box): MEASURED
  //     0.0371 / 0.0383 / 0.0365 at taps 8 / 24 / 50.
  // The streamed numbers are ~10x the built-whole one and FLAT in depth
  // -- 8, 24 and 50 layers all land in the same place. Flat is what
  // rules out a per-layer defect, which would compound; whatever the
  // streamed reference does differently, it does once. The cause is not
  // established here, and deliberately was not chased, because the two
  // independently-packed copies of these weights (MiniMaxAI's and
  // Comfy-Org's) score IDENTICALLY on it -- 0.036493 both -- so it
  // cannot be either checkpoint.
  const bool streamed = golden_streamed_(gdir);
  EXPECT_TRUE(rel < (cfg.quantized ? 0.08 : (streamed ? 0.05 : 0.02)));
  EXPECT_TRUE(den > 0.0);
}

// Layer streaming must be the SAME FUNCTION as preloading.
//
// The 50 tapped layers of Qwen3-VL-32B are ~48 GB bf16, which no 16 GB
// box holds -- so Config::lm.stream_layers builds each layer inside the
// prefill and frees it once the GPU is done, leaving ~one layer plus the
// embedding table resident. The trade is only acceptable if the answer
// does not move, and because a streamed layer goes through the SAME
// build_layer_ a resident load runs, the bar is BIT-IDENTICAL rather
// than "close". Anything else means the two paths read the checkpoint
// differently, which is the failure this design exists to rule out.
//
// Runs at the golden's (shallow) tap: what streaming can break is the
// build/free/commit protocol, and that is exercised by layer 2 exactly
// as by layer 50. The two loads are SEQUENTIAL -- the first encoder is
// destroyed before the second is built -- so this never holds two
// copies.
TEST(minimax_h3_text_enc, streaming_matches_resident)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* gd   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_GOLDEN");
  if (root == nullptr || *root == '\0' || gd == nullptr || *gd == '\0') {
    return;
  }
  const std::string gdir = gd;
  const std::vector<std::int32_t> ids = read_i32_(gdir + "/ids.i32");
  if (ids.empty()) { return; }
  int gn = 0, gdim = 0, gtap = 0;
  {
    std::ifstream d(gdir + "/dims.txt");
    if (d) { d >> gn >> gdim >> gtap; }
  }
  if (gtap <= 0) { return; }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }

  MiniMaxH3TextEncoder::Config base;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, base, &cerr));
  base.tap = gtap;
  base.lm.n_layers = gtap;

  // Resident first, then let it go before the streamed load opens.
  std::vector<std::uint16_t> want;
  {
    auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, base);
    ASSERT_TRUE(m != nullptr);
    EXPECT_TRUE(!m->streaming());
    std::string eerr;
    SharedBuffer h = m->encode_ids(ids, &eerr);
    if (h.empty()) { std::printf("[minimax_h3_text_enc] %s\n", eerr.c_str()); }
    ASSERT_TRUE(!h.empty());
    const auto* p = static_cast<const std::uint16_t*>(h.contents());
    want.assign(p, p + h.byte_size() / 2);
  }

  MiniMaxH3TextEncoder::Config scfg = base;
  scfg.lm.stream_layers = true;
  scfg.lm.pin_frac      = 0.0;   // pure streaming: every layer takes the path
  auto sm = MiniMaxH3TextEncoder::load(root, mc, &sess, scfg);
  ASSERT_TRUE(sm != nullptr);
  // Without this the rest of the test passes vacuously: load() DOWNGRADES
  // streaming to resident for anything with an output head, and a silent
  // downgrade would make this compare a model against itself.
  EXPECT_TRUE(sm->streaming());
  EXPECT_TRUE(sm->pinned_layers() == 0);

  std::string serr;
  SharedBuffer sh = sm->encode_ids(ids, &serr);
  if (sh.empty()) { std::printf("[minimax_h3_text_enc] %s\n", serr.c_str()); }
  ASSERT_TRUE(!sh.empty());
  ASSERT_TRUE(sh.byte_size() / 2 == want.size());

  const auto* g = static_cast<const std::uint16_t*>(sh.contents());
  std::size_t diff = 0;
  double worst = 0.0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (g[i] == want[i]) { continue; }
    ++diff;
    worst = std::max(worst,
                     std::fabs((double)bf16_to_f32_(g[i]) -
                               (double)bf16_to_f32_(want[i])));
  }
  std::printf("[minimax_h3_text_enc] streamed vs resident at tap %d: %zu/%zu "
              "words differ (max abs %.6f)\n", gtap, diff, want.size(), worst);
  EXPECT_TRUE(diff == 0);
  // Encoding a SECOND prompt has to work too: the streamed layers were
  // freed at the end of the first prefill, so a per-forward rebuild that
  // only works once would pass everything above and fail in production
  // on prompt two.
  SharedBuffer again = sm->encode_ids(ids, &serr);
  ASSERT_TRUE(!again.empty() && again.byte_size() == sh.byte_size());
  const auto* g2 = static_cast<const std::uint16_t*>(again.contents());
  std::size_t diff2 = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    if (g2[i] != want[i]) { ++diff2; }
  }
  std::printf("[minimax_h3_text_enc] streamed re-encode: %zu words differ\n",
              diff2);
  EXPECT_TRUE(diff2 == 0);
  sm.reset();

  // THE PATH THE STAGES TAKE: the raw-source slot pair, with a resident
  // set grown by measurement in place of the pinned prefix (asked for,
  // and ignored). Three encodes: growth off (no reserve), then on, then
  // again against what was kept -- each the resident answer exactly.
  MiniMaxH3TextEncoder::Config rcfg = base;
  rcfg.lm.stream_layers = true;
  rcfg.lm.stream_decode = true;
  rcfg.lm.pin_frac      = 0.5;
  auto rm = MiniMaxH3TextEncoder::load(root, mc, &sess, rcfg);
  ASSERT_TRUE(rm != nullptr);
  if (rm == nullptr) { return; }
  EXPECT_TRUE(rm->streams_resident_set());
  EXPECT_TRUE(rm->pinned_layers() == 0);
  std::size_t rdiff = 0;
  int kept[3] = {0, 0, 0};
  for (int pass = 0; pass < 3; ++pass) {
    if (pass == 1) {
      rm->set_residency_reserve(0);
      rm->set_residency_schedule(4);
    }
    SharedBuffer r = rm->encode_ids(ids, &serr);
    ASSERT_TRUE(!r.empty() && r.byte_size() == sh.byte_size());
    if (r.empty() || r.byte_size() != sh.byte_size()) { return; }
    const auto* g3 = static_cast<const std::uint16_t*>(r.contents());
    for (std::size_t i = 0; i < want.size(); ++i) {
      if (g3[i] != want[i]) { ++rdiff; }
    }
    kept[pass] = rm->resident_layer_count();
  }
  std::printf("[minimax_h3_text_enc] through the slots, three encodes: %zu "
              "words differ; %d / %d / %d of %d layers kept\n", rdiff,
              kept[0], kept[1], kept[2], gtap);
  EXPECT_TRUE(rdiff == 0);
  EXPECT_TRUE(kept[0] == 0);
  EXPECT_TRUE(kept[1] > 0);
}

// THE WEIGHTS FROM A DRAW THINGS .ckpt (Config::weights), the config and
// tokenizer from the release: the same ids through both, at a shallow
// tap. Draw Things stores the 32B's linears as i8x (dequantized here)
// and its embedding table in f16 -- whose rows, copied raw into the bf16
// backbone input as a bf16 table's are, were noise until the table was
// converted. So the bar is the int8 floor, and the failure it guards
// against is O(1).
TEST(minimax_h3_text_enc, a_drawthings_checkpoint_encodes_as_the_release)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* ck   = std::getenv("VPIPE_DRAWTHINGS_QWEN3VL_CKPT");
  if (root == nullptr || *root == '\0' || ck == nullptr || *ck == '\0') {
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config base;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, base, &cerr));
  base.tap = 4;
  base.lm.n_layers = 4;
  std::vector<std::int32_t> ids;
  for (int i = 0; i < 48; ++i) { ids.push_back(1000 + 977 * i % 60000); }
  auto run = [&](const std::string& weights, std::vector<float>* out) {
    MiniMaxH3TextEncoder::Config c = base;
    c.weights = weights;
    auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, c);
    if (m == nullptr) { return false; }
    std::string e;
    SharedBuffer h = m->encode_ids(ids, &e);
    if (h.empty()) {
      std::printf("[minimax_h3_text_enc] %s\n", e.c_str());
      return false;
    }
    const auto* p = static_cast<const std::uint16_t*>(h.contents());
    out->resize(h.byte_size() / 2);
    for (std::size_t i = 0; i < out->size(); ++i) {
      (*out)[i] = bf16_to_f32_(p[i]);
    }
    return true;
  };
  std::vector<float> rel, dt;
  ASSERT_TRUE(run({}, &rel));
  ASSERT_TRUE(run(ck, &dt));
  ASSERT_TRUE(rel.size() == dt.size() && !rel.empty());
  if (rel.size() != dt.size() || rel.empty()) { return; }
  double e2 = 0, r2 = 0;
  for (std::size_t i = 0; i < rel.size(); ++i) {
    e2 += ((double)dt[i] - rel[i]) * ((double)dt[i] - rel[i]);
    r2 += (double)rel[i] * rel[i];
  }
  const double r = std::sqrt(e2 / std::max(r2, 1e-30));
  std::printf("[minimax_h3_text_enc] the .ckpt's tap %d vs the release's: "
              "rel-L2 %.4f over %zu values\n", base.tap, r, rel.size());
  EXPECT_TRUE(std::isfinite(r) && r < 0.05);
}

// The REAL tap, at the production depth, with no reference to compare
// against -- there is no box here that can hold this encoder and an
// fp32 copy of it at once.
//
// So this checks the one thing arithmetic cannot: that 50 layers of a
// 62 GB checkpoint actually load and produce finite conditioning on
// this machine. Gated off by default because it reads ~50 GB and takes
// minutes; set VPIPE_MINIMAX_H3_TEXT_ENC_FULL=1 to run it.
//
// VPIPE_MINIMAX_H3_TEXT_ENC_STREAM=1 additionally runs it with layer
// streaming, which is the only way to get a process holding NOTHING but
// a streamed encoder -- what the peak-footprint measurement needs (the
// equivalence test above deliberately loads resident first).
TEST(minimax_h3_text_enc, full_depth_load)
{
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* on   = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_FULL");
  if (root == nullptr || *root == '\0' || on == nullptr || *on == '\0') {
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }

  MiniMaxH3TextEncoder::Config cfg;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &cerr));
  if (const char* s = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_STREAM")) {
    cfg.lm.stream_layers = (std::atoi(s) != 0);
  }
  auto m = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  if (m == nullptr) { std::printf("[minimax_h3_text_enc] full load failed\n"); }
  ASSERT_TRUE(m != nullptr);

  int n = 0;
  std::string eerr;
  SharedBuffer h = m->encode(kPrompt, &n, &eerr);
  if (h.empty()) { std::printf("[minimax_h3_text_enc] %s\n", eerr.c_str()); }
  ASSERT_TRUE(!h.empty());
  EXPECT_TRUE(n > 0);

  double sq = 0.0;
  bool finite = true;
  const auto* g = static_cast<const std::uint16_t*>(h.contents());
  const std::size_t cnt = (std::size_t)n * cfg.text_dim;
  for (std::size_t i = 0; i < cnt; ++i) {
    const float v = bf16_to_f32_(g[i]);
    if (!std::isfinite(v)) { finite = false; break; }
    sq += (double)v * (double)v;
  }
  const double rms = cnt > 0 ? std::sqrt(sq / (double)cnt) : 0.0;
  std::printf("[minimax_h3_text_enc] FULL depth: %d layers of %d, %d tokens "
              "-> rms %.4f\n", cfg.lm.n_layers, cfg.total_layers, n, rms);
  EXPECT_TRUE(finite);
  // A stack this deep that silently produced zeros, or that overflowed
  // bf16 into infinities, would both pass a shape check.
  EXPECT_TRUE(rms > 0.0);
}

// Quantize the text encoder and reload it through this class.
//
// No H3-specific code runs here -- the encoder is a stock Qwen3-VL and
// the quantizer's default linear set matches it prefix-agnostically.
// What this pins is the SEAM: config_from_json has to read the
// `quantization` block, because the loader auto-detects quantized-vs-
// dense weights but takes the bit width from the config. Left at the
// default, an 8-bit checkpoint decodes with the 4-bit kernel and
// returns garbage rather than failing.
//
// Env: VPIPE_MINIMAX_H3_TEXT_ENC_QUANT (output dir) + ..._ROOT (the
// partition root, whose text_encoder component is the source).
TEST(minimax_h3_text_enc, quantized_reloads)
{
  const char* rootd = std::getenv("VPIPE_MINIMAX_H3_ROOT");
  const char* qo    = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_QUANT");
  if (rootd == nullptr || *rootd == '\0' || qo == nullptr || *qo == '\0') {
    return;
  }
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path out(qo);
  const fs::path enc = out / "text_encoder";

  if (!fs::exists(enc / "config.json", ec)) {
    Session sess;
    if (sess.metal_compute() == nullptr) { return; }
    FlexData cfg = FlexData::make_object();
    {
      auto o = cfg.as_object();
      o.insert("src_model", FlexData::make_string(rootd));
      o.insert("output_name", FlexData::make_string(out.string()));
      o.insert("target", FlexData::make_string("text_encoder"));
      o.insert("bits", FlexData::make_int(4));
      o.insert("group_size", FlexData::make_int(64));
      o.insert("skip_existing", FlexData::make_bool(false));
    }
    ModelQuantizeStage s(&sess, "mq-h3-enc", std::vector<InEdge>{},
                         std::move(cfg));
    if (!s.config_error().empty()) {
      std::printf("[minimax_h3_text_enc] quantize config: %s\n",
                  s.config_error().c_str());
    }
    ASSERT_TRUE(s.config_error().empty());
    ASSERT_TRUE(s.quantize_once());
  }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string cerr;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(enc.string(), cfg, &cerr));
  // The whole point of the seam: the width came from the checkpoint.
  std::printf("[minimax_h3_text_enc] quantized encoder: w%d, %d layers of "
              "%d loaded\n", cfg.lm.quant_bits, cfg.lm.n_layers,
              cfg.total_layers);
  EXPECT_TRUE(cfg.lm.quant_bits == 4);

  // Shallow, so this stays a load-and-run check rather than a second
  // 50-layer read.
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  auto m = MiniMaxH3TextEncoder::load(enc.string(), mc, &sess, cfg);
  ASSERT_TRUE(m != nullptr);
  int n = 0;
  std::string eerr;
  SharedBuffer h = m->encode(kPrompt, &n, &eerr);
  if (h.empty()) { std::printf("[minimax_h3_text_enc] %s\n", eerr.c_str()); }
  ASSERT_TRUE(!h.empty());
  double sq = 0.0;
  bool finite = true;
  const auto* g = static_cast<const std::uint16_t*>(h.contents());
  for (std::size_t i = 0; i < (std::size_t)n * cfg.text_dim; ++i) {
    const float v = bf16_to_f32_(g[i]);
    if (!std::isfinite(v)) { finite = false; break; }
    sq += (double)v * (double)v;
  }
  std::printf("[minimax_h3_text_enc] quantized tap rms %.4f over %d tokens\n",
              std::sqrt(sq / (double)((std::size_t)n * cfg.text_dim)), n);
  EXPECT_TRUE(finite);
  EXPECT_TRUE(sq > 0.0);
}

// A reference NOT PRESENTED is the DiT's alone: no label, no tower run,
// the tags after it numbered without it, its rows laid out as ever. Two
// pictures, the first not presented, must present EXACTLY as the second
// alone -- its "<Picture 1>", the same ids, tags and conditioning bytes
// -- while both presented present more; the tower must not run for the
// first (the encoder's own progress labels say which ran). A carried
// latent with no pixels: presented, refused up front ("not presented"
// in the reason); not presented, the prompt alone is presented.
//
// Truncated to two layers as the prompt-only test is: the claim is
// equality. No VAE is loaded, so a picture's rows are not encoded --
// the presentation is what is under test. Env:
// VPIPE_MINIMAX_H3_TEXT_ENC_PATH only.
TEST(minimax_h3_text_enc, an_unpresented_reference_is_the_dits_alone)
{
  namespace h3 = minimax_h3;
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  if (root == nullptr || *root == '\0') { return; }

  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &err));
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  auto enc = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  auto tower = MiniMaxH3TextEncoder::load_vision(root, mc, cfg, &err);
  if (!tower) { std::printf("[minimax_h3_text_enc] tower: %s\n", err.c_str()); }
  ASSERT_TRUE(enc != nullptr && tower != nullptr);
  if (enc == nullptr || tower == nullptr) { return; }

  // Two different pictures, already on the 32-grid, kept at that size.
  auto picture = [](int H, int W, int seed) {
    h3::MediaReference m;
    m.kind = h3::MediaReference::Kind::kImage;
    m.num_frames = 1;
    m.height = H;
    m.width = W;
    m.short_edge = 0;
    m.rgb.resize((std::size_t)3 * H * W);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          m.rgb[((std::size_t)c * H + y) * W + x] =
              (std::uint8_t)((x * (c + seed) + y * (2 * seed + 1)) & 255);
        }
      }
    }
    return m;
  };
  const h3::MediaReference a = picture(96, 128, 1);
  const h3::MediaReference b = picture(128, 96, 3);
  h3::MediaReference a_alone = a;
  a_alone.presented = false;

  h3::ReferencePlan plan;
  plan.target_frames = 39;
  h3::ReferenceEncoders models;
  models.mc = mc;
  models.vision = tower.get();
  models.text = enc.get();
  std::vector<std::string> details;
  models.progress = [&details](std::uint64_t, std::uint64_t,
                               const std::string& d) {
    details.push_back(d);
  };
  auto run = [&](std::vector<h3::MediaReference> refs,
                 h3::EncodedReferences* out, std::string* e) {
    details.clear();
    e->clear();
    const bool ok = h3::encode_references(refs, kPrompt, plan, models, out, e);
    if (!ok) { std::printf("[minimax_h3_text_enc] %s\n", e->c_str()); }
    return ok;
  };
  auto ran = [&details](const std::string& what) {
    for (const std::string& d : details) {
      if (d == what) { return true; }
    }
    return false;
  };

  h3::EncodedReferences e_ab, e_b, e_both, e_none;
  std::string e1, e2, e3, e4;
  ASSERT_TRUE(run({a_alone, b}, &e_ab, &e1));
  const bool tower_a = ran("reference 1/2 (image): vision tower");
  const bool tower_b = ran("reference 2/2 (image): vision tower");
  ASSERT_TRUE(run({b}, &e_b, &e2));
  ASSERT_TRUE(run({a, b}, &e_both, &e3));
  ASSERT_TRUE(run({}, &e_none, &e4));

  const std::size_t row = (std::size_t)cfg.text_dim * 2;
  auto same_rows = [&](const h3::EncodedReferences& x,
                       const h3::EncodedReferences& y) {
    const std::size_t n = (std::size_t)x.n_tokens * row;
    return x.n_tokens == y.n_tokens && x.token_tags == y.token_tags &&
           x.conditioning.byte_size() >= n &&
           y.conditioning.byte_size() >= n &&
           std::memcmp(x.conditioning.contents(), y.conditioning.contents(),
                       n) == 0;
  };
  const bool as_b = same_rows(e_ab, e_b);
  std::printf("[minimax_h3_text_enc] presentation: the prompt %d tokens, "
              "b alone %d, a unpresented + b %d (%s b's), a + b %d; tower "
              "run for a: %s, for b: %s\n", e_none.n_tokens, e_b.n_tokens,
              e_ab.n_tokens, as_b ? "IDENTICAL to" : "DIFFERS from",
              e_both.n_tokens, tower_a ? "yes" : "no",
              tower_b ? "yes" : "no");
  EXPECT_TRUE(as_b);
  EXPECT_TRUE(e_both.n_tokens > e_b.n_tokens);
  EXPECT_TRUE(e_b.n_tokens > e_none.n_tokens);
  EXPECT_TRUE(!tower_a && tower_b);
  // Both laid out: the presentation is all that left it.
  EXPECT_TRUE(e_ab.layout.size() == 2 && e_b.layout.size() == 1);

  // A still's latent with no pixels. Presented, the tower has nothing to
  // read, and it is refused before the conditioner runs.
  h3::MediaReference lat;
  lat.kind = h3::MediaReference::Kind::kImage;
  lat.latent_z = 4;
  lat.latent_frames = 1;
  lat.latent_height = 4;
  lat.latent_width = 6;
  lat.video_latent.assign((std::size_t)4 * 4 * 6, 0.25f);
  h3::EncodedReferences e_lat;
  std::string el;
  details.clear();
  EXPECT_FALSE(h3::encode_references({lat}, kPrompt, plan, models, &e_lat,
                                     &el));
  EXPECT_TRUE(el.find("not presented") != std::string::npos);
  // Not presented: the prompt alone, the latent's rows laid out.
  lat.presented = false;
  ASSERT_TRUE(run({lat}, &e_lat, &el));
  EXPECT_TRUE(same_rows(e_lat, e_none));
  EXPECT_TRUE(e_lat.layout.size() == 1 &&
              e_lat.layout[0].kind == h3::Reference::Kind::kImage &&
              e_lat.video_rows.size() == lat.video_latent.size());
}

// Comfy-Org's NVFP4 AWQ repack of the encoder (`qwen3vl_32b_minimax_h3_
// nvfp4_awq.safetensors`: the projections NVFP4 in ComfyUI's spelling, an
// AWQ scale on o_proj and down_proj, the token table int8, no header)
// against the bf16 encoder it was made from: the tap, token by token,
// within what four-bit weights keep -- and not a model that merely loads.
// Env: VPIPE_MINIMAX_H3_TEXT_ENC_NVFP4 (the file),
// VPIPE_MINIMAX_H3_TEXT_ENC_PATH (the bf16 encoder).
TEST(minimax_h3_text_enc, nvfp4_awq_repack_reads_as_its_bf16_encoder)
{
  const char* nv = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_NVFP4");
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  if (nv == nullptr || *nv == '\0' || root == nullptr || *root == '\0') {
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config qc, bc;
  std::string err;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(nv, qc, &err));
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, bc, &err));
  // The repack is pruned to the tap; the bf16 one is read to the same.
  bc.tap = qc.tap;
  bc.lm.n_layers = qc.tap;
  std::printf("[minimax_h3_text_enc] NVFP4 repack: %d layers, hidden %d, "
              "ffn %d\n", qc.tap, qc.lm.hidden, qc.lm.ffn_inner);
  // A prompt's worth of ordinary token ids.
  std::vector<std::int32_t> ids;
  for (int i = 0; i < 96; ++i) { ids.push_back(1000 + (i * 7919) % 90000); }
  auto encode = [&](const std::string& dir,
                    const MiniMaxH3TextEncoder::Config& c,
                    double* secs) -> std::vector<float> {
    std::vector<float> out;
    const auto t0 = std::chrono::steady_clock::now();
    auto m = MiniMaxH3TextEncoder::load(dir, mc, &sess, c);
    if (m == nullptr) { return out; }
    std::string e;
    SharedBuffer h = m->encode_ids(ids, &e);
    if (h.empty()) {
      std::printf("[minimax_h3_text_enc] %s\n", e.c_str());
      return out;
    }
    *secs = std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                          t0).count();
    const auto* p = static_cast<const std::uint16_t*>(h.contents());
    for (std::size_t i = 0; i < h.byte_size() / 2; ++i) {
      out.push_back(bf16_to_f32_(p[i]));
    }
    return out;
  };
  double tq = 0, tb = 0;
  const std::vector<float> q = encode(nv, qc, &tq);
  ASSERT_TRUE(!q.empty());
  const std::vector<float> b = encode(root, bc, &tb);
  ASSERT_TRUE(!b.empty() && b.size() == q.size());
  const std::size_t H = (std::size_t)qc.lm.hidden;
  const std::size_t T = q.size() / H;
  double worst = 1.0, mean = 0.0;
  bool finite = true;
  for (std::size_t t = 0; t < T; ++t) {
    double dot = 0, nq = 0, nb = 0;
    for (std::size_t i = 0; i < H; ++i) {
      const double x = q[t * H + i], y = b[t * H + i];
      finite = finite && std::isfinite(x);
      dot += x * y;
      nq += x * x;
      nb += y * y;
    }
    const double c = dot / std::sqrt(nq * nb + 1e-30);
    worst = std::min(worst, c);
    mean += c / (double)T;
  }
  std::printf("[minimax_h3_text_enc] NVFP4 AWQ vs bf16 at the tap: cosine "
              "mean %.4f, worst token %.4f over %zu tokens (load + encode "
              "%.1f s against %.1f s)\n", mean, worst, T, tq, tb);
  EXPECT_TRUE(finite);
  EXPECT_TRUE(mean > 0.95);
  EXPECT_TRUE(worst > 0.85);
}

// The NVFP4 AWQ repack STREAMS as the conditioner asks it to
// (stream_layers + stream_decode, a pin_frac it ignores): through the
// raw-source slots -- the codes and block scales placed as they sit, the
// served super-blocks built on the GPU -- never a pinned prefix. The
// conditioning is the resident load's BYTE FOR BYTE at the tap with growth
// off (every layer streamed), on, and once the slots are given back. Held
// at the floor: the floor's slot pair and the final norm. Booked: the
// floor's trunk counts the int8 token table at the bf16 the encoder holds
// it in, and the whole (dir_weights_bytes) is that trunk and every layer
// as kept, to the byte.
TEST(minimax_h3_text_enc, nvfp4_awq_repack_streams_as_it_holds)
{
  const char* nv = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_NVFP4");
  if (nv == nullptr || *nv == '\0') { return; }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config c;
  std::string err;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(nv, c, &err));
  std::vector<std::int32_t> ids;
  for (int i = 0; i < 96; ++i) { ids.push_back(1000 + (i * 7919) % 90000); }
  auto bytes_of = [](const SharedBuffer& h) {
    const auto* p = static_cast<const std::uint8_t*>(h.contents());
    return h.empty() ? std::vector<std::uint8_t>{}
                     : std::vector<std::uint8_t>(p, p + h.byte_size());
  };
  auto same = [](const std::vector<std::uint8_t>& a,
                 const std::vector<std::uint8_t>& b) {
    return !a.empty() && a == b;
  };
  std::vector<std::uint8_t> want;
  {
    auto m = MiniMaxH3TextEncoder::load(nv, mc, &sess, c);
    ASSERT_TRUE(m != nullptr);
    if (m == nullptr) { return; }
    EXPECT_TRUE(!m->streams_resident_set());
    want = bytes_of(m->encode_ids(ids, &err));
  }
  ASSERT_TRUE(!want.empty());
  (void)mc->memory_budget_settled();

  MiniMaxH3TextEncoder::Config s = c;
  s.lm.stream_layers = true;
  s.lm.stream_decode = true;
  s.lm.pin_frac = 0.5;
  auto m = MiniMaxH3TextEncoder::load(nv, mc, &sess, s);
  ASSERT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  EXPECT_TRUE(m->streams_resident_set());
  EXPECT_TRUE(m->pinned_layers() == 0);
  auto wts = MetalLlamaWeights::open_model(nv);
  ASSERT_TRUE(wts.has_value());
  if (!wts.has_value()) { return; }
  const std::string stem = c.lm.weight_prefix + c.lm.model_seg + "layers.";
  const MetalQwenModel::RawSizes rs =
      MetalQwenModel::raw_sizes(*wts, stem, c.lm.n_layers, 0);
  EXPECT_TRUE(rs.nv && rs.n_layers == c.lm.n_layers);
  // The final norm where the file has one (this repack, pruned to the
  // tap, does not).
  const std::size_t final_norm =
      wts->info(c.lm.weight_prefix + c.lm.model_seg + "norm.weight") !=
              nullptr
          ? (std::size_t)c.lm.hidden * 2
          : 0;

  // 1. Growth off: every layer streamed, the floor's slot pair held.
  const auto g1 = bytes_of(m->encode_ids(ids, &err));
  EXPECT_TRUE(same(g1, want));
  EXPECT_TRUE(m->resident_layer_count() == 0);
  const std::size_t held0 = (std::size_t)m->resident_bytes();
  EXPECT_TRUE(held0 == 2 * rs.slot + final_norm);
  // The floor's trunk: the int8 token table at bf16, the rest as stored.
  const std::size_t floor = MiniMaxH3TextEncoder::streaming_floor_bytes(nv);
  std::size_t stored = 0, table = 0, table_n = 0;
  for (const std::string& nm : wts->tensor_names()) {
    if (genai::stream_sizing_alias(nm) || nm.rfind(stem, 0) == 0) {
      continue;
    }
    const auto* ti = wts->info(nm);
    if (ti == nullptr) { continue; }
    stored += (std::size_t)ti->nbytes;
    if (ti->dtype == "I8") {
      table = (std::size_t)ti->nbytes;
      table_n = 1;
      for (auto d : ti->shape) { table_n *= (std::size_t)d; }
    }
  }
  const std::size_t trunk = floor - 2 * rs.slot;
  EXPECT_TRUE(table > 0 && trunk == stored - table + 2 * table_n);
  // 2. Growth on, then the prompt again against what was kept.
  m->set_residency_reserve(test_residency_reserve(1ull << 30));
  m->set_residency_schedule(4);
  const auto g2 = bytes_of(m->encode_ids(ids, &err));
  const auto g3 = bytes_of(m->encode_ids(ids, &err));
  EXPECT_TRUE(same(g2, want) && same(g3, want));
  const int kept = m->resident_layer_count();
  EXPECT_TRUE(kept > 0);
  // 3. The slots given back where every layer is kept.
  m->release_idle_slots();
  const auto g4 = bytes_of(m->encode_ids(ids, &err));
  EXPECT_TRUE(same(g4, want));
  const std::size_t held = (std::size_t)m->resident_bytes();
  const bool all = kept == c.lm.n_layers;
  EXPECT_TRUE(held == (std::size_t)kept * rs.layer + final_norm +
                          (all ? 0 : 2 * rs.slot));
  // The whole, as dir_weights_bytes books it: the trunk and every layer.
  std::size_t raw = 0;
  const std::size_t whole = MetalQwenModel::nvfp4_held_bytes(*wts, &raw);
  EXPECT_TRUE(whole == trunk + (std::size_t)c.lm.n_layers * rs.layer);
  std::error_code ec;
  const std::size_t file = (std::size_t)fs::file_size(nv, ec);
  EXPECT_TRUE(model_memory::dir_weights_bytes(nv) == file + whole - raw);
  std::printf("[minimax_h3_text_enc] NVFP4 streamed: floor %zu MB (trunk "
              "%zu, the int8 table at bf16 %zu; slot pair %zu), held at it "
              "%zu MB; %d of %d layers kept (%zu MB a layer), held %zu MB; "
              "booked whole %zu MB (file %zu); the tap byte-identical to "
              "resident: %d %d %d %d\n",
              floor >> 20, trunk >> 20, (2 * table_n) >> 20,
              (2 * rs.slot) >> 20, held0 >> 20, kept, c.lm.n_layers,
              rs.layer >> 20, held >> 20,
              model_memory::dir_weights_bytes(nv) >> 20, file >> 20,
              (int)same(g1, want), (int)same(g2, want), (int)same(g3, want),
              (int)same(g4, want));
}

// What a reference request ALLOCATES against what it books
// (h3::reference_encode_bytes): the tower's read of each reference, the
// video VAE's encode of it and the presentation's prefill through the
// encoder, one at a time, beside what every reference leaves held. The
// device's peak allocation is sampled through encode_references for
// pictures and clips under each image model's rules; the booking may
// carry host bytes the device does not see, so it must cover the peak,
// and the presentation's length it counts (the encoder's own builder on
// the tower's grids) must be the encode's. Env:
// VPIPE_MINIMAX_H3_TEXT_ENC_PATH (the encoder, run at 2 layers, with
// its tower) and VPIPE_MINIMAX_H3_TEST_MODEL_PATH (a root with the video
// VAE).
TEST(minimax_h3_text_enc, a_request_allocates_what_it_books)
{
  namespace h3 = minimax_h3;
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* h3root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0' || h3root == nullptr ||
      *h3root == '\0') {
    std::printf("  SKIP: VPIPE_MINIMAX_H3_TEXT_ENC_PATH / "
                "VPIPE_MINIMAX_H3_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &err));
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  cfg.lm.max_seq = 16384;
  auto enc = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  auto tower = MiniMaxH3TextEncoder::load_vision(root, mc, cfg, &err);
  MetalMiniMaxH3VideoVae::Config vc;
  const std::string vdir = MetalMiniMaxH3VideoVae::resolve_vae_dir(h3root);
  ASSERT_TRUE(MetalMiniMaxH3VideoVae::config_from_json(vdir, vc, &err));
  auto vae = MetalMiniMaxH3VideoVae::load(vdir, mc, vc);
  ASSERT_TRUE(enc != nullptr && tower != nullptr && vae != nullptr);
  if (enc == nullptr || tower == nullptr || vae == nullptr) { return; }
  // The route the plan reads off the checkpoint is the one it loaded.
  const bool dense_ckpt = MiniMaxH3TextEncoder::dense_checkpoint(cfg, root);
  std::printf("  the encoder's stack: %s as loaded, %s off the checkpoint\n",
              enc->dense_weights() ? "dense" : "packed",
              dense_ckpt ? "dense" : "packed");
  EXPECT_TRUE(dense_ckpt == enc->dense_weights());

  auto media = [](h3::MediaReference::Kind kind, int frames, int H, int W,
                  int seed) {
    h3::MediaReference m;
    m.kind = kind;
    m.num_frames = frames;
    m.height = H;
    m.width = W;
    m.fps = h3::kFps;
    m.rgb.resize((std::size_t)frames * 3 * H * W);
    for (std::size_t i = 0; i < m.rgb.size(); ++i) {
      m.rgb[i] = (std::uint8_t)(((i + seed) * 2654435761u) >> 24);
    }
    return m;
  };
  using K = h3::MediaReference::Kind;
  h3::ReferenceEncoders models;
  models.mc = mc;
  models.vision = tower.get();
  models.video_vae = vae.get();
  models.text = enc.get();

  struct Case {
    const char* name;
    std::vector<h3::MediaReference> refs;
    int image_model;   // 0 Ref2VA, 1 MiniMax-H3-Image, 2 P-H3-Image
  };
  std::vector<Case> cases;
  cases.push_back({"prompt only", {}, 0});
  cases.push_back({"a picture 1024x768", {media(K::kImage, 1, 768, 1024, 1)},
                   0});
  {
    // At its own 2048 short edge: 5,472 tokens, past the band line where
    // a matrix-core prefill takes the band tuner's probe weight.
    h3::MediaReference big = media(K::kImage, 1, 768, 1024, 8);
    big.short_edge = 2048;
    cases.push_back({"a picture past the band", {big}, 0});
  }
  cases.push_back({"a clip 22 x 640x352",
                   {media(K::kVideo, 22, 352, 640, 2)}, 0});
  cases.push_back({"a picture and a clip",
                   {media(K::kImage, 1, 600, 800, 3),
                    media(K::kVideo, 39, 352, 640, 4)}, 0});
  cases.push_back({"MiniMax-H3-Image: 1536x1024",
                   {media(K::kImage, 1, 1024, 1536, 5)}, 1});
  cases.push_back({"P-H3-Image: two pictures",
                   {media(K::kImage, 1, 1024, 1024, 6),
                    media(K::kImage, 1, 512, 768, 7)}, 2});
  // The video VAE's encoder half loads at its first encode -- weights,
  // which its own claim books, not this arena -- so one small request
  // runs first, unmeasured.
  {
    h3::ReferencePlan plan;
    plan.target_frames = 39;
    plan.patch_h = 2;
    plan.patch_w = 2;
    h3::EncodedReferences warm;
    std::string e;
    ASSERT_TRUE(h3::encode_references({media(K::kImage, 1, 256, 256, 9)},
                                      kPrompt, plan, models, &warm, &e));
  }
  bool all_cover = true, all_counted = true, all_released = true;
  for (Case& c : cases) {
    h3::ReferencePlan plan;
    plan.target_frames = 39;
    plan.patch_h = 2;
    plan.patch_w = 2;
    // A Ref2VA picture on a 768 short edge (its rule; the release's 2048
    // is minutes of a 2-layer run for the same check).
    plan.reference_image_short_edge = 768;
    if (c.image_model == 1) {
      plan.edge_min = h3i::kReferenceMinShortEdge;
      plan.edge_max = h3i::kReferenceMaxShortEdge;
      plan.vision_edge = h3i::kVisionShortEdge;
      plan.canvas_multiple = h3i::kCanvasMultiple;
      plan.posterior_seed = 7;
      plan.posterior_one_stream = true;
    } else if (c.image_model == 2) {
      plan.area_min_pixels = 512 * 512;
      plan.area_max_pixels = 1024 * 1024;
      plan.first_min_pixels = 768 * 768;
      plan.vision_pixels = 1024 * 1024;
      plan.canvas_multiple = 16;
      plan.posterior_seed = 42;
    }
    const std::size_t booked =
        h3::reference_encode_bytes(c.refs, kPrompt, plan, models);
    (void)mc->memory_budget_settled();
    const std::size_t before = mc->memory_budget().allocated;
    std::atomic<std::size_t> peak{before};
    std::atomic<bool> done{false};
    std::thread sampler([&] {
      while (!done.load()) {
        peak = std::max(peak.load(), mc->memory_budget().allocated);
        std::this_thread::sleep_for(std::chrono::microseconds(200));
      }
    });
    h3::EncodedReferences out;
    std::string e;
    const bool ok =
        h3::encode_references(c.refs, kPrompt, plan, models, &out, &e);
    done = true;
    sampler.join();
    ASSERT_TRUE(ok);
    if (!ok) { std::printf("  %s: %s\n", c.name, e.c_str()); continue; }
    const std::size_t grew = peak.load() - before;
    // The count the booking took is the encode's own: the figure at the
    // encode's length, through the shapes, is the same figure.
    h3::ReferenceShapes sh;
    sh.video_vae = &vae->config();
    sh.vision = &tower->config();
    sh.text = &enc->config();
    sh.matrix_cores = mc->supports_matrix_cores();
    sh.text_dense = enc->dense_weights();
    const std::size_t at_n =
        h3::reference_encode_bytes(c.refs, plan, sh, out.n_tokens);
    std::printf("  %-30s %5d tokens: peak growth %7.1f MB, booked %7.1f "
                "MB (%.2fx)%s\n", c.name, out.n_tokens, grew / 1048576.0,
                booked / 1048576.0,
                grew > 0 ? (double)booked / (double)grew : 0.0,
                at_n == booked ? "" : "  [COUNT DIFFERS]");
    all_cover = all_cover && grew <= booked;
    all_counted = all_counted && at_n == booked;
    // The VAE's activations were given back before the presentation: a
    // request's growth is measured from the one before it, so a set kept
    // across requests would sit in `before` unseen -- and in the real
    // run beside the next presentation's prefill.
    (void)mc->memory_budget_settled();
    const std::size_t held = mc->memory_budget().allocated;
    vae->release_encode_scratch();
    (void)mc->memory_budget_settled();
    const std::size_t after = mc->memory_budget().allocated;
    const std::size_t kept = held > after ? held - after : 0;
    if (kept > 0) {
      std::printf("  %-30s the VAE kept %.1f MB of activations\n", c.name,
                  kept / 1048576.0);
    }
    all_released = all_released && kept == 0;
  }
  EXPECT_TRUE(all_cover);
  EXPECT_TRUE(all_counted);
  EXPECT_TRUE(all_released);
}

// CODEC PRUNING through the reference encoder (ReferencePlan::codec),
// with a stand-in signal source so it runs without libx264: which rows
// leave, that the kept DiT rows are the unpruned ones bit for bit (the
// condition noise drawn over every row before the cut), and that the
// conditioning's rows before the first dropped vision row are the
// unpruned presentation's (the language model is causal). Every token
// kept is the unpruned encode, byte for byte.
//
// VPIPE_MINIMAX_H3_TEXT_ENC_PATH (the encoder at 2 layers, its tower) and
// VPIPE_MINIMAX_H3_TEST_MODEL_PATH (a root with the video VAE).
TEST(minimax_h3_text_enc, codec_pruning_leaves_the_dropped_rows_out)
{
  namespace h3 = minimax_h3;
  namespace cp = codecopsd;
  const char* root = std::getenv("VPIPE_MINIMAX_H3_TEXT_ENC_PATH");
  const char* h3root = std::getenv("VPIPE_MINIMAX_H3_TEST_MODEL_PATH");
  if (root == nullptr || *root == '\0' || h3root == nullptr ||
      *h3root == '\0') {
    std::printf("  SKIP: VPIPE_MINIMAX_H3_TEXT_ENC_PATH / "
                "VPIPE_MINIMAX_H3_TEST_MODEL_PATH unset\n");
    return;
  }
  Session sess;
  MetalCompute* mc = sess.metal_compute();
  if (mc == nullptr) { return; }
  MiniMaxH3TextEncoder::Config cfg;
  std::string err;
  ASSERT_TRUE(MiniMaxH3TextEncoder::config_from_json(root, cfg, &err));
  cfg.tap = 2;
  cfg.lm.n_layers = 2;
  cfg.lm.max_seq = 16384;
  auto enc = MiniMaxH3TextEncoder::load(root, mc, &sess, cfg);
  auto tower = MiniMaxH3TextEncoder::load_vision(root, mc, cfg, &err);
  MetalMiniMaxH3VideoVae::Config vc;
  const std::string vdir = MetalMiniMaxH3VideoVae::resolve_vae_dir(h3root);
  ASSERT_TRUE(MetalMiniMaxH3VideoVae::config_from_json(vdir, vc, &err));
  auto vae = MetalMiniMaxH3VideoVae::load(vdir, mc, vc);
  ASSERT_TRUE(enc != nullptr && tower != nullptr && vae != nullptr);
  if (enc == nullptr || tower == nullptr || vae == nullptr) { return; }

  auto media = [](h3::MediaReference::Kind k, int F, int H, int W,
                  int seed) {
    h3::MediaReference m;
    m.kind = k;
    m.num_frames = F;
    m.height = H;
    m.width = W;
    m.short_edge = 0;
    m.rgb.resize((std::size_t)F * 3 * H * W);
    for (int f = 0; f < F; ++f) {
      for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < H; ++y) {
          for (int x = 0; x < W; ++x) {
            m.rgb[(((std::size_t)f * 3 + c) * H + y) * W + x] =
                (std::uint8_t)(((x + 3 * f) * (c + seed) +
                                y * (2 * seed + 1)) & 255);
          }
        }
      }
    }
    return m;
  };
  const h3::MediaReference pic =
      media(h3::MediaReference::Kind::kImage, 1, 96, 128, 1);
  const h3::MediaReference pic2 =
      media(h3::MediaReference::Kind::kImage, 1, 128, 96, 3);
  const h3::MediaReference clip =
      media(h3::MediaReference::Kind::kVideo, 22, 128, 160, 2);

  h3::ReferenceEncoders models;
  models.mc = mc;
  models.vision = tower.get();
  models.text = enc.get();
  models.video_vae = vae.get();
  auto run = [&](const std::vector<h3::MediaReference>& refs,
                 const h3::ReferencePlan& plan, h3::EncodedReferences* out) {
    std::string e;
    const bool ok = h3::encode_references(refs, kPrompt, plan, models, out,
                                          &e);
    if (!ok) { std::printf("  encode: %s\n", e.c_str()); }
    return ok;
  };
  h3::ReferencePlan plain;
  plain.target_frames = 39;
  // Every macroblock moving: every token kept (a picture's threshold
  // decision alone; a clip would still be cut to its share).
  h3::ReferencePlan all = plain;
  all.codec.signals = [](const std::uint8_t*, int frames, int h, int w,
                         cp::Kind, cp::MacroblockSignals* o,
                         std::string*) {
    o->frames = frames;
    o->mb_h = h / 16;
    o->mb_w = w / 16;
    const std::size_t n = (std::size_t)frames * o->mb_h * o->mb_w;
    o->motion.assign(n, 1 << 20);
    o->residual.assign(n, 0);
    o->skip.assign(n, 0);
    return true;
  };
  // A pattern: a third of the macroblocks moving.
  h3::ReferencePlan some = plain;
  some.codec.video_drop = 0.5;
  some.codec.signals = [](const std::uint8_t*, int frames, int h, int w,
                          cp::Kind, cp::MacroblockSignals* o,
                          std::string*) {
    o->frames = frames;
    o->mb_h = h / 16;
    o->mb_w = w / 16;
    const std::size_t n = (std::size_t)frames * o->mb_h * o->mb_w;
    o->motion.assign(n, 0);
    o->residual.assign(n, 0);
    o->skip.assign(n, 0);
    for (int f = 0; f < frames; ++f) {
      for (int y = 0; y < o->mb_h; ++y) {
        for (int x = 0; x < o->mb_w; ++x) {
          const std::size_t k = ((std::size_t)f * o->mb_h + y) * o->mb_w + x;
          if ((x + 2 * y + f) % 7 < 2) { o->motion[k] = 1 << 20; }
          o->residual[k] = (std::int32_t)(((x * 13 + y * 7 + f * 3) % 97)
                                          * 256);
        }
      }
    }
    return true;
  };

  // (1) Every token kept: the unpruned encode, byte for byte.
  h3::EncodedReferences e_plain, e_all;
  ASSERT_TRUE(run({pic, pic2}, plain, &e_plain));
  ASSERT_TRUE(run({pic, pic2}, all, &e_all));
  const std::size_t row = (std::size_t)cfg.text_dim * 2;
  EXPECT_TRUE(e_all.video_rows == e_plain.video_rows);
  EXPECT_TRUE(e_all.n_tokens == e_plain.n_tokens);
  EXPECT_TRUE(e_all.n_tokens > 0 &&
              std::memcmp(e_all.conditioning.contents(),
                          e_plain.conditioning.contents(),
                          (std::size_t)e_all.n_tokens * row) == 0);
  bool ones = e_all.row_keep.size() == 2;
  for (const auto& k : e_all.row_keep) {
    ones = ones && !k.empty() &&
           std::count(k.begin(), k.end(), (std::uint8_t)0) == 0;
  }
  EXPECT_TRUE(ones);

  // (2) A cut: a picture and a clip.
  h3::EncodedReferences p2, s2;
  ASSERT_TRUE(run({pic, clip}, plain, &p2));
  ASSERT_TRUE(run({pic, clip}, some, &s2));
  if (s2.row_keep.size() != 2 || p2.layout.size() != 2) { return; }
  const int PE = p2.video_row_elems;
  // The kept DiT rows are the unpruned ones.
  std::vector<float> want;
  std::size_t at = 0, kept_rows = 0, all_rows = 0;
  for (std::size_t i = 0; i < 2; ++i) {
    const h3::Reference& L = p2.layout[i];
    const std::size_t n = (std::size_t)L.num_latent_frames *
                          (L.latent_height / 2) * (L.latent_width / 2);
    const auto& k = s2.row_keep[i];
    ASSERT_TRUE(k.size() == n);
    if (k.size() != n) { return; }
    for (std::size_t r = 0; r < n; ++r, ++at) {
      ++all_rows;
      if (k[r] == 0) { continue; }
      ++kept_rows;
      want.insert(want.end(), p2.video_rows.begin() + at * PE,
                  p2.video_rows.begin() + (at + 1) * PE);
    }
  }
  std::printf("  DiT rows kept %zu of %zu\n", kept_rows, all_rows);
  EXPECT_TRUE(kept_rows > 0 && kept_rows < all_rows);
  EXPECT_TRUE(s2.video_rows == want);
  // The clip kept at most half its tokens (the drop), at least one.
  const auto& ck = s2.row_keep[1];
  const auto clip_kept = std::count(ck.begin(), ck.end(), (std::uint8_t)1);
  EXPECT_TRUE(clip_kept >= 1 && clip_kept * 2 <= (long)ck.size() + 1);

  // The conditioning: the full presentation's tags, its kept rows only,
  // dropped rows vision rows alone.
  ASSERT_TRUE(s2.token_tags == p2.token_tags);
  ASSERT_TRUE(s2.text_row_keep.size() == p2.token_tags.size());
  if (s2.text_row_keep.size() != p2.token_tags.size()) { return; }
  const auto text_kept = std::count(s2.text_row_keep.begin(),
                                    s2.text_row_keep.end(), (std::uint8_t)1);
  EXPECT_TRUE(text_kept == s2.n_tokens);
  EXPECT_TRUE(s2.n_tokens < p2.n_tokens);
  bool vision_only = true;
  std::size_t first_drop = s2.text_row_keep.size();
  for (std::size_t i = 0; i < s2.text_row_keep.size(); ++i) {
    if (s2.text_row_keep[i] != 0) { continue; }
    vision_only = vision_only && p2.token_tags[i] == h3::kVideoTag;
    first_drop = std::min(first_drop, i);
  }
  EXPECT_TRUE(vision_only);
  std::printf("  conditioning rows kept %lld of %zu, first dropped %zu\n",
              (long long)text_kept, p2.token_tags.size(), first_drop);
  // Causal: the rows before the first dropped one see what they saw.
  const auto* a = static_cast<const std::uint16_t*>(p2.conditioning.contents());
  const auto* b = static_cast<const std::uint16_t*>(s2.conditioning.contents());
  auto bf = [](std::uint16_t v) {
    std::uint32_t u = (std::uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  };
  const std::size_t D = (std::size_t)cfg.text_dim;
  double num = 0, den = 0, num2 = 0, den2 = 0;
  for (std::size_t i = 0; i < first_drop * D; ++i) {
    const double d = bf(a[i]) - bf(b[i]);
    num += d * d;
    den += (double)bf(a[i]) * bf(a[i]);
  }
  // The prompt's last rows: after every vision row, so they read fewer.
  for (std::size_t r = 1; r <= 8; ++r) {
    const std::size_t ia = ((std::size_t)p2.n_tokens - r) * D;
    const std::size_t ib = ((std::size_t)s2.n_tokens - r) * D;
    for (std::size_t j = 0; j < D; ++j) {
      const double d = bf(a[ia + j]) - bf(b[ib + j]);
      num2 += d * d;
      den2 += (double)bf(a[ia + j]) * bf(a[ia + j]);
    }
  }
  const double pre = std::sqrt(num / std::max(den, 1e-30));
  const double post = std::sqrt(num2 / std::max(den2, 1e-30));
  std::printf("  rows before the first drop %.3g from unpruned, the "
              "prompt's last rows %.3g\n", pre, post);
  EXPECT_TRUE(pre < 1e-3);
  EXPECT_TRUE(post > 10 * pre && post > 1e-3);
}
