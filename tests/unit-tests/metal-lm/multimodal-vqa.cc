// multimodal-vqa.cc -- Multimodal (image / audio / video) end-to-end paths:
// image-VQA decode and its MTP token-exact twin, the 12B unified + OptiQ VQA
// and A/V end-to-end smokes, and the GGUF vision-tower load / equivalence
// checks.

#include "tests/unit-tests/metal-lm/metal-lm-test-common.h"

#include "common/flex-bag.h"

#include <atomic>
#include <filesystem>
#include <thread>

#include <sys/resource.h>
#include <unistd.h>

// Metal image-VQA smoke: load a Qwen3-VL model on the metal backend,
// encode a synthetic RGB image with the metal vision tower, splice
// text + image tokens via prefill_multimodal_metal (3-axis mROPE), and
// decode a few tokens. Runs in BOTH builds; proves the no-MLX image-VQA
// path end-to-end. Env: VPIPE_METAL_VQA_SMOKE_MODEL=/path/Qwen3.5-4B-...
TEST(metal_lm_smoke, image_vqa_decode) {
  const char* path = std::getenv("VPIPE_METAL_VQA_SMOKE_MODEL");
  if (!path || !*path) {
    return;
  }
  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) {
    ::unsetenv("VPIPE_LLM_BACKEND");
    return;
  }
  auto* mgr = sess.generative_model_manager();
  if (!mgr) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  genai::LoadSpec spec;
  spec.hf_dir = path;
  spec.compute_dtype = "f16";
  spec.page_tokens = 512;
  spec.max_pages = 16;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());

  auto* vis = lm->metal_vision_encoder();
  ASSERT_TRUE(vis != nullptr);
  const int S = vis->config().spatial_merge;

  // Synthetic 128x128 RGB-planar image.
  const int H = 128, W = 128;
  std::vector<std::uint8_t> img((std::size_t)3 * H * W);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        img[((std::size_t)c * H + y) * W + x] =
            (std::uint8_t)((x + 2 * y + 40 * c) & 0xFF);
      }
    }
  }
  auto enc = vis->encode(img.data(), H, W);
  ASSERT_TRUE(enc.n_tokens > 0 && !enc.embeddings.empty());
  const int n_im = enc.n_tokens;
  const int mh = enc.grid_h / S, mw = enc.grid_w / S;
  ASSERT_TRUE(mh * mw == n_im);

  // Build refs: text prefix + image-token run (referencing the host
  // embeddings) + text suffix.
  auto pre = lm->tokenizer().encode("Describe the image:");
  auto suf = lm->tokenizer().encode("\nAnswer:");
  std::vector<genai::TokenRef> refs;
  refs.reserve(pre.size() + n_im + suf.size());
  for (auto id : pre) {
    genai::TokenRef r;
    r.kind = genai::TokenRef::Kind::Text;
    r.text_id = id;
    refs.push_back(r);
  }
  for (int off = 0; off < n_im; ++off) {
    genai::TokenRef r;
    r.kind = genai::TokenRef::Kind::ImageTokens;
    r.embeddings_buf = &enc.embeddings;
    r.image_token_offset = off;
    refs.push_back(r);
  }
  for (auto id : suf) {
    genai::TokenRef r;
    r.kind = genai::TokenRef::Kind::Text;
    r.text_id = id;
    refs.push_back(r);
  }

  std::pair<int, int> grid{mh, mw};
  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  const std::int32_t first = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs),
      std::span<const std::pair<int, int>>(&grid, 1));
  ASSERT_TRUE(first >= 0);
  std::vector<std::int32_t> gen = {first};
  for (int i = 0; i < 8; ++i) {
    const std::int32_t nx = lm->next_token(ctx);
    if (nx < 0) { break; }
    gen.push_back(nx);
  }
  const auto text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[metal_lm_smoke.image_vqa] n_im=%d grid=%dx%d | gen='%s'\n",
              n_im, mh, mw, text.c_str());
  EXPECT_TRUE(gen.size() >= 2u);
  EXPECT_TRUE(!text.empty());
}

// VideoTurn (generative-models/video-turn.h) -- the turn a plugin stage
// drives -- IS the turn built by hand from the model's own parts: the
// frames through its tower, the template's timed video between the
// words, one prefill, the plain greedy decode. Greedy, the reply is the
// same token for token, its drafter included (the OptiQ checkpoint's MTP
// head). Then a turn of words alone; the frames go with each reply.
// Env: VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH (with a drafter), else
// VPIPE_METAL_VQA_SMOKE_MODEL.
TEST(metal_lm_smoke, video_turn_is_the_turn_built_by_hand) {
  const char* path = std::getenv("VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH");
  if (!path || !*path) { path = std::getenv("VPIPE_METAL_VQA_SMOKE_MODEL"); }
  if (!path || !*path) {
    return;
  }
  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  auto* mgr = sess.generative_model_manager();
  if (mc == nullptr || !mc->valid() || !mgr) {
    ::unsetenv("VPIPE_LLM_BACKEND");
    return;
  }
  genai::LoadSpec spec;
  spec.hf_dir = path;
  spec.compute_dtype = "f16";
  spec.page_tokens = 16;
  spec.max_pages = 256;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm || !lm->valid()) { return; }
  auto* vis = lm->metal_vision_encoder();
  ASSERT_TRUE(vis != nullptr);
  if (!vis) { return; }

  // Two frames a second apart: gradients that differ.
  const int H = 128, W = 192;
  std::vector<std::vector<std::uint8_t>> frames(2);
  for (int f = 0; f < 2; ++f) {
    frames[f].resize((std::size_t)3 * H * W);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          frames[f][((std::size_t)c * H + y) * W + x] =
              (std::uint8_t)((x * (1 + f) + 2 * y + 70 * c) & 0xFF);
        }
      }
    }
  }
  const std::string ask = "Describe what happens in this video.";
  constexpr int kMax = 24;

  auto turn = genai::VideoTurn::make(lm, &sess);
  ASSERT_TRUE(turn != nullptr);
  if (!turn) { return; }
  for (int f = 0; f < 2; ++f) {
    ASSERT_TRUE(turn->add_frame(frames[f].data(), H, W, (double)f));
  }
  EXPECT_TRUE(turn->frames() == 2);
  const int tokens = turn->tokens();
  const std::string via_turn = turn->reply("", ask, nullptr, kMax);
  EXPECT_TRUE(turn->frames() == 0);
  EXPECT_TRUE(turn->tokens() == 0);

  // By hand.
  auto tpl = genai::make_chat_template(lm->config(), lm->tokenizer(),
                                       /*disable_thinking=*/true);
  ASSERT_TRUE(tpl != nullptr);
  if (!tpl) { return; }
  // The two frames as ONE block -- the tower's temporal patch, as the
  // processor reads a video -- at their middle.
  const int S = std::max(1, vis->config().spatial_merge);
  std::vector<std::uint8_t> two(frames[0]);
  two.insert(two.end(), frames[1].begin(), frames[1].end());
  std::vector<genai::MetalQwenVisionEncoder::Result> enc;
  std::vector<float> times;
  std::vector<int> counts;
  std::vector<std::pair<int, int>> grids;
  enc.push_back(vis->encode_video(two.data(), 2, H, W));
  times.push_back(0.5f);
  counts.push_back(enc.back().n_tokens);
  grids.emplace_back(enc.back().grid_h / S, enc.back().grid_w / S);
  EXPECT_TRUE(counts[0] == tokens);
  EXPECT_TRUE(vpipe::bag::integer(turn->last_stats(), "frames") == 2);
  EXPECT_TRUE(vpipe::bag::integer(turn->last_stats(), "blocks") == 1);
  std::vector<std::int32_t> ids;
  ASSERT_TRUE(tpl->render_video_prefix(times, counts, true, &ids));
  ASSERT_TRUE(tpl->render_vlm_completion(ask, &ids));
  const std::int32_t pad = tpl->video_pad_token_id();
  std::vector<genai::TokenRef> refs;
  std::size_t fi = 0;
  int row = 0;
  for (std::int32_t id : ids) {
    genai::TokenRef r;
    if (id == pad && fi < enc.size()) {
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_buf = &enc[fi].embeddings;
      r.image_token_offset = row++;
      if (row >= enc[fi].n_tokens) { ++fi; row = 0; }
    } else {
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
    }
    refs.push_back(r);
  }
  ASSERT_TRUE(fi == enc.size());
  auto ctx = lm->make_context();
  std::int32_t cur = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs),
      std::span<const std::pair<int, int>>(grids));
  ASSERT_TRUE(cur >= 0);
  if (cur < 0) { return; }
  auto sd = lm->tokenizer().make_stream_decoder();
  std::string by_hand;
  for (int n = 0; n < kMax && cur >= 0 && !tpl->is_stop_token(cur); ++n) {
    by_hand += lm->tokenizer().step(sd, cur);
    if (n + 1 >= kMax) { break; }
    cur = lm->next_token(ctx);
  }
  by_hand = tpl->sanitize_output(std::move(by_hand));
  std::printf("[metal_lm_smoke.video_turn] %d tokens, drafter '%s'\n"
              "  turn:    '%s'\n  by hand: '%s'\n", tokens,
              lm->spec_drafter().c_str(), via_turn.c_str(), by_hand.c_str());
  EXPECT_TRUE(!via_turn.empty());
  EXPECT_TRUE(via_turn == by_hand);

  // Words alone.
  const std::string words = turn->reply("Answer in one word.",
                                        "What colour is the sky?", nullptr,
                                        8);
  EXPECT_TRUE(!words.empty());
}

// VideoTurn's FRAME PAIRS (a Qwen3-VL tower): three frames of one size
// make two blocks -- a pair and the third padded alone -- each the tokens
// grid_for gives two frames; a held frame counted by frames() and, as the
// block it will be, by tokens(); a size changed mid-pair flushes the held
// one alone; the reply's stats say frames and blocks, and the turn is
// empty after it. Env: VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH, else
// VPIPE_METAL_VQA_SMOKE_MODEL.
TEST(metal_lm_smoke, video_turn_pairs_its_frames) {
  const char* path = std::getenv("VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH");
  if (!path || !*path) { path = std::getenv("VPIPE_METAL_VQA_SMOKE_MODEL"); }
  if (!path || !*path) {
    return;
  }
  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  auto* mgr = sess.generative_model_manager();
  if (mc == nullptr || !mc->valid() || !mgr) {
    ::unsetenv("VPIPE_LLM_BACKEND");
    return;
  }
  genai::LoadSpec spec;
  spec.hf_dir = path;
  spec.compute_dtype = "f16";
  spec.page_tokens = 16;
  spec.max_pages = 256;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());
  if (!lm || !lm->valid()) { return; }
  auto* vis = lm->metal_vision_encoder();
  ASSERT_TRUE(vis != nullptr);
  if (!vis) { return; }
  const auto frame = [](int H, int W, int f) {
    std::vector<std::uint8_t> px((std::size_t)3 * H * W);
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
          px[((std::size_t)c * H + y) * W + x] =
              (std::uint8_t)((x * (1 + f) + 2 * y + 70 * c) & 0xFF);
        }
      }
    }
    return px;
  };
  const auto block = [&](int H, int W) {
    return genai::MetalQwenVisionEncoder::grid_for(vis->config(), 2, H, W,
                                                   true).tokens;
  };
  const int H = 128, W = 192;
  const int b = block(H, W);
  ASSERT_TRUE(b > 0);

  auto turn = genai::VideoTurn::make(lm, &sess);
  ASSERT_TRUE(turn != nullptr);
  if (!turn) { return; }
  // One held: counted, as the block it will be.
  ASSERT_TRUE(turn->add_frame(frame(H, W, 0).data(), H, W, 0.0));
  EXPECT_TRUE(turn->frames() == 1);
  EXPECT_TRUE(turn->tokens() == b);
  // Its partner: one block.
  ASSERT_TRUE(turn->add_frame(frame(H, W, 1).data(), H, W, 1.0));
  EXPECT_TRUE(turn->frames() == 2);
  EXPECT_TRUE(turn->tokens() == b);
  // A third, held, then padded alone at the reply.
  ASSERT_TRUE(turn->add_frame(frame(H, W, 2).data(), H, W, 2.0));
  EXPECT_TRUE(turn->frames() == 3);
  EXPECT_TRUE(turn->tokens() == 2 * b);
  const std::string said = turn->reply("", "What changes?", nullptr, 8);
  EXPECT_TRUE(!said.empty());
  EXPECT_TRUE(vpipe::bag::integer(turn->last_stats(), "frames") == 3);
  EXPECT_TRUE(vpipe::bag::integer(turn->last_stats(), "blocks") == 2);
  EXPECT_TRUE(turn->frames() == 0);
  EXPECT_TRUE(turn->tokens() == 0);

  // A size changed mid-pair: the held one goes alone, the new one held.
  const int H2 = 96, W2 = 160;
  const int b2 = block(H2, W2);
  ASSERT_TRUE(turn->add_frame(frame(H, W, 0).data(), H, W, 0.0));
  ASSERT_TRUE(turn->add_frame(frame(H2, W2, 1).data(), H2, W2, 1.0));
  EXPECT_TRUE(turn->frames() == 2);
  EXPECT_TRUE(turn->tokens() == b + b2);
  (void)turn->reply("", "What changes?", nullptr, 4);
  EXPECT_TRUE(vpipe::bag::integer(turn->last_stats(), "blocks") == 2);
  // Cleared, nothing held.
  ASSERT_TRUE(turn->add_frame(frame(H, W, 0).data(), H, W, 0.0));
  turn->clear();
  EXPECT_TRUE(turn->frames() == 0);
  EXPECT_TRUE(turn->tokens() == 0);
}

// MULTIMODAL MTP token-exactness: the spec-decode path on a POST-IMAGE context
// (rope_first >= 0, the mROPE-advanced position) MUST reproduce the serial
// greedy loop the stages run without MTP -- this is what visual-qa /
// realtime-vqa scene-describe exercise. Encodes a synthetic image, splices it
// via prefill_multimodal_metal (3-axis mROPE), then compares lm->mtp_generate
// against a next_token_greedy reference from the IDENTICAL post-image state.
// Validates the rope_delta threading (the riskiest part of the stage wiring).
// Gated on VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH (the only model here with BOTH a
// vision tower -- via the optiq_vision.safetensors sidecar -- and an MTP head).
TEST(metal_lm_smoke, image_vqa_mtp_token_exact) {
  const char* path = std::getenv("VPIPE_QWEN_OPTIQ_TEST_MODEL_PATH");
  if (!path || !*path) { return; }
  ::unsetenv("VPIPE_LLM_BACKEND");
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  auto* mgr = sess.generative_model_manager();
  ASSERT_TRUE(mgr != nullptr);
  genai::LoadSpec spec;
  spec.hf_dir = path;
  spec.compute_dtype = "f16";
  spec.page_tokens = 512;
  spec.max_pages = 16;
  auto lm = mgr->load(spec);
  ASSERT_TRUE(lm != nullptr && lm->valid());
  auto* vis = lm->metal_vision_encoder();
  ASSERT_TRUE(vis != nullptr);          // the OptiQ vision sidecar now loads
  ASSERT_TRUE(lm->mtp_available());
  const auto* tpl = lm->chat_template();
  ASSERT_TRUE(tpl != nullptr);
  const int S = vis->config().spatial_merge;

  // Synthetic 128x128 RGB-planar image (same fixture as image_vqa_decode).
  const int H = 128, W = 128;
  std::vector<std::uint8_t> img((std::size_t)3 * H * W);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        img[((std::size_t)c * H + y) * W + x] =
            (std::uint8_t)((x + 2 * y + 40 * c) & 0xFF);
      }
    }
  }
  auto enc = vis->encode(img.data(), H, W);
  ASSERT_TRUE(enc.n_tokens > 0 && !enc.embeddings.empty());
  const int n_im = enc.n_tokens;
  const int mh = enc.grid_h / S, mw = enc.grid_w / S;
  ASSERT_TRUE(mh * mw == n_im);
  std::pair<int, int> grid{mh, mw};

  // Rebuild the text+image+text ref stream per context (refs borrow enc.
  // embeddings, which outlive both prefills).
  auto build_refs = [&]() {
    auto pre = lm->tokenizer().encode("Describe the image:");
    auto suf = lm->tokenizer().encode("\nAnswer:");
    std::vector<genai::TokenRef> refs;
    refs.reserve(pre.size() + (std::size_t)n_im + suf.size());
    for (auto id : pre) {
      genai::TokenRef r;
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
      refs.push_back(r);
    }
    for (int off = 0; off < n_im; ++off) {
      genai::TokenRef r;
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_buf = &enc.embeddings;
      r.image_token_offset = off;
      refs.push_back(r);
    }
    for (auto id : suf) {
      genai::TokenRef r;
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
      refs.push_back(r);
    }
    return refs;
  };
  auto is_stop = [tpl](std::int32_t id) { return tpl->is_stop_token(id); };
  const int kBudget = 64;

  // Reference: the serial greedy loop a stage runs WITHOUT MTP, over the
  // post-image mROPE positions (next_token_greedy reads ctx._rope_next_position).
  std::vector<std::int32_t> ref;
  bool ref_stop = false;
  {
    auto refs = build_refs();
    auto ctx = lm->make_context();
    ASSERT_TRUE(ctx.valid());
    std::int32_t cur = lm->prefill_multimodal_metal(
        ctx, std::span<const genai::TokenRef>(refs),
        std::span<const std::pair<int, int>>(&grid, 1));
    ASSERT_TRUE(cur >= 0);
    for (int i = 0; i < kBudget; ++i) {
      if (is_stop(cur)) { ref_stop = true; break; }
      ref.push_back(cur);
      cur = lm->next_token_greedy(ctx, cur);
      if (cur < 0) { break; }
    }
  }
  ASSERT_TRUE(!ref.empty());

  // MTP from the IDENTICAL post-image state (fresh context, same prefill).
  std::vector<std::int32_t> got;
  int  produced = 0;
  bool hit_stop = false;
  {
    auto refs = build_refs();
    auto ctx = lm->make_context();
    ASSERT_TRUE(ctx.valid());
    std::int32_t first = lm->prefill_multimodal_metal(
        ctx, std::span<const genai::TokenRef>(refs),
        std::span<const std::pair<int, int>>(&grid, 1));
    ASSERT_TRUE(first >= 0);
    auto on_toks = [&](std::span<const std::int32_t> toks) -> bool {
      for (std::int32_t id : toks) { got.push_back(id); }
      return true;
    };
    EXPECT_TRUE(lm->mtp_generate(ctx, first, kBudget, genai::SamplerParams{},
                                 is_stop, on_toks, &produced, &hit_stop));
  }

  int mism = 0;
  const std::size_t nn = std::min(ref.size(), got.size());
  for (std::size_t i = 0; i < nn; ++i) { if (ref[i] != got[i]) { ++mism; } }
  std::printf("[image_vqa_mtp] n_im=%d ref=%zu got=%zu produced=%d hit=%d "
              "ref_stop=%d mism=%d\n",
              n_im, ref.size(), got.size(), produced, (int)hit_stop,
              (int)ref_stop, mism);
  EXPECT_TRUE(mism == 0);
  EXPECT_TRUE(got.size() == ref.size());     // stopped in lockstep
  EXPECT_TRUE((int)got.size() == produced);
  EXPECT_TRUE(hit_stop == ref_stop);
}

// Gemma-4-12B "unified" (gemma4_unified, GGUF) END-TO-END vision VQA:
// loader detects the sibling mmproj -> builds Gemma4UnifiedEmbedder ->
// encode_image (host f32) -> Gemma VLM chat render -> owns_kv metal
// multimodal splice (prefill_multimodal_metal) -> greedy decode. Confirms
// the whole wiring at runtime (the embedder graph itself is golden-checked
// in gemma4_unified_embedder.*). Gated on the GGUF dir + a P6 PPM image.
TEST(metal_lm_smoke, gemma12b_unified_vqa_e2e) {
  const char* dir = std::getenv("VPIPE_GEMMA12B_GGUF_PATH");
  const char* imgp = std::getenv("VPIPE_GEMMA12B_TEST_IMAGE");
  if (!dir || !*dir || !imgp || !*imgp) { return; }
  // Read a binary P6 PPM -> planar [3,H,W] u8.
  std::FILE* f = std::fopen(imgp, "rb");
  if (!f) { return; }
  char magic[3] = {0};
  int W = 0, H = 0, maxv = 0;
  if (std::fscanf(f, "%2s %d %d %d", magic, &W, &H, &maxv) != 4 ||
      std::string(magic) != "P6" || W <= 0 || H <= 0) {
    std::fclose(f); return;
  }
  std::fgetc(f);   // single whitespace after maxval
  std::vector<std::uint8_t> inter((std::size_t)3 * H * W);
  const std::size_t got = std::fread(inter.data(), 1, inter.size(), f);
  std::fclose(f);
  ASSERT_TRUE(got == inter.size());
  std::vector<std::uint8_t> planar((std::size_t)3 * H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        planar[((std::size_t)c * H + y) * W + x] =
            inter[((std::size_t)y * W + x) * 3 + c];
      }
    }
  }

  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) {
    ::unsetenv("VPIPE_LLM_BACKEND"); return;
  }
  auto* mgr = sess.generative_model_manager();
  if (!mgr) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  genai::LoadSpec spec;
  spec.hf_dir = dir;
  spec.compute_dtype = "f16";
  spec.page_tokens = 1024;
  spec.max_pages = 8;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());

  // Loader plumbing: the unified embedder must be constructed from the
  // sibling mmproj GGUF.
  auto* uni = lm->gemma4_unified_embedder();
  ASSERT_TRUE(uni != nullptr);
  ASSERT_TRUE(uni->has_vision());

  auto enc = uni->encode_image(planar.data(), H, W);
  ASSERT_TRUE(enc.has_value());
  ASSERT_TRUE(enc->n_tokens > 0);
  const int n_im = enc->n_tokens;

  auto tpl = genai::make_chat_template(lm->config().architecture,
                                     lm->tokenizer());
  ASSERT_TRUE(tpl != nullptr);
  const std::int32_t image_pad = tpl->image_pad_token_id();
  std::vector<std::int32_t> ids;
  const int counts[1] = {n_im};
  tpl->render_user_turn_vlm("Describe this image in one sentence.",
                            std::span<const int>(counts, 1),
                            /*is_first_turn=*/true, &ids);
  ASSERT_TRUE(!ids.empty());

  std::vector<genai::TokenRef> refs;
  refs.reserve(ids.size());
  int img_off = 0;
  for (std::int32_t id : ids) {
    genai::TokenRef r;
    if (id == image_pad && img_off < n_im) {
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_host = &enc->rows;
      r.image_token_offset = img_off++;
    } else {
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
    }
    refs.push_back(r);
  }
  ASSERT_TRUE(img_off == n_im);

  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  const std::int32_t first = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs), {});
  ASSERT_TRUE(first >= 0);
  std::vector<std::int32_t> gen;
  std::int32_t nx = first;
  for (int i = 0; i < 64 && nx >= 0 && !tpl->is_stop_token(nx); ++i) {
    gen.push_back(nx);
    nx = lm->next_token(ctx);
  }
  const auto text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[metal_lm_smoke.gemma12b_unified_vqa] %dx%d -> %d img tok | "
              "gen(%zu)='%s'\n", W, H, n_im, gen.size(), text.c_str());
  EXPECT_TRUE(gen.size() >= 2u);
  EXPECT_TRUE(!text.empty());
}

// Gemma-4-12B OptiQ (per-tensor mixed-precision) IMAGE end-to-end: the same
// unified-embedder VQA path, but the model is the mixed 4/8-bit OptiQ pack and
// its vision/audio adaptor ships in the optiq/optiq_vision.safetensors shard
// (dense bf16). Confirms the raw-safetensors unified embedder loads
// (has_unified_safetensors -> load_safetensors), encode_image projects raw
// patches to soft tokens, and the mixed forward consumes text+image tokens.
// Gated on VPIPE_GEMMA12B_OPTIQ_TEST_MODEL_PATH + VPIPE_GEMMA12B_TEST_IMAGE.
TEST(metal_lm_smoke, gemma12b_optiq_vqa_e2e) {
  const char* dir = std::getenv("VPIPE_GEMMA12B_OPTIQ_TEST_MODEL_PATH");
  const char* imgp = std::getenv("VPIPE_GEMMA12B_TEST_IMAGE");
  if (!dir || !*dir || !imgp || !*imgp) { return; }
  std::FILE* f = std::fopen(imgp, "rb");
  if (!f) { return; }
  char magic[3] = {0};
  int W = 0, H = 0, maxv = 0;
  if (std::fscanf(f, "%2s %d %d %d", magic, &W, &H, &maxv) != 4 ||
      std::string(magic) != "P6" || W <= 0 || H <= 0) {
    std::fclose(f); return;
  }
  std::fgetc(f);
  std::vector<std::uint8_t> inter((std::size_t)3 * H * W);
  const std::size_t got = std::fread(inter.data(), 1, inter.size(), f);
  std::fclose(f);
  ASSERT_TRUE(got == inter.size());
  std::vector<std::uint8_t> planar((std::size_t)3 * H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        planar[((std::size_t)c * H + y) * W + x] =
            inter[((std::size_t)y * W + x) * 3 + c];
      }
    }
  }

  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) {
    ::unsetenv("VPIPE_LLM_BACKEND"); return;
  }
  auto* mgr = sess.generative_model_manager();
  if (!mgr) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  genai::LoadSpec spec;
  spec.hf_dir = dir;
  spec.compute_dtype = "bf16";
  spec.page_tokens = 1024;
  spec.max_pages = 8;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());

  // The unified embedder must be built from the optiq_vision safetensors shard.
  auto* uni = lm->gemma4_unified_embedder();
  ASSERT_TRUE(uni != nullptr);
  ASSERT_TRUE(uni->has_vision());

  auto enc = uni->encode_image(planar.data(), H, W);
  ASSERT_TRUE(enc.has_value());
  ASSERT_TRUE(enc->n_tokens > 0);
  const int n_im = enc->n_tokens;

  auto tpl = genai::make_chat_template(lm->config().architecture,
                                     lm->tokenizer());
  ASSERT_TRUE(tpl != nullptr);
  const std::int32_t image_pad = tpl->image_pad_token_id();
  std::vector<std::int32_t> ids;
  const int counts[1] = {n_im};
  tpl->render_user_turn_vlm("Describe this image in one sentence.",
                            std::span<const int>(counts, 1),
                            /*is_first_turn=*/true, &ids);
  ASSERT_TRUE(!ids.empty());

  std::vector<genai::TokenRef> refs;
  refs.reserve(ids.size());
  int img_off = 0;
  for (std::int32_t id : ids) {
    genai::TokenRef r;
    if (id == image_pad && img_off < n_im) {
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_host = &enc->rows;
      r.image_token_offset = img_off++;
    } else {
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
    }
    refs.push_back(r);
  }
  ASSERT_TRUE(img_off == n_im);

  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  const std::int32_t first = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs), {});
  ASSERT_TRUE(first >= 0);
  std::vector<std::int32_t> gen;
  std::int32_t nx = first;
  for (int i = 0; i < 64 && nx >= 0 && !tpl->is_stop_token(nx); ++i) {
    gen.push_back(nx);
    nx = lm->next_token(ctx);
  }
  const auto text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[metal_lm_smoke.gemma12b_optiq_vqa] %dx%d -> %d img tok | "
              "gen(%zu)='%s'\n", W, H, n_im, gen.size(), text.c_str());
  EXPECT_TRUE(gen.size() >= 2u);
  EXPECT_TRUE(!text.empty());
}

// Gemma-4-12B unified AUDIO+VIDEO end-to-end: mirrors the realtime-vqa
// metal path exactly -- render_video_prefix (1 frame) + render_audio_block
// (the new inline audio block) + render_vlm_completion, splicing BOTH image
// and audio soft tokens (TokenRef Image/Audio + embeddings_host) ->
// prefill_multimodal_metal -> greedy decode. Synthetic audio (a tone) so we
// only assert coherent text + that audio_pad slots were all consumed. Gated
// on the GGUF dir (audio needs no external file -- it is synthesised).
TEST(metal_lm_smoke, gemma12b_unified_av_e2e) {
  const char* dir = std::getenv("VPIPE_GEMMA12B_GGUF_PATH");
  const char* imgp = std::getenv("VPIPE_GEMMA12B_TEST_IMAGE");
  if (!dir || !*dir || !imgp || !*imgp) { return; }
  std::FILE* f = std::fopen(imgp, "rb");
  if (!f) { return; }
  char magic[3] = {0};
  int W = 0, H = 0, maxv = 0;
  if (std::fscanf(f, "%2s %d %d %d", magic, &W, &H, &maxv) != 4 ||
      std::string(magic) != "P6") { std::fclose(f); return; }
  std::fgetc(f);
  std::vector<std::uint8_t> inter((std::size_t)3 * H * W);
  if (std::fread(inter.data(), 1, inter.size(), f) != inter.size()) {
    std::fclose(f); return;
  }
  std::fclose(f);
  std::vector<std::uint8_t> planar((std::size_t)3 * H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        planar[((std::size_t)c * H + y) * W + x] =
            inter[((std::size_t)y * W + x) * 3 + c];
      }
    }
  }

  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  auto* mgr = sess.generative_model_manager();
  if (!mgr) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  genai::LoadSpec spec;
  spec.hf_dir = dir;
  spec.compute_dtype = "f16";
  spec.page_tokens = 1024;
  spec.max_pages = 8;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());
  auto* uni = lm->gemma4_unified_embedder();
  ASSERT_TRUE(uni != nullptr && uni->has_vision() && uni->has_audio());

  auto ei = uni->encode_image(planar.data(), H, W);
  ASSERT_TRUE(ei.has_value() && ei->n_tokens > 0);
  const int n_im = ei->n_tokens;
  // 2 s of 440 Hz tone @ 16 kHz -> ceil(32000/640)=50 audio tokens.
  std::vector<float> pcm(32000);
  for (std::size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
  }
  auto ea = uni->encode_audio(pcm.data(), pcm.size());
  ASSERT_TRUE(ea.has_value() && ea->n_tokens > 0);
  const int n_au = ea->n_tokens;

  auto tpl = genai::make_chat_template(lm->config().architecture,
                                     lm->tokenizer());
  ASSERT_TRUE(tpl != nullptr);
  const std::int32_t video_pad = tpl->video_pad_token_id();
  const std::int32_t audio_pad = tpl->audio_pad_token_id();
  ASSERT_TRUE(audio_pad >= 0);

  const float fts[1] = {0.0f};
  const int counts[1] = {n_im};
  std::vector<std::int32_t> ids;
  ASSERT_TRUE(tpl->render_video_prefix(std::span<const float>(fts, 1),
                                       std::span<const int>(counts, 1),
                                       /*is_first_turn=*/true,
                                       std::string_view(), &ids));
  ASSERT_TRUE(tpl->render_audio_block(
      "Audio captured during this scene (<0.0 seconds> to <2.0 seconds>):\n",
      n_au, &ids));
  ASSERT_TRUE(tpl->render_vlm_completion("Describe the scene.", &ids));

  std::vector<genai::TokenRef> refs;
  refs.reserve(ids.size());
  int img_off = 0, aud_off = 0;
  for (std::int32_t id : ids) {
    genai::TokenRef r;
    if (id == video_pad && img_off < n_im) {
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_host = &ei->rows;
      r.image_token_offset = img_off++;
    } else if (id == audio_pad && aud_off < n_au) {
      r.kind = genai::TokenRef::Kind::AudioTokens;
      r.embeddings_host = &ea->rows;
      r.audio_token_offset = aud_off++;
    } else {
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
    }
    refs.push_back(r);
  }
  EXPECT_TRUE(img_off == n_im);
  EXPECT_TRUE(aud_off == n_au);   // all audio_pad slots consumed by the block

  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  const std::int32_t first = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs), {});
  ASSERT_TRUE(first >= 0);
  std::vector<std::int32_t> gen;
  std::int32_t nx = first;
  for (int i = 0; i < 48 && nx >= 0 && !tpl->is_stop_token(nx); ++i) {
    gen.push_back(nx);
    nx = lm->next_token(ctx);
  }
  const auto text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[metal_lm_smoke.gemma12b_unified_av] img=%d aud=%d tok | "
              "gen(%zu)='%s'\n", n_im, n_au, gen.size(), text.c_str());
  EXPECT_TRUE(gen.size() >= 2u);
  EXPECT_TRUE(!text.empty());
}

// Gemma-4-12B OptiQ (mixed-precision) AUDIO+VIDEO end-to-end: the same unified
// realtime-vqa path (image + synthetic-tone audio spliced as soft tokens ->
// prefill_multimodal_metal -> greedy), but the model is the mixed 4/8-bit
// OptiQ pack whose vision AND audio adaptors ship in optiq_vision.safetensors.
// Confirms has_vision()+has_audio(), encode_audio, and the mixed forward over a
// text+image+audio token stream. Gated on VPIPE_GEMMA12B_OPTIQ_TEST_MODEL_PATH
// + VPIPE_GEMMA12B_TEST_IMAGE.
TEST(metal_lm_smoke, gemma12b_optiq_av_e2e) {
  const char* dir = std::getenv("VPIPE_GEMMA12B_OPTIQ_TEST_MODEL_PATH");
  const char* imgp = std::getenv("VPIPE_GEMMA12B_TEST_IMAGE");
  if (!dir || !*dir || !imgp || !*imgp) { return; }
  std::FILE* f = std::fopen(imgp, "rb");
  if (!f) { return; }
  char magic[3] = {0};
  int W = 0, H = 0, maxv = 0;
  if (std::fscanf(f, "%2s %d %d %d", magic, &W, &H, &maxv) != 4 ||
      std::string(magic) != "P6") { std::fclose(f); return; }
  std::fgetc(f);
  std::vector<std::uint8_t> inter((std::size_t)3 * H * W);
  if (std::fread(inter.data(), 1, inter.size(), f) != inter.size()) {
    std::fclose(f); return;
  }
  std::fclose(f);
  std::vector<std::uint8_t> planar((std::size_t)3 * H * W);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      for (int c = 0; c < 3; ++c) {
        planar[((std::size_t)c * H + y) * W + x] =
            inter[((std::size_t)y * W + x) * 3 + c];
      }
    }
  }

  ::setenv("VPIPE_LLM_BACKEND", "metal", 1);
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  auto* mgr = sess.generative_model_manager();
  if (!mgr) { ::unsetenv("VPIPE_LLM_BACKEND"); return; }
  genai::LoadSpec spec;
  spec.hf_dir = dir;
  spec.compute_dtype = "bf16";
  spec.page_tokens = 1024;
  spec.max_pages = 8;
  auto lm = mgr->load(spec);
  ::unsetenv("VPIPE_LLM_BACKEND");
  ASSERT_TRUE(lm != nullptr && lm->valid());
  auto* uni = lm->gemma4_unified_embedder();
  ASSERT_TRUE(uni != nullptr && uni->has_vision() && uni->has_audio());

  auto ei = uni->encode_image(planar.data(), H, W);
  ASSERT_TRUE(ei.has_value() && ei->n_tokens > 0);
  const int n_im = ei->n_tokens;
  std::vector<float> pcm(32000);
  for (std::size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = 0.2f * std::sin(2.0f * 3.14159265f * 440.0f * i / 16000.0f);
  }
  auto ea = uni->encode_audio(pcm.data(), pcm.size());
  ASSERT_TRUE(ea.has_value() && ea->n_tokens > 0);
  const int n_au = ea->n_tokens;

  auto tpl = genai::make_chat_template(lm->config().architecture,
                                     lm->tokenizer());
  ASSERT_TRUE(tpl != nullptr);
  const std::int32_t video_pad = tpl->video_pad_token_id();
  const std::int32_t audio_pad = tpl->audio_pad_token_id();
  ASSERT_TRUE(audio_pad >= 0);

  const float fts[1] = {0.0f};
  const int counts[1] = {n_im};
  std::vector<std::int32_t> ids;
  ASSERT_TRUE(tpl->render_video_prefix(std::span<const float>(fts, 1),
                                       std::span<const int>(counts, 1),
                                       /*is_first_turn=*/true,
                                       std::string_view(), &ids));
  ASSERT_TRUE(tpl->render_audio_block(
      "Audio captured during this scene (<0.0 seconds> to <2.0 seconds>):\n",
      n_au, &ids));
  ASSERT_TRUE(tpl->render_vlm_completion("Describe the scene.", &ids));

  std::vector<genai::TokenRef> refs;
  refs.reserve(ids.size());
  int img_off = 0, aud_off = 0;
  for (std::int32_t id : ids) {
    genai::TokenRef r;
    if (id == video_pad && img_off < n_im) {
      r.kind = genai::TokenRef::Kind::ImageTokens;
      r.embeddings_host = &ei->rows;
      r.image_token_offset = img_off++;
    } else if (id == audio_pad && aud_off < n_au) {
      r.kind = genai::TokenRef::Kind::AudioTokens;
      r.embeddings_host = &ea->rows;
      r.audio_token_offset = aud_off++;
    } else {
      r.kind = genai::TokenRef::Kind::Text;
      r.text_id = id;
    }
    refs.push_back(r);
  }
  EXPECT_TRUE(img_off == n_im);
  EXPECT_TRUE(aud_off == n_au);

  auto ctx = lm->make_context();
  ASSERT_TRUE(ctx.valid());
  const std::int32_t first = lm->prefill_multimodal_metal(
      ctx, std::span<const genai::TokenRef>(refs), {});
  ASSERT_TRUE(first >= 0);
  std::vector<std::int32_t> gen;
  std::int32_t nx = first;
  for (int i = 0; i < 48 && nx >= 0 && !tpl->is_stop_token(nx); ++i) {
    gen.push_back(nx);
    nx = lm->next_token(ctx);
  }
  const auto text = lm->tokenizer().decode(
      std::span<const std::int32_t>(gen.data(), gen.size()));
  std::printf("[metal_lm_smoke.gemma12b_optiq_av] img=%d aud=%d tok | "
              "gen(%zu)='%s'\n", n_im, n_au, gen.size(), text.c_str());
  EXPECT_TRUE(gen.size() >= 2u);
  EXPECT_TRUE(!text.empty());
}

// The Qwen3.5-VL vision tower loaded from mmproj-*.gguf (llama.cpp CLIP layout,
// BF16/F32) must produce the SAME image embeddings as the safetensors tower --
// the mmproj just renames the tensors + splits/transposes the patch-embed
// conv, no requant. Same config + image, only the weight source differs, so
// rel-L2 should be f16-rounding tiny. Gated on VPIPE_QWEN35_TEST_MODEL_PATH
// (safetensors-VL dir: config + reference weights) + VPIPE_QWEN_MMPROJ_TEST_PATH
// (the mmproj-BF16.gguf).
TEST(metal_lm_smoke, qwen_gguf_vision_matches_safetensors) {
  const char* path = std::getenv("VPIPE_QWEN35_TEST_MODEL_PATH");
  const char* mmp = std::getenv("VPIPE_QWEN_MMPROJ_TEST_PATH");
  if (!path || !*path || !mmp || !*mmp) { return; }
  ::unsetenv("VPIPE_LLM_BACKEND");
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  genai::ModelLoader loader(&sess);
  auto mcfg = loader.load_config(path);
  if (!mcfg.has_value() || !mcfg->vision.present) { return; }
  auto cfg = genai::MetalQwenVisionEncoder::config_from(*mcfg);
  if (cfg.depth == 0 || cfg.hidden == 0) { return; }

  const int H = 128, W = 128;
  std::vector<std::uint8_t> img((std::size_t)3 * H * W);
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        img[((std::size_t)c * H + y) * W + x] =
            (std::uint8_t)((x * 3 + y * 5 + 17 * c) & 0xFF);
      }
    }
  }
  auto enc = [&](const std::string& gg) -> std::vector<float> {
    auto c = cfg;
    c.gguf_mmproj = gg;          // empty = safetensors, set = mmproj gguf
    auto mv = genai::MetalQwenVisionEncoder::load(path, mc, c);
    if (!mv) { return {}; }
    auto r = mv->encode(img.data(), H, W);
    const auto* p = static_cast<const __fp16*>(r.embeddings.contents());
    std::vector<float> out(r.embeddings.byte_size() / 2);
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = (float)p[i]; }
    return out;
  };
  std::vector<float> st = enc("");
  std::vector<float> gg = enc(mmp);
  ASSERT_TRUE(!st.empty() && st.size() == gg.size());
  double sq = 0.0, df = 0.0;
  float mx = 0.0f;
  for (std::size_t i = 0; i < st.size(); ++i) {
    sq += (double)st[i] * st[i];
    const float d = std::fabs(gg[i] - st[i]);
    df += (double)d * d;
    mx = std::max(mx, d);
  }
  const float rms = (float)std::sqrt(sq / st.size());
  const float drms = (float)std::sqrt(df / st.size());
  std::printf("[gguf-vs-st] tokens=%zu max|d|=%.4f rms=%.4f diff=%.4f (%.3f%%)\n",
              st.size(), mx, rms, drms, 100.0f * drms / rms);
  EXPECT_TRUE(drms < 0.02f * rms);
}

// Loader integration: ModelLoader::load on a Qwen3.5 GGUF (whose dir also holds
// a sibling mmproj-*.gguf, projector_type qwen3vl_merger) must detect it and
// populate VisionConfig from the clip.vision.* metadata (present + dims +
// mmproj_path) so the manager builds the metal vision tower. Gated on
// VPIPE_QWEN_GGUF_TEST_MODEL_PATH (the LM .gguf with a sibling mmproj).
TEST(metal_lm_smoke, qwen_gguf_loader_detects_mmproj_vision) {
  const char* gguf = std::getenv("VPIPE_QWEN_GGUF_TEST_MODEL_PATH");
  if (!gguf || !*gguf) { return; }
  Session sess;
  genai::ModelLoader loader(&sess);
  auto w = loader.load(gguf);
  if (!w.has_value()) { return; }   // needs a sibling mmproj to assert vision
  const auto& v = w->config.vision;
  if (!v.present) { return; }        // no mmproj in this dir -> nothing to check
  std::printf("[gguf-dir-vision] present=%d depth=%d hidden=%d heads=%d "
              "merge=%d out=%d numpos=%d mmproj='%s'\n",
              v.present, v.depth, v.hidden_size, v.num_heads,
              v.spatial_merge_size, v.out_hidden_size,
              v.num_position_embeddings,
              v.mmproj_path.empty() ? "" : "set");
  EXPECT_TRUE(!v.mmproj_path.empty());
  EXPECT_TRUE(v.depth > 0 && v.hidden_size > 0 && v.num_heads > 0);
  EXPECT_TRUE(v.out_hidden_size == w->config.hidden);
  EXPECT_TRUE(v.spatial_merge_size == 2 && v.temporal_patch_size == 2);
  EXPECT_TRUE(v.num_position_embeddings > 0);
}

// A Qwen-VL checkpoint's own picture bounds reach the tower: its
// preprocessor_config.json `size` (pixel COUNTS on this processor) for a
// still picture, video_preprocessor_config.json's for a clip. Without the
// file, or where `size` is an edge length (Pixtral's: no merge_size), the
// tower keeps its defaults. And the scratch estimate a plan books grows
// with the bound -- and a caller's budget holds it down.
TEST(metal_lm_smoke, picture_bounds_come_from_the_checkpoint)
{
  namespace fs = std::filesystem;
  using genai::MetalQwenVisionEncoder;
  namespace mk = genai::model_config;
  const fs::path root = fs::temp_directory_path() /
                        ("vpipe-vis-bounds-" + std::to_string(::getpid()));
  const char* cfg =
      "{\"architectures\": [\"Qwen3_5ForConditionalGeneration\"], "
      "\"model_type\": \"qwen3_5\", \"vision_config\": {\"depth\": 27, "
      "\"hidden_size\": 1152, \"num_heads\": 16, \"patch_size\": 16, "
      "\"spatial_merge_size\": 2, \"temporal_patch_size\": 2, "
      "\"out_hidden_size\": 2560, \"intermediate_size\": 4304, "
      "\"num_position_embeddings\": 2304}}";
  struct Arm {
    const char* name;
    const char* pp;      // preprocessor_config.json, or none
    const char* vp;      // video_preprocessor_config.json, or none
    long long lo, hi, vlo, vhi;
  };
  const MetalQwenVisionEncoder::Config def;
  const Arm arms[] = {
    {"qwen3vl",
     "{\"size\": {\"shortest_edge\": 65536, \"longest_edge\": 16777216}, "
     "\"patch_size\": 16, \"temporal_patch_size\": 2, \"merge_size\": 2}",
     "{\"size\": {\"shortest_edge\": 4096, \"longest_edge\": 25165824}, "
     "\"patch_size\": 16, \"temporal_patch_size\": 2, \"merge_size\": 2}",
     65536, 16777216, 4096, 25165824},
    {"qwen25vl",
     "{\"min_pixels\": 3136, \"max_pixels\": 12845056, \"patch_size\": 14, "
     "\"temporal_patch_size\": 2, \"merge_size\": 2}", nullptr,
     3136, 12845056, def.video_min_pixels, def.video_max_pixels},
    {"edge", "{\"size\": {\"longest_edge\": 1540}, \"patch_size\": 14}",
     nullptr, def.min_pixels, def.max_pixels, def.video_min_pixels,
     def.video_max_pixels},
    {"none", nullptr, nullptr, def.min_pixels, def.max_pixels,
     def.video_min_pixels, def.video_max_pixels},
  };
  for (const Arm& a : arms) {
    const fs::path d = root / a.name;
    fs::create_directories(d);
    std::ofstream(d / "config.json") << cfg;
    if (a.pp != nullptr) {
      std::ofstream(d / "preprocessor_config.json") << a.pp;
    }
    if (a.vp != nullptr) {
      std::ofstream(d / "video_preprocessor_config.json") << a.vp;
    }
    genai::ModelLoader loader(nullptr);
    const auto mc = loader.load_config(d.string());
    ASSERT_TRUE(mc.has_value() && mc->vision.present);
    if (!mc) { continue; }
    const auto v = MetalQwenVisionEncoder::config_from(*mc);
    std::printf("[vision-bounds] %s: picture %d .. %d, clip %lld .. %lld\n",
                a.name, v.min_pixels, v.max_pixels,
                (long long)v.video_min_pixels,
                (long long)v.video_max_pixels);
    EXPECT_TRUE(v.min_pixels == a.lo && v.max_pixels == a.hi);
    EXPECT_TRUE(v.video_min_pixels == a.vlo && v.video_max_pixels == a.vhi);
    if (std::string(a.name) == "edge") {
      EXPECT_FALSE(vpipe::bag::has(mc->extra, mk::kVisionMaxPixels));
    }
  }
  // The estimate: linear in the picture's patches, a budget holds it.
  MetalQwenVisionEncoder::Config c;
  c.depth = 27; c.hidden = 1152; c.n_heads = 16; c.patch_size = 16;
  c.spatial_merge = 2; c.temporal_patch = 2; c.out_hidden = 2560;
  c.intermediate = 4304;
  c.max_pixels = 16777216;
  const std::size_t big = MetalQwenVisionEncoder::encode_scratch_bytes(c);
  const std::size_t one =
      MetalQwenVisionEncoder::encode_scratch_bytes(c, 28LL * 28 * 1280);
  std::printf("[vision-bounds] a picture's scratch at 16.7 MP: %zu MB; at "
              "~1 MP: %zu MB\n", big >> 20, one >> 20);
  EXPECT_TRUE(big > 15 * one && big < 18 * one);
  std::error_code ec;
  fs::remove_all(root, ec);
}

// THE LIFT, through the real tower: a 2048^2 picture keeps its size
// (64 x 64 merged tokens, where the old ~1 MP cap gave about a quarter),
// and a caller's budget (a live frame's) still holds one down. Prints the
// encode's time and the process's peak footprint against the estimate.
// Env: VPIPE_METAL_VQA_SMOKE_MODEL (a Qwen3.5-VL checkpoint whose
// preprocessor_config.json states the Qwen3-VL bounds);
// VPIPE_VISION_LARGEST=1 adds the largest picture (4096^2, 16384 tokens).
TEST(metal_lm_smoke, a_large_picture_keeps_its_size)
{
  const char* path = std::getenv("VPIPE_METAL_VQA_SMOKE_MODEL");
  if (!path || !*path) { return; }
  Session sess;
  auto* mc = sess.metal_compute();
  if (mc == nullptr || !mc->valid()) { return; }
  using genai::MetalQwenVisionEncoder;
  genai::ModelLoader loader(&sess);
  const auto mcfg = loader.load_config(path);
  ASSERT_TRUE(mcfg.has_value() && mcfg->vision.present);
  if (!mcfg || !mcfg->vision.present) { return; }
  const auto vc = MetalQwenVisionEncoder::config_from(*mcfg);
  if (vc.max_pixels <= 28 * 28 * 1280) {
    std::printf("[vision-lift] %s states no larger bound; skipped\n", path);
    return;
  }
  auto vis = MetalQwenVisionEncoder::load(path, mc, vc);
  ASSERT_TRUE(vis != nullptr);
  if (!vis) { return; }
  const int cell = vc.patch_size * vc.spatial_merge;
  auto peak_mb = [] {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (double)ru.ru_maxrss / 1048576.0;
  };
  std::vector<int> sides{2048};
  if (std::getenv("VPIPE_VISION_LARGEST") != nullptr) {
    sides.push_back(4096);
  }
  for (const int side : sides) {
    std::vector<std::uint8_t> rgb((std::size_t)3 * side * side);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
      rgb[i] = (std::uint8_t)((i * 2654435761u) >> 24);
    }
    // The device's allocated size, sampled while the encode runs (the
    // Metal buffers are the transient; a CPU-side resident size misses
    // what only the GPU touches).
    const std::size_t base = mc->memory_budget().allocated;
    std::atomic<bool> done{false};
    std::atomic<std::size_t> top{base};
    std::thread probe([&] {
      while (!done.load()) {
        const std::size_t a = mc->memory_budget().allocated;
        if (a > top.load()) { top.store(a); }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
    });
    const double before = peak_mb();
    const auto t0 = std::chrono::steady_clock::now();
    const auto r = vis->encode(rgb.data(), side, side);
    const double s = std::chrono::duration<double>(
                         std::chrono::steady_clock::now() - t0).count();
    done.store(true);
    probe.join();
    const double grew = peak_mb() - before +
                        (double)(top.load() - base) / 1048576.0;
    const int want = (side / cell) * (side / cell);
    std::printf("[vision-lift] %d^2: %d tokens (%d x %d) in %.1f s; the "
                "GPU's allocations rose %.0f MB at their peak and the host's "
                "resident size %.0f MB; the estimate %zu MB\n", side,
                r.n_tokens, r.grid_h / vc.spatial_merge,
                r.grid_w / vc.spatial_merge, s,
                (double)(top.load() - base) / 1048576.0,
                grew - (double)(top.load() - base) / 1048576.0,
                MetalQwenVisionEncoder::encode_scratch_bytes(
                    vc, (std::int64_t)side * side) >> 20);
    EXPECT_TRUE(r.n_tokens == want);
  }
  // A live frame's budget still holds a picture down.
  {
    const int side = 2048;
    std::vector<std::uint8_t> rgb((std::size_t)3 * side * side, 128);
    const auto r = vis->encode(rgb.data(), side, side, 28LL * 28 * 1280);
    std::printf("[vision-lift] 2048^2 under a ~1 MP budget: %d tokens\n",
                r.n_tokens);
    EXPECT_TRUE(r.n_tokens > 0 &&
                (std::int64_t)r.n_tokens * cell * cell <= 28LL * 28 * 1280);
  }
}
