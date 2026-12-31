#include "minitest.h"
#include "stages/model-catalog.h"
#include "stages/model-fetch-stage.h"

#include <unistd.h>
#include "stages/qwen-asr-tokenizer.h"
#include "common/flex-data.h"

#include <algorithm>
#include <fstream>
#include <filesystem>
#include <cstdio>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace std;
using namespace vpipe;

namespace {
bool has_(const vector<string>& v, const string& x) {
  return std::find(v.begin(), v.end(), x) != v.end();
}
string flex_str_(const FlexData& obj, const char* key) {
  auto o = obj.as_object();
  return o.contains(key) ? string(o.at(key).as_string("")) : string();
}
vector<string> flex_arr_(const FlexData& obj, const char* key) {
  vector<string> out;
  auto o = obj.as_object();
  if (!o.contains(key)) { return out; }
  FlexData a = o.at(key);
  if (!a.is_array()) { return out; }
  auto arr = a.as_array();
  for (size_t i = 0; i < arr.size(); ++i) {
    out.push_back(string(arr.at(i).as_string("")));
  }
  return out;
}
}

TEST(model_catalog, families_present) {
  auto f = catalog_families();
  EXPECT_TRUE(has_(f, "Qwen"));
  EXPECT_TRUE(has_(f, "Gemma"));
  EXPECT_TRUE(has_(f, "MOSS"));
}

// family -> version -> param -> variant drill-down filters correctly.
TEST(model_catalog, drilldown_qwen) {
  auto v = catalog_versions("Qwen");
  EXPECT_TRUE(has_(v, "3.5"));
  EXPECT_TRUE(has_(v, "3-ASR"));

  auto p = catalog_param_classes("Qwen", "3.5");
  EXPECT_TRUE(has_(p, "9B"));
  EXPECT_TRUE(has_(p, "4B"));
  EXPECT_TRUE(has_(p, "2B"));
  EXPECT_FALSE(has_(p, "1.7B"));   // that's a 3-ASR class

  auto asr = catalog_param_classes("Qwen", "3-ASR");
  EXPECT_TRUE(has_(asr, "1.7B"));
  EXPECT_TRUE(has_(asr, "0.6B"));

  // 9B: two publishers' MLX 4-bit + the OptiQ 4-bit variant.
  auto vars = catalog_variants("Qwen", "3.5", "9B");
  EXPECT_TRUE(vars.size() == 3);

  // Qwen 3.6 is its own version with a 27B class.
  EXPECT_TRUE(has_(catalog_versions("Qwen"), "3.6"));
  EXPECT_TRUE(has_(catalog_param_classes("Qwen", "3.6"), "27B"));
}

TEST(model_catalog, find_resolves_entry) {
  auto vars = catalog_variants("Qwen", "3.5", "9B");
  EXPECT_TRUE(!vars.empty());
  const ModelCatalogEntry* e =
      catalog_find("Qwen", "3.5", "9B", vars[0]);
  EXPECT_TRUE(e != nullptr);
  EXPECT_TRUE(e->family == "Qwen");
  // Qwen3.5 MLX repos ship tokenizer.json -> no synthesis needed.
  EXPECT_FALSE(e->needs_tokenizer_json);
  EXPECT_TRUE(e->hf_path.find("Qwen3.5-9B-MLX-4bit") != string::npos);
}

// Only Qwen3-ASR is flagged for tokenizer.json synthesis.
TEST(model_catalog, asr_flagged_for_tokenizer_prep) {
  const ModelCatalogEntry* e =
      catalog_by_path("mlx-community/Qwen3-ASR-0.6B-8bit");
  EXPECT_TRUE(e != nullptr);
  EXPECT_TRUE(e->version == "3-ASR");
  EXPECT_TRUE(e->needs_tokenizer_json);
}

TEST(model_catalog, find_unknown_is_null) {
  EXPECT_TRUE(catalog_find("Qwen", "3.5", "9B", "nope") == nullptr);
}

TEST(model_catalog, gemma_needs_no_tokenizer_prep) {
  const ModelCatalogEntry* e =
      catalog_by_path("mlx-community/gemma-4-e4b-it-4bit");
  EXPECT_TRUE(e != nullptr);
  EXPECT_TRUE(e->family == "Gemma");
  EXPECT_FALSE(e->needs_tokenizer_json);
}

TEST(model_catalog, by_path_unknown_is_null) {
  EXPECT_TRUE(catalog_by_path("nobody/nothing") == nullptr);
}

// 8-bit MLX + GGUF variants were added for the 2B/4B classes (4-bit and
// 8-bit from both publishers, plus the unsloth GGUF).
TEST(model_catalog, qwen35_4b_has_8bit_and_gguf_variants) {
  auto vars = catalog_variants("Qwen", "3.5", "4B");
  EXPECT_TRUE(has_(vars, "MLX 4-bit (mlx-community)"));
  EXPECT_TRUE(has_(vars, "MLX 8-bit (lmstudio-community)"));
  EXPECT_TRUE(has_(vars, "MLX 8-bit (mlx-community)"));
  EXPECT_TRUE(has_(vars, "Q4_K_M GGUF +mmproj (unsloth)"));
  EXPECT_TRUE(has_(vars, "MTP Q4_K_M GGUF +mmproj +imatrix (unsloth)"));

  auto v2 = catalog_variants("Qwen", "3.5", "2B");
  EXPECT_TRUE(has_(v2, "MLX 8-bit (lmstudio-community)"));
  EXPECT_TRUE(has_(v2, "Q4_K_M GGUF +mmproj (unsloth)"));
}

// A Qwen3.5 GGUF entry pins the main quant + the BF16 mmproj (multimodal
// projector) out of the multi-quant repo; the MTP entry also pins the
// imatrix. MLX entries leave `files` empty (fetch the whole repo).
TEST(model_catalog, gguf_entry_pins_quant_and_companions) {
  const ModelCatalogEntry* g = catalog_by_path("unsloth/Qwen3.5-4B-GGUF");
  EXPECT_TRUE(g != nullptr);
  EXPECT_TRUE(g->model_type == "qwen3.5");
  EXPECT_TRUE(g->files.size() == 2);
  EXPECT_TRUE(g->files[0] == "Qwen3.5-4B-Q4_K_M.gguf");
  EXPECT_TRUE(g->files[1] == "mmproj-BF16.gguf");
  EXPECT_FALSE(g->needs_tokenizer_json);

  const ModelCatalogEntry* mtp =
      catalog_by_path("unsloth/Qwen3.5-4B-MTP-GGUF");
  EXPECT_TRUE(mtp != nullptr);
  EXPECT_TRUE(mtp->files.size() == 3);
  EXPECT_TRUE(mtp->files[0] == "Qwen3.5-4B-Q4_K_M.gguf");
  EXPECT_TRUE(mtp->files[1] == "mmproj-BF16.gguf");
  EXPECT_TRUE(mtp->files[2] == "imatrix_unsloth.gguf_file");

  const ModelCatalogEntry* b2 = catalog_by_path("unsloth/Qwen3.5-2B-GGUF");
  EXPECT_TRUE(b2 != nullptr);
  EXPECT_TRUE(b2->files.size() == 2);
  EXPECT_TRUE(b2->files[1] == "mmproj-BF16.gguf");

  // MLX 8-bit entry: no pinned files (whole-repo fetch).
  const ModelCatalogEntry* mlx =
      catalog_by_path("mlx-community/Qwen3.5-4B-MLX-8bit");
  EXPECT_TRUE(mlx != nullptr);
  EXPECT_TRUE(mlx->files.empty());
}

// Qwen4-35B-A3B's llama.cpp GGUFs (unsloth's, AtomicChat's uncensored
// ones): each record registers its model's first file (local_subdir, one
// of its files), fetches every split and the BF16 projector (the vision
// tower; the MTP head is in the model), and a model_variant handle picks
// exactly it within its repo.
TEST(model_catalog, qwen4_ggufs_fetch_their_tower_and_select_by_quant) {
  struct Want { const char* repo; const char* alias; int files; };
  const Want wants[] = {
      {"unsloth/Qwen4-35B-A3B-GGUF", "UD-Q4_K_M", 3},
      {"unsloth/Qwen4-35B-A3B-GGUF", "Q8_0", 3},
      {"AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "AD-Q4_K_M", 3},
      {"AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "AD-Q5_K_M", 3},
      {"AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "AD-Q6_K", 3},
      {"AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF", "Q8_0", 3}};
  for (const Want& w : wants) {
    std::vector<const ModelCatalogEntry*> hits;
    const ModelCatalogEntry* e =
        catalog_pick_variant(catalog_all_by_path(w.repo), w.alias, &hits);
    ASSERT_TRUE(e != nullptr);
    if (e == nullptr) {
      std::printf("[catalog] %s %s: %zu hits\n", w.repo, w.alias,
                  hits.size());
      continue;
    }
    EXPECT_TRUE(e->model_type == "qwen4");
    EXPECT_TRUE((int)e->files.size() == w.files);
    EXPECT_FALSE(e->needs_tokenizer_json);
    bool tower = false;
    for (const std::string& f : e->files) {
      tower = tower || f.find("mmproj") != std::string::npos;
    }
    EXPECT_TRUE(tower);
    FlexData extra = e->extra;
    ASSERT_TRUE(extra.is_object());
    if (!extra.is_object()) { continue; }
    auto o = extra.as_object();
    ASSERT_TRUE(o.contains(catalog_extra::kLocalSubdir));
    const std::string sub(o.at(catalog_extra::kLocalSubdir).as_string());
    EXPECT_TRUE(sub == e->files.front());
    EXPECT_TRUE(sub.size() > 5 &&
                sub.compare(sub.size() - 5, 5, ".gguf") == 0);
  }
}

// unsloth's MTP/ folder beside its Qwen4 GGUFs: the updated MTP head alone
// and the DFlash 2 drafter's GGUF, each one file, picked by its handle
// within the repo (never by a quantization's: "Q8_0" stays the model's).
TEST(model_catalog, qwen4_heads_beside_the_ggufs) {
  const auto all = catalog_all_by_path("unsloth/Qwen4-35B-A3B-GGUF");
  struct Want { const char* alias; const char* file; const char* type; };
  const Want wants[] = {
      {"mtp-q8_0", "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf", "mtp"},
      {"dflash-q8_0", "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", "dflash2"}};
  for (const Want& w : wants) {
    std::vector<const ModelCatalogEntry*> hits;
    const ModelCatalogEntry* e = catalog_pick_variant(all, w.alias, &hits);
    ASSERT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->files.size() == 1 && e->files.front() == w.file);
    EXPECT_TRUE(e->model_type == w.type);
    // a supplement of Qwen4-35B-A3B, never a model to load
    EXPECT_TRUE(e->parent_model_type == "qwen4" &&
                e->parent_param_class == "35B-A3B");
    EXPECT_TRUE(catalog_category(*e) == "supplement");
  }
  std::vector<const ModelCatalogEntry*> hits;
  const ModelCatalogEntry* q8 = catalog_pick_variant(all, "Q8_0", &hits);
  ASSERT_TRUE(q8 != nullptr);
  if (q8 != nullptr) {
    EXPECT_TRUE(q8->files.front() ==
                "Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf");
  }
  const ModelCatalogEntry* df = catalog_pick_variant(
      all, "GGUF DFlash 2 drafter Q8_0", &hits);
  ASSERT_TRUE(df != nullptr);
  if (df != nullptr) {
    EXPECT_TRUE(df->family == "DFlash" && df->parent_model_type == "qwen4");
  }
}

// The supplementary CoreML models (vpipe-supplement) share ONE hf_path, so
// each pins its .tar, sets extract_archive, and carries a distinct `name`
// (the registration key) plus a compatibility model_type. catalog_by_path
// can't disambiguate the shared repo, so resolve via catalog_find.
TEST(model_catalog, supplement_archive_entries) {
  struct Want {
    const char* family;
    const char* version;
    const char* param_class;
    const char* variant;
    const char* model_type;
    const char* name;
    const char* tar;
  };
  const Want wants[] = {
    {"Qwen", "3.5", "4B", "Vision tower CoreML 512x320 w8 (vpipe-supplement)",
     "qwen3.5-vision-encoder", "qwen3_5_mlx_4b_vision_vid_512x320",
     "qwen3_5_mlx_4b_vision_vid_512x320_w8.tar"},
    {"Qwen", "3.5", "4B", "Vision tower CoreML 768x480 w8 (vpipe-supplement)",
     "qwen3.5-vision-encoder", "qwen3_5_mlx_4b_vision_vid_768x480",
     "qwen3_5_mlx_4b_vision_vid_768x480_w8.tar"},
    {"Gemma", "4", "E4B", "Vision tower CoreML 768x480 w8 (vpipe-supplement)",
     "gemma4-vision-encoder", "gemma4_mlx_e4b_vision_768x480",
     "gemma4_mlx_e4b_vision_768x480_w8.tar"},
    {"YOLOX", "L", "1024x640", "CoreML w8 (vpipe-supplement)",
     "yolo", "yolox_l_1024x640", "yolox_l_1024x640_w8.tar"},
    {"Silero", "VAD v6", "unified", "CoreML (vpipe-supplement)",
     "silero-vad", "silero_vad_unified_v6", "silero-vad-unified-v6.tar"},
    {"BEATs", "iter3+", "AS2M",
     "Audio tagging CoreML 10s (vpipe-supplement)",
     "audio-tagging", "beats_as2m_10s", "beats_as2m_10s.tar"},
  };
  for (const Want& w : wants) {
    const ModelCatalogEntry* e =
        catalog_find(w.family, w.version, w.param_class, w.variant);
    EXPECT_TRUE(e != nullptr);
    EXPECT_TRUE(e->hf_path == "tgo-app-dev/vpipe-supplement");
    EXPECT_TRUE(e->model_type == w.model_type);
    EXPECT_TRUE(e->name == w.name);
    EXPECT_TRUE(e->extract_archive);
    EXPECT_TRUE(e->files.size() == 1u);
    EXPECT_TRUE(e->files[0] == w.tar);
    EXPECT_FALSE(e->needs_tokenizer_json);
  }
}

// The MOSS text-to-speech pair: the LM (hf_dir, model_type "moss-tts")
// and the audio codec (codec_dir, model_type "moss-codec"). Both are
// whole-repo fetches (no pinned files, no tokenizer.json synthesis) and
// live under their own "MOSS" family with distinct versions so the
// drill-down keeps them apart.
TEST(model_catalog, moss_tts_pair_present) {
  EXPECT_TRUE(has_(catalog_versions("MOSS"), "TTS"));
  EXPECT_TRUE(has_(catalog_versions("MOSS"), "Audio-Tokenizer"));

  const ModelCatalogEntry* lm =
      catalog_by_path("mlx-community/MOSS-TTS-8B-8bit");
  EXPECT_TRUE(lm != nullptr);
  EXPECT_TRUE(lm->family == "MOSS");
  EXPECT_TRUE(lm->model_type == "moss-tts");
  EXPECT_TRUE(lm->files.empty());
  EXPECT_FALSE(lm->needs_tokenizer_json);

  const ModelCatalogEntry* codec =
      catalog_by_path("OpenMOSS-Team/MOSS-Audio-Tokenizer");
  EXPECT_TRUE(codec != nullptr);
  EXPECT_TRUE(codec->family == "MOSS");
  EXPECT_TRUE(codec->model_type == "moss-codec");
  EXPECT_TRUE(codec->files.empty());
  EXPECT_FALSE(codec->needs_tokenizer_json);

  // MOSS-TTS-v1.5: the delay-pattern model's successor, same model_type,
  // fetched whole -- its normalizer script is how the stage knows to run
  // the v1.5 text clean-up.
  const ModelCatalogEntry* v15 =
      catalog_by_path("OpenMOSS-Team/MOSS-TTS-v1.5");
  EXPECT_TRUE(v15 != nullptr);
  if (v15 != nullptr) {
    EXPECT_TRUE(v15->family == "MOSS");
    EXPECT_TRUE(v15->model_type == "moss-tts");
    EXPECT_TRUE(v15->files.empty());
    EXPECT_FALSE(v15->needs_tokenizer_json);
  }
}

// Fish Audio Drama 3: one repo carries the LM and its codec (codec.pth),
// pinned to what the text-to-speech stage reads -- every shard the index
// names, the tokenizer and the codec.
TEST(model_catalog, drama3_present) {
  const ModelCatalogEntry* e = catalog_by_path("fishaudio/drama-3");
  EXPECT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->family == "Fish Audio");
  EXPECT_TRUE(e->model_type == "fish-drama3");
  EXPECT_FALSE(e->needs_tokenizer_json);
  for (const char* f : {"config.json", "model.safetensors.index.json",
                        "model-00001-of-00015.safetensors",
                        "model-00015-of-00015.safetensors",
                        "tokenizer.json", "codec.pth"}) {
    EXPECT_TRUE(has_(e->files, f));
  }
  // Re-sharded upstream (2026-10-29): none of the eight left pinned.
  for (const auto& f : e->files) {
    EXPECT_TRUE(f.find("-of-00008") == std::string::npos);
  }
  // The int4 copy: the same type, its twelve shards, no eval clips.
  const ModelCatalogEntry* q = catalog_by_path("fishaudio/drama-3-int4");
  EXPECT_TRUE(q != nullptr);
  if (q == nullptr) { return; }
  EXPECT_TRUE(q->model_type == "fish-drama3");
  EXPECT_TRUE(has_(q->files, "model-00012-of-00012.safetensors"));
  EXPECT_TRUE(has_(q->files, "codec.pth"));
  for (const auto& f : q->files) {
    EXPECT_TRUE(f.rfind("eval", 0) != 0 && f.rfind("media", 0) != 0);
  }
}

// Ternary-Bonsai: the MLX pack whole, the GGUF repo's two packings of one
// model each pinned with the BF16 projector, told apart by variant.
TEST(model_catalog, ternary_bonsai_present) {
  const ModelCatalogEntry* m =
      catalog_by_path("prism-ml/Ternary-Bonsai-27B-mlx-2bit");
  EXPECT_TRUE(m != nullptr);
  if (m == nullptr) { return; }
  EXPECT_TRUE(m->model_type == "qwen3.5" && m->files.empty());
  const auto all = catalog_all_by_path("prism-ml/Ternary-Bonsai-2-27B-gguf");
  EXPECT_TRUE(all.size() == 2);
  for (const char* v : {"PTQ1_0", "PQ2_0"}) {
    const ModelCatalogEntry* e = catalog_pick_variant(all, v);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->model_type == "qwen3.5" && e->files.size() == 2);
    EXPECT_TRUE(e->files[0] ==
                std::string("Ternary-Bonsai-2-27B-") + v + ".gguf");
    EXPECT_TRUE(e->files[1] == "Ternary-Bonsai-2-27B-mmproj-BF16.gguf");
  }
}

// OptiQ 4-bit MLX variants for 2B/4B/9B; whole-repo fetch (no pin).
TEST(model_catalog, optiq_variants_present) {
  EXPECT_TRUE(has_(catalog_variants("Qwen", "3.5", "9B"),
                   "MLX OptiQ 4-bit (mlx-community)"));
  for (const char* p : {"mlx-community/Qwen3.5-2B-OptiQ-4bit",
                        "mlx-community/Qwen3.5-4B-OptiQ-4bit",
                        "mlx-community/Qwen3.5-9B-OptiQ-4bit"}) {
    const ModelCatalogEntry* e = catalog_by_path(p);
    EXPECT_TRUE(e != nullptr);
    EXPECT_TRUE(e->files.empty());
    EXPECT_FALSE(e->needs_tokenizer_json);
  }
}

// The Gemma-4 OptiQ 4-bit MLX variants: dense 12B/31B + the 26B-A4B MoE.
// All three are "gemma4_unified" (like their bf16 sources -- the E-series
// PLE models are the ones tagged "gemma4") and whole-repo fetches.
TEST(model_catalog, gemma4_optiq_variants_present) {
  // {OptiQ repo, param class, the gated bf16 source it sits beside}.
  struct Row { const char* path; const char* param; const char* src; };
  const Row rows[] = {
      {"mlx-community/gemma-4-12B-it-OptiQ-4bit", "12B",
       "bf16 (google, gated)"},
      {"mlx-community/gemma-4-31B-it-OptiQ-4bit", "31B",
       "bf16 (google, gated)"},
      {"mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit", "26B-A4B",
       "bf16 MoE (google, gated)"}};
  for (const Row& r : rows) {
    const ModelCatalogEntry* e = catalog_by_path(r.path);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->family == "Gemma");
    EXPECT_TRUE(e->version == "4");
    EXPECT_TRUE(e->param_class == r.param);
    EXPECT_TRUE(e->variant == "MLX OptiQ 4-bit (mlx-community)");
    EXPECT_TRUE(e->model_type == "gemma4_unified");
    EXPECT_TRUE(e->files.empty());
    EXPECT_FALSE(e->needs_tokenizer_json);
    EXPECT_TRUE(catalog_category(*e) == "model");
    // Reachable through the drill-down, beside the gated bf16 source.
    auto vars = catalog_variants("Gemma", "4", r.param);
    EXPECT_TRUE(has_(vars, "MLX OptiQ 4-bit (mlx-community)"));
    EXPECT_TRUE(has_(vars, r.src));
  }
}

// The Qwen 3.6 OptiQ 4-bit MLX variants (27B dense-hybrid + 35B-A3B MoE).
// Both are qwen3_5-family configs -> model_type "qwen3.5" (like their bf16
// sources), and both are whole-repo fetches -- `files` must stay empty so
// the recursive tree walk also picks up the optiq/ companions (the MTP head
// and the vision tower).
TEST(model_catalog, qwen36_optiq_variants_present) {
  struct Row { const char* path; const char* param; };
  const Row rows[] = {
      {"mlx-community/Qwen3.6-27B-OptiQ-4bit", "27B"},
      {"mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit", "35B-A3B"}};
  for (const Row& r : rows) {
    const ModelCatalogEntry* e = catalog_by_path(r.path);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->family == "Qwen");
    EXPECT_TRUE(e->version == "3.6");
    EXPECT_TRUE(e->param_class == r.param);
    EXPECT_TRUE(e->variant == "MLX OptiQ 4-bit (mlx-community)");
    EXPECT_TRUE(e->model_type == "qwen3.5");
    EXPECT_TRUE(e->files.empty());
    EXPECT_FALSE(e->needs_tokenizer_json);
    EXPECT_TRUE(catalog_category(*e) == "model");
    // Reachable through the drill-down, next to the bf16 source.
    auto vars = catalog_variants("Qwen", "3.6", r.param);
    EXPECT_TRUE(has_(vars, "MLX OptiQ 4-bit (mlx-community)"));
    EXPECT_TRUE(has_(vars, "bf16 (Qwen)"));
  }
  EXPECT_TRUE(has_(catalog_param_classes("Qwen", "3.6"), "35B-A3B"));
}

// Qwen 3.8 is its own DISPLAY version over the qwen3.5 runtime family --
// its config.json is Qwen3.6-27B's field for field bar the transformers
// version, so it runs the same path and must be labelled apart from it.
TEST(model_catalog, qwen38_27b_family) {
  EXPECT_TRUE(has_(catalog_versions("Qwen"), "3.8"));
  auto p = catalog_param_classes("Qwen", "3.8");
  // 27B and Flash-Next (its own runtime tag, below).
  EXPECT_TRUE(p.size() == 2);
  EXPECT_TRUE(has_(p, "27B"));
  EXPECT_TRUE(has_(p, "Flash-Next"));
  {
    const ModelCatalogEntry* e = catalog_by_path(
        "mlx-community/Qwen3.8-Flash-Next-Uncensored-oQ5e-mtp");
    EXPECT_TRUE(e != nullptr);
    if (e != nullptr) {
      EXPECT_TRUE(e->model_type == "qwen3.8-flash");
      EXPECT_TRUE(catalog_category(*e) == "model");
    }
  }
  EXPECT_TRUE(catalog_variants("Qwen", "3.8", "27B").size() == 5);

  struct Row { const char* path; const char* variant; };
  const Row rows[] = {
      {"Qwen/Qwen3.8-27B", "bf16 (Qwen)"},
      {"lmstudio-community/Qwen3.8-27B-MLX-4bit",
       "MLX 4-bit (lmstudio-community)"},
      {"mlx-community/Qwen3.8-27B-4bit", "MLX 4-bit (mlx-community)"},
      {"mlx-community/Qwen3.8-27B-OptiQ-4bit",
       "MLX OptiQ 4-bit (mlx-community)"},
      {"unsloth/Qwen3.8-27B-GGUF", "Q8_0 GGUF +mmproj (unsloth)"},
  };
  for (const Row& r : rows) {
    const ModelCatalogEntry* e = catalog_by_path(r.path);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->family == "Qwen");
    EXPECT_TRUE(e->version == "3.8");
    EXPECT_TRUE(e->param_class == "27B");
    EXPECT_TRUE(e->variant == r.variant);
    // The RUNTIME tag is the 3.5 family's, deliberately: every consumer
    // of the tag treats 3.5 and 3.6 alike, and a third spelling would be
    // one more thing each of them has to learn for no behaviour change.
    EXPECT_TRUE(e->model_type == "qwen3.5");
    EXPECT_FALSE(e->needs_tokenizer_json);
  }

  // Only the GGUF entry pins files; the safetensors repos fetch whole --
  // the OptiQ pack's optiq/ companions (its MTP head) with it.
  EXPECT_TRUE(catalog_by_path("Qwen/Qwen3.8-27B")->files.empty());
  EXPECT_TRUE(
      catalog_by_path("lmstudio-community/Qwen3.8-27B-MLX-4bit")
          ->files.empty());
  EXPECT_TRUE(
      catalog_by_path("mlx-community/Qwen3.8-27B-OptiQ-4bit")
          ->files.empty());
  // ONE GGUF row: the Q4_K_M file it once pinned is gone upstream
  // (2026-08-19), and a pin to a file the repo lacks fails every fetch.
  auto gs = catalog_all_by_path("unsloth/Qwen3.8-27B-GGUF");
  EXPECT_TRUE(gs.size() == 1);
  const ModelCatalogEntry* g = catalog_by_path("unsloth/Qwen3.8-27B-GGUF");
  EXPECT_TRUE(!gs.empty() && g == gs[0]);
  const char* quants[] = {"Qwen3.8-27B-Q8_0.gguf"};
  for (std::size_t i = 0; i < gs.size() && i < 1; ++i) {
    EXPECT_TRUE(gs[i]->files.size() == 2);
    EXPECT_TRUE(gs[i]->files[0] == quants[i]);
    // The F16 projector, NOT the BF16 one: they differ in how
    // v.patch_embd.weight is stored (F16 vs F32) and the tower reads both.
    EXPECT_TRUE(has_(gs[i]->files, "mmproj-F16.gguf"));
    EXPECT_FALSE(has_(gs[i]->files, "mmproj-BF16.gguf"));
  }
}

// It is a VLM, so the derived modalities take images and video in and
// text out -- the same defaulting the 3.5/3.6 entries rely on.
TEST(model_catalog, qwen38_io_modalities) {
  std::vector<std::string> in, out;
  catalog_default_io("qwen3.5", in, out);
  EXPECT_TRUE(has_(in, "text"));
  EXPECT_TRUE(has_(in, "image"));
  EXPECT_TRUE(has_(in, "video"));
  EXPECT_TRUE(out.size() == 1 && out[0] == "text");
}

// BOTH MiniMax-H3 partitions derive their modalities, not just FL2VA.
//
// The two ship from one repo and differ in what they CONSUME: FL2VA
// takes a prompt and up to two keyframes, Ref2VA also takes video and
// audio references. Only FL2VA was in the table, so a Ref2VA registered
// from disk -- which is every locally quantized one -- derived nothing,
// and a picker filtering on need_inputs hid it from the stages that
// would use it. A fetched one was unaffected, because its catalogue
// entry records the I/O explicitly, which is why the gap survived.
TEST(model_catalog, both_h3_partitions_derive_their_modalities) {
  std::vector<std::string> in, out;
  catalog_default_io("minimax-h3-fl2va", in, out);
  EXPECT_TRUE(has_(in, "text"));
  EXPECT_TRUE(has_(in, "image"));
  EXPECT_FALSE(has_(in, "video"));
  EXPECT_TRUE(has_(out, "video") && has_(out, "audio"));

  std::vector<std::string> rin, rout;
  catalog_default_io("minimax-h3-ref2va", rin, rout);
  EXPECT_TRUE(has_(rin, "text"));
  EXPECT_TRUE(has_(rin, "image"));
  EXPECT_TRUE(has_(rin, "video"));
  EXPECT_TRUE(has_(rin, "audio"));
  EXPECT_TRUE(has_(rout, "video") && has_(rout, "audio"));

  // And the derived list matches what the CATALOGUE entry for the same
  // partition records, so a registered model and a fetched one describe
  // themselves identically.
  const ModelCatalogEntry* e = nullptr;
  for (const ModelCatalogEntry& c : model_catalog()) {
    if (c.model_type == "minimax-h3-ref2va" && !c.inputs.empty()) {
      e = &c;
      break;
    }
  }
  EXPECT_TRUE(e != nullptr);
  if (e != nullptr) { EXPECT_TRUE(e->inputs == rin && e->outputs == rout); }
}

// No catalogue entry repeats a modality.
//
// catalog_default_io APPENDS, and a detection path that already filled
// its I/O and then ran it again produced ["text","image","text","image"]
// on a quantized MiniMax-H3. The compatibility filters use includes()
// and survived it; the picker drew one badge per entry and did not.
TEST(model_catalog, no_entry_repeats_a_modality) {
  for (const ModelCatalogEntry& c : model_catalog()) {
    for (const auto* list : {&c.inputs, &c.outputs}) {
      for (std::size_t i = 0; i < list->size(); ++i) {
        for (std::size_t j = i + 1; j < list->size(); ++j) {
          EXPECT_FALSE((*list)[i] == (*list)[j]);
        }
      }
    }
  }
}

// The Qwen3.6 27B GGUF entry pins the main quant + mmproj + imatrix.
TEST(model_catalog, qwen36_27b_pins_multimodal_files) {
  const ModelCatalogEntry* e =
      catalog_by_path("unsloth/Qwen3.6-27B-MTP-GGUF");
  EXPECT_TRUE(e != nullptr);
  EXPECT_TRUE(e->version == "3.6");
  EXPECT_TRUE(e->param_class == "27B");
  EXPECT_TRUE(e->model_type == "qwen3.6");
  EXPECT_TRUE(e->files.size() == 3);
  EXPECT_TRUE(has_(e->files, "Qwen3.6-27B-Q4_K_M.gguf"));
  EXPECT_TRUE(has_(e->files, "mmproj-BF16.gguf"));
  EXPECT_TRUE(has_(e->files, "imatrix_unsloth.gguf_file"));
}

TEST(model_catalog, boogu_image_family_present) {
  struct Row { const char* path; const char* ver; const char* mt; };
  const Row rows[] = {
      {"Boogu/Boogu-Image-0.1-Base", "0.1", "boogu-image"},
      {"Boogu/Boogu-Image-0.1-Turbo", "0.1", "boogu-image"},
      {"Boogu/Boogu-Image-0.1-Edit", "0.1-Edit", "boogu-image-edit"},
      {"Boogu/Boogu-Image-0.1-Edit-Turbo", "0.1-Edit", "boogu-image-edit"}};
  for (const Row& r : rows) {
    const ModelCatalogEntry* e = catalog_by_path(r.path);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->family == "Boogu-Image");
    EXPECT_TRUE(e->version == r.ver);
    EXPECT_TRUE(e->param_class == "10B");
    EXPECT_TRUE(e->model_type == r.mt);
    EXPECT_FALSE(e->needs_tokenizer_json);
    // Pinned layout: the sharded DiT + the mllm text encoder + the VAE +
    // processor/scheduler configs, and NO assets/ or trust_remote_code shims.
    EXPECT_TRUE(has_(e->files, "model_index.json"));
    EXPECT_TRUE(has_(
        e->files, "transformer/diffusion_pytorch_model-00003-of-00003.safetensors"));
    EXPECT_TRUE(has_(e->files, "mllm/model-00004-of-00004.safetensors"));
    EXPECT_TRUE(has_(e->files, "vae/diffusion_pytorch_model.safetensors"));
    EXPECT_TRUE(has_(e->files, "processor/chat_template.jinja"));
    EXPECT_TRUE(has_(e->files, "scheduler/scheduler_config.json"));
    EXPECT_FALSE(has_(e->files, "transformer/transformer_boogu.py"));
  }
  // Both variants of each task drill down under one family.
  auto gen = catalog_variants("Boogu-Image", "0.1", "10B");
  EXPECT_TRUE(gen.size() == 2);
  EXPECT_TRUE(has_(gen, "Turbo 4-step distilled bf16 (Boogu)"));
  auto edit = catalog_variants("Boogu-Image", "0.1-Edit", "10B");
  EXPECT_TRUE(edit.size() == 2);
  EXPECT_TRUE(has_(edit, "Edit-Turbo 4-step distilled bf16 (Boogu)"));

  // Modalities: Edit is image-conditioned, the t2i pair is not.
  FlexData ef = catalog_entry_to_flex(
      *catalog_by_path("Boogu/Boogu-Image-0.1-Edit-Turbo"));
  auto ein = flex_arr_(ef, "inputs");
  EXPECT_TRUE(has_(ein, "text"));
  EXPECT_TRUE(has_(ein, "image"));
  EXPECT_TRUE(has_(flex_arr_(ef, "outputs"), "image"));
  FlexData tf = catalog_entry_to_flex(
      *catalog_by_path("Boogu/Boogu-Image-0.1-Turbo"));
  auto tin = flex_arr_(tf, "inputs");
  EXPECT_TRUE(has_(tin, "text"));
  EXPECT_FALSE(has_(tin, "image"));
}

TEST(model_catalog, qwen_image_pair_present) {
  // The two Qwen-Image checkpoints are the same architecture -- verified
  // tensor by tensor -- and DIFFERENT recipes: 2512 is the text-to-image
  // pipeline, Edit-2511 the multi-reference edit one, and they condition
  // through different system prompts. So they carry different
  // model_types, and this asserts that rather than leaving it to whoever
  // next tidies the table: typing 2512 as the edit model would load, run
  // and quietly condition it on the wrong prompt.
  const ModelCatalogEntry* t2i = catalog_by_path("Qwen/Qwen-Image-2512");
  const ModelCatalogEntry* edt =
      catalog_by_path("Qwen/Qwen-Image-Edit-2511");
  ASSERT_TRUE(t2i != nullptr);
  ASSERT_TRUE(edt != nullptr);
  EXPECT_TRUE(t2i->family == "Qwen-Image");
  EXPECT_TRUE(edt->family == "Qwen-Image");
  EXPECT_TRUE(t2i->version == "2512");
  EXPECT_TRUE(edt->version == "Edit-2511");
  EXPECT_TRUE(t2i->param_class == "20B");
  EXPECT_TRUE(t2i->model_type == "qwen-image");
  EXPECT_TRUE(edt->model_type == "qwen-image-edit");
  // 2512 ships vocab.json + merges.txt under tokenizer/ and no
  // consolidated tokenizer.json, so it needs the synthesis step; the
  // edit repo carries one in processor/ and does not.
  EXPECT_TRUE(t2i->needs_tokenizer_json);
  EXPECT_FALSE(edt->needs_tokenizer_json);
  // The 20B DiT ships in nine shards here against Edit-2511's five, so a
  // copied file list would fetch a partial checkpoint that still has an
  // index pointing at the shards it lacks.
  EXPECT_TRUE(has_(t2i->files,
                   "transformer/diffusion_pytorch_model-00009-of-00009."
                   "safetensors"));
  EXPECT_FALSE(has_(t2i->files,
                    "transformer/diffusion_pytorch_model-00001-of-00005."
                    "safetensors"));
  EXPECT_TRUE(has_(t2i->files,
                   "transformer/diffusion_pytorch_model.safetensors.index."
                   "json"));
  EXPECT_TRUE(has_(t2i->files, "vae/diffusion_pytorch_model.safetensors"));
  EXPECT_TRUE(has_(t2i->files, "scheduler/scheduler_config.json"));
  // No processor/ here: a model that takes no reference image needs no
  // image preprocessor, and its chat template sits in tokenizer/.
  EXPECT_TRUE(has_(t2i->files, "tokenizer/chat_template.jinja"));
  EXPECT_FALSE(has_(t2i->files, "processor/preprocessor_config.json"));
  EXPECT_TRUE(has_(edt->files, "processor/preprocessor_config.json"));
  // Text in and image out, where the edit sibling also takes an image:
  // a picker that filters on need_inputs must not offer this one to a
  // stage wanting an image input, since it has nowhere to put one.
  FlexData tf = catalog_entry_to_flex(*t2i);
  auto tin = flex_arr_(tf, "inputs");
  EXPECT_TRUE(tin.size() == 1);
  EXPECT_TRUE(has_(tin, "text"));
  EXPECT_TRUE(has_(flex_arr_(tf, "outputs"), "image"));
  FlexData ef = catalog_entry_to_flex(*edt);
  EXPECT_TRUE(has_(flex_arr_(ef, "inputs"), "image"));
  EXPECT_TRUE(catalog_category(*t2i) == "model");
}

TEST(model_catalog, qwen_image_21_present) {
  // 2.1 carries its own model_type despite the shared family name: it is
  // a single-stream 7B DiT with an RGBA /16 VAE, sharing neither the
  // transformer nor the autoencoder with the 20B pair above. Typing it
  // as either of those would load a config that does not describe it.
  const ModelCatalogEntry* e = catalog_by_path("Qwen/Qwen-Image-2.1");
  ASSERT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->family == "Qwen-Image");
  EXPECT_TRUE(e->version == "2.1");
  EXPECT_TRUE(e->param_class == "7B");
  EXPECT_TRUE(e->model_type == "qwen-image-21");
  // The consolidated tokenizer.json ships in processor/, so no synthesis
  // step -- unlike 2512, which has only vocab.json + merges.txt.
  EXPECT_FALSE(e->needs_tokenizer_json);
  // Two DiT shards here against 2512's nine and Edit-2511's five: a
  // copied file list fetches an index pointing at shards it lacks.
  EXPECT_TRUE(has_(e->files,
                   "transformer/diffusion_pytorch_model-00002-of-00002."
                   "safetensors"));
  EXPECT_FALSE(has_(e->files,
                    "transformer/diffusion_pytorch_model-00003-of-00009."
                    "safetensors"));
  EXPECT_TRUE(has_(e->files,
                   "transformer/diffusion_pytorch_model.safetensors.index."
                   "json"));
  EXPECT_TRUE(has_(e->files, "text_encoder/model-00004-of-00004.safetensors"));
  EXPECT_TRUE(has_(e->files, "vae/diffusion_pytorch_model.safetensors"));
  EXPECT_TRUE(has_(e->files, "processor/tokenizer.json"));
  EXPECT_TRUE(has_(e->files, "processor/preprocessor_config.json"));
  EXPECT_TRUE(has_(e->files, "scheduler/scheduler_config.json"));
  // There is no tokenizer/ subdir in this repo at all.
  EXPECT_FALSE(has_(e->files, "tokenizer/vocab.json"));
  // ONE checkpoint answers both tasks, so unlike the qwen-image /
  // qwen-image-edit split this takes an OPTIONAL image input and must
  // still be offered to a stage that wants one.
  FlexData f = catalog_entry_to_flex(*e);
  auto in = flex_arr_(f, "inputs");
  EXPECT_TRUE(in.size() == 2);
  EXPECT_TRUE(has_(in, "text"));
  EXPECT_TRUE(has_(in, "image"));
  EXPECT_TRUE(has_(flex_arr_(f, "outputs"), "image"));
  EXPECT_TRUE(catalog_category(*e) == "model");
}

// The Turbo checkpoint is the same family, model_type and code path as
// the base -- and its own packing: ONE text-encoder file where the base
// has four shards, and the transformers-5 processor/ with a consolidated
// processor_config.json and no preprocessor_config.json. A file list
// copied from the base row would fetch an index and shards that are not
// there. It is a second VARIANT of the same version, offered beside the
// base in the browser rather than replacing it.
TEST(model_catalog, qwen_image_21_turbo_present) {
  const ModelCatalogEntry* e = catalog_by_path("Qwen/Qwen-Image-2.1-Turbo");
  ASSERT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->family == "Qwen-Image");
  EXPECT_TRUE(e->version == "2.1");
  EXPECT_TRUE(e->param_class == "7B");
  EXPECT_TRUE(e->model_type == "qwen-image-21");
  EXPECT_FALSE(e->needs_tokenizer_json);
  // model_index.json carries the schedule (`sample_sigmas`), so it is not
  // just packaging here.
  EXPECT_TRUE(has_(e->files, "model_index.json"));
  EXPECT_TRUE(has_(e->files, "scheduler/scheduler_config.json"));
  EXPECT_TRUE(has_(e->files, "text_encoder/model.safetensors"));
  EXPECT_FALSE(has_(e->files, "text_encoder/model.safetensors.index.json"));
  EXPECT_FALSE(has_(e->files,
                    "text_encoder/model-00001-of-00004.safetensors"));
  EXPECT_TRUE(has_(e->files,
                   "transformer/diffusion_pytorch_model-00002-of-00002."
                   "safetensors"));
  EXPECT_TRUE(has_(e->files, "processor/tokenizer.json"));
  EXPECT_TRUE(has_(e->files, "processor/processor_config.json"));
  EXPECT_FALSE(has_(e->files, "processor/preprocessor_config.json"));
  // Showcase assets are 40 MB the model does not need.
  for (const std::string& f : e->files) {
    EXPECT_TRUE(f.rfind("assets/", 0) != 0);
  }
  // Two variants of one version: the base and the Turbo.
  const auto vs = catalog_variants("Qwen-Image", "2.1", "7B");
  EXPECT_TRUE(vs.size() == 2);
  FlexData f = catalog_entry_to_flex(*e);
  auto in = flex_arr_(f, "inputs");
  EXPECT_TRUE(has_(in, "text"));
  EXPECT_TRUE(has_(in, "image"));
  EXPECT_TRUE(has_(flex_arr_(f, "outputs"), "image"));
}

// Input/output modalities + derived category are exposed via
// catalog_entry_to_flex (gemma-4 e4b multimodal-in/text-out; flux2
// text+image-in/image-out).
TEST(model_catalog, io_types_and_category) {
  const ModelCatalogEntry* g =
      catalog_by_path("mlx-community/gemma-4-e4b-it-4bit");
  EXPECT_TRUE(g != nullptr);
  EXPECT_TRUE(catalog_category(*g) == "model");
  FlexData gf = catalog_entry_to_flex(*g);
  EXPECT_TRUE(flex_str_(gf, "category") == "model");
  auto gin = flex_arr_(gf, "inputs");
  EXPECT_TRUE(has_(gin, "text"));
  EXPECT_TRUE(has_(gin, "image"));
  EXPECT_TRUE(has_(gin, "audio"));
  EXPECT_TRUE(has_(gin, "video"));
  auto gout = flex_arr_(gf, "outputs");
  EXPECT_TRUE(gout.size() == 1);
  EXPECT_TRUE(has_(gout, "text"));

  // The unified 12B is the same multimodal Gemma-4 family (not text-only):
  // image/audio/video/text in, text out -- like the e4b.
  const ModelCatalogEntry* g12 =
      catalog_by_path("google/gemma-4-12B-it-qat-q4_0-gguf");
  EXPECT_TRUE(g12 != nullptr);
  FlexData g12f = catalog_entry_to_flex(*g12);
  auto g12in = flex_arr_(g12f, "inputs");
  EXPECT_TRUE(has_(g12in, "text"));
  EXPECT_TRUE(has_(g12in, "image"));
  EXPECT_TRUE(has_(g12in, "audio"));
  EXPECT_TRUE(has_(g12in, "video"));
  auto g12out = flex_arr_(g12f, "outputs");
  EXPECT_TRUE(g12out.size() == 1);
  EXPECT_TRUE(has_(g12out, "text"));

  const ModelCatalogEntry* fx =
      catalog_by_path("black-forest-labs/FLUX.2-klein-4B");
  EXPECT_TRUE(fx != nullptr);
  FlexData ff = catalog_entry_to_flex(*fx);
  auto fin = flex_arr_(ff, "inputs");
  EXPECT_TRUE(has_(fin, "text"));
  EXPECT_TRUE(has_(fin, "image"));
  auto fout = flex_arr_(ff, "outputs");
  EXPECT_TRUE(has_(fout, "image"));
  EXPECT_FALSE(has_(fout, "text"));
}

// Datasets are their own category.
TEST(model_catalog, dataset_category) {
  const ModelCatalogEntry* d =
      catalog_by_path("vpipe-eval-datasets/wikitext-2-raw-test");
  EXPECT_TRUE(d != nullptr);
  EXPECT_TRUE(catalog_category(*d) == "dataset");
  EXPECT_TRUE(flex_str_(catalog_entry_to_flex(*d), "category") == "dataset");
}

// Supplements (vision towers, LoRA) carry an explicit parent linkage, and
// catalog_by_name disambiguates the ones sharing the vpipe-supplement repo.
TEST(model_catalog, supplement_parent_linkage) {
  const ModelCatalogEntry* qt =
      catalog_by_name("qwen3_5_mlx_4b_vision_vid_512x320");
  EXPECT_TRUE(qt != nullptr);
  EXPECT_TRUE(qt->model_type == "qwen3.5-vision-encoder");
  EXPECT_TRUE(catalog_category(*qt) == "supplement");
  FlexData qf = catalog_entry_to_flex(*qt);
  EXPECT_TRUE(flex_str_(qf, "category") == "supplement");
  EXPECT_TRUE(flex_str_(qf, "parent_model_type") == "qwen3.5");
  EXPECT_TRUE(flex_str_(qf, "parent_param_class") == "4B");

  const ModelCatalogEntry* gt =
      catalog_by_name("gemma4_mlx_e4b_vision_768x480");
  EXPECT_TRUE(gt != nullptr);
  EXPECT_TRUE(gt->model_type == "gemma4-vision-encoder");
  EXPECT_TRUE(gt->parent_model_type == "gemma4");
  EXPECT_TRUE(gt->parent_param_class == "E4B");

  // The Krea LoRA attaches to any krea2 DiT (no size pin).
  const ModelCatalogEntry* lora =
      catalog_by_path("krea/Krea-2-LoRA-softwatercolor");
  EXPECT_TRUE(lora != nullptr);
  EXPECT_TRUE(catalog_category(*lora) == "supplement");
  EXPECT_TRUE(lora->parent_model_type == "krea2");
  EXPECT_TRUE(lora->parent_param_class.empty());

  // The community Krea-2 LoRAs (fusible via the ai-toolkit name remap + LoKr
  // support in lora-fuse) are catalogued as krea2 supplements too.
  for (const char* p : {"mgwr/M87", "RudySen/Krea2-realism-V2"}) {
    const ModelCatalogEntry* e = catalog_by_path(p);
    EXPECT_TRUE(e != nullptr);
    EXPECT_TRUE(catalog_category(*e) == "supplement");
    EXPECT_TRUE(e->parent_model_type == "krea2");
  }

  // VOSR's DINOv2 tower. This link is what the fetch stage reads to
  // say, at the end of a VOSR fetch, that a second checkpoint is still
  // missing -- so the key it names has to be the one the conditioner
  // then looks up, and with no `name` override that is the hf path.
  const ModelCatalogEntry* dino = catalog_by_path("facebook/dinov2-large");
  ASSERT_TRUE(dino != nullptr);
  EXPECT_TRUE(catalog_category(*dino) == "supplement");
  EXPECT_TRUE(dino->parent_model_type == "vosr");
  EXPECT_TRUE(dino->parent_param_class.empty());
  EXPECT_TRUE(dino->name.empty());
  EXPECT_TRUE(has_(dino->files, "model.safetensors"));
  EXPECT_TRUE(has_(dino->files, "config.json"));
  const ModelCatalogEntry* vosr = catalog_by_name("VOSR-2.0");
  ASSERT_TRUE(vosr != nullptr);
  EXPECT_TRUE(vosr->model_type == "vosr");

  // A plain model has no parent linkage.
  const ModelCatalogEntry* lm =
      catalog_by_path("lmstudio-community/Qwen3.5-4B-MLX-4bit");
  EXPECT_TRUE(lm != nullptr);
  EXPECT_TRUE(lm->parent_model_type.empty());

  EXPECT_TRUE(catalog_by_name("nope") == nullptr);
  EXPECT_TRUE(catalog_by_name("") == nullptr);
}

// FlashVSR is fetched AS PUBLISHED and read in place: three of its files
// are torch.save() archives that map as shards, so the entry pins those
// files rather than a conversion of them. The one thing the model page
// lacks is the fixed context, which the reference keeps on GitHub; a
// companion can only name a HuggingFace repo, so it names a copy verified
// byte-identical to GitHub's.
TEST(model_catalog, flashvsr_fetches_the_published_files) {
  const ModelCatalogEntry* e = catalog_by_path("JunhaoZhuang/FlashVSR-v1.1");
  ASSERT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->model_type == "flashvsr");
  EXPECT_TRUE(e->parent_model_type.empty());
  EXPECT_TRUE(catalog_category(*e) != "supplement");
  // ...the reference's tiny decoder among them, which vae-decode runs.
  for (const char* f : {"diffusion_pytorch_model_streaming_dmd.safetensors",
                        "LQ_proj_in.ckpt", "Wan2.1_VAE.pth",
                        "TCDecoder.ckpt"}) {
    EXPECT_TRUE(has_(e->files, f));
  }
  ASSERT_TRUE(e->companion_files.size() == 1);
  if (e->companion_files.size() != 1) { return; }
  EXPECT_TRUE(e->companion_files[0].repo == "deAPI-ai/flashvsr-v1-1");
  EXPECT_TRUE(e->companion_files[0].file == "posi_prompt.pth");
  EXPECT_TRUE(e->companion_files[0].dest == "posi_prompt.pth");
  // A copy registered from disk reads the same modalities as a fetch.
  std::vector<std::string> in, out;
  catalog_default_io("flashvsr", in, out);
  EXPECT_TRUE(in == e->inputs && out == e->outputs);
  EXPECT_TRUE(in == std::vector<std::string>({"video"}));
  EXPECT_TRUE(out == std::vector<std::string>({"video"}));
}

TEST(model_catalog, normalize_paths) {
  EXPECT_TRUE(normalize_hf_path(
      "https://huggingface.co/mlx-community/Qwen3.5-9B-MLX-4bit")
      == "mlx-community/Qwen3.5-9B-MLX-4bit");
  EXPECT_TRUE(normalize_hf_path(
      "huggingface.co/google/gemma-4-12B-it-qat-q4_0-gguf/tree/main")
      == "google/gemma-4-12B-it-qat-q4_0-gguf");
  EXPECT_TRUE(normalize_hf_path("  owner/repo/  ") == "owner/repo");
  EXPECT_TRUE(normalize_hf_path(
      "https://huggingface.co/owner/repo?library=mlx") == "owner/repo");
  EXPECT_TRUE(normalize_hf_path("owner/repo/resolve/main/x.bin")
      == "owner/repo");
  EXPECT_TRUE(normalize_hf_path(
      "https://www.huggingface.co/a/b") == "a/b");
  EXPECT_TRUE(normalize_hf_path("notapath").empty());
  EXPECT_TRUE(normalize_hf_path("").empty());
}

TEST(model_catalog, hf_tree_files_parses_and_filters) {
  const char* json = R"([
    {"type":"file","path":"config.json","size":1234},
    {"type":"directory","path":"subdir"},
    {"type":"file","path":"model.safetensors","size":999},
    {"type":"file","path":""},
    {"oops":"no type"}
  ])";
  FlexData tree = FlexData::from_json(json);
  auto files = hf_tree_files(tree);
  EXPECT_TRUE(files.size() == 2);
  EXPECT_TRUE(files[0].path == "config.json");
  EXPECT_TRUE(files[0].size == 1234u);
  EXPECT_TRUE(files[1].path == "model.safetensors");
  EXPECT_TRUE(files[1].size == 999u);
}

// The tree API is the only place the checksums come from, and they are
// what a resumed download is checked against. A parser that quietly
// dropped them would leave every check reporting "nothing published"
// and passing -- which reads exactly like a check that ran.
TEST(model_catalog, hf_tree_files_carries_the_published_checksums) {
  const char* json = R"([
    {"type":"file","path":"config.json","size":3366,
     "oid":"cb3e1a878a5c4a0505e0c9967da45820b2ca6bd3"},
    {"type":"file","path":"model.safetensors","size":135,
     "oid":"8dca545f7a23dbc24af451db83a558c31a97ef09",
     "lfs":{"oid":"52dc943eaf6093a2313271a7a0abc36d127b2a166","size":3034301037,
            "pointerSize":135}}
  ])";
  FlexData tree = FlexData::from_json(json);
  auto files = hf_tree_files(tree);
  ASSERT_TRUE(files.size() == 2);
  // A small file git stores itself: a blob id and no LFS object.
  EXPECT_TRUE(files[0].git_oid == "cb3e1a878a5c4a0505e0c9967da45820b2ca6bd3");
  EXPECT_TRUE(files[0].sha256.empty());
  EXPECT_TRUE(files[0].size == 3366u);
  // A shard: the LFS object id is the content SHA-256, and the LFS size
  // is the real one -- the outer `size` is the pointer file's.
  EXPECT_TRUE(files[1].sha256 == "52dc943eaf6093a2313271a7a0abc36d127b2a166");
  EXPECT_TRUE(files[1].git_oid == "8dca545f7a23dbc24af451db83a558c31a97ef09");
  EXPECT_TRUE(files[1].size == 3034301037ull);
}

TEST(model_catalog, hf_tree_files_non_array_is_empty) {
  FlexData obj = FlexData::make_object();
  EXPECT_TRUE(hf_tree_files(obj).empty());
}

// ---- Qwen3-ASR tokenizer.json synthesis (no transformers) ----------

// Synthesize tokenizer.json from vocab.json + merges.txt +
// tokenizer_config.json and verify it carries everything vpipe's
// Tokenizer parser consumes: BPE model, the vocab, the merges, the
// special tokens, a \p{L}/\p{N} pre-tokenizer, and no metaspace
// normalizer (so encoding stays byte-level).
TEST(model_catalog, build_qwen_asr_tokenizer_json_structure) {
  const char* vocab = R"({"!":0,"Ġthe":2,"a":3})";
  const char* merges = "#version: 0.2\nĠ t\nĠt h\n\n";
  const char* cfg = R"({
    "added_tokens_decoder": {
      "151643": {"content":"<|endoftext|>","special":true},
      "151704": {"content":"<asr_text>","special":true}
    }
  })";
  std::string err;
  std::string js = build_qwen_asr_tokenizer_json(vocab, merges, cfg, err);
  EXPECT_TRUE(err.empty());
  EXPECT_TRUE(!js.empty());

  FlexData root = FlexData::from_json(js);
  EXPECT_TRUE(root.is_object());
  auto ro = root.as_object();

  // model.type == BPE, vocab + merges carried through.
  EXPECT_TRUE(ro.contains("model"));
  FlexData model = ro.at("model");
  auto mo = model.as_object();
  EXPECT_TRUE(string(mo.at("type").as_string("")) == "BPE");
  FlexData v = mo.at("vocab");
  EXPECT_TRUE(v.is_object());
  EXPECT_TRUE(v.as_object().at("Ġthe").as_int(-1) == 2);
  FlexData m = mo.at("merges");
  EXPECT_TRUE(m.is_array());
  // 2 real merges (the "#version" header is dropped).
  EXPECT_TRUE(m.as_array().size() == 2);
  EXPECT_TRUE(string(m.as_array().at(0).as_string("")) == "Ġ t");

  // added_tokens: both specials present, keyed by id + content.
  FlexData added = ro.at("added_tokens");
  EXPECT_TRUE(added.is_array());
  EXPECT_TRUE(added.as_array().size() == 2);

  // No metaspace normalizer -> byte-level.
  EXPECT_TRUE(ro.contains("normalizer"));
  EXPECT_TRUE(ro.at("normalizer").is_null());

  // pre_tokenizer regex carries \p{L} and \p{N} (vpipe's Qwen scanner
  // trigger). Just check the substrings survive into the JSON.
  EXPECT_TRUE(js.find("\\\\p{L}") != string::npos
              || js.find("p{L}") != string::npos);
  EXPECT_TRUE(js.find("p{N}") != string::npos);
}

// An invalid vocab.json is reported, not crashed on.
TEST(model_catalog, build_qwen_asr_tokenizer_json_bad_vocab) {
  std::string err;
  std::string js =
      build_qwen_asr_tokenizer_json("not json", "a b\n", "", err);
  EXPECT_TRUE(js.empty());
  EXPECT_FALSE(err.empty());
}

// Empty tokenizer_config -> still valid, just no special tokens.
TEST(model_catalog, build_qwen_asr_tokenizer_json_no_config) {
  std::string err;
  std::string js =
      build_qwen_asr_tokenizer_json(R"({"a":0})", "a b\n", "", err);
  EXPECT_TRUE(err.empty());
  FlexData root = FlexData::from_json(js);
  EXPECT_TRUE(root.as_object().at("added_tokens").as_array().size() == 0);
}

// The Comfy-Org repack of MiniMax-H3: a SECOND entry for the same model,
// pinned to the precisions this build can read.
//
// Comfy-Org publishes five DiT variants and three text-encoder variants
// in one repo, most of them in their own int8_convrot / fp8_scaled /
// nvfp4 packings that no loader here opens. An unpinned fetch would pull
// ~250 GB of which ~180 GB is unreadable, so `files` is a whitelist --
// the same reason the GGUF entries pin one quant. This test is the
// guard on that whitelist: it is data, so nothing else fails when a
// packing we cannot read creeps back in.
TEST(model_catalog, comfy_org_minimax_h3_pins_readable_precisions) {
  const ModelCatalogEntry* e = catalog_by_path("Comfy-Org/MiniMax-H3");
  ASSERT_TRUE(e != nullptr);
  EXPECT_TRUE(e->weight_format == "comfyui");
  EXPECT_TRUE(e->model_type == "minimax-h3-fl2va");
  EXPECT_TRUE(!e->files.empty());
  for (const std::string& f : e->files) {
    // Readable precision, and the FL2VA partition (Ref2VA is a different
    // packed layout that this tree does not implement).
    const bool ok = f.find("_bf16") != std::string::npos
                 || f.find("_fp16") != std::string::npos
                 || f.find("_fp32") != std::string::npos;
    EXPECT_TRUE(ok);
    EXPECT_TRUE(f.find("int8_convrot") == std::string::npos);
    EXPECT_TRUE(f.find("fp8") == std::string::npos);
    EXPECT_TRUE(f.find("nvfp4") == std::string::npos);
    EXPECT_TRUE(f.find("ref2va") == std::string::npos);
  }
  // The released MiniMaxAI entry stays -- the point of this one is to be
  // a second opinion on that one, not to replace it.
  EXPECT_TRUE(catalog_by_path("MiniMaxAI/MiniMax-H3") != nullptr);
}

// The whitelist above says which files are READABLE; this one says the
// set is USABLE. They are different failures: a fetch can pin nothing but
// bf16 and still leave a directory that cannot make a video, which is
// what this entry did before the text encoder was pinned -- a DiT and two
// VAEs with no way to encode a prompt, reported as a successful fetch.
TEST(model_catalog, comfy_org_minimax_h3_fetches_a_runnable_set) {
  const ModelCatalogEntry* e = catalog_by_path("Comfy-Org/MiniMax-H3");
  ASSERT_TRUE(e != nullptr);
  bool dit = false, enc = false, vvae = false, avae = false;
  for (const std::string& f : e->files) {
    if (f.find("diffusion_models/") == 0) { dit = true; }
    if (f.find("text_encoders/") == 0) { enc = true; }
    if (f.find("video_vae") != std::string::npos) { vvae = true; }
    if (f.find("audio_vae") != std::string::npos) { avae = true; }
  }
  // All four components. Audio is not optional here: the DiT emits both
  // modalities from one packed sequence, so a set without the audio VAE
  // has a latent it cannot decode.
  EXPECT_TRUE(dit && enc && vvae && avae);

  // The tokenizer the repack does not ship, landing where the encoder's
  // own search looks (repo-root `tokenizer/`). Assert the DESTINATION,
  // not just that a companion exists: a correct file in the wrong place
  // fetches fine and fails at load.
  bool tok = false;
  for (const auto& c : e->companion_files) {
    EXPECT_TRUE(!c.repo.empty() && !c.file.empty() && !c.dest.empty());
    if (c.dest == "tokenizer/tokenizer.json") {
      tok = true;
      EXPECT_TRUE(c.repo == "MiniMaxAI/MiniMax-H3");
    }
  }
  EXPECT_TRUE(tok);
}

// The standalone Krea2-HD VAE, and the three things about it that a
// wrong catalogue entry gets silently wrong.
//
// It lives in a repo that also publishes ten DiT quantizations totalling
// ~100 GB, ships no config.json of its own, and is offered to a stage
// that filters on model_type. Miss the first and a `vae` selection
// downloads a hundred gigabytes; miss the second and the decode has no
// latents_mean/std to un-whiten with; miss the third and the entry
// exists but nothing can pick it.
TEST(model_catalog, krea2_hd_vae_is_a_standalone_vae) {
  const ModelCatalogEntry* e = nullptr;
  for (const ModelCatalogEntry& c : model_catalog()) {
    if (c.hf_path == "wikeeyang/Krea2-Turbo-HD-V1") { e = &c; }
  }
  ASSERT_TRUE(e != nullptr);
  if (e == nullptr) { return; }

  EXPECT_TRUE(e->model_type == "krea2-vae");
  // A supplement to Krea-2, not a Krea-2: catalog_category reads the
  // parent link, and the pickers that offer a WHOLE model must not offer
  // this one.
  EXPECT_TRUE(e->parent_model_type == "krea2");
  EXPECT_TRUE(catalog_category(*e) == "supplement");

  // ONE file, and it is the VAE. The repo's other members are DiT
  // quantizations of 7-15 GB each; an unpinned entry fetches the lot.
  EXPECT_TRUE(e->files.size() == 1);
  bool vae_only = !e->files.empty();
  for (const std::string& f : e->files) {
    if (f.find("vae") == std::string::npos ||
        f.find(".gguf") != std::string::npos) {
      vae_only = false;
    }
  }
  EXPECT_TRUE(vae_only);

  // The config it does not ship, landing at the checkpoint's own root --
  // there is no `vae/` subdirectory here for it to sit in, because the
  // checkpoint IS the root.
  //
  // FROM AN UNGATED REPO, and that is the assertion with teeth. This VAE
  // needs no licence, so nobody fetching it has a reason to hold a
  // Krea-2 token -- and krea/Krea-2-Turbo answers an anonymous request
  // with 401. Sourcing a companion from a gated repo makes an ungated
  // download fail for everyone who has not separately accepted someone
  // else's licence, and it fails late: the weights land, the companion
  // warns, and the decode stage goes inert about latents_mean.
  bool cfg = false;
  for (const auto& c : e->companion_files) {
    EXPECT_TRUE(!c.repo.empty() && !c.file.empty() && !c.dest.empty());
    if (c.dest == "config.json") {
      cfg = true;
      EXPECT_TRUE(c.repo == "Qwen/Qwen-Image");
      EXPECT_TRUE(c.repo != "krea/Krea-2-Turbo");   // gated; see above
      EXPECT_TRUE(c.file == "vae/config.json");
    }
  }
  EXPECT_TRUE(cfg);
}

// Both MiniMax-H3 partitions, and that they are two ENTRIES rather than
// one. They share a repo, an encoder and both VAEs, and their DiTs are
// byte-identical in every respect but the weights -- so nothing about a
// checkout distinguishes them except which DiT file it holds, and the
// catalogue is where that distinction has to live.
TEST(model_catalog, minimax_h3_has_both_partitions) {
  const ModelCatalogEntry* fl = nullptr;
  const ModelCatalogEntry* rf = nullptr;
  for (const ModelCatalogEntry& e : model_catalog()) {
    if (e.model_type == "minimax-h3-fl2va" &&
        e.hf_path == "Comfy-Org/MiniMax-H3") { fl = &e; }
    // The repack's, explicitly: both publishers offer this partition, so
    // "the last one that matched" would be whichever the table lists
    // second and the file-list claims below would follow the wrong one.
    if (e.model_type == "minimax-h3-ref2va" &&
        e.hf_path == "Comfy-Org/MiniMax-H3") { rf = &e; }
  }
  ASSERT_TRUE(fl != nullptr);
  ASSERT_TRUE(rf != nullptr);
  EXPECT_TRUE(rf->hf_path == "Comfy-Org/MiniMax-H3");

  // The two pin DIFFERENT DiTs and the SAME everything else -- a
  // ref2va entry that pinned the fl2va DiT would fetch, load and
  // generate, conditioned on nothing.
  auto dit_of = [](const ModelCatalogEntry& e) {
    for (const std::string& f : e.files) {
      if (f.find("diffusion_models/") == 0) { return f; }
    }
    return std::string();
  };
  const std::string a = dit_of(*fl), b = dit_of(*rf);
  EXPECT_TRUE(!a.empty() && !b.empty());
  EXPECT_TRUE(a != b);
  EXPECT_TRUE(b.find("ref2va") != std::string::npos);
  // ...and NOT the pruned variant, which is a different model.
  EXPECT_TRUE(b.find("pruned") == std::string::npos);

  // Ref2VA takes reference video and audio as well as images; declaring
  // otherwise is what the web-ui and model-select filter on.
  bool video_in = false, audio_in = false;
  for (const std::string& i : rf->inputs) {
    if (i == "video") { video_in = true; }
    if (i == "audio") { audio_in = true; }
  }
  EXPECT_TRUE(video_in && audio_in);

  // Its tokenizer companion comes from the Ref2VA partition and lands
  // where the encoder looks.
  bool tok = false;
  for (const auto& c : rf->companion_files) {
    if (c.dest == "tokenizer/tokenizer.json") {
      tok = true;
      EXPECT_TRUE(c.file.find("Ref2VA/") == 0);
    }
  }
  EXPECT_TRUE(tok);
}

// BOTH publishers offer BOTH partitions.
//
// Ref2VA was catalogued from the repack first, and an entry offered in
// only one publisher's spelling reads as a partition only that publisher
// has -- where in fact MiniMaxAI ships `FL2VA/` and `Ref2VA/` side by
// side, each a complete pipeline. The released weights are also the
// reference the repack is diffed against, so the one that cannot be
// selected is the one a disagreement would be settled with.
TEST(model_catalog, minimaxai_publishes_both_partitions_too) {
  const ModelCatalogEntry* fl = nullptr;
  const ModelCatalogEntry* rf = nullptr;
  for (const ModelCatalogEntry& e : model_catalog()) {
    if (e.hf_path != "MiniMaxAI/MiniMax-H3") { continue; }
    if (e.model_type == "minimax-h3-fl2va")  { fl = &e; }
    if (e.model_type == "minimax-h3-ref2va") { rf = &e; }
  }
  ASSERT_TRUE(fl != nullptr);
  ASSERT_TRUE(rf != nullptr);
  EXPECT_TRUE(rf->version == "H3-Ref2VA");
  // Reference video and audio, like the repack's Ref2VA and unlike
  // either FL2VA -- this is what model-select and the web-ui filter on.
  EXPECT_TRUE(has_(rf->inputs, "video"));
  EXPECT_TRUE(has_(rf->inputs, "audio"));

  // The two subtrees are MIRRORS: same names, same shard counts, one
  // prefix apart. Asserted as a mapping rather than as a count, because
  // what breaks a fetch is a MISSING file, and a count matches just as
  // well when a path is wrong.
  EXPECT_TRUE(!fl->files.empty());
  EXPECT_TRUE(fl->files.size() == rf->files.size());
  for (size_t i = 0; i < fl->files.size(); ++i) {
    EXPECT_TRUE(fl->files[i].rfind("FL2VA/", 0) == 0);
    EXPECT_TRUE(rf->files[i].rfind("Ref2VA/", 0) == 0);
    EXPECT_TRUE(fl->files[i].substr(6) == rf->files[i].substr(7));
  }
  // A COMPLETE pipeline each: the DiT, the encoder and both VAEs. A
  // partition pinning only its DiT would fetch 66 GB that cannot encode
  // a prompt, since these are distinct paths from the other partition's
  // rather than the same file under a shared name.
  auto pins_ = [](const ModelCatalogEntry* e, const char* frag) {
    for (const auto& f : e->files) {
      if (f.find(frag) != std::string::npos) { return true; }
    }
    return false;
  };
  EXPECT_TRUE(pins_(rf, "/transformer/model-00013-of-00013.safetensors"));
  EXPECT_TRUE(pins_(rf, "/text_encoder/model-00014-of-00014.safetensors"));
  EXPECT_TRUE(pins_(rf, "/video_vae/source/model.safetensors"));
  EXPECT_TRUE(pins_(rf, "/audio_vae/model.safetensors"));
  EXPECT_TRUE(pins_(rf, "/tokenizer/tokenizer.json"));
  // ...and NOTHING from the other partition, which is the whole point of
  // pinning a subset of a repo that holds both.
  EXPECT_FALSE(pins_(rf, "FL2VA/"));
  EXPECT_FALSE(pins_(fl, "Ref2VA/"));

  std::printf("[model_catalog] MiniMaxAI/MiniMax-H3 publishes both "
              "partitions, %zu files each\n", rf->files.size());
}

// One repo, several models: `catalog_by_path` answers with the FIRST,
// which is the right answer only when there is one. The places this
// bites are the two MiniMax-H3 repos (each publishing both partitions,
// pinning different DiTs out of one directory) and the supplement repo
// (six archives) -- and on an H3 pair the first-match answer is
// silently wrong, because a caller asking for Ref2VA gets FL2VA's file
// list under Ref2VA's name.
//
// Which is why each of those entries carries a `name`: the registration
// key is what a consumer resolves, and two records over ONE directory
// can only be told apart by it.
TEST(model_catalog, several_models_can_share_one_repo) {
  // MiniMaxAI's repo publishes a third: its text encoder alone, which
  // MiniMax-H3-Image conditions on -- and the partitions in pieces, each
  // one's DiT and the VAEs they share (three more), and the tokenizer
  // and processor alone (one more). Comfy-Org's four
  // more: the PRUNED FL2VA DiT (int8 ConvRot and bf16) pi-H3's adapters
  // run on, and the pruned Ref2VA DiT (both) DWD UltraFrame runs on --
  // DiTs hanging off the partitions, which is why a partition is
  // selected by its exact handle
  // (minimax_h3_partitions_resolve_from_their_variant).
  for (const char* repo : {"Comfy-Org/MiniMax-H3", "MiniMaxAI/MiniMax-H3"}) {
    const auto h3 = catalog_all_by_path(repo);
    // MiniMaxAI: two partitions + their pieces; Comfy-Org: two
    // partitions, two pruned DiTs each, and the int8 video VAE.
    EXPECT_TRUE(h3.size() == 7u);
    bool fl = false, ref = false;
    std::vector<std::string> keys;
    for (const auto* e : h3) {
      if (e->model_type == "minimax-h3-fl2va")  { fl = true; }
      if (e->model_type == "minimax-h3-ref2va") { ref = true; }
      // NAMED, and named DISTINCTLY. Empty would put both records under
      // the repo path, where the second fetch overwrites the first and
      // the surviving record carries one partition's model_type for
      // both.
      EXPECT_FALSE(e->name.empty());
      EXPECT_TRUE(e->name != e->hf_path);
      EXPECT_TRUE(!has_(keys, e->name));
      keys.push_back(e->name);
    }
    EXPECT_TRUE(fl && ref);
  }
  const auto h3 = catalog_all_by_path("Comfy-Org/MiniMax-H3");

  // And they pin DIFFERENT files, which is why picking the wrong one is
  // a wrong download rather than a cosmetic mislabel.
  auto pins = [](const ModelCatalogEntry* e, const char* frag) {
    for (const auto& f : e->files) {
      if (f.find(frag) != std::string::npos) { return true; }
    }
    return false;
  };
  // A pruned DiT's model_type is the DiT's, not the partition's: its
  // name says which partition it was pruned from. The int8 video VAE is
  // both partitions' (no partition to pin).
  for (const auto* e : h3) {
    if (e->model_type == "minimax-h3-vae") { continue; }
    const bool is_ref = e->model_type == "minimax-h3-ref2va" ||
                        e->name.find("Ref2VA") != std::string::npos;
    EXPECT_TRUE(pins(e, is_ref ? "ref2va" : "fl2va"));
    EXPECT_FALSE(pins(e, is_ref ? "fl2va" : "ref2va"));
  }

  const auto sup = catalog_all_by_path("tgo-app-dev/vpipe-supplement");
  EXPECT_TRUE(sup.size() > 1);

  // A repo publishing exactly one model still answers with one, so the
  // fetch stage's "no ambiguity, no key needed" path stays the norm.
  const auto one = catalog_all_by_path("Qwen/Qwen3.8-27B");
  EXPECT_TRUE(one.size() == 1);
  EXPECT_TRUE(catalog_all_by_path("no/such-repo").empty());

  std::printf("[model_catalog] Comfy-Org/MiniMax-H3 publishes %zu models, "
              "vpipe-supplement %zu\n", h3.size(), sup.size());
}

// THE SHIPPED PREPARE PIPELINES NAME A MODEL THAT WILL EXIST.
//
// docs/pipelines/prepare-*.vpipeline fetch a model and then quantize it,
// and the second stage names the first stage's result by its DB KEY. The
// key is not the repo path: model-fetch registers under `model_key` when
// set, else the catalogue entry's `name`, else the hf path -- so for any
// repo publishing more than one model, where the catalogue gives each a
// distinct name, the repo path is exactly the string that will NOT
// resolve.
//
// prepare-minimax-h3-8bit shipped that way. Its fetch pulled
// Comfy-Org/MiniMax-H3 with model_variant=fl2va, which registers as
// "Comfy-Org/MiniMax-H3-FL2VA", and its quantize asked for
// "Comfy-Org/MiniMax-H3" -- so the fetch succeeded and the quantize
// could not find its input. Both Ref2VA siblings had it right, which is
// what made it a one-file slip rather than a misunderstanding.
//
// Nothing else reads these files: they are documentation, so a wrong key
// is invisible until a user runs one. This walks them instead.
TEST(model_catalog, shipped_prepare_pipelines_name_a_resolvable_model)
{
#ifndef VPIPE_DOCS_PIPELINES_DIR
  std::printf("[catalog] no docs dir defined; skipped\n");
#else
  namespace fs = std::filesystem;
  const fs::path dir(VPIPE_DOCS_PIPELINES_DIR);
  if (!fs::is_directory(dir)) {
    std::printf("[catalog] %s is not a directory; skipped\n",
                dir.string().c_str());
    return;
  }
  // The key a model-fetch stage will register under, through the SAME
  // resolver the stage calls. The first cut of this re-implemented the
  // variant match as a plain substring scan taking the first hit, which
  // agreed with the stage on every shipped pipeline while disagreeing
  // about exact-beats-substring and about ambiguity being an error --
  // so it would have kept passing while drifting away from the thing it
  // is here to check.
  auto fetch_key = [](const std::string& path, const std::string& key,
                      const std::string& variant) {
    if (!key.empty()) { return key; }
    const ModelCatalogEntry* hit =
        catalog_pick_variant(catalog_all_by_path(path), variant);
    if (hit != nullptr && !hit->name.empty()) { return hit->name; }
    return path;
  };

  int checked = 0;
  for (const fs::directory_entry& de : fs::directory_iterator(dir)) {
    const std::string fn = de.path().filename().string();
    if (fn.rfind("prepare-", 0) != 0) { continue; }
    if (de.path().extension() != ".vpipeline") { continue; }
    std::string txt, line;
    {
      std::ifstream in(de.path());
      while (std::getline(in, line)) { txt += line + "\n"; }
    }
    FlexData fd = FlexData::from_json(txt);
    auto root = fd.as_object();
    // A malformed example pipeline is its own failure, and a silent
    // `continue` here would let one hide the rest of the file's checks.
    EXPECT_TRUE(root.contains("stages"));
    if (!root.contains("stages")) { continue; }
    const FlexData stages = root.at("stages");
    // Keys a stage in THIS pipeline produces, so a later src_model may
    // name an intermediate that does not exist on disk yet.
    std::vector<std::string> produced;
    for (const FlexData& st : stages.as_array()) {
      auto o = st.as_object();
      if (!o.contains("config")) { continue; }
      const FlexData cfg = o.at("config");
      auto c = cfg.as_object();
      auto str = [&](const char* k) {
        return c.contains(k) ? std::string(c.at(k).as_string("")) : "";
      };
      const std::string type = std::string(o.at("type").as_string(""));
      if (type == "model-fetch") {
        produced.push_back(fetch_key(str("model_path"), str("model_key"),
                                     str("model_variant")));
        continue;
      }
      if (type != "model-quantize") { continue; }
      const std::string src = str("src_model");
      if (src.empty()) { continue; }
      const bool from_pipeline =
          std::find(produced.begin(), produced.end(), src) != produced.end();
      if (!from_pipeline) {
        std::printf("[catalog] %s: quantize src_model '%s' is neither a key "
                    "an earlier stage registers nor its output\n",
                    fn.c_str(), src.c_str());
      }
      EXPECT_TRUE(from_pipeline);
      ++checked;
      if (!str("output_name").empty()) {
        produced.push_back(str("output_name"));
      }
    }
  }
  std::printf("[catalog] %d quantize stages across the shipped prepare "
              "pipelines name a model an earlier stage produces\n", checked);
  EXPECT_TRUE(checked > 0);
#endif
}

// EVERY SHIPPED FETCH SELECTS ONE CATALOGUE ENTRY.
//
// The check above follows a fetch's REGISTRATION KEY, and takes a
// `model_key` as that key without asking which entry the fetch selects --
// so prepare-minimax-h3-8bit (model_variant "fl2va", model_key set) read
// green while "fl2va" matched three entries of Comfy-Org/MiniMax-H3 and
// the stage would have refused it. `model_key` only names the record;
// what is DOWNLOADED is the entry `model_variant` selects, by the rule
// model-fetch applies: a repo publishing one entry and no variant takes
// it, anything else goes through catalog_pick_variant and must come down
// to exactly one. This walks every shipped graph's fetches through that.
TEST(model_catalog, shipped_fetches_select_one_entry)
{
#ifndef VPIPE_DOCS_PIPELINES_DIR
  std::printf("[catalog] no docs dir defined; skipped\n");
#else
  namespace fs = std::filesystem;
  const fs::path dir(VPIPE_DOCS_PIPELINES_DIR);
  if (!fs::is_directory(dir)) {
    std::printf("[catalog] %s is not a directory; skipped\n",
                dir.string().c_str());
    return;
  }
  int checked = 0, several = 0;
  for (const fs::directory_entry& de : fs::directory_iterator(dir)) {
    if (de.path().extension() != ".vpipeline") { continue; }
    const std::string fn = de.path().filename().string();
    std::string txt, line;
    {
      std::ifstream in(de.path());
      while (std::getline(in, line)) { txt += line + "\n"; }
    }
    FlexData fd = FlexData::from_json(txt);
    if (!fd.is_object()) { continue; }
    auto root = fd.as_object();
    if (!root.contains("stages")) { continue; }
    const FlexData stages = root.at("stages");
    for (const FlexData& st : stages.as_array()) {
      auto o = st.as_object();
      if (std::string(o.at("type").as_string("")) != "model-fetch") {
        continue;
      }
      if (!o.contains("config")) { continue; }
      const FlexData cfg = o.at("config");
      auto c = cfg.as_object();
      auto str = [&](const char* k) {
        return c.contains(k) ? std::string(c.at(k).as_string("")) : "";
      };
      const std::string path = str("model_path");
      const std::string variant = str("model_variant");
      const auto cands = catalog_all_by_path(path);
      if (cands.empty()) { continue; }  // not catalogued: fetched as typed
      ++checked;
      if (cands.size() > 1) { ++several; }
      if (cands.size() == 1 && variant.empty()) { continue; }
      std::vector<const ModelCatalogEntry*> hits;
      const ModelCatalogEntry* e =
          catalog_pick_variant(cands, variant, &hits);
      if (e == nullptr) {
        std::printf("[catalog] %s: model_variant '%s' selects %zu of the "
                    "%zu entries of %s\n", fn.c_str(), variant.c_str(),
                    hits.size(), cands.size(), path.c_str());
      }
      EXPECT_TRUE(e != nullptr);
    }
  }
  std::printf("[catalog] %d shipped fetches of catalogued repos select one "
              "entry (%d from repos publishing several)\n", checked,
              several);
  EXPECT_TRUE(several > 0);
#endif
}

// THE VARIANT RULE, stated as tests rather than as a comment.
//
// catalog_pick_variant decides WHICH model one repo's several entries a
// `model_variant` string means. Two of its properties are easy to
// re-implement wrongly, and both were, in the first version of the
// pipeline check above: an exact hit outranks a substring hit, and an
// ambiguous match is refused rather than resolved by catalogue order.
// Getting either wrong downloads a different model and registers it
// under the right name, which is the failure the rule exists to prevent.
TEST(model_catalog, variant_resolution_is_exact_before_substring)
{
  // Synthetic, so the properties are pinned independently of what the
  // shipped catalogue happens to contain today.
  ModelCatalogEntry a, b;
  a.version = "turbo";
  a.name    = "x/turbo";
  b.version = "turbo-8step";
  b.name    = "x/turbo-8step";
  const std::vector<const ModelCatalogEntry*> both = {&a, &b};
  const std::vector<const ModelCatalogEntry*> rev  = {&b, &a};
  const std::vector<const ModelCatalogEntry*> one  = {&a};

  // "turbo" is EXACT on a's version and a substring of b's. The exact hit
  // wins, and it wins from either order -- a first-match scan would have
  // returned b from `rev`.
  EXPECT_TRUE(catalog_pick_variant(both, "turbo") == &a);
  EXPECT_TRUE(catalog_pick_variant(rev, "turbo") == &a);

  // A substring hitting both is AMBIGUOUS, and ambiguity is nullptr --
  // never the first one.
  EXPECT_TRUE(catalog_pick_variant(both, "turb") == nullptr);
  EXPECT_TRUE(catalog_pick_variant(rev, "turb") == nullptr);

  // An empty variant selects only when there is nothing to choose.
  EXPECT_TRUE(catalog_pick_variant(both, "") == nullptr);
  EXPECT_TRUE(catalog_pick_variant(one, "") == &a);
  EXPECT_TRUE(catalog_pick_variant({}, "turbo") == nullptr);

  // A miss is a miss, however close.
  EXPECT_TRUE(catalog_pick_variant(both, "turbot") == nullptr);

  // VARIANT ALIASES are exact hits and nothing else. c's handle "fl2va"
  // equals none of its fields; d's version merely contains it. Without
  // the alias the two tie on substrings (refused); with it c wins, from
  // either order. An alias never matches as a substring: "fl2" is d's
  // and c's version substring alone, a tie.
  ModelCatalogEntry c, d, e;
  c.version = "H3-FL2VA";
  c.name    = "x/fl2va";
  d.version = "H3-FL2VA";
  d.variant = "pruned";
  d.name    = "x/fl2va-pruned";
  e.version = "other";
  e.name    = "x/other";
  const std::vector<const ModelCatalogEntry*> cd = {&c, &d}, dc = {&d, &c};
  ModelCatalogEntry c_bare = c;
  const std::vector<const ModelCatalogEntry*> bare = {&c_bare, &d};
  EXPECT_TRUE(catalog_pick_variant(bare, "fl2va") == nullptr);
  {
    FlexData list = FlexData::make_array();
    list.as_array().push_back(std::string_view("FL2VA"));
    c.extra = FlexData::make_object();
    c.extra.as_object().insert_or_assign(catalog_extra::kVariantAliases,
                                         std::move(list));
  }
  EXPECT_TRUE(catalog_pick_variant(cd, "fl2va") == &c);
  EXPECT_TRUE(catalog_pick_variant(dc, "fl2va") == &c);
  EXPECT_TRUE(catalog_pick_variant(cd, "fl2") == nullptr);
  e.extra = c.extra;
  const std::vector<const ModelCatalogEntry*> e1 = {&e};
  EXPECT_TRUE(catalog_pick_variant(e1, "fl2va") == &e);
  EXPECT_TRUE(catalog_pick_variant(e1, "fl2") == nullptr);
  // Two entries claiming one alias is ambiguity, not a choice.
  const std::vector<const ModelCatalogEntry*> ce = {&c, &e};
  EXPECT_TRUE(catalog_pick_variant(ce, "fl2va") == nullptr);

  // `matched` carries the hit set so a refusing caller can name it: the
  // tie on an ambiguous match, and nothing on a miss.
  std::vector<const ModelCatalogEntry*> hits;
  EXPECT_TRUE(catalog_pick_variant(both, "turb", &hits) == nullptr);
  EXPECT_TRUE(hits.size() == 2);
  EXPECT_TRUE(catalog_pick_variant(both, "nope", &hits) == nullptr);
  EXPECT_TRUE(hits.empty());
  EXPECT_TRUE(catalog_pick_variant(both, "turbo", &hits) == &a);
  EXPECT_TRUE(hits.size() == 1);
}

// And the shipped case the prepare pipelines depend on: one repo, two
// partitions, and the variant string each pipeline passes -- on both
// publishers' repos. A partition is selected by its EXACT handle
// (variant_aliases), never by being the only substring hit: Comfy-Org's
// repo also publishes the pruned FL2VA DiTs, whose version and name
// contain "fl2va", and when those were added "fl2va" matched three
// entries by substring and none exactly -- prepare-minimax-h3-8bit could
// no longer fetch its DiT.
TEST(model_catalog, minimax_h3_partitions_resolve_from_their_variant)
{
  for (const std::string pub : {"Comfy-Org", "MiniMaxAI"}) {
    const std::vector<const ModelCatalogEntry*> cands =
        catalog_all_by_path(pub + "/MiniMax-H3");
    if (cands.size() < 2) {
      std::printf("[catalog] %s/MiniMax-H3 publishes %zu entries; the "
                  "two-partition check needs both\n", pub.c_str(),
                  cands.size());
      continue;
    }
    std::vector<const ModelCatalogEntry*> hits;
    const ModelCatalogEntry* fl = catalog_pick_variant(cands, "fl2va", &hits);
    EXPECT_TRUE(hits.size() == 1);
    const ModelCatalogEntry* rf = catalog_pick_variant(cands, "ref2va");
    ASSERT_TRUE(fl != nullptr);
    ASSERT_TRUE(rf != nullptr);
    if (fl == nullptr || rf == nullptr) { continue; }
    EXPECT_TRUE(fl != rf);
    // The NAME is what model-fetch registers under with no model_key,
    // and therefore what a downstream `src_model` has to say.
    EXPECT_TRUE(fl->name == pub + "/MiniMax-H3-FL2VA");
    EXPECT_TRUE(rf->name == pub + "/MiniMax-H3-Ref2VA");
    EXPECT_TRUE(fl->model_type == "minimax-h3-fl2va");
    EXPECT_TRUE(rf->model_type == "minimax-h3-ref2va");
    // Case is not part of a handle.
    EXPECT_TRUE(catalog_pick_variant(cands, "FL2VA") == fl);
    // Bare "h3" cannot choose between them, and must not pretend to.
    EXPECT_TRUE(catalog_pick_variant(cands, "h3") == nullptr);
    // Neither may an empty variant, which is the case that sends the
    // fetch stage to its "publishes N models" refusal.
    EXPECT_TRUE(catalog_pick_variant(cands, "") == nullptr);
  }

  // The pruned DiTs beside the partitions: each by its own name, and the
  // words they share with the partition or each other refused.
  const auto comfy = catalog_all_by_path("Comfy-Org/MiniMax-H3");
  const std::string i8 = "Comfy-Org/MiniMax-H3-FL2VA-pruned-int8-convrot";
  const std::string bf = "Comfy-Org/MiniMax-H3-FL2VA-pruned-bf16";
  const ModelCatalogEntry* pi8 = catalog_pick_variant(comfy, i8);
  const ModelCatalogEntry* pbf = catalog_pick_variant(comfy, bf);
  ASSERT_TRUE(pi8 != nullptr && pbf != nullptr);
  if (pi8 == nullptr || pbf == nullptr) { return; }
  EXPECT_TRUE(pi8->name == i8 && pbf->name == bf);
  EXPECT_TRUE(pi8->model_type == "minimax-h3-dit");
  // And the Ref2VA pair (DWD UltraFrame's base) the same way.
  const std::string ri8 = "Comfy-Org/MiniMax-H3-Ref2VA-pruned-int8-convrot";
  const std::string rbf = "Comfy-Org/MiniMax-H3-Ref2VA-pruned-bf16";
  const ModelCatalogEntry* qi8 = catalog_pick_variant(comfy, ri8);
  const ModelCatalogEntry* qbf = catalog_pick_variant(comfy, rbf);
  ASSERT_TRUE(qi8 != nullptr && qbf != nullptr);
  if (qi8 == nullptr || qbf == nullptr) { return; }
  EXPECT_TRUE(qi8->name == ri8 && qbf->name == rbf);
  EXPECT_TRUE(qi8->model_type == "minimax-h3-dit" &&
              qbf->model_type == "minimax-h3-dit");
  std::vector<const ModelCatalogEntry*> hits;
  EXPECT_TRUE(catalog_pick_variant(comfy, "pruned", &hits) == nullptr);
  EXPECT_TRUE(hits.size() == 4);
  // A substring of the handle is not the handle: the three FL2VA entries
  // all contain it, so it is refused -- and the three Ref2VA ones "ref2v".
  EXPECT_TRUE(catalog_pick_variant(comfy, "fl2v", &hits) == nullptr);
  EXPECT_TRUE(hits.size() == 3);
  EXPECT_TRUE(catalog_pick_variant(comfy, "ref2v", &hits) == nullptr);
  EXPECT_TRUE(hits.size() == 3);
}

// The partitions in PIECES: each one's own files, the VAEs once, and the
// root's text encoder -- together every file of a whole partition, none
// twice, and each piece picked by its own name, the whole partitions'
// "fl2va" / "ref2va" still theirs alone.
TEST(model_catalog, minimax_h3_pieces_make_both_partitions_whole)
{
  const auto cands = catalog_all_by_path("MiniMaxAI/MiniMax-H3");
  const auto* fl = catalog_by_name("MiniMaxAI/MiniMax-H3-FL2VA");
  const auto* rf = catalog_by_name("MiniMaxAI/MiniMax-H3-Ref2VA");
  const auto* fd = catalog_by_name("MiniMaxAI/MiniMax-H3-FL2VA-DiT");
  const auto* rd = catalog_by_name("MiniMaxAI/MiniMax-H3-Ref2VA-DiT");
  const auto* va = catalog_by_name("MiniMaxAI/MiniMax-H3-VAE");
  const auto* te = catalog_by_name("MiniMaxAI/MiniMax-H3-text-encoder");
  ASSERT_TRUE(fl && rf && fd && rd && va && te);
  for (const auto* e : {fd, rd, va, te}) {
    EXPECT_TRUE(catalog_pick_variant(cands, e->name) == e);
  }
  EXPECT_TRUE(catalog_pick_variant(cands, "fl2va") == fl);
  EXPECT_TRUE(catalog_pick_variant(cands, "ref2va") == rf);
  EXPECT_TRUE(catalog_pick_variant(cands, "MiniMaxAI/MiniMax-H3-FL2VA") ==
              fl);
  // What a pipeline or a database from before the pieces says still names
  // the whole partitions: their names, aliases and model types.
  EXPECT_TRUE(catalog_pick_variant(cands, "minimax-h3-fl2va") == fl);
  EXPECT_TRUE(catalog_pick_variant(cands, "minimax-h3-ref2va") == rf);
  EXPECT_TRUE(catalog_pick_variant(cands, "MiniMaxAI/MiniMax-H3-Ref2VA") ==
              rf);
  EXPECT_TRUE(fl->model_type == "minimax-h3-fl2va" &&
              rf->model_type == "minimax-h3-ref2va");
  // The pieces are parts, not supplements: a whole partition's fetch
  // lists none of them as a companion missing.
  for (const auto* e : {fd, rd, va}) {
    EXPECT_TRUE(e->parent_model_type.empty());
    EXPECT_TRUE(catalog_category(*e) == "model");
  }
  // A whole partition's files: its own piece, the VAEs (FL2VA's, under
  // the partition's own prefix for Ref2VA), the root's encoder under it.
  for (const auto& [whole, own, pfx] :
       {std::tuple{fl, fd, std::string("FL2VA/")},
        std::tuple{rf, rd, std::string("Ref2VA/")}}) {
    std::vector<std::string> pieces = own->files;
    for (const std::string& f : va->files) {
      pieces.push_back(pfx + f.substr(sizeof("FL2VA/") - 1));
    }
    for (const std::string& f : te->files) { pieces.push_back(pfx + f); }
    std::vector<std::string> want = whole->files;
    std::sort(pieces.begin(), pieces.end());
    std::sort(want.begin(), want.end());
    EXPECT_TRUE(std::adjacent_find(pieces.begin(), pieces.end()) ==
                pieces.end());
    EXPECT_TRUE(pieces == want);
    for (const std::string& f : own->files) {
      EXPECT_TRUE(f.find("/text_encoder/") == std::string::npos &&
                  f.find("_vae/") == std::string::npos);
    }
  }
  for (const std::string& f : va->files) {
    EXPECT_TRUE(f.starts_with("FL2VA/video_vae/") ||
                f.starts_with("FL2VA/audio_vae/"));
  }
}

// WHAT AN OLD CALLER SENDS STILL NAMES WHAT IT DID. A model_variant is
// matched against every record's version, variant, name and model type
// (and aliases), exact before substring -- so a record added to a repo
// can take a handle away by sharing a value with an old one (the pieces
// first shared the partitions' versions, "H3-FL2VA" turning ambiguous,
// and the encoder's "text encoder"). Each value of the repo's records
// from before the pieces, and the words a person types for them, with
// the record it picks today ("" -- ambiguous or none, as it was).
TEST(model_catalog, minimax_h3_old_handles_pick_what_they_did)
{
  const auto cands = catalog_all_by_path("MiniMaxAI/MiniMax-H3");
  const std::string fl = "MiniMaxAI/MiniMax-H3-FL2VA";
  const std::string rf = "MiniMaxAI/MiniMax-H3-Ref2VA";
  const std::string te = "MiniMaxAI/MiniMax-H3-text-encoder";
  const auto* te_rec = catalog_by_name(te);
  ASSERT_TRUE(te_rec != nullptr);
  const std::vector<std::pair<std::string, std::string>> want = {
      {"H3-FL2VA", fl},          {"h3-fl2va", fl},
      {"H3-Ref2VA", rf},         {"h3-ref2va", rf},
      {"fl2va", fl},             {"FL2VA", fl},
      {"ref2va", rf},            {"Ref2VA", rf},
      {"minimax-h3-fl2va", fl},  {"minimax-h3-ref2va", rf},
      {fl, fl},                  {rf, rf},
      {te, te},                  {"minimax-h3-text-encoder", te},
      {"H3-Image", te},          {te_rec->variant, te},
      {"encoder", te},           {"text encoder", te},
      {"text", te},              {"alone", te},
      {"Qwen3-VL", te},          {"32B", te},
      // Ambiguous before the pieces, and still.
      {"h3", ""},                {"H3", ""},
      {"minimax-h3", ""},        {"MiniMaxAI", ""},
      {"diffusers", ""},         {"omni", ""},
      {"bf16 omni video+audio (MiniMaxAI, diffusers)", ""},
  };
  for (const auto& [handle, name] : want) {
    const ModelCatalogEntry* e = catalog_pick_variant(cands, handle);
    const std::string got = e != nullptr ? e->name : "";
    if (got != name) {
      std::printf("[old_handles] '%s' picks '%s', wanted '%s'\n",
                  handle.c_str(), got.c_str(), name.c_str());
    }
    EXPECT_TRUE(got == name);
  }
}

// The tokenizer ALONE, for a layout that holds the encoder as one file
// and no tokenizer: FL2VA's tokenizer/ and processor/ files exactly, by
// its own name -- and no handle an older caller sends picks it, nor
// stops picking what it did (minimax_h3_old_handles_pick_what_they_did
// keeps the full list).
TEST(model_catalog, minimax_h3_tokenizer_is_a_record_of_its_own)
{
  const auto cands = catalog_all_by_path("MiniMaxAI/MiniMax-H3");
  const std::string name = "MiniMaxAI/MiniMax-H3-tokenizer";
  const auto* tk = catalog_by_name(name);
  const auto* fl = catalog_by_name("MiniMaxAI/MiniMax-H3-FL2VA");
  ASSERT_TRUE(tk != nullptr && fl != nullptr);
  if (tk == nullptr || fl == nullptr) { return; }
  EXPECT_TRUE(tk->hf_path == "MiniMaxAI/MiniMax-H3");
  EXPECT_TRUE(tk->model_type == "minimax-h3-tokenizer");
  EXPECT_TRUE(tk->version == "H3-tokenizer");
  EXPECT_TRUE(tk->parent_model_type.empty());
  EXPECT_FALSE(tk->needs_tokenizer_json);
  EXPECT_TRUE(catalog_pick_variant(cands, name) == tk);
  EXPECT_TRUE(catalog_pick_variant(cands, "minimax-h3-tokenizer") == tk);
  EXPECT_TRUE(catalog_pick_variant(cands, "H3-tokenizer") == tk);
  std::vector<std::string> want;
  for (const std::string& f : fl->files) {
    if (f.starts_with("FL2VA/tokenizer/") ||
        f.starts_with("FL2VA/processor/")) {
      want.push_back(f);
    }
  }
  EXPECT_TRUE(!want.empty() && tk->files == want);
  // The handles of the whole partitions and of the pieces stay theirs.
  for (const char* h : {"fl2va", "FL2VA", "H3-FL2VA", "ref2va", "H3-Ref2VA",
                        "minimax-h3-fl2va", "minimax-h3-ref2va"}) {
    const ModelCatalogEntry* e = catalog_pick_variant(cands, h);
    EXPECT_TRUE(e != nullptr && e != tk);
  }
  for (const char* h : {"h3", "H3", "minimax-h3"}) {
    EXPECT_TRUE(catalog_pick_variant(cands, h) == nullptr);
  }
}

// The MiniMax-H3 single-image VAE, which is what makes a still out of a
// one-latent-frame H3 latent. Its own entry rather than a supplement:
// it is a COMPLETE autoencoder (H3's frozen encoder plus a decoder
// retrained to read one latent frame), and the same file serves both H3
// partitions, so pinning a parent would either be wrong for one of them
// or duplicate a 5.2 GB fetch under two names.
TEST(model_catalog, minimax_h3_image_vae_entry) {
  const ModelCatalogEntry* e =
      catalog_by_path("Mamad8/MiniMax-H3-Image-VAE");
  ASSERT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->model_type == "minimax-h3-image-vae");
  EXPECT_TRUE(e->name == "Mamad8/MiniMax-H3-Image-VAE");
  // Its repo publishes exactly ONE model, so a fetch needs no
  // model_variant -- the single-candidate path in ModelFetchStage
  // resolves it from model_path alone.
  auto cands = catalog_all_by_path("Mamad8/MiniMax-H3-Image-VAE");
  EXPECT_TRUE(cands.size() == 1);
  // Weights-only Comfy packing: the config rides the safetensors
  // __metadata__, so there is no config.json to fetch and no tokenizer
  // to synthesize.
  EXPECT_TRUE(e->weight_format == "comfyui");
  EXPECT_FALSE(e->needs_tokenizer_json);
  // The ONE file, pinned by name. It must not be fetched as a whole
  // repo: the repo also carries a 980 KB example PNG.
  EXPECT_TRUE(e->files.size() == 1);
  if (e->files.size() == 1) {
    EXPECT_TRUE(e->files[0] == "minimax_h3_t1_image_vae_step1597.safetensors");
    // The filename carries no "video_vae", which is load-bearing: the
    // component resolver PREFERS that substring, so this file loses to
    // the real video VAE when both sit in one vae/ directory and can
    // only be selected by naming it.
    EXPECT_TRUE(e->files[0].find("video_vae") == string::npos);
  }
  // Pixels in, pixels out -- no prompt, no denoise.
  EXPECT_TRUE(has_(e->inputs, "image"));
  EXPECT_TRUE(has_(e->outputs, "image"));
  EXPECT_TRUE(e->inputs.size() == 1 && e->outputs.size() == 1);
}

// The DFlash drafters are SUPPLEMENTS of the target they were trained
// for: no modality of their own, and a parent pinned by type and size so
// a picker offers each beside the right model only.
TEST(model_catalog, dflash_drafters) {
  struct Row {
    const char* path;
    const char* type;
    const char* version;
    const char* parent_type;
    const char* parent_class;
  };
  const Row rows[] = {
      {"incoai/Qwen3.8-27B-DFlash2", "dflash2", "2", "qwen3.5", "27B"},
      {"incoai/Qwen3.8-Flash-Next-DFlash2", "dflash2", "2",
       "qwen3.8-flash", "Flash-Next"},
      {"z-lab/Qwen3.5-4B-DFlash", "dflash", "1", "qwen3.5", "4B"},
  };
  for (const Row& r : rows) {
    const ModelCatalogEntry* e = catalog_by_path(r.path);
    EXPECT_TRUE(e != nullptr);
    if (e == nullptr) { continue; }
    EXPECT_TRUE(e->family == "DFlash");
    EXPECT_TRUE(e->version == r.version);
    EXPECT_TRUE(e->model_type == r.type);
    EXPECT_TRUE(e->parent_model_type == r.parent_type);
    EXPECT_TRUE(e->parent_param_class == r.parent_class);
    EXPECT_TRUE(e->inputs.empty() && e->outputs.empty());
    EXPECT_FALSE(e->needs_tokenizer_json);
  }
}

// Ministral-3 14B: catalogued under its own family, whole-repo fetch,
// and a mistral3 registration (from disk or the catalogue) takes images
// as well as text -- the Pixtral tower -- and answers in text.
TEST(model_catalog, ministral3_present_with_vision) {
  EXPECT_TRUE(has_(catalog_families(), "Ministral"));
  const ModelCatalogEntry* e = catalog_by_path(
      "mlx-community/Ministral-3-14B-Instruct-2512-4bit");
  EXPECT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->family == "Ministral" && e->version == "3");
  EXPECT_TRUE(e->param_class == "14B");
  EXPECT_TRUE(e->model_type == "mistral3");
  EXPECT_FALSE(e->needs_tokenizer_json);
  EXPECT_TRUE(e->files.empty());
  std::vector<std::string> in, out;
  catalog_default_io("mistral3", in, out);
  EXPECT_TRUE(has_(in, "text") && has_(in, "image"));
  EXPECT_FALSE(has_(in, "audio"));
  EXPECT_TRUE(out.size() == 1 && out[0] == "text");
}

// LFM3-VL: catalogued with its file list (the repo's Python is not
// fetched), text / image / video in, text out.
TEST(model_catalog, lfm3_vl_present_with_vision) {
  EXPECT_TRUE(has_(catalog_families(), "LFM"));
  const ModelCatalogEntry* e = catalog_by_path("LiquidAI/LFM3-VL-2B");
  EXPECT_TRUE(e != nullptr);
  if (e == nullptr) { return; }
  EXPECT_TRUE(e->family == "LFM" && e->version == "3-VL");
  EXPECT_TRUE(e->param_class == "2B");
  EXPECT_TRUE(e->model_type == "lfm3-vl");
  EXPECT_TRUE(has_(e->files, "model.safetensors"));
  EXPECT_TRUE(has_(e->files, "processor_config.json"));
  for (const auto& f : e->files) {
    EXPECT_TRUE(f.find(".py") == std::string::npos);
  }
  std::vector<std::string> in, out;
  catalog_default_io("lfm3-vl", in, out);
  EXPECT_TRUE(has_(in, "text") && has_(in, "image"));
  EXPECT_FALSE(has_(in, "audio"));
  EXPECT_TRUE(out.size() == 1 && out[0] == "text");
}

// FlashVSR+ publishes Turbo and Base as FOLDERS of one repository around
// files they share, and the folder is the model -- the two are the same
// tensors and differ only in how the family drives them. So each entry
// pins its own folder's two files plus the shared ones, registers under
// its own key, and names its folder as `local_subdir`, which is what
// model-fetch registers as the record's local_path.
TEST(model_catalog, flashvsr_plus_variants_register_their_folders) {
  const auto cands = catalog_all_by_path("ruchangyao/FlashVSR_plus");
  ASSERT_TRUE(cands.size() == 2);
  if (cands.size() != 2) { return; }
  std::vector<std::string> subs, names;
  for (const ModelCatalogEntry* e : cands) {
    EXPECT_TRUE(e->model_type == "flashvsr");
    FlexData extra = e->extra;
    ASSERT_TRUE(extra.is_object() &&
                extra.as_object().contains(catalog_extra::kLocalSubdir));
    if (!extra.is_object() ||
        !extra.as_object().contains(catalog_extra::kLocalSubdir)) {
      return;
    }
    const std::string sub(
        extra.as_object().at(catalog_extra::kLocalSubdir).as_string(""));
    subs.push_back(sub);
    names.push_back(e->name);
    auto pinned = [&](const std::string& f) {
      return std::find(e->files.begin(), e->files.end(), f) != e->files.end();
    };
    EXPECT_TRUE(pinned(sub + "/dit.safetensors"));
    EXPECT_TRUE(pinned(sub + "/lq_proj_in.safetensors"));
    EXPECT_TRUE(pinned("Wan2.1_VAE.pth") && pinned("config.json"));
    // The reference's default decoder, shared at the root like the VAE.
    EXPECT_TRUE(pinned("TCDecoder.ckpt"));
    // The other variant's weights are not this one's download.
    const std::string other = sub == "turbo" ? "base" : "turbo";
    EXPECT_FALSE(pinned(other + "/dit.safetensors"));
    // The fixed context is not in the repository; it is v1.1's.
    ASSERT_TRUE(e->companion_files.size() == 1);
    if (e->companion_files.size() == 1) {
      EXPECT_TRUE(e->companion_files[0].file == "posi_prompt.pth");
    }
  }
  std::sort(subs.begin(), subs.end());
  EXPECT_TRUE(subs == (std::vector<std::string>{"base", "turbo"}));
  EXPECT_TRUE(names[0] != names[1] && !names[0].empty() && !names[1].empty());
}

// A COMPONENT fetched from a repo it shares (a vision tower, a projector,
// an n-gram table: parent_model_type set) registers under a key no other
// record of that repo has -- model-fetch's `name`, else the hf_path.
// Under the repo's key, fetching Flash-Next's mmproj alone took over the
// registration of the quantization it was fetched for.
TEST(model_catalog, a_shared_repos_component_registers_under_its_own_key)
{
  int checked = 0;
  for (const ModelCatalogEntry& c : model_catalog()) {
    if (c.parent_model_type.empty() || c.hf_path.empty()) { continue; }
    const string key = c.name.empty() ? c.hf_path : c.name;
    for (const ModelCatalogEntry* o : catalog_all_by_path(c.hf_path)) {
      if (o == &c) { continue; }
      const string other = o->name.empty() ? o->hf_path : o->name;
      if (other == key) {
        std::printf("[shared-key] '%s' [%s] and [%s] both register as "
                    "'%s'\n", c.hf_path.c_str(), c.variant.c_str(),
                    o->variant.c_str(), key.c_str());
      }
      EXPECT_TRUE(other != key);
      ++checked;
    }
  }
  EXPECT_TRUE(checked > 0);
  const auto mm = catalog_all_by_path(
      "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF");
  EXPECT_TRUE(std::any_of(mm.begin(), mm.end(), [](const auto* e) {
    return e->name == "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF-mmproj";
  }));
}

// Vidu S3: one repository, two tasks in two variants (Pro, Mini), each
// record registering its TASK FOLDER (the vidu-s3-generate stage reads
// the shared components from its parent) and fetching only that task's
// backbone and refiner -- a Mini the same refiner as its Pro; the
// components the release fetches from other repos are supplements.
TEST(model_catalog, vidu_s3_tasks_register_their_folders)
{
  const auto cands = catalog_all_by_path("GensPI/Vidu-S3");
  const auto* av = catalog_by_name("GensPI/Vidu-S3-avatar-pro");
  const auto* ed = catalog_by_name("GensPI/Vidu-S3-editing-pro");
  const auto* am = catalog_by_name("GensPI/Vidu-S3-avatar-mini");
  const auto* em = catalog_by_name("GensPI/Vidu-S3-editing-mini");
  ASSERT_TRUE(av != nullptr && ed != nullptr && am != nullptr &&
              em != nullptr);
  if (av == nullptr || ed == nullptr || am == nullptr || em == nullptr) {
    return;
  }
  EXPECT_TRUE(cands.size() == 4);
  for (const auto* e : {av, ed, am, em}) {
    EXPECT_TRUE(e->model_type == "vidu-s3");
    EXPECT_TRUE(e->parent_model_type.empty());
    FlexData x = e->extra;
    EXPECT_TRUE(x.is_object() &&
                x.as_object().contains(catalog_extra::kLocalSubdir));
  }
  auto sub = [](const ModelCatalogEntry* e) {
    FlexData x = e->extra;
    return std::string(
        x.as_object().at(catalog_extra::kLocalSubdir).as_string(""));
  };
  EXPECT_TRUE(sub(av) == "avatar-pro" && sub(ed) == "editing-pro");
  EXPECT_TRUE(sub(am) == "avatar-mini" && sub(em) == "editing-mini");
  auto has = [](const ModelCatalogEntry* e, const std::string& pre) {
    int n = 0;
    for (const std::string& f : e->files) { n += f.starts_with(pre); }
    return n;
  };
  EXPECT_TRUE(has(av, "avatar-pro/backbone/quantized/model-") == 12);
  EXPECT_TRUE(has(av, "refiner/avatar/quantized/model-") == 3);
  EXPECT_TRUE(has(av, "audio_vae/") > 0 && has(av, "lightvae/") > 0);
  EXPECT_TRUE(has(av, "editing-pro/") == 0 && has(av, "refiner/editing") == 0);
  EXPECT_TRUE(has(ed, "editing-pro/backbone/quantized/model-") == 12);
  EXPECT_TRUE(has(ed, "refiner/editing/quantized/model-") == 2);
  EXPECT_TRUE(has(ed, "audio_vae/") == 0 && has(ed, "lightvae/") > 0);
  EXPECT_TRUE(has(ed, "avatar-pro/") == 0 && has(ed, "refiner/avatar") == 0);
  EXPECT_TRUE(has(am, "avatar-mini/backbone/quantized/model-") == 4);
  EXPECT_TRUE(has(am, "refiner/avatar/quantized/model-") == 3);
  EXPECT_TRUE(has(am, "audio_vae/") > 0 && has(am, "lightvae/") > 0);
  EXPECT_TRUE(has(am, "avatar-pro/") == 0 && has(am, "editing-") == 0);
  EXPECT_TRUE(has(em, "editing-mini/backbone/quantized/model-") == 3);
  EXPECT_TRUE(has(em, "refiner/editing/quantized/model-") == 2);
  EXPECT_TRUE(has(em, "audio_vae/") == 0 && has(em, "lightvae/") > 0);
  EXPECT_TRUE(has(em, "editing-pro/") == 0 && has(em, "avatar-") == 0);
  // A Mini fetches its Pro sibling's refiner, file for file.
  auto files_of = [](const ModelCatalogEntry* e, const std::string& pre) {
    std::vector<std::string> v;
    for (const std::string& f : e->files) {
      if (f.starts_with(pre)) { v.push_back(f); }
    }
    return v;
  };
  EXPECT_TRUE(files_of(am, "refiner/") == files_of(av, "refiner/"));
  EXPECT_TRUE(files_of(em, "refiner/") == files_of(ed, "refiner/"));
  for (const auto* e : {av, ed, am, em}) {
    int idx = 0;   // the root's and the task's
    for (const std::string& f : e->files) {
      idx += f.ends_with("model_index.json");
    }
    EXPECT_TRUE(idx == 2);
    EXPECT_TRUE(has(e, "LICENSE") >= 1);
  }
  EXPECT_TRUE(catalog_pick_variant(cands, "avatar") == av);
  EXPECT_TRUE(catalog_pick_variant(cands, "editing-pro") == ed);
  EXPECT_TRUE(catalog_pick_variant(cands, "GensPI/Vidu-S3-editing-pro") ==
              ed);
  EXPECT_TRUE(catalog_pick_variant(cands, "avatar-mini") == am);
  EXPECT_TRUE(catalog_pick_variant(cands, "editing-mini") == em);
  EXPECT_TRUE(catalog_pick_variant(cands, "GensPI/Vidu-S3-avatar-mini") ==
              am);
  EXPECT_TRUE(catalog_pick_variant(cands, "vidu-s3") == nullptr);
  // The shared components, each a supplement of the family.
  for (const char* p : {"Wan-AI/Wan2.2-TI2V-5B", "facebook/wav2vec2-base-960h",
                        "google/t5gemma-9b-9b-prefixlm-it"}) {
    const auto* e = catalog_by_path(p);
    EXPECT_TRUE(e != nullptr && e->parent_model_type == "vidu-s3");
  }
  const auto* wan = catalog_by_path("Wan-AI/Wan2.2-TI2V-5B");
  EXPECT_TRUE(wan != nullptr && has(wan, "Wan2.2_VAE.pth") == 1 &&
              has(wan, "diffusion_pytorch_model") == 0 &&
              has(wan, "models_t5") == 0);
}

// A FETCHED MODEL'S COMPANIONS, as model-fetch warns about them: a
// companion record of the same repo whose files are all in the fetched
// folder is no gap (a Muse Glimmer quant pins and fetches its DFlash 2
// drafter), nor the other repo's twin of it; nothing fetched, both are.
// A Qwen4 GGUF quant pins no drafter: its own is still listed.
TEST(model_catalog, a_fetched_models_companions_already_here_are_no_gap)
{
  const auto find = [](const string& name) -> const ModelCatalogEntry* {
    for (const ModelCatalogEntry& e : model_catalog()) {
      if (e.name == name) { return &e; }
    }
    return nullptr;
  };
  const ModelCatalogEntry* muse =
      find("unsloth/Muse-Glimmer-1.5-30B-GGUF-UD-Q4_K_XL");
  const ModelCatalogEntry* unc =
      find("AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-Q4_K_M");
  const ModelCatalogEntry* qwen = find("unsloth/Qwen4-35B-A3B-GGUF-UD-Q4_K_M");
  ASSERT_TRUE(muse && unc && qwen);
  const string ud = "unsloth/Muse-Glimmer-1.5-30B-GGUF-DFlash2-Q8_0";
  const string ad =
      "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF-DFlash2-Q8_0";
  auto has = [](const vector<string>& v, const string& k) {
    return std::find(v.begin(), v.end(), k) != v.end();
  };
  const auto root = filesystem::temp_directory_path() /
                    ("vpipe-companions-" + to_string(::getpid()));
  filesystem::remove_all(root);
  auto lay = [&](const ModelCatalogEntry& e) {
    const auto dir = root / e.hf_path;
    for (const string& f : e.files) {
      filesystem::create_directories((dir / f).parent_path());
      ofstream(dir / f) << "x";
    }
    return dir;
  };
  auto none = [](const string&) { return false; };
  // Nothing there: both drafters listed.
  auto a = model_fetch_absent_companions(*muse, root / muse->hf_path, none);
  EXPECT_TRUE(has(a, ud) && has(a, ad));
  // unsloth's quant fetched (its drafter in dflash/): neither listed.
  a = model_fetch_absent_companions(*muse, lay(*muse), none);
  std::printf("  unsloth's quant fetched: %zu listed\n", a.size());
  EXPECT_TRUE(!has(a, ud) && !has(a, ad));
  // AtomicChat's: neither either (its own in the repo's root).
  a = model_fetch_absent_companions(*unc, lay(*unc), none);
  EXPECT_TRUE(!has(a, ud) && !has(a, ad));
  // Registered elsewhere counts as before -- for that record alone: its
  // twin is still named (a twin stands in only for one here).
  a = model_fetch_absent_companions(
      *muse, root / "nowhere", [&](const string& k) { return k == ad; });
  EXPECT_TRUE(has(a, ud) && !has(a, ad));
  // An FL2VA with one H3 LoRA registered: every other LoRA still named
  // (they are different adapters, not alternatives).
  const ModelCatalogEntry* fl2va = nullptr;
  vector<const ModelCatalogEntry*> loras;
  for (const ModelCatalogEntry& e : model_catalog()) {
    if (e.model_type == "minimax-h3-fl2va" && fl2va == nullptr) { fl2va = &e; }
  }
  ASSERT_TRUE(fl2va != nullptr);
  for (const ModelCatalogEntry& e : model_catalog()) {
    if (e.model_type == "minimax-h3-lora" &&
        e.parent_model_type == "minimax-h3-fl2va" &&
        (e.parent_param_class.empty() ||
         e.parent_param_class == fl2va->param_class)) {
      loras.push_back(&e);
    }
  }
  ASSERT_TRUE(loras.size() >= 3);
  auto key = [](const ModelCatalogEntry& e) {
    return e.name.empty() ? e.hf_path : e.name;
  };
  const string one = key(*loras.front());
  a = model_fetch_absent_companions(
      *fl2va, root / "nowhere", [&](const string& k) { return k == one; });
  size_t named = 0;
  for (const auto* l : loras) { named += has(a, key(*l)) ? 1 : 0; }
  std::printf("  FL2VA, one of %zu LoRAs registered: %zu others named\n",
              loras.size(), named);
  EXPECT_TRUE(!has(a, one) && named == loras.size() - 1);
  // Qwen4's GGUF quant pins no drafter: its drafters still listed.
  a = model_fetch_absent_companions(*qwen, lay(*qwen), none);
  bool dflash = false;
  for (const string& k : a) { dflash = dflash || k.find("DFlash") != string::npos; }
  EXPECT_TRUE(dflash);
  filesystem::remove_all(root);
}
