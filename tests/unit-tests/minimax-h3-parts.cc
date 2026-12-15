// MiniMax-H3's parts from folders of their own (stages/minimax-h3-parts.h):
// `text_encoder_dir`, `video_vae_dir` and `audio_vae_dir`.
//
// No weights anywhere. Every answer these keys change is read off the
// filesystem -- a config, a safetensors header, a folder's name -- so a
// few bytes per part are the whole fixture, and the claims a stage makes
// for the planning phase are what the memory plan sums: a part counted
// twice, or not at all, shows up as a key here before any model loads.

#include "minitest.h"

#include "common/flex-data.h"
#include "common/lmdb-db.h"
#include "common/lmdb-env.h"
#include "common/lmdb-txn.h"
#include "common/session.h"
#include "pipeline/stage-registry.h"
#include "plugin/plugin-abi.h"
#include "plugin/plugin-context.h"
#include "stages/minimax-h3-image-host.h"
#include "stages/minimax-h3-parts.h"
#include "stages/model-catalog.h"
#include "stages/model-registry.h"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace vpipe;
namespace parts = vpipe::minimax_h3_parts;

namespace {

namespace fs = std::filesystem;

fs::path
fresh_(const char* name)
{
  const fs::path r = fs::temp_directory_path() / "vpipe-h3-parts-test" / name;
  std::error_code ec;
  fs::remove_all(r, ec);
  fs::create_directories(r);
  return r;
}

void
text_(const fs::path& p, const std::string& s)
{
  fs::create_directories(p.parent_path());
  std::ofstream(p) << s;
}

// A valid safetensors of F32 zeros: `tensors` name -> shape, and an
// optional `__metadata__` entry. Only headers are ever read here.
void
safetensors_(const fs::path& p,
             const std::vector<std::pair<std::string, std::vector<int>>>&
                 tensors,
             const std::string& meta_key = {},
             const std::string& meta_val = {})
{
  FlexData hdr = FlexData::make_object();
  std::int64_t off = 0;
  {
    auto o = hdr.as_object();
    if (!meta_key.empty()) {
      FlexData md = FlexData::make_object();
      md.as_object().insert_or_assign(meta_key,
                                      FlexData::make_string(meta_val));
      o.insert_or_assign("__metadata__", std::move(md));
    }
    for (const auto& [name, shape] : tensors) {
      std::int64_t n = 4;
      FlexData t = FlexData::make_object();
      auto to = t.as_object();
      to.insert_or_assign("dtype", FlexData::make_string("F32"));
      FlexData sh = FlexData::make_array();
      for (int d : shape) {
        sh.as_array().push_back(FlexData::make_int(d));
        n *= d;
      }
      to.insert_or_assign("shape", std::move(sh));
      FlexData ofs = FlexData::make_array();
      ofs.as_array().push_back(FlexData::make_int(off));
      ofs.as_array().push_back(FlexData::make_int(off + n));
      to.insert_or_assign("data_offsets", std::move(ofs));
      o.insert_or_assign(name, std::move(t));
      off += n;
    }
  }
  const std::string json = hdr.to_json(false);
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary);
  const std::uint64_t n = json.size();
  f.write(reinterpret_cast<const char*>(&n), 8);
  f.write(json.data(), (std::streamsize)json.size());
  const std::string zeros((std::size_t)off, '\0');
  f.write(zeros.data(), (std::streamsize)zeros.size());
}

void
placeholder_(const fs::path& p)
{
  safetensors_(p, {{"probe.weight", {1}}});
}

constexpr const char* kReleasedDit =
    "{\"_class_name\": \"MiniMaxH3DiTModel\", \"hidden_size\": 5376, "
    "\"num_layers\": 50, \"token_refiner_num_layers\": 2, "
    "\"num_attention_heads\": 56, \"attention_head_dim\": 128, "
    "\"ffn_hidden_size\": 14336, \"latents_dim\": 24, "
    "\"audio_latents_dim\": 32, \"patch_size\": [1, 2, 2], "
    "\"text_dim\": 5120, \"timestep_input_dim\": 256, "
    "\"time_embed_hidden_size\": 5376, \"time_embed_dim\": 2688, "
    "\"adaln_out_features\": 96768, \"final_adaln_out_features\": 10752, "
    "\"rope_inv_freq_len\": 16, \"norm_eps\": 1e-05, "
    "\"qk_norm_eps\": 1e-05, \"final_norm_eps\": 1e-05}";

// The parts as the released partitions lay them out, each a folder.
void
text_encoder_folder_(const fs::path& d)
{
  text_(d / "config.json",
        "{\"model_type\": \"qwen3_vl\", \"text_config\": {}}");
  placeholder_(d / "model.safetensors");
}

void
video_vae_folder_(const fs::path& d)
{
  text_(d / "config.json", "{\"_class_name\": \"MiniMaxH3VideoVAE\"}");
  text_(d / "source" / "config.json", "{}");
  placeholder_(d / "source" / "model.safetensors");
}

void
audio_vae_folder_(const fs::path& d)
{
  text_(d / "config.json", "{\"_class_name\": \"MiniMaxH3AudioVAE\"}");
  text_(d / "metadata.json", "{\"metadata\": {\"kwargs\": {}}}");
  placeholder_(d / "model.safetensors");
}

// The same parts as Comfy-Org's single files. The encoder's geometry is
// measured from its tensors, so it carries a tiny but whole one.
void
text_encoder_file_(const fs::path& f)
{
  safetensors_(f,
               {{"model.embed_tokens.weight", {8, 4}},
                {"model.layers.0.input_layernorm.weight", {4}},
                {"model.layers.0.self_attn.q_norm.weight", {2}},
                {"model.layers.0.self_attn.q_proj.weight", {4, 4}},
                {"model.layers.0.self_attn.k_proj.weight", {2, 4}},
                {"model.layers.0.mlp.gate_proj.weight", {8, 4}}},
               "minimax_h3_te", "{}");
}

void
video_vae_file_(const fs::path& f)
{
  safetensors_(f, {{"probe.weight", {1}}}, "minimax_h3_video_vae",
               "{\"source_config\": {}}");
}

void
audio_vae_file_(const fs::path& f)
{
  safetensors_(f, {{"probe.weight", {1}}}, "minimax_h3_audio_vae",
               "{\"kwargs\": {}}");
}

// A released partition: the DiT and every part inside it.
void
partition_(const fs::path& p, const char* part)
{
  text_(p / "model_index.json",
        std::string("{\"_class_name\": \"MiniMaxH3Pipeline\", "
                    "\"_minimax_h3\": {\"schema_version\": 1, "
                    "\"partition\": \"") + part + "\"}}");
  text_(p / "transformer" / "config.json", kReleasedDit);
  placeholder_(p / "transformer" / "model.safetensors");
  text_(p / "tokenizer" / "tokenizer.json", "{}");
  text_encoder_folder_(p / "text_encoder");
  video_vae_folder_(p / "video_vae");
  audio_vae_folder_(p / "audio_vae");
}

// A "-DiT" piece: the DiT and the tokenizer, no part at all.
void
dit_piece_(const fs::path& p, const char* part)
{
  text_(p / "model_index.json",
        std::string("{\"_class_name\": \"MiniMaxH3Pipeline\", "
                    "\"_minimax_h3\": {\"schema_version\": 1, "
                    "\"partition\": \"") + part + "\"}}");
  text_(p / "transformer" / "config.json", kReleasedDit);
  placeholder_(p / "transformer" / "model.safetensors");
  text_(p / "tokenizer" / "tokenizer.json", "{}");
}

bool
same_(const std::string& a, const fs::path& b)
{
  return fs::path(a).lexically_normal() == b.lexically_normal();
}

// Whether `key` names `dir` or something inside it.
bool
under_(const std::string& key, const fs::path& dir)
{
  const std::string k = fs::path(key).lexically_normal().string();
  const std::string d = dir.lexically_normal().string();
  return k == d || k.starts_with(d + "/");
}

// The claim keys a stage of `type` makes for the planning phase over
// `root`, with `extra` keys in its config.
// A session over a models DB of its own in the scratch folder, so a
// test registers keys without touching any real database.
std::unique_ptr<Session>
session_()
{
  const fs::path db = fs::temp_directory_path() / "vpipe-h3-parts-test" /
                      "db";
  fs::create_directories(db);
  FlexData cfg = FlexData::make_object();
  FlexData d = FlexData::make_object();
  d.as_object().insert("path", FlexData::make_string(db.string()));
  cfg.as_object().insert("db", std::move(d));
  return std::make_unique<Session>(cfg);
}

void
register_(Session& sess, const std::string& key, const fs::path& local,
          const std::string& model_type)
{
  LmdbEnv* env = sess.lmdb_env();
  LmdbDb db(*env, kModelRegistryDb);
  LmdbTxn txn(*env, LmdbTxn::Mode::ReadWrite);
  FlexData rec = FlexData::make_object();
  rec.as_object().insert_or_assign("local_path",
                                   FlexData::make_string(local.string()));
  rec.as_object().insert_or_assign("model_type",
                                   FlexData::make_string(model_type));
  db.put(txn, key, rec.to_binary());
  txn.commit();
}

std::vector<std::string>
claims_on_(Session& sess, const char* type, const std::string& hf,
           const std::map<std::string, std::string>& extra = {})
{
  FlexData cfg = FlexData::make_object();
  cfg.as_object().insert("hf_dir", FlexData::make_string(hf));
  for (const auto& [k, v] : extra) {
    cfg.as_object().insert_or_assign(k, FlexData::make_string(v));
  }
  StagePtr st = StageRegistry::get().create(type, &sess, "s", {},
                                            std::move(cfg));
  std::vector<std::string> keys;
  if (!st) {
    std::printf("[h3_parts] no stage '%s'\n", type);
    return keys;
  }
  for (const ResourceClaim& c : st->declare_resources()) {
    keys.push_back(c.key);
  }
  return keys;
}

std::vector<std::string>
claims_(const char* type, const fs::path& root,
        const std::map<std::string, std::string>& extra = {})
{
  auto sess = session_();
  return claims_on_(*sess, type, root.string(), extra);
}

std::size_t
count_under_(const std::vector<std::string>& keys, const fs::path& dir)
{
  std::size_t n = 0;
  for (const std::string& k : keys) { n += under_(k, dir) ? 1 : 0; }
  return n;
}

void
print_(const char* what, const std::vector<std::string>& keys)
{
  std::printf("[h3_parts] %s:", what);
  for (const std::string& k : keys) { std::printf(" %s", k.c_str()); }
  std::printf("\n");
}

constexpr const char* kStages[] = {
    "diffusion-conditioner", "video-ref-encoder", "vae-encode",
    "vae-decode",            "audio-vae-encode",  "audio-vae-decode",
    "generate-video",        "train-lora"};

}  // namespace

// A SOUNDTRACK given (iport 19) may be shorter than the clip, its tail an
// encoded silence: the audio VAE that encodes it is booked, as a refine's.
TEST(minimax_h3_parts, a_given_soundtracks_silence_is_booked)
{
  const fs::path t = fresh_("sound");
  partition_(t / "FL2VA", "fl2va");
  auto sess = session_();
  auto keys = [&](bool sound, const char* root = "FL2VA") {
    FlexData cfg = FlexData::make_object();
    cfg.as_object().insert("hf_dir",
                           FlexData::make_string((t / root).string()));
    StagePtr up = StageRegistry::get().create("audio-vae-encode", sess.get(),
                                              "up", {}, cfg);
    std::vector<InEdge> edges(20, InEdge{nullptr, 0});
    if (sound) { edges[19] = InEdge{up.get(), 0}; }
    StagePtr st = StageRegistry::get().create(
        "generate-video", sess.get(), "s", edges, std::move(cfg));
    std::vector<std::string> out;
    for (const ResourceClaim& c : st->declare_resources()) {
      out.push_back(c.key);
    }
    return out;
  };
  const fs::path avae = t / "FL2VA" / "audio_vae";
  EXPECT_TRUE(count_under_(keys(false), avae) == 0);
  EXPECT_TRUE(count_under_(keys(true), avae) == 1);
  // A root with no audio VAE -- an image model's, another family's: the
  // port wired there books nothing more, the root itself least of all.
  partition_(t / "bare", "fl2va");
  fs::remove_all(t / "bare" / "audio_vae");
  text_(t / "wan" / "model_index.json",
        "{\"_class_name\": \"WanPipeline\"}");
  placeholder_(t / "wan" / "transformer" / "model.safetensors");
  for (const char* root : {"bare", "wan"}) {
    EXPECT_TRUE(keys(true, root) == keys(false, root));
  }
}

// Each key takes a component folder, a Comfy-Org single file and a root
// that holds the part, and answers the part itself.
TEST(minimax_h3_parts, text_encoder_dir_resolves_a_folder_a_file_or_a_root)
{
  const fs::path t = fresh_("te");
  text_encoder_folder_(t / "enc");
  EXPECT_TRUE(same_(parts::text_encoder_at((t / "enc").string()), t / "enc"));
  const fs::path f =
      t / "comfy" / "text_encoders" / "qwen3vl_32b_minimax_h3_bf16.safetensors";
  text_encoder_file_(f);
  EXPECT_TRUE(same_(parts::text_encoder_at(f.string()), f));
  // Comfy-Org's repository root, holding the file under text_encoders/.
  EXPECT_TRUE(same_(parts::text_encoder_at((t / "comfy").string()), f));
  // A partition root holding text_encoder/.
  partition_(t / "FL2VA", "fl2va");
  EXPECT_TRUE(same_(parts::text_encoder_at((t / "FL2VA").string()),
                    t / "FL2VA" / "text_encoder"));
  // A missing path, a folder of something else, the empty key: none.
  EXPECT_TRUE(parts::text_encoder_at((t / "nowhere").string()).empty());
  EXPECT_TRUE(parts::text_encoder_at(
                  (t / "FL2VA" / "transformer").string()).empty());
  EXPECT_TRUE(parts::text_encoder_at("").empty());
}

TEST(minimax_h3_parts, video_vae_dir_resolves_a_folder_a_file_or_a_root)
{
  const fs::path t = fresh_("vvae");
  // The released `video_vae/`: answered as the stages name it, the outer
  // folder whose config names the class -- from itself or its source/.
  video_vae_folder_(t / "video_vae");
  EXPECT_TRUE(same_(parts::video_vae_at((t / "video_vae").string()),
                    t / "video_vae"));
  EXPECT_TRUE(same_(
      parts::video_vae_at((t / "video_vae" / "source").string()),
      t / "video_vae"));
  const fs::path f =
      t / "comfy" / "vae" / "minimax_h3_video_vae_fp16.safetensors";
  video_vae_file_(f);
  EXPECT_TRUE(same_(parts::video_vae_at(f.string()), f));
  EXPECT_TRUE(same_(parts::video_vae_at((t / "comfy").string()), f));
  partition_(t / "FL2VA", "fl2va");
  EXPECT_TRUE(same_(parts::video_vae_at((t / "FL2VA").string()),
                    t / "FL2VA" / "video_vae"));
  EXPECT_TRUE(parts::video_vae_at((t / "nowhere").string()).empty());
  // The audio VAE is not a video VAE.
  EXPECT_TRUE(parts::video_vae_at(
                  (t / "FL2VA" / "audio_vae").string()).empty());
  EXPECT_TRUE(parts::video_vae_at((t / "FL2VA" /
                                   "text_encoder").string()).empty());
}

TEST(minimax_h3_parts, audio_vae_dir_resolves_a_folder_a_file_or_a_root)
{
  const fs::path t = fresh_("avae");
  audio_vae_folder_(t / "audio_vae");
  EXPECT_TRUE(same_(parts::audio_vae_at((t / "audio_vae").string()),
                    t / "audio_vae"));
  const fs::path f =
      t / "comfy" / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
  audio_vae_file_(f);
  EXPECT_TRUE(same_(parts::audio_vae_at(f.string()), f));
  EXPECT_TRUE(same_(parts::audio_vae_at((t / "comfy").string()), f));
  partition_(t / "FL2VA", "fl2va");
  EXPECT_TRUE(same_(parts::audio_vae_at((t / "FL2VA").string()),
                    t / "FL2VA" / "audio_vae"));
  EXPECT_TRUE(parts::audio_vae_at((t / "nowhere").string()).empty());
  EXPECT_TRUE(parts::audio_vae_at(
                  (t / "FL2VA" / "video_vae").string()).empty());
}

// Unset or empty keys are the old reading: every root answered as the
// root, and each stage claims exactly what it claimed with no keys.
TEST(minimax_h3_parts, unset_keys_leave_every_stage_as_it_was)
{
  const fs::path t = fresh_("unset");
  partition_(t / "FL2VA", "fl2va");
  dit_piece_(t / "DiT", "fl2va");
  const parts::Parts none{};
  for (const fs::path& root : {t / "FL2VA", t / "DiT"}) {
    const std::string r = root.string();
    EXPECT_TRUE(parts::text_encoder_root(nullptr, none, r) == r);
    EXPECT_TRUE(parts::video_vae_root(nullptr, none, r) == r);
    EXPECT_TRUE(parts::audio_vae_root(nullptr, none, r) == r);
    EXPECT_FALSE(parts::text_encoder_named(none, r));
    EXPECT_FALSE(parts::video_vae_named(none, r));
    EXPECT_FALSE(parts::audio_vae_named(none, r));
    EXPECT_TRUE(parts::problem(nullptr, none, r, 7u).empty());
    EXPECT_TRUE(parts::passed_over(none, r).empty());
    EXPECT_TRUE(parts::root_tokenizer(none, r).empty());
    EXPECT_TRUE(same_(parts::text_encoder_peer(nullptr, none, r),
                      root / "text_encoder"));
  }
  const std::map<std::string, std::string> empty = {
      {"text_encoder_dir", ""}, {"video_vae_dir", ""}, {"audio_vae_dir", ""}};
  for (const char* st : kStages) {
    for (const fs::path& root : {t / "FL2VA", t / "DiT"}) {
      const auto a = claims_(st, root);
      const auto b = claims_(st, root, empty);
      if (a != b) {
        std::printf("[h3_parts] %s over %s:\n", st, root.c_str());
        print_("  unset", a);
        print_("  empty", b);
      }
      EXPECT_TRUE(a == b);
    }
  }
}

// A key that holds no such part is refused BY NAME -- the key and the
// path in the words -- never answered from the root's copy.
TEST(minimax_h3_parts, a_bad_path_is_refused_by_name)
{
  const fs::path t = fresh_("bad");
  partition_(t / "FL2VA", "fl2va");
  const std::string r = (t / "FL2VA").string();
  const std::string gone = (t / "nowhere").string();
  const std::string wrong = (t / "FL2VA" / "transformer").string();
  struct Case {
    parts::Parts p;
    unsigned which;
    const char* key;
    std::string path;
  };
  const Case cases[] = {
      {{gone, "", ""}, parts::kTextEncoder, "text_encoder_dir", gone},
      {{"", gone, ""}, parts::kVideoVae, "video_vae_dir", gone},
      {{"", "", gone}, parts::kAudioVae, "audio_vae_dir", gone},
      {{wrong, "", ""}, parts::kTextEncoder, "text_encoder_dir", wrong},
      {{"", (t / "FL2VA" / "audio_vae").string(), ""}, parts::kVideoVae,
       "video_vae_dir", (t / "FL2VA" / "audio_vae").string()},
      {{"", "", (t / "FL2VA" / "video_vae").string()}, parts::kAudioVae,
       "audio_vae_dir", (t / "FL2VA" / "video_vae").string()},
  };
  for (const Case& c : cases) {
    const std::string why = parts::problem(nullptr, c.p, r, c.which);
    if (why.empty() || why.find(c.key) == std::string::npos ||
        why.find(c.path) == std::string::npos) {
      std::printf("[h3_parts] %s: '%s'\n", c.key, why.c_str());
    }
    EXPECT_TRUE(!why.empty());
    EXPECT_TRUE(why.find(c.key) != std::string::npos);
    EXPECT_TRUE(why.find(c.path) != std::string::npos);
    // Only the parts asked about: a stage that reads no such part is
    // not refused over another part's key.
    EXPECT_TRUE(parts::problem(nullptr, c.p, r, 7u & ~c.which).empty());
  }
  // A key that holds the part: nothing to say.
  video_vae_folder_(t / "vv");
  EXPECT_TRUE(parts::problem(nullptr, {"", (t / "vv").string(), ""}, r,
                             parts::kVideoVae).empty());
  // And a bad key claims nothing -- not its bare path, and not the
  // root's copy in the part's place.
  const std::map<std::string, std::string> bad = {
      {"text_encoder_dir", gone}, {"video_vae_dir", gone},
      {"audio_vae_dir", gone}};
  for (const char* st : kStages) {
    for (const char* rn : {"FL2VA", "Ref2VA"}) {
      if (!fs::exists(t / rn)) { partition_(t / rn, "ref2va"); }
      const auto keys = claims_(st, t / rn, bad);
      const std::size_t n = count_under_(keys, t / "nowhere") +
                            count_under_(keys, t / rn / "text_encoder") +
                            count_under_(keys, t / rn / "video_vae") +
                            count_under_(keys, t / rn / "audio_vae");
      if (n != 0) { print_(st, keys); }
      EXPECT_TRUE(n == 0);
    }
  }
}

// A part named outside the root is claimed ONCE, where it is, and the
// root's own copy not at all: the plan counts it once, never twice and
// never as nothing.
TEST(minimax_h3_parts, claims_count_an_outside_part_once_and_the_roots_not)
{
  const fs::path t = fresh_("claims");
  partition_(t / "FL2VA", "fl2va");
  partition_(t / "Ref2VA", "ref2va");
  dit_piece_(t / "DiT", "fl2va");
  text_encoder_folder_(t / "parts" / "text_encoder");
  video_vae_folder_(t / "parts" / "video_vae");
  audio_vae_folder_(t / "parts" / "audio_vae");
  const fs::path te = t / "parts" / "text_encoder";
  const fs::path vv = t / "parts" / "video_vae";
  const fs::path av = t / "parts" / "audio_vae";
  const std::map<std::string, std::string> keys = {
      {"text_encoder_dir", te.string()},
      {"video_vae_dir", vv.string()},
      {"audio_vae_dir", av.string()}};
  struct Want {
    const char* stage;
    const char* root;
    bool te, vv, av;
  };
  const Want wants[] = {
      {"diffusion-conditioner", "FL2VA", true, false, false},
      {"video-ref-encoder", "Ref2VA", true, true, true},
      {"vae-encode", "FL2VA", false, true, false},
      {"vae-decode", "FL2VA", false, true, false},
      {"audio-vae-encode", "FL2VA", false, false, true},
      {"audio-vae-decode", "FL2VA", false, false, true},
  };
  for (const Want& w : wants) {
    for (const char* rn : {w.root, "DiT"}) {
      const fs::path root = t / rn;
      const auto before = claims_(w.stage, root);
      const auto got = claims_(w.stage, root, keys);
      bool ok = true;
      auto check = [&](bool reads, const fs::path& out, const char* part) {
        const std::size_t outside = count_under_(got, out);
        const std::size_t inside = count_under_(got, root / part);
        const bool good = reads ? (outside == 1 && inside == 0)
                                : (outside == 0);
        if (!good) {
          std::printf("[h3_parts] %s over %s: %s %zu outside, %zu in the "
                      "root\n", w.stage, rn, part, outside, inside);
        }
        ok = ok && good;
      };
      check(w.te, te, "text_encoder");
      check(w.vv, vv, "video_vae");
      check(w.av, av, "audio_vae");
      // Nothing the stage claimed before is lost beyond the parts moved:
      // the DiT and anything else stay as they were.
      for (const std::string& k : before) {
        // A "-DiT" piece names no part, so before the keys a stage that
        // looks for one claimed the root itself in its place -- the claim
        // the key replaces.
        if (same_(k, root) && std::string(rn) == "DiT") { continue; }
        if (under_(k, root / "text_encoder") ||
            under_(k, root / "video_vae") || under_(k, root / "audio_vae")) {
          continue;
        }
        bool kept = false;
        for (const std::string& g : got) { kept = kept || g == k; }
        if (!kept) {
          std::printf("[h3_parts] %s over %s lost '%s'\n", w.stage, rn,
                      k.c_str());
        }
        ok = ok && kept;
      }
      if (!ok) {
        print_("  before", before);
        print_("  after", got);
      }
      EXPECT_TRUE(ok);
    }
  }
}

// Comfy-Org's single files named apart are claimed as the files.
TEST(minimax_h3_parts, a_comfy_file_named_apart_is_claimed_as_itself)
{
  const fs::path t = fresh_("comfy");
  dit_piece_(t / "DiT", "fl2va");
  const fs::path te =
      t / "c" / "text_encoders" / "qwen3vl_32b_minimax_h3_bf16.safetensors";
  const fs::path vv = t / "c" / "vae" / "minimax_h3_video_vae_fp16.safetensors";
  const fs::path av = t / "c" / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
  text_encoder_file_(te);
  video_vae_file_(vv);
  audio_vae_file_(av);
  const auto c = claims_("diffusion-conditioner", t / "DiT",
                         {{"text_encoder_dir", te.string()}});
  const auto d = claims_("vae-decode", t / "DiT",
                         {{"video_vae_dir", vv.string()}});
  const auto a = claims_("audio-vae-decode", t / "DiT",
                         {{"audio_vae_dir", (t / "c").string()}});
  EXPECT_TRUE(count_under_(c, te) == 1);
  EXPECT_TRUE(count_under_(d, vv) == 1);
  EXPECT_TRUE(count_under_(a, av) == 1);
  if (count_under_(c, te) != 1 || count_under_(d, vv) != 1 ||
      count_under_(a, av) != 1) {
    print_("conditioner", c);
    print_("vae-decode", d);
    print_("audio-vae-decode", a);
  }
}

// WHOSE KEYS: a P-H3-Image root reads none of them, a MiniMax-H3-Image
// root reads the text encoder's alone, a root of another family's VAE
// not the video VAE's -- each said at debug level, never acted on.
TEST(minimax_h3_parts, image_roots_keep_their_own_parts)
{
  const fs::path t = fresh_("whose");
  const parts::Parts all{(t / "te").string(), (t / "vv").string(),
                         (t / "av").string()};
  text_(t / "ph3" / "modular_model_index.json",
        "{\"_class_name\": \"PH3ImageModularPipeline\"}");
  const std::string ph3 = (t / "ph3").string();
  EXPECT_FALSE(parts::text_encoder_named(all, ph3));
  EXPECT_FALSE(parts::video_vae_named(all, ph3));
  EXPECT_FALSE(parts::audio_vae_named(all, ph3));
  EXPECT_TRUE(parts::video_vae_root(nullptr, all, ph3) == ph3);
  EXPECT_TRUE(parts::problem(nullptr, all, ph3, 7u).empty());
  EXPECT_TRUE(parts::passed_over(all, ph3).find("text_encoder_dir") !=
              std::string::npos);

  text_(t / "h3i" / "model_index.json",
        "{\"_class_name\": \"MiniMaxH3ImagePipeline\"}");
  const std::string h3i = (t / "h3i").string();
  EXPECT_TRUE(parts::text_encoder_named(all, h3i));
  EXPECT_FALSE(parts::video_vae_named(all, h3i));
  EXPECT_FALSE(parts::audio_vae_named(all, h3i));
  const std::string said = parts::passed_over(all, h3i);
  EXPECT_TRUE(said.find("video_vae_dir") != std::string::npos &&
              said.find("audio_vae_dir") != std::string::npos &&
              said.find("text_encoder_dir") == std::string::npos);

  // A FLUX.2-style root: its `vae/` is an AutoencoderKL.
  text_(t / "flux" / "vae" / "config.json",
        "{\"_class_name\": \"AutoencoderKLFlux2\"}");
  const std::string flux = (t / "flux").string();
  EXPECT_FALSE(parts::video_vae_named(all, flux));
  EXPECT_TRUE(parts::video_vae_root(nullptr, all, flux) == flux);
}

// With the encoder named apart, the prompt is still tokenized by the
// model root's tokenizer first.
TEST(minimax_h3_parts, the_roots_tokenizer_goes_with_an_encoder_apart)
{
  const fs::path t = fresh_("tok");
  dit_piece_(t / "DiT", "fl2va");
  text_encoder_folder_(t / "enc");
  const parts::Parts p{(t / "enc").string(), "", ""};
  EXPECT_TRUE(same_(parts::root_tokenizer(p, (t / "DiT").string()),
                    t / "DiT" / "tokenizer" / "tokenizer.json"));
  EXPECT_TRUE(same_(parts::text_encoder_peer(nullptr, p,
                                             (t / "DiT").string()),
                    t / "enc"));
  // processor/ when there is no tokenizer/.
  text_(t / "P" / "processor" / "tokenizer.json", "{}");
  EXPECT_TRUE(same_(parts::root_tokenizer(p, (t / "P").string()),
                    t / "P" / "processor" / "tokenizer.json"));
  // Neither: "" -- the encoder's own, as its loader searches.
  EXPECT_TRUE(parts::root_tokenizer(p, (t / "enc").string()).empty());
}

// Every stage that reads a part from the root declares the three keys.
TEST(minimax_h3_parts, every_h3_stage_declares_the_keys)
{
  for (const char* type : kStages) {
    const StageSpec* spec = StageRegistry::get().spec(type);
    ASSERT_TRUE(spec != nullptr);
    if (spec == nullptr) { continue; }
    for (std::string_view k :
         {parts::kTextEncoderDir, parts::kVideoVaeDir, parts::kAudioVaeDir}) {
      bool found = false;
      for (const ConfigKey& a : spec->attrs) {
        if (a.key == k) {
          found = true;
          EXPECT_FALSE(a.required);
        }
      }
      if (!found) {
        std::printf("[h3_parts] %s lacks %.*s\n", type, (int)k.size(),
                    k.data());
      }
      EXPECT_TRUE(found);
    }
  }
}

namespace {
// Where a feature is in host_features(), -1 when it is not there.
int
feature_index_(std::string_view f)
{
  const auto fs = host_features();
  for (std::size_t i = 0; i < fs.size(); ++i) {
    if (fs[i] == f) { return (int)i; }
  }
  return -1;
}
}  // namespace

TEST(minimax_h3_parts, the_feature_is_listed)
{
  EXPECT_TRUE(std::string_view(VPIPE_FEATURE_MINIMAX_H3_PARTS) ==
              "minimax-h3-parts/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-parts/1"));
  // Listed right after the feature before it: the list only grows at
  // its end, so a feature added later leaves this test alone.
  EXPECT_TRUE(feature_index_(VPIPE_FEATURE_MINIMAX_H3_PARTS) ==
              feature_index_(VPIPE_FEATURE_SIGMAS_AS_RUN) + 1);
}

namespace {

// The transformer config Comfy-Org embeds in its single-file DiT (the
// `config` metadata key), as minimax-h3-comfy.cc keeps it verbatim.
constexpr const char* kComfyDitConfig =
    "{\"transformer\": {\"hidden_size\": 5376, \"num_layers\": 50, "
    "\"token_refiner_num_layers\": 2, \"num_attention_heads\": 56, "
    "\"attention_head_dim\": 128, \"ffn_hidden_size\": 14336, "
    "\"latents_dim\": 24, \"audio_latents_dim\": 32, "
    "\"patch_size\": [1, 2, 2], \"text_dim\": 5120, "
    "\"timestep_input_dim\": 256, \"time_embed_hidden_size\": 5376, "
    "\"time_embed_dim\": 2688, \"adaln_out_features\": 96768, "
    "\"final_adaln_out_features\": 10752, \"rope_inv_freq_len\": 16, "
    "\"norm_eps\": 1e-05, \"qk_norm_eps\": 1e-05, "
    "\"final_norm_eps\": 1e-05, \"image_model\": \"minimax_h3\"}}";

void
dit_file_(const fs::path& f)
{
  safetensors_(f, {{"probe.weight", {1}}}, "config", kComfyDitConfig);
}

// The partition's own two small configs, as an application may write
// them: the model index naming the partition, and the DiT's config.
void
partition_configs_(const fs::path& p, const char* part)
{
  text_(p / "model_index.json",
        std::string("{\"_class_name\": \"MiniMaxH3Pipeline\", "
                    "\"_minimax_h3\": {\"schema_version\": 1, "
                    "\"partition\": \"") + part + "\"}}");
  text_(p / "transformer" / "config.json", kReleasedDit);
}

}  // namespace

// A "-DiT" piece named by its models-DB key resolves to the REPOSITORY
// root, its tokenizer under the partition folder: with the encoder named
// apart (a Comfy-Org file, which carries none), the prompt's tokenizer
// is the partition folder's -- the record's partition first, either one
// when it names none.
TEST(minimax_h3_parts, a_repository_roots_tokenizer_is_its_partitions)
{
  const fs::path t = fresh_("repo-tok");
  const fs::path r = t / "MiniMax-H3";
  dit_piece_(r / "FL2VA", "fl2va");
  dit_piece_(r / "Ref2VA", "ref2va");
  const fs::path te =
      t / "c" / "text_encoders" / "qwen3vl_32b_minimax_h3_bf16.safetensors";
  text_encoder_file_(te);
  const parts::Parts p{te.string(), "", ""};
  auto sess = session_();
  register_(*sess, "h3-parts-test/Ref2VA-DiT", r, "minimax-h3-ref2va-dit");
  register_(*sess, "h3-parts-test/FL2VA-DiT", r, "minimax-h3-fl2va-dit");
  const ResolvedModel rk =
      resolve_model(sess.get(), "h3-parts-test/Ref2VA-DiT");
  EXPECT_TRUE(same_(rk.dir, r));
  EXPECT_TRUE(same_(parts::root_tokenizer(p, rk.dir, rk.model_type),
                    r / "Ref2VA" / "tokenizer" / "tokenizer.json"));
  const ResolvedModel fk =
      resolve_model(sess.get(), "h3-parts-test/FL2VA-DiT");
  EXPECT_TRUE(same_(parts::root_tokenizer(p, fk.dir, fk.model_type),
                    r / "FL2VA" / "tokenizer" / "tokenizer.json"));
  // A path, no record: FL2VA's (the files are the same in both).
  EXPECT_TRUE(same_(parts::root_tokenizer(p, r.string()),
                    r / "FL2VA" / "tokenizer" / "tokenizer.json"));
  // Only the other partition here: that one's.
  const fs::path r2 = t / "only-ref";
  dit_piece_(r2 / "Ref2VA", "ref2va");
  EXPECT_TRUE(same_(parts::root_tokenizer(p, r2.string(),
                                          "minimax-h3-fl2va-dit"),
                    r2 / "Ref2VA" / "tokenizer" / "tokenizer.json"));
  // processor/ when the partition has no tokenizer/.
  const fs::path r3 = t / "proc";
  partition_configs_(r3 / "FL2VA", "fl2va");
  text_(r3 / "FL2VA" / "processor" / "tokenizer.json", "{}");
  EXPECT_TRUE(same_(parts::root_tokenizer(p, r3.string()),
                    r3 / "FL2VA" / "processor" / "tokenizer.json"));
  // A repack's tokenizer.json at its top.
  const fs::path r4 = t / "repack";
  partition_configs_(r4, "fl2va");
  text_(r4 / "tokenizer.json", "{}");
  EXPECT_TRUE(same_(parts::root_tokenizer(p, r4.string()),
                    r4 / "tokenizer.json"));
  // The encoder by key, over the repository root by key: claimed once,
  // nothing under the root's (absent) text_encoder/.
  for (const char* st : {"diffusion-conditioner", "video-ref-encoder"}) {
    const auto keys = claims_on_(*sess, st, "h3-parts-test/Ref2VA-DiT",
                                 {{"text_encoder_dir", te.string()}});
    if (count_under_(keys, te) != 1) { print_(st, keys); }
    EXPECT_TRUE(count_under_(keys, te) == 1);
    EXPECT_TRUE(count_under_(keys, r / "text_encoder") == 0);
    EXPECT_TRUE(count_under_(keys, r / "Ref2VA" / "text_encoder") == 0);
  }
}

// The tokenizer record's files land in the FL2VA partition folder. With
// the partition's two small configs written beside them, that folder is
// a runnable FL2VA root whose DiT (dit_dir), text encoder and VAEs (the
// part keys) are Comfy-Org single files: no weights of MiniMaxAI's
// fetched. Each stage finds the tokenizer there and claims each part
// once.
TEST(minimax_h3_parts, the_tokenizer_record_makes_a_root_of_comfy_files)
{
  const fs::path t = fresh_("tok-root");
  const fs::path repo = t / "MiniMax-H3";
  const ModelCatalogEntry* rec =
      catalog_by_name("MiniMaxAI/MiniMax-H3-tokenizer");
  ASSERT_TRUE(rec != nullptr);
  if (rec == nullptr) { return; }
  for (const std::string& f : rec->files) { text_(repo / f, "{}"); }
  const fs::path root = repo / "FL2VA";
  ASSERT_TRUE(fs::exists(root / "tokenizer" / "tokenizer.json"));
  partition_configs_(root, "fl2va");
  const fs::path c = t / "comfy";
  const fs::path dit = c / "diffusion_models" /
                       "minimax_h3_fl2va_bf16.safetensors";
  const fs::path te =
      c / "text_encoders" / "qwen3vl_32b_minimax_h3_bf16.safetensors";
  const fs::path vv = c / "vae" / "minimax_h3_video_vae_fp16.safetensors";
  const fs::path av = c / "vae" / "minimax_h3_audio_vae_fp32.safetensors";
  dit_file_(dit);
  text_encoder_file_(te);
  video_vae_file_(vv);
  audio_vae_file_(av);
  const std::map<std::string, std::string> keys = {
      {"dit_dir", dit.string()},
      {"text_encoder_dir", te.string()},
      {"video_vae_dir", vv.string()},
      {"audio_vae_dir", av.string()}};
  const parts::Parts p{te.string(), vv.string(), av.string()};
  const std::string r = root.string();
  EXPECT_TRUE(parts::problem(nullptr, p, r, 7u).empty());
  EXPECT_TRUE(parts::text_encoder_named(p, r) &&
              parts::video_vae_named(p, r) && parts::audio_vae_named(p, r));
  EXPECT_TRUE(same_(parts::root_tokenizer(p, r),
                    root / "tokenizer" / "tokenizer.json"));
  struct Want {
    const char* stage;
    bool te, vv, av;
  };
  const Want wants[] = {
      {"diffusion-conditioner", true, false, false},
      {"video-ref-encoder", true, true, true},
      {"vae-decode", false, true, false},
      {"audio-vae-decode", false, false, true},
  };
  for (const Want& w : wants) {
    const auto got = claims_(w.stage, root, keys);
    const bool ok = count_under_(got, te) == (w.te ? 1u : 0u) &&
                    count_under_(got, vv) == (w.vv ? 1u : 0u) &&
                    count_under_(got, av) == (w.av ? 1u : 0u) &&
                    count_under_(got, root / "text_encoder") == 0 &&
                    count_under_(got, root / "video_vae") == 0 &&
                    count_under_(got, root / "audio_vae") == 0;
    if (!ok) { print_(w.stage, got); }
    EXPECT_TRUE(ok);
  }
}

// A root of another family with no config.json at its top (RelayVSR's,
// MAGI-2's) is not a DiT-only H3 piece: `video_vae_dir` passes it by,
// said and not acted on, and the VAE stages claim what they did.
TEST(minimax_h3_parts, another_familys_configless_root_keeps_its_vae)
{
  const fs::path t = fresh_("other");
  const fs::path root = t / "relay";
  placeholder_(root / "relayvsr_x4.safetensors");
  text_(root / "README.md", "not H3");
  video_vae_folder_(t / "vv");
  const parts::Parts p{"", (t / "vv").string(), ""};
  const std::string r = root.string();
  EXPECT_FALSE(parts::video_vae_applies(r));
  EXPECT_FALSE(parts::video_vae_named(p, r));
  EXPECT_TRUE(parts::video_vae_root(nullptr, p, r) == r);
  EXPECT_TRUE(parts::passed_over(p, r).find("video_vae_dir") !=
              std::string::npos);
  for (const char* st : {"vae-decode", "vae-encode"}) {
    const auto a = claims_(st, root);
    const auto b = claims_(st, root, {{"video_vae_dir", (t / "vv").string()}});
    if (a != b) {
      print_(st, a);
      print_(st, b);
    }
    EXPECT_TRUE(a == b);
  }
  // A DiT-only H3 piece, no config.json at its top either, still takes it.
  dit_piece_(t / "DiT", "fl2va");
  EXPECT_TRUE(parts::video_vae_named(p, (t / "DiT").string()));
}

// MiniMax-H3-Image's encoder named by `text_encoder_dir` is claimed
// exactly where its load finds it -- minimax_h3_image_encoder_dir with the
// key -- by both stages that read it, whether the key names the encoder
// folder, a Comfy-Org file or a root holding text_encoder/.
TEST(minimax_h3_parts, an_h3_image_roots_encoder_is_claimed_as_loaded)
{
  const fs::path t = fresh_("h3i-enc");
  const fs::path root = t / "h3i";
  text_(root / "model_index.json",
        "{\"_class_name\": \"MiniMaxH3ImagePipeline\", "
        "\"text_encoder\": [\"MiniMaxAI/MiniMax-H3\", \"text_encoder\"]}");
  text_(root / "transformer" / "config.json", kReleasedDit);
  placeholder_(root / "transformer" / "model.safetensors");
  text_encoder_folder_(t / "enc");
  const fs::path file =
      t / "c" / "text_encoders" / "qwen3vl_32b_minimax_h3_bf16.safetensors";
  text_encoder_file_(file);
  partition_(t / "FL2VA", "fl2va");
  auto sess = session_();
  for (const fs::path& key : {t / "enc", file, t / "FL2VA"}) {
    const std::string want =
        minimax_h3_image_encoder_dir(sess.get(), root.string(), key.string());
    EXPECT_TRUE(!want.empty());
    for (const char* st : {"diffusion-conditioner", "video-ref-encoder"}) {
      const auto got = claims_on_(*sess, st, root.string(),
                                  {{"text_encoder_dir", key.string()}});
      std::size_t n = 0;
      for (const std::string& k : got) { n += same_(k, want) ? 1 : 0; }
      if (n != 1) {
        std::printf("[h3_parts] %s, key %s: want %s\n", st, key.c_str(),
                    want.c_str());
        print_("  got", got);
      }
      EXPECT_TRUE(n == 1);
    }
  }
}

TEST(minimax_h3_parts, keyframes_with_references_is_listed)
{
  EXPECT_TRUE(std::string_view(
                  VPIPE_FEATURE_MINIMAX_H3_KEYFRAMES_WITH_REFERENCES) ==
              "minimax-h3-keyframes-with-references/1");
  EXPECT_TRUE(host_has_feature("minimax-h3-keyframes-with-references/1"));
  EXPECT_TRUE(
      feature_index_(VPIPE_FEATURE_MINIMAX_H3_KEYFRAMES_WITH_REFERENCES) ==
      feature_index_(VPIPE_FEATURE_MINIMAX_H3_PARTS) + 1);
}
