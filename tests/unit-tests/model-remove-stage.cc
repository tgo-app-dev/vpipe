// ModelRemoveStage: config-validation + port-shape tests plus real-LMDB
// removal runs driven through the remove_once() test seam (a Session
// constructed with a temp db path yields a live env, as in the
// videos-db-cleanup-stage test).

#include "minitest.h"

#include "common/flex-data.h"
#include "common/lmdb-db.h"
#include "common/lmdb-env.h"
#include "common/lmdb-txn.h"
#include "common/session.h"
#include "pipeline/stage-registry.h"
#include "stages/model-registry.h"
#include "stages/model-remove-stage.h"
#include "stages/model-repo-dir.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

using namespace std;
using namespace vpipe;

namespace {

// Redirect std::cerr for the duration of a test that intentionally logs a
// warn (missing model / unsafe path), so the suite output stays clean.
class CerrSilencer {
public:
  CerrSilencer() : _saved(std::cerr.rdbuf()) { std::cerr.rdbuf(&_null); }
  ~CerrSilencer() { std::cerr.rdbuf(_saved); }
private:
  struct NullBuf : std::streambuf {
    int overflow(int c) override { return c; }
  };
  std::streambuf* _saved;
  NullBuf         _null;
};

string
make_tempdir_()
{
  auto base = filesystem::temp_directory_path() / "vpipe_model_rm_XXXXXX";
  string tmpl = base.string();
  if (!mkdtemp(tmpl.data())) {
    throw runtime_error("mkdtemp failed");
  }
  return tmpl;
}

struct TempDir {
  string path;
  TempDir() : path(make_tempdir_()) {}
  ~TempDir()
  {
    error_code ec;
    filesystem::remove_all(path, ec);
  }
};

FlexData
cfg_(string_view model, bool delete_files = false, bool missing_ok = true)
{
  FlexData c = FlexData::make_object();
  auto o = c.as_object();
  o.insert_or_assign("model", FlexData::make_string(model));
  o.insert_or_assign("delete_files", FlexData::make_bool(delete_files));
  o.insert_or_assign("missing_ok", FlexData::make_bool(missing_ok));
  return c;
}

// Seed a models-DB record (optionally with a local_path). Scoped so no
// LmdbDb handle stays open across the stage's own db construction.
void
seed_(LmdbEnv& env, string_view db, string_view key, string_view local_path)
{
  FlexData rec = FlexData::make_object();
  if (!local_path.empty()) {
    rec.as_object().insert_or_assign(
        "local_path", FlexData::make_string(local_path));
  }
  LmdbDb  d(env, db);
  LmdbTxn txn(env, LmdbTxn::Mode::ReadWrite);
  const string bytes = rec.to_binary();
  d.put(txn, key, bytes);
  txn.commit();
}

// Seed a record that pins its files, relative to its repo folder: the
// local_path ancestor ending in `hf_path`, else the local_path.
void
seed_files_(LmdbEnv& env, string_view key, string_view local_path,
            const vector<string>& files, string_view hf_path = {},
            bool from_disk = false)
{
  FlexData rec = FlexData::make_object();
  auto o = rec.as_object();
  o.insert_or_assign("local_path", FlexData::make_string(local_path));
  if (!hf_path.empty()) {
    o.insert_or_assign("hf_path", FlexData::make_string(hf_path));
  }
  if (from_disk) {
    o.insert_or_assign("registered_from_disk", FlexData::make_bool(true));
  }
  if (!files.empty()) {
    FlexData fl = FlexData::make_array();
    for (const string& f : files) {
      fl.as_array().push_back(FlexData::make_string(f));
    }
    o.insert_or_assign("files", std::move(fl));
  }
  LmdbDb  d(env, kModelRegistryDb);
  LmdbTxn txn(env, LmdbTxn::Mode::ReadWrite);
  const string bytes = rec.to_binary();
  d.put(txn, key, bytes);
  txn.commit();
}

void
touch_(const filesystem::path& p)
{
  error_code ec;
  filesystem::create_directories(p.parent_path(), ec);
  std::ofstream(p) << "xx";
}

bool
has_record_(LmdbEnv& env, string_view db, string_view key)
{
  LmdbDb  d(env, db);
  LmdbTxn txn(env, LmdbTxn::Mode::ReadOnly);
  const bool present = d.get(txn, key).has_value();
  txn.abort();
  return present;
}

string
db_cfg_(const string& path)
{
  return R"({"db":{"path":")" + path + R"("}})";
}

}  // namespace

TEST(model_remove_stage, type_is_registered)
{
  EXPECT_TRUE(std::string_view(ModelRemoveStage::kTypeName) ==
              "model-remove");
  EXPECT_TRUE(StageRegistry::get().find_id("model-remove") !=
              StageTypeId::unknown);
}

// model is required -> a missing one is recorded in config_error() and
// deferred to launch (ctor never throws).
TEST(model_remove_stage, missing_model_deferred)
{
  Session sess;
  CerrSilencer hush;
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     FlexData::make_object());
  EXPECT_FALSE(s.config_error().empty());
}

TEST(model_remove_stage, config_defaults)
{
  Session sess;
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{}, cfg_("some-model"));
  EXPECT_TRUE(s.model() == "some-model");
  EXPECT_FALSE(s.delete_files());
  EXPECT_TRUE(s.missing_ok());
  EXPECT_TRUE(s.config_error().empty());
}

TEST(model_remove_stage, config_overrides)
{
  Session sess;
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("m", /*delete_files*/ true, /*missing_ok*/ false));
  EXPECT_TRUE(s.delete_files());
  EXPECT_FALSE(s.missing_ok());
}

// One trigger iport (any beat type) + one FlexData summary oport so the
// stage cascades into a preparation recipe / save-text.
TEST(model_remove_stage, trigger_and_summary_ports)
{
  Session sess;
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{}, cfg_("m"));
  const StageSpec& sp = s.spec();
  ASSERT_TRUE(sp.iports.size() == 1u);
  ASSERT_TRUE(sp.oports.size() == 1u);
  EXPECT_TRUE(std::string_view(sp.iports[0].name) == "trigger");
  EXPECT_TRUE(sp.iports[0].type == nullptr);          // any beat type
  EXPECT_TRUE(std::string_view(sp.oports[0].name) == "summary");
  // By mangled name, not typeid pointer (stage in libvpipe vs test image).
  ASSERT_TRUE(sp.oports[0].type != nullptr);
  EXPECT_TRUE(std::string_view(sp.oports[0].type->name())
              == typeid(FlexDataPayload).name());
}

TEST(model_remove_stage, removes_registered_record)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  seed_(*env, kModelRegistryDb, "org/repo", "");
  EXPECT_TRUE(has_record_(*env, kModelRegistryDb, "org/repo"));

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{}, cfg_("org/repo"));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.present);
  EXPECT_TRUE(r.removed);
  EXPECT_FALSE(r.files_deleted);
  EXPECT_FALSE(has_record_(*env, kModelRegistryDb, "org/repo"));
}

// missing_ok (default) -> a not-registered model is a success (already
// removed), so a cascade keeps flowing; nothing is removed.
TEST(model_remove_stage, missing_ok_is_success)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  ASSERT_TRUE(sess.lmdb_env() != nullptr);

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{}, cfg_("no/such"));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_FALSE(r.present);
  EXPECT_FALSE(r.removed);
}

// missing_ok=false -> a not-registered model is a failure (halts a cascade:
// ok=false so process() emits no summary).
TEST(model_remove_stage, missing_not_ok_is_failure)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  CerrSilencer hush;
  ASSERT_TRUE(sess.lmdb_env() != nullptr);

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("no/such", /*delete_files*/ false,
                          /*missing_ok*/ false));
  const auto r = s.remove_once();
  EXPECT_FALSE(r.ok);
  EXPECT_FALSE(r.present);
  EXPECT_FALSE(r.removed);
}

// delete_files=true also removes the recorded local_path directory.
TEST(model_remove_stage, delete_files_removes_local_path)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  // A model dir with a file inside, under the temp root.
  const auto model_dir = filesystem::path(tdir.path) / "the-model";
  error_code ec;
  filesystem::create_directories(model_dir, ec);
  { std::ofstream(model_dir / "weights.bin") << "xx"; }
  ASSERT_TRUE(filesystem::exists(model_dir, ec));

  seed_(*env, kModelRegistryDb, "org/m", model_dir.string());

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/m", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.removed);
  EXPECT_TRUE(r.files_deleted);
  EXPECT_TRUE(r.local_path == model_dir.string());
  EXPECT_FALSE(filesystem::exists(model_dir, ec));
  EXPECT_FALSE(has_record_(*env, kModelRegistryDb, "org/m"));
}

// Default (delete_files=false) removes only the record; the on-disk model
// directory is left untouched.
TEST(model_remove_stage, keeps_files_when_delete_files_false)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  const auto model_dir = filesystem::path(tdir.path) / "keep-me";
  error_code ec;
  filesystem::create_directories(model_dir, ec);
  { std::ofstream(model_dir / "weights.bin") << "xx"; }

  seed_(*env, kModelRegistryDb, "org/keep", model_dir.string());

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{}, cfg_("org/keep"));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.removed);
  EXPECT_FALSE(r.files_deleted);
  EXPECT_TRUE(filesystem::exists(model_dir, ec));   // files survive
  EXPECT_FALSE(has_record_(*env, kModelRegistryDb, "org/keep"));
}

// The removal is scoped to the model registry; a same-keyed record in
// another sub-db is not touched.
TEST(model_remove_stage, only_removes_from_registry_sub_db)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  seed_(*env, kModelRegistryDb, "shared/key", "");
  seed_(*env, "other",  "shared/key", "");

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("shared/key"));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.removed);
  EXPECT_FALSE(has_record_(*env, kModelRegistryDb, "shared/key"));
  EXPECT_TRUE(has_record_(*env, "other", "shared/key"));   // untouched
}

// A partitioned repo keeps several records at one root, each pinning its
// own files. Removing one with delete_files deletes only its own: what
// another record pins stays, the root and the other partition with it.
TEST(model_remove_stage, a_shared_root_loses_only_the_records_own_files)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  const auto root = filesystem::path(tdir.path) / "MiniMax-H3";
  for (const char* f : {"FL2VA/transformer/a.bin", "FL2VA/text_encoder/e.bin",
                        "FL2VA/vae/v.bin", "Ref2VA/transformer/b.bin"}) {
    touch_(root / f);
  }
  seed_files_(*env, "org/h3-fl2va", root.string(),
              {"FL2VA/transformer/a.bin", "FL2VA/text_encoder/e.bin",
               "FL2VA/vae/v.bin"});
  seed_files_(*env, "org/h3-vae", root.string(), {"FL2VA/vae/v.bin"});
  // The same folder named with a trailing separator is the same folder.
  seed_files_(*env, "org/h3-ref2va", root.string() + "/",
              {"Ref2VA/transformer/b.bin"});

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/h3-fl2va", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.removed);
  EXPECT_TRUE(r.files_deleted);
  error_code ec;
  EXPECT_FALSE(filesystem::exists(root / "FL2VA/transformer", ec));
  EXPECT_FALSE(filesystem::exists(root / "FL2VA/text_encoder", ec));
  EXPECT_TRUE(filesystem::exists(root / "FL2VA/vae/v.bin", ec));
  EXPECT_TRUE(filesystem::exists(root / "Ref2VA/transformer/b.bin", ec));
  EXPECT_FALSE(has_record_(*env, kModelRegistryDb, "org/h3-fl2va"));
  EXPECT_TRUE(has_record_(*env, kModelRegistryDb, "org/h3-vae"));
}

// Where a record sharing the folder pins no files, whose files are whose
// cannot be told: nothing is deleted, the record still goes.
TEST(model_remove_stage, a_shared_root_without_file_lists_is_kept)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);
  CerrSilencer hush;

  const auto root = filesystem::path(tdir.path) / "repo";
  touch_(root / "sub/model.bin");
  touch_(root / "other.bin");
  seed_files_(*env, "org/sub", root.string(), {"sub/model.bin"});
  // A record INSIDE the folder, with no file list of its own.
  seed_files_(*env, "org/inner", (root / "sub").string(), {});

  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/sub", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.removed);
  EXPECT_FALSE(r.files_deleted);
  error_code ec;
  EXPECT_TRUE(filesystem::exists(root / "sub/model.bin", ec));
  EXPECT_TRUE(filesystem::exists(root / "other.bin", ec));
  EXPECT_TRUE(r.delete_note.find("org/inner") != string::npos);
}

// The parts of a partitioned repo laid into each partition as relative
// links (the encoder at the root, the VAEs in one partition): a record
// pinning a partition whole reaches them through the links. Removing it
// deletes its own DiT and nothing behind a link; the links stay.
TEST(model_remove_stage, a_partition_never_deletes_through_its_links)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto root = fs::path(tdir.path) / "MiniMax-H3";
  for (const char* f : {"text_encoder/e.bin", "FL2VA/video_vae/v.bin",
                        "FL2VA/audio_vae/a.bin", "FL2VA/transformer/f.bin",
                        "Ref2VA/transformer/b.bin"}) {
    touch_(root / f);
  }
  error_code ec;
  fs::create_directory_symlink("../text_encoder",
                               root / "FL2VA/text_encoder", ec);
  fs::create_directory_symlink("../text_encoder",
                               root / "Ref2VA/text_encoder", ec);
  fs::create_directory_symlink("../FL2VA/video_vae",
                               root / "Ref2VA/video_vae", ec);
  fs::create_directory_symlink("../FL2VA/audio_vae",
                               root / "Ref2VA/audio_vae", ec);
  ASSERT_TRUE(fs::exists(root / "Ref2VA/video_vae/v.bin", ec));

  seed_files_(*env, "org/h3-te", root.string(), {"text_encoder/e.bin"});
  seed_files_(*env, "org/h3-vae", root.string(),
              {"FL2VA/video_vae/v.bin", "FL2VA/audio_vae/a.bin"});
  seed_files_(*env, "org/h3-fl2va-dit", root.string(),
              {"FL2VA/transformer/f.bin"});
  seed_files_(*env, "org/h3-ref2va", root.string(),
              {"Ref2VA/transformer/b.bin", "Ref2VA/text_encoder/e.bin",
               "Ref2VA/video_vae/v.bin", "Ref2VA/audio_vae/a.bin"});

  // The encoder's record goes while the whole Ref2VA still pins it.
  {
    ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                       cfg_("org/h3-te", /*delete_files*/ true));
    const auto r = s.remove_once();
    EXPECT_TRUE(r.ok);
    EXPECT_FALSE(r.files_deleted);
    EXPECT_TRUE(fs::exists(root / "text_encoder/e.bin", ec));
  }
  // The whole Ref2VA: its DiT alone.
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/h3-ref2va", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(root / "Ref2VA/transformer", ec));
  EXPECT_TRUE(fs::exists(root / "text_encoder/e.bin", ec));
  EXPECT_TRUE(fs::exists(root / "FL2VA/video_vae/v.bin", ec));
  EXPECT_TRUE(fs::exists(root / "FL2VA/audio_vae/a.bin", ec));
  EXPECT_TRUE(fs::exists(root / "FL2VA/transformer/f.bin", ec));
  for (const char* l : {"Ref2VA/text_encoder", "Ref2VA/video_vae",
                        "Ref2VA/audio_vae", "FL2VA/text_encoder"}) {
    EXPECT_TRUE(fs::is_symlink(fs::symlink_status(root / l, ec)));
  }
  EXPECT_TRUE(r.delete_note.find("reached through a link") !=
              string::npos);
}

// A record naming a folder INSIDE its download (`local_subdir`) pins its
// files from the repo folder -- the local_path ancestor ending in its
// hf_path -- and takes its pinned files beside that folder too. Another
// record in the same repo shares it; alone, the last takes the repo.
TEST(model_remove_stage, a_subfolder_record_pins_from_its_repo)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto repo = fs::path(tdir.path) / "org" / "repo";
  touch_(repo / "split_files/diffusion_models/dit.safetensors");
  touch_(repo / "split_files/text_encoders/te.safetensors");
  touch_(repo / "mmproj.gguf");
  seed_files_(*env, "org/repo-dit",
              (repo / "split_files/diffusion_models").string(),
              {"split_files/diffusion_models/dit.safetensors",
               "mmproj.gguf"}, "org/repo");
  seed_files_(*env, "org/repo-te",
              (repo / "split_files/text_encoders").string(),
              {"split_files/text_encoders/te.safetensors"}, "org/repo");

  error_code ec;
  {
    ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                       cfg_("org/repo-dit", /*delete_files*/ true));
    const auto r = s.remove_once();
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.files_deleted);
    EXPECT_FALSE(fs::exists(repo / "split_files/diffusion_models", ec));
    EXPECT_FALSE(fs::exists(repo / "mmproj.gguf", ec));
    EXPECT_TRUE(
        fs::exists(repo / "split_files/text_encoders/te.safetensors", ec));
  }
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/repo-te", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(repo, ec));
  EXPECT_TRUE(fs::exists(repo.parent_path(), ec));
}

// A split GGUF registers its first part; every part it pins goes.
TEST(model_remove_stage, a_split_gguf_loses_every_part)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto repo = fs::path(tdir.path) / "org" / "g";
  touch_(repo / "m-00001-of-00002.gguf");
  touch_(repo / "m-00002-of-00002.gguf");
  seed_files_(*env, "org/g", (repo / "m-00001-of-00002.gguf").string(),
              {"m-00001-of-00002.gguf", "m-00002-of-00002.gguf"}, "org/g");
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/g", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.files_deleted);
  error_code ec;
  EXPECT_FALSE(fs::exists(repo / "m-00002-of-00002.gguf", ec));
  EXPECT_FALSE(fs::exists(repo, ec));
}

// A local_path that is a link goes as the link, what it points at kept;
// shared with another record, nothing goes.
TEST(model_remove_stage, a_linked_local_path_goes_as_the_link)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto real = fs::path(tdir.path) / "real";
  touch_(real / "w.bin");
  const auto link = fs::path(tdir.path) / "linked";
  error_code ec;
  fs::create_directory_symlink(real, link, ec);
  seed_files_(*env, "org/a", link.string(), {"w.bin"});
  seed_files_(*env, "org/b", link.string(), {"w.bin"});
  {
    ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                       cfg_("org/a", /*delete_files*/ true));
    const auto r = s.remove_once();
    EXPECT_TRUE(r.ok);
    EXPECT_FALSE(r.files_deleted);
    EXPECT_TRUE(fs::is_symlink(fs::symlink_status(link, ec)));
    EXPECT_TRUE(fs::exists(real / "w.bin", ec));
  }
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/b", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.ok);
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(fs::symlink_status(link, ec)));
  EXPECT_TRUE(fs::exists(real / "w.bin", ec));
}

// A record's files are relative to its repo folder: the local_path
// ancestor ending in its hf_path -- any number of folders up -- else the
// local_path, or the folder a file lies in (not the record's own).
TEST(model_remove_stage, a_records_repo_folder_ends_in_its_hf_path)
{
  namespace fs = filesystem;
  auto dir = [](const fs::path& p, string_view hf) {
    return record_repo_dir(p, hf).dir;
  };
  EXPECT_TRUE(dir("/m/Comfy-Org/H3/split_files/diffusion_models",
                  "Comfy-Org/H3") == fs::path("/m/Comfy-Org/H3"));
  EXPECT_TRUE(record_repo_dir("/m/Comfy-Org/H3/split_files/x",
                              "Comfy-Org/H3").named);
  EXPECT_TRUE(dir("/m/org/r/", "org/r") == fs::path("/m/org/r"));
  EXPECT_TRUE(dir("/m/org/r/pkg/x.mlpackage", "org/r") ==
              fs::path("/m/org/r"));
  EXPECT_TRUE(dir("/elsewhere/dir", "org/r") == fs::path("/elsewhere/dir"));
  EXPECT_FALSE(record_repo_dir("/elsewhere/dir", "org/r").named);
  EXPECT_TRUE(dir("/elsewhere/dir", "") == fs::path("/elsewhere/dir"));

  // A file registered from disk: its hf_path made from its path names
  // the file, and its folder is where it lies -- not the record's own.
  TempDir tdir;
  const fs::path f = fs::path(tdir.path) / "loras" / "a.safetensors";
  touch_(f);
  const RecordRepoDir rd = record_repo_dir(f, "loras/a.safetensors");
  EXPECT_TRUE(rd.dir == f.parent_path());
  EXPECT_FALSE(rd.named);
}

// A record whose local_path is a FILE and that pins none -- an adapter
// train-lora wrote -- holds that file: alone it goes, the folder it lay
// in kept; beside another in that folder, each its own.
TEST(model_remove_stage, a_lone_file_record_holds_its_file)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto out = fs::path(tdir.path) / "trained";
  touch_(out / "a.safetensors");
  touch_(out / "b.safetensors");
  seed_files_(*env, "lora-a", (out / "a.safetensors").string(), {});
  seed_files_(*env, "lora-b", (out / "b.safetensors").string(), {});
  error_code ec;
  {
    ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                       cfg_("lora-a", /*delete_files*/ true));
    const auto r = s.remove_once();
    EXPECT_TRUE(r.ok);
    EXPECT_TRUE(r.files_deleted);
    EXPECT_FALSE(fs::exists(out / "a.safetensors", ec));
    EXPECT_TRUE(fs::exists(out / "b.safetensors", ec));
  }
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("lora-b", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(out / "b.safetensors", ec));
  EXPECT_TRUE(fs::is_directory(out, ec));      // not the record's folder
}

// Archive records share their repo, each pinning its .tar and naming
// the package unpacked from it: the package goes with the .tar, the
// others' stay.
TEST(model_remove_stage, a_shared_records_own_folder_goes_with_it)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto repo = fs::path(tdir.path) / "org" / "supp";
  for (const char* f : {"a.tar", "A/a.mlpackage/m.bin", "b.tar",
                        "B/b.mlpackage/m.bin"}) {
    touch_(repo / f);
  }
  seed_files_(*env, "a", (repo / "A/a.mlpackage").string(), {"a.tar"},
              "org/supp");
  seed_files_(*env, "b", (repo / "B/b.mlpackage").string(), {"b.tar"},
              "org/supp");
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("a", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  error_code ec;
  EXPECT_FALSE(fs::exists(repo / "a.tar", ec));
  EXPECT_FALSE(fs::exists(repo / "A", ec));
  EXPECT_TRUE(fs::exists(repo / "b.tar", ec));
  EXPECT_TRUE(fs::exists(repo / "B/b.mlpackage/m.bin", ec));
}

// A record pinning a FILE that is a link to another's file pins that
// file: the other's removal keeps it.
TEST(model_remove_stage, a_file_linked_to_another_is_kept_for_it)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto root = fs::path(tdir.path) / "H3";
  touch_(root / "FL2VA/vae/v.bin");
  touch_(root / "FL2VA/transformer/f.bin");
  error_code ec;
  fs::create_directories(root / "Ref2VA/vae", ec);
  fs::create_symlink("../../FL2VA/vae/v.bin", root / "Ref2VA/vae/v.bin",
                     ec);
  ASSERT_TRUE(fs::exists(root / "Ref2VA/vae/v.bin", ec));
  seed_files_(*env, "fl2va", root.string(),
              {"FL2VA/vae/v.bin", "FL2VA/transformer/f.bin"});
  seed_files_(*env, "ref2va", root.string(), {"Ref2VA/vae/v.bin"});
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("fl2va", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(root / "FL2VA/transformer", ec));
  EXPECT_TRUE(fs::exists(root / "FL2VA/vae/v.bin", ec));
  EXPECT_TRUE(fs::exists(root / "Ref2VA/vae/v.bin", ec));   // resolves
}

// A local_path that is a link to a file elsewhere (a weight moved to
// another drive) goes as the link; its pinned companions beside it go
// too, the Finder's .DS_Store not keeping their folder.
TEST(model_remove_stage, a_linked_file_goes_with_its_companions)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto dock = fs::path(tdir.path) / "dock" / "m.gguf";
  touch_(dock);
  const auto repo = fs::path(tdir.path) / "org" / "g";
  touch_(repo / "mmproj.gguf");
  touch_(repo / ".DS_Store");
  error_code ec;
  fs::create_symlink(dock, repo / "m.gguf", ec);
  seed_files_(*env, "org/g", (repo / "m.gguf").string(),
              {"m.gguf", "mmproj.gguf"}, "org/g");
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("org/g", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(repo, ec));
  EXPECT_TRUE(fs::exists(dock, ec));
}

// A stale record -- its file deleted by hand, nothing pinned -- holds
// nothing, and does not stop its neighbours' deletes.
TEST(model_remove_stage, a_stale_record_does_not_block_its_neighbours)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto out = fs::path(tdir.path) / "trained";
  touch_(out / "face.safetensors");
  seed_files_(*env, "face", (out / "face.safetensors").string(), {});
  seed_files_(*env, "style", (out / "style.safetensors").string(), {});
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("face", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  error_code ec;
  EXPECT_FALSE(fs::exists(out / "face.safetensors", ec));
  EXPECT_TRUE(fs::is_directory(out, ec));
}

// A model registered from disk: its hf_path is made from the path it was
// given, so the folder it names -- the one the person pointed at -- is
// not the record's own and stays; a file registered under another name
// than its list's is its own and goes.
TEST(model_remove_stage, a_registered_models_folder_is_not_its_own)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto dl = fs::path(tdir.path) / "home" / "Downloads";
  touch_(dl / "yolo.mlpackage/m.bin");
  touch_(dl / ".DS_Store");
  const string lp = (dl / "yolo.mlpackage").string();
  seed_files_(*env, "yolo", lp, {}, "home/Downloads", /*from_disk*/ true);
  error_code ec;
  {
    ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                       cfg_("yolo", /*delete_files*/ true));
    const auto r = s.remove_once();
    EXPECT_TRUE(r.files_deleted);
    EXPECT_FALSE(fs::exists(dl / "yolo.mlpackage", ec));
    EXPECT_TRUE(fs::is_directory(dl, ec));
  }
  touch_(dl / "renamed.gguf");
  touch_(dl / "mmproj-F16.gguf");
  seed_files_(*env, "inkling", (dl / "renamed.gguf").string(),
              {"Inkling-Q4.gguf", "mmproj-F16.gguf"},
              "home/Downloads/renamed.gguf", /*from_disk*/ true);
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("inkling", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(dl / "renamed.gguf", ec));
  EXPECT_FALSE(fs::exists(dl / "mmproj-F16.gguf", ec));
  EXPECT_TRUE(fs::is_directory(dl, ec));
}

// A pinned file that is a link to another record's file goes as the
// link: its target stays for the other.
TEST(model_remove_stage, an_own_link_to_anothers_file_goes)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);

  namespace fs = filesystem;
  const auto root = fs::path(tdir.path) / "H3";
  touch_(root / "B/v.bin");
  error_code ec;
  fs::create_directories(root / "A", ec);
  fs::create_symlink("../B/v.bin", root / "A/v.bin", ec);
  seed_files_(*env, "a", root.string(), {"A/v.bin"});
  seed_files_(*env, "b", root.string(), {"B/v.bin"});
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("a", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(fs::symlink_status(root / "A/v.bin", ec)));
  EXPECT_TRUE(fs::exists(root / "B/v.bin", ec));
}

// A record sharing the repo may pin a path through a link inside our
// local_path's folder: the folder stays, so its path still leads to it.
TEST(model_remove_stage, a_path_through_our_folder_keeps_it)
{
  TempDir tdir;
  Session sess(db_cfg_(tdir.path));
  LmdbEnv* env = sess.lmdb_env();
  ASSERT_TRUE(env != nullptr);
  CerrSilencer hush;

  namespace fs = filesystem;
  const auto repo = fs::path(tdir.path) / "org" / "r";
  touch_(repo / "a.tar");
  touch_(repo / "A/m.bin");
  touch_(repo / "shared/v.bin");
  error_code ec;
  fs::create_directory_symlink("../shared", repo / "A/X", ec);
  seed_files_(*env, "a", (repo / "A").string(), {"a.tar"}, "org/r");
  seed_files_(*env, "b", repo.string(), {"A/X/v.bin"}, "org/r");
  ModelRemoveStage s(&sess, "rm", std::vector<InEdge>{},
                     cfg_("a", /*delete_files*/ true));
  const auto r = s.remove_once();
  EXPECT_TRUE(r.files_deleted);
  EXPECT_FALSE(fs::exists(repo / "a.tar", ec));
  EXPECT_TRUE(fs::exists(repo / "A/X/v.bin", ec));
  EXPECT_TRUE(fs::exists(repo / "shared/v.bin", ec));
}

