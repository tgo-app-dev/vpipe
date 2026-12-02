#include "stages/model-remove-stage.h"

#include "common/flex-data.h"
#include "common/lmdb-cursor.h"
#include "common/lmdb-db.h"
#include "common/lmdb-env.h"
#include "common/lmdb-txn.h"
#include "common/vpipe-format.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"
#include "pipeline/runtime-context.h"
#include "stages/model-registry.h"
#include "stages/model-repo-dir.h"

#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace std;
namespace fs = std::filesystem;

namespace vpipe {

namespace {

// Guard the opt-in on-disk deletion: refuse an empty path or a filesystem
// root (path == its own root_path, i.e. "/" or "C:\\"). The recorded
// local_path is a model directory model-fetch wrote, but never trust a
// registry value enough to rm -rf "/".
bool
safe_to_delete_(const fs::path& p)
{
  if (p.empty()) {
    return false;
  }
  const fs::path abs = p.lexically_normal();
  if (abs.empty() || abs == abs.root_path() || abs == ".") {
    return false;
  }
  return true;
}

// Read a model's registered `local_path` (empty if the record has none).
string
record_local_path_(const FlexData& rec)
{
  if (!rec.is_object()) {
    return {};
  }
  auto obj = rec.as_object();
  if (obj.contains("local_path")) {
    return string(obj.at("local_path").as_string(""));
  }
  return {};
}

// A record's pinned files, relative to its repo folder (none: not listed).
vector<string>
record_files_(const FlexData& rec)
{
  vector<string> out;
  if (!rec.is_object()) {
    return out;
  }
  auto obj = rec.as_object();
  if (!obj.contains("files")) {
    return out;
  }
  const FlexData fl = obj.at("files");
  if (!fl.is_array()) {
    return out;
  }
  const auto fa = fl.as_array();
  for (size_t i = 0; i < fa.size(); ++i) {
    string f(fa[i].as_string(""));
    if (!f.empty()) { out.push_back(std::move(f)); }
  }
  return out;
}

// A path spelled without "." / ".." or a trailing separator.
fs::path
plain_(const fs::path& p)
{
  fs::path c = p.lexically_normal();
  if (!c.has_filename() && c != c.root_path()) {
    c = c.parent_path();               // "a/b/" -> "a/b"
  }
  return c;
}

// What a record holds on disk, as deletion reads it.
struct Held {
  fs::path       lp;       // its local_path, spelled plainly
  fs::path       base;     // its repo folder: `files` are relative to it
  bool           named{};  // the repo folder found by hf_path (its own)
  vector<string> files;    // its pinned files; a file local_path its own
};

// A record's repo folder (record_repo_dir) and the files it holds there.
// A record whose local_path is a FILE and that pins none (an adapter
// train-lora wrote, a single file registered from disk) holds that file.
Held
held_(const FlexData& rec, const string& local_path)
{
  string hf;
  bool from_disk = false;
  if (rec.is_object()) {
    auto o = rec.as_object();
    if (o.contains("hf_path")) {
      hf = string(o.at("hf_path").as_string(""));
    }
    if (o.contains("registered_from_disk")) {
      from_disk = o.at("registered_from_disk").as_bool(false);
    }
  }
  Held h;
  h.lp = plain_(fs::path(local_path));
  const RecordRepoDir rd = record_repo_dir(h.lp, hf);
  h.base = rd.dir;
  // A registered record's hf_path is made from the path it was given, so
  // a match names the folder the person pointed at -- a CoreML bundle's
  // container, say -- not one the record owns.
  h.named = rd.named && !from_disk;
  h.files = record_files_(rec);
  // A file local_path is the record's own, whatever its list names (a
  // file registered under another name than the catalogue's).
  std::error_code ec;
  if (h.lp != h.base && fs::exists(fs::symlink_status(h.lp, ec)) &&
      !fs::is_directory(h.lp, ec)) {
    bool listed = false;
    for (const string& f : h.files) {
      listed = listed || (h.base / f).lexically_normal() == h.lp;
    }
    if (!listed) {
      h.files.push_back(h.lp.lexically_relative(h.base).generic_string());
    }
  }
  return h;
}

// A folder as records are compared: symlinks in it resolved where it
// exists, so two records naming one folder two ways are seen to share it.
fs::path
folder_of_(const fs::path& p)
{
  std::error_code ec;
  fs::path c = fs::weakly_canonical(p, ec);
  if (ec || c.empty()) {
    c = p;
  }
  return plain_(c);
}

// Where a file's NAME is: its folder resolved, the file's own name kept
// (a file that is itself a link is that link). Two records pinning one
// file through different folders -- one through a link another record's
// folder is reached by -- pin the same name.
fs::path
located_(const fs::path& p)
{
  const fs::path q = plain_(p);
  return folder_of_(q.parent_path()) / q.filename();
}

// Where a file's BYTES are: every link on the way resolved, the file's
// own too. A record pinning a link to another's file pins that file.
fs::path
resolved_(const fs::path& p)
{
  return folder_of_(p);
}

// `inner` is `outer` or lies under it, by whole components.
bool
within_(const fs::path& inner, const fs::path& outer)
{
  auto i = inner.begin();
  for (auto o = outer.begin(); o != outer.end(); ++o, ++i) {
    if (i == inner.end() || *i != *o) {
      return false;
    }
  }
  return true;
}

// Whether `p` -- at or below `base` -- is reached through a link: `base`
// itself, a folder between it and `p`, or `p`. What lies behind a link
// is another folder's, never deleted through it. Links ABOVE the repo
// folder (a models root moved to another drive, a link left) are the
// path to it, not a part of it, and are followed.
bool
linked_from_(const fs::path& base, const fs::path& p)
{
  std::error_code ec;
  fs::path d = base;
  if (fs::is_symlink(fs::symlink_status(d, ec))) { return true; }
  const fs::path rel = p.lexically_relative(base);
  for (const fs::path& c : rel) {
    if (c == ".") { continue; }
    d /= c;
    if (fs::is_symlink(fs::symlink_status(d, ec))) { return true; }
  }
  return false;
}

// An emptied folder as the prune reads it: nothing in it but the
// Finder's .DS_Store, which goes with it.
bool
emptied_(const fs::path& d)
{
  std::error_code ec;
  vector<fs::path> junk;
  for (const auto& e : fs::directory_iterator(d, ec)) {
    if (e.path().filename() != ".DS_Store") { return false; }
    junk.push_back(e.path());
  }
  if (ec) { return false; }
  for (const fs::path& j : junk) { fs::remove(j, ec); }
  return true;
}

// Another record whose repo folder overlaps this one's: the same folder,
// one inside it, or one it lies in. A partitioned repo (MiniMax-H3's)
// keeps several records in one folder, each pinning its own files;
// deleting the folder for one of them takes the others' files with it.
struct Sharer {
  string   key;
  Held     held;
  fs::path folder;   // its repo folder resolved: what overlaps are told by
};

vector<Sharer>
sharers_(LmdbEnv& env, LmdbDb& db, string_view self, const fs::path& folder)
{
  vector<Sharer> out;
  LmdbTxn    txn(env, LmdbTxn::Mode::ReadOnly);
  LmdbCursor cur(txn, db);
  string_view k, v;
  if (cur.first(k, v)) {
    do {
      if (k == self) { continue; }
      FlexData rec;
      try {
        rec = FlexData::from_binary(string(v));
      } catch (...) {
        continue;
      }
      const string lp = record_local_path_(rec);
      if (lp.empty()) { continue; }
      // A stale record -- its local_path gone, no files pinned (an
      // adapter deleted by hand) -- holds nothing here to keep.
      std::error_code ec;
      if (!fs::exists(fs::symlink_status(lp, ec)) &&
          record_files_(rec).empty()) {
        continue;
      }
      Held h = held_(rec, lp);
      const fs::path f = folder_of_(h.base);
      if (within_(f, folder) || within_(folder, f)) {
        out.push_back({string(k), std::move(h), f});
      }
    } while (cur.next(k, v));
  }
  txn.abort();
  return out;
}

// Delete a record's files from disk.
//
// One rule for links: nothing is deleted THROUGH a link at or below the
// repo folder -- not a file in a folder reached by one (another
// folder's, laid in this one), not a file another record reaches by a
// link of its own, not what a linked local_path points at. A local_path
// that is a link to a folder goes as the link, and only where no other
// record shares its repo folder; a pinned file that is a link goes as
// the link.
//
// Alone in its repo folder, a record takes its local_path whole (as it
// always did) and its pinned files beside it: a `local_subdir` record's
// companions, a split GGUF's later parts. Sharing it, only its pinned
// files no record sharing it pins go, and its local_path's folder where
// nothing of theirs lies in it, then the folders they leave empty --
// never the shared folder. Refused (nothing deleted) where this record or
// one sharing the folder holds no files: what is whose cannot be told.
void
delete_files_(const SessionContextIntf*         s,
              string_view                       id,
              string_view                       model,
              const Held&                       me,
              const vector<Sharer>&             shared,
              ModelRemoveStage::RemoveResult&   r)
{
  const fs::path& lp   = me.lp;
  const fs::path& base = me.base;
  string names;
  for (const Sharer& sh : shared) {
    names += (names.empty() ? "" : ", ") + sh.key;
  }
  auto nothing = [&](string note) {
    r.delete_note = std::move(note);
    s->warn(fmt("ModelRemoveStage('{}'): deleted nothing for '{}' ({})",
                id, model, r.delete_note));
  };
  std::error_code ec;
  const auto lst = fs::symlink_status(lp, ec);
  const bool lp_here = fs::exists(lst);
  const bool lp_link = fs::is_symlink(lst);
  const bool lp_dir_link = lp_link && fs::is_directory(lp, ec);
  const bool lp_dir = fs::is_directory(lst);      // a real folder
  const bool behind = lp == base ? false
                                 : linked_from_(base, lp.parent_path());

  if (lp_here && behind) {
    nothing(shared.empty()
        ? string("local_path is reached through a link")
        : fmt("local_path is reached through a link, its folder shared "
              "with {}", names)());
    return;
  }
  if (lp_dir_link && !shared.empty()) {
    nothing(fmt("local_path is a link, its folder shared with {}",
                names)());
    return;
  }
  if (!shared.empty()) {
    string unlisted;
    for (const Sharer& sh : shared) {
      if (sh.held.files.empty()) {
        unlisted += (unlisted.empty() ? "" : ", ") + sh.key;
      }
    }
    if (me.files.empty() || !unlisted.empty()) {
      nothing(fmt("folder shared with {}; {} holds no files, so what is "
                  "whose cannot be told", names,
                  me.files.empty() ? string("this record") : unlisted)());
      return;
    }
  }

  std::set<fs::path> claimed;
  for (const Sharer& sh : shared) {
    for (const string& f : sh.held.files) {
      claimed.insert(located_(sh.held.base / f));
      claimed.insert(resolved_(sh.held.base / f));
    }
  }
  // What a whole local_path folder takes: a link in it to its own
  // contents is taken with it, not kept behind.
  const fs::path lp_real = lp_dir ? folder_of_(lp) : fs::path();
  std::set<fs::path> parents;
  size_t removed = 0, kept = 0, linked = 0, missing = 0;
  for (const string& f : me.files) {
    const fs::path p = (base / f).lexically_normal();
    if (p == base || !within_(p, base)) { continue; }   // "..", absolute
    // A file that is itself a link goes as the link and never touches
    // its target: only where its own name is claimed is it kept.
    const bool is_link = fs::is_symlink(fs::symlink_status(p, ec));
    if (claimed.count(located_(p)) ||
        (!is_link && claimed.count(resolved_(p)))) {
      ++kept;
      continue;
    }
    if (!fs::exists(fs::symlink_status(p, ec)) || ec) {
      ++missing;
      continue;
    }
    if (linked_from_(base, p.parent_path())) {
      const bool taken = shared.empty() && lp_dir &&
                         within_(resolved_(p), lp_real);
      if (!taken) { ++linked; }
      continue;
    }
    // symlink_status above: a file that is a link goes as the link.
    if (fs::remove(p, ec) && !ec) {
      ++removed;
      parents.insert(p.parent_path());
    }
  }

  // The local_path itself: alone, whole (a folder link as the link);
  // sharing, its folder where nothing of the others' lies in it.
  bool take_lp = false;
  if (shared.empty()) {
    take_lp = lp_dir || lp_dir_link;
  } else if (lp_dir && lp != base && within_(lp, base)) {
    take_lp = true;
    for (const Sharer& sh : shared) {
      if (within_(folder_of_(sh.held.lp), lp_real) ||
          within_(sh.folder, lp_real)) {
        take_lp = false;
      }
      // Its files as its path names them -- its repo folder resolved,
      // nothing past it: one reached through a link in our folder
      // (A/X -> ../shared, pinned as A/X/v.bin) keeps the folder, which
      // the link and the path with it would otherwise go.
      for (const string& f : sh.held.files) {
        if (within_((sh.folder / f).lexically_normal(), lp_real)) {
          take_lp = false;
        }
      }
    }
    for (const fs::path& c : claimed) {
      if (within_(c, lp_real)) { take_lp = false; }
    }
  }
  std::uintmax_t entries = 0;
  if (take_lp) {
    if (lp_dir_link) {
      entries = fs::remove(lp, ec) ? 1 : 0;
    } else {
      entries = fs::remove_all(lp, ec);
    }
    if (ec) {
      r.delete_note = fmt("delete failed: {}", ec.message())();
      s->warn(fmt("ModelRemoveStage('{}'): deleting '{}' failed: {}",
                  id, r.local_path, ec.message()));
      return;
    }
    if (lp != base) { parents.insert(lp.parent_path()); }
  }

  // The folders left empty, deepest first, up to the repo folder -- and
  // it too only alone, and only where it is the record's own (found by
  // its hf_path, or its local_path): never the folder a lone file lay in.
  const bool keep_base = !shared.empty() || (!me.named && base != lp);
  for (auto it = parents.rbegin(); it != parents.rend(); ++it) {
    for (fs::path d = *it; within_(d, base); d = d.parent_path()) {
      if (d == base && keep_base) { break; }
      const auto st = fs::symlink_status(d, ec);
      if (ec || !fs::is_directory(st) || fs::is_symlink(st)) { break; }
      if (!emptied_(d) || !fs::remove(d, ec) || ec) { break; }
      if (d == base) { break; }
    }
  }

  string also;
  if (missing > 0) { also += fmt(", {} not found", missing)(); }
  if (linked > 0) {
    also += fmt(", {} reached through a link kept", linked)();
  }
  r.files_deleted = removed > 0 || entries > 0;
  if (!shared.empty()) {
    r.delete_note = fmt("folder shared with {}: removed {} of its {} "
                        "files{}, {} kept for them{}", names, removed,
                        me.files.size(),
                        entries > 0 ? string(" and its folder")
                                    : string(),
                        kept, also)();
  } else if (!r.files_deleted && !lp_here) {
    r.delete_note = "local_path did not exist on disk" + also;
  } else {
    const std::uintmax_t n = entries + removed;
    r.delete_note = fmt("removed {} entr{}{}", n, n == 1 ? "y" : "ies",
                        also)();
  }
  if (r.files_deleted || !lp_here) {
    s->info(fmt("ModelRemoveStage('{}'): '{}' {}", id, r.local_path,
                r.delete_note));
  } else {
    nothing(r.delete_note);
  }
}

constexpr ConfigKey kAttrs[] = {
  {.key = "model", .type = ConfigType::String, .required = true,
   .doc = "models-DB key to remove (the key model-fetch / model-quantize "
          "registered the model under)",
   .suggest_db = kModelRegistryDb},
  {.key = "delete_files", .type = ConfigType::Bool,
   .doc = "also delete the model's recorded local_path directory from disk, "
          "and its pinned files beside it in its repo folder (opt-in; "
          "destructive -- the record alone is removed otherwise). Where "
          "another record's repo folder overlaps it, only this record's "
          "pinned files that no such record pins are deleted. Nothing is "
          "deleted through a link at or below the repo folder; a "
          "local_path that is a link goes as the link, where no other "
          "record shares its folder",
   .def_bool = false},
  {.key = "missing_ok", .type = ConfigType::Bool,
   .doc = "treat a model that is not registered as a success (already "
          "removed) instead of halting a cascade", .def_bool = true},
};
// Trigger iport (optional, any beat) + summary oport -- see model-fetch for
// the shared "preparation recipe" rationale.
const PortSpec kIports[] = {
  {.name = "trigger",
   .doc  = "optional pacing trigger (any beat type); when wired, the work "
           "waits for one beat before running -- lets these preparation "
           "stages cascade into a recipe",
   .type = nullptr, .clock_group = 0},
};
const PortSpec kOports[] = {
  {.name = "summary",
   .doc  = "FlexData summary of the completed work; its `text` field "
           "renders a report via save-text, and the beat also triggers "
           "the next stage in a recipe",
   .type = &typeid(FlexDataPayload), .clock_group = 0},
};
const StageSpec kSpec = {
  .type_name = "model-remove",
  .doc       = "One-shot: remove a registered model from the models DB "
               "(the inverse of model-fetch). Deletes the record keyed by "
               "`model`; with delete_files=true also removes the recorded "
               "local_path directory from disk. A model already absent is a "
               "success when missing_ok. Optional trigger in / summary out.",
  .display_name = "Model Remove",
  .category  = StageCategory::Preparation,
  .iports    = kIports,
  .oports    = kOports,
  .attrs     = kAttrs,
};

}  // namespace

ModelRemoveStage::ModelRemoveStage(const SessionContextIntf* s,
                                   string                    id,
                                   vector<InEdge>            iports,
                                   FlexData                  config)
  : TypedStage<ModelRemoveStage>(s, std::move(id), std::move(iports),
                                 std::move(config))
{
  _model        = attr_str("model");
  _delete_files = attr_bool("delete_files");
  _missing_ok   = attr_bool("missing_ok");

  if (_model.empty()) {
    fail_config(fmt("ModelRemoveStage('{}'): config.model is required",
                    this->id()));
  }

  allocate_oports(spec().oports.size());
}

const StageSpec&
ModelRemoveStage::spec() const noexcept
{
  return kSpec;
}

ModelRemoveStage::RemoveResult
ModelRemoveStage::remove_once()
{
  RemoveResult r;
  const SessionContextIntf* s = session();

  LmdbEnv* env = s->services()->lmdb_env();
  if (!env) {
    // No registry to remove from -> failure (halt the cascade). warn (not
    // error) so process() exits cleanly without throwing through the
    // coroutine and without emitting a summary.
    s->warn(fmt("ModelRemoveStage('{}'): session lmdb_env() unavailable",
                this->id()));
    return r;   // ok stays false
  }

  // Construct the db handle BEFORE any user txn (its ctor opens its own RW
  // boot txn; opening it while another RW txn is live on the env deadlocks).
  LmdbDb db(*env, kModelRegistryDb);

  // -------- 1. Read the record (does the model exist?) -----------------
  FlexData rec;
  {
    LmdbTxn txn(*env, LmdbTxn::Mode::ReadOnly);
    auto view = db.get(txn, _model);
    if (view) {
      const string bytes(*view);          // copy before the txn ends
      r.present = true;
      try {
        rec = FlexData::from_binary(bytes);
      } catch (...) {
        rec = FlexData::make_object();     // corrupt record: still removable
      }
    }
    txn.abort();
  }

  if (!r.present) {
    if (_missing_ok) {
      s->info(fmt(
          "ModelRemoveStage('{}'): '{}' not registered in the model "
          "registry; nothing to remove", this->id(), _model));
      r.ok = true;   // desired end-state ("not registered") already holds
    } else {
      // A missing model is a failure -- halt the cascade (no summary).
      s->warn(fmt(
          "ModelRemoveStage('{}'): '{}' is not registered in the model "
          "registry; set missing_ok=true to treat this as a no-op",
          this->id(), _model));
    }
    return r;
  }

  // -------- 2. Optional on-disk deletion (best-effort) -----------------
  r.local_path = record_local_path_(rec);
  if (_delete_files) {
    const fs::path lp(r.local_path);
    if (!safe_to_delete_(lp)) {
      r.delete_note = r.local_path.empty()
          ? "no local_path recorded" : "unsafe local_path; skipped";
      s->warn(fmt(
          "ModelRemoveStage('{}'): refusing to delete files for '{}' ({})",
          this->id(), _model, r.delete_note));
    } else if (const Held me = held_(rec, r.local_path);
               !safe_to_delete_(me.base)) {
      r.delete_note = "unsafe repo folder; skipped";
      s->warn(fmt(
          "ModelRemoveStage('{}'): refusing to delete files for '{}' ({})",
          this->id(), _model, r.delete_note));
    } else {
      const auto shared = sharers_(*env, db, _model, folder_of_(me.base));
      delete_files_(s, this->id(), _model, me, shared, r);
    }
  }

  // -------- 3. Remove the registry record ------------------------------
  {
    LmdbTxn txn(*env, LmdbTxn::Mode::ReadWrite);
    r.removed = db.del(txn, _model);
    txn.commit();
  }
  if (!r.removed) {
    // Raced with another remover between the read and the delete: the
    // end-state ("not registered") still holds, so treat it as success.
    s->info(fmt(
        "ModelRemoveStage('{}'): '{}' was already gone at delete time",
        this->id(), _model));
  }
  s->info(fmt(
      "ModelRemoveStage('{}'): removed '{}' from the model registry{}",
      this->id(), _model,
      r.files_deleted ? " (+ deleted files)" : ""));
  r.ok = true;
  return r;
}

Job
ModelRemoveStage::process(RuntimeContext& ctx)
{
  if (ctx.stop_requested()) {
    ctx.signal_done();
    co_return;
  }

  // Optional trigger: when the iport is wired, wait for one beat so this
  // stage can cascade in a preparation recipe (any beat type; payload
  // ignored). Upstream EOS -> nothing to do.
  if (ctx.iport_connected(0)) {
    auto trig = co_await ctx.read(0);
    if (!trig) {
      ctx.signal_done();
      co_return;
    }
  }

  const RemoveResult r = remove_once();

  // Emit the summary only on success, so a failed removal halts the
  // cascade (mirrors model-quantize / -benchmark / -eval).
  if (r.ok && ctx.has_consumers(0)) {
    FlexData sum = FlexData::make_object();
    auto so = sum.as_object();
    so.insert_or_assign("stage", FlexData::make_string("model-remove"));
    so.insert_or_assign("model", FlexData::make_string(_model));
    so.insert_or_assign("present", FlexData::make_bool(r.present));
    so.insert_or_assign("removed", FlexData::make_bool(r.removed));
    so.insert_or_assign("files_deleted",
                        FlexData::make_bool(r.files_deleted));
    if (!r.local_path.empty()) {
      so.insert_or_assign("local_path",
                          FlexData::make_string(r.local_path));
    }
    so.insert_or_assign("text", FlexData::make_string(
        r.present
            ? fmt("[model-remove] {}\n  <- the model registry{}",
                  _model,
                  _delete_files
                      ? fmt("\n  files: {}", r.delete_note.empty()
                                ? string("(none)") : r.delete_note)()
                      : string())()
            : fmt("[model-remove] {} not registered (nothing to remove)",
                  _model)()));
    co_await ctx.write(0, make_payload<FlexDataPayload>(std::move(sum)));
  }
  ctx.signal_done();
  co_return;
}

VPIPE_REGISTER_STAGE(ModelRemoveStage)
VPIPE_REGISTER_SPEC(ModelRemoveStage, kSpec)

}  // namespace vpipe
