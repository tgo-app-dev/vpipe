#include "stages/model-registry.h"
#include "stages/model-repo-dir.h"
#include "common/beat-keys.h"

#include "common/flex-data.h"
#include "common/lmdb-db.h"
#include "common/lmdb-env.h"
#include "common/lmdb-txn.h"
#include "common/vpipe-format.h"
#include "common/fs-scan.h"
#include "interfaces/session-context-intf.h"
#include "interfaces/session-services-intf.h"

#include <algorithm>
#include <cstddef>
#include <filesystem>

namespace vpipe {

std::filesystem::path
session_db_dir(const SessionContextIntf* session)
{
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path cwd = fs::current_path(ec);
  const fs::path fallback = ec ? fs::path(".") : cwd;
  if (session == nullptr || session->services() == nullptr) {
    return fallback;
  }
  LmdbEnv* env = session->services()->lmdb_env();
  if (env == nullptr) {
    return fallback;
  }
  const std::string p(env->path());
  if (p.empty()) {
    return fallback;
  }
  const fs::path abs = fs::absolute(fs::path(p), ec);
  return ec ? fallback : abs.lexically_normal();
}

std::filesystem::path
default_models_dir(const SessionContextIntf* session)
{
  return session_db_dir(session) / "models";
}

ResolvedModel
resolve_model(const SessionContextIntf* session, const std::string& ref)
{
  ResolvedModel out;
  out.dir = ref;
  if (!session) {
    return out;
  }
  // An empty reference cannot name a model, and LMDB will not be asked
  // whether it does: mdb_get rejects a zero-length key with
  // MDB_BAD_VALSIZE, which surfaces as a registry ERROR naming neither
  // the caller nor what it was looking for. A stage whose model arrives
  // on an iport has an empty hf_dir until that beat lands, so reaching
  // here with "" is ordinary rather than exceptional -- it deserves an
  // empty answer, not a database error.
  if (ref.empty()) {
    return out;
  }
  LmdbEnv* env = session->services()->lmdb_env();
  if (!env) {
    return out;
  }
  std::string local;
  std::string mtype;
  std::vector<std::string> pinned;
  try {
    // LmdbDb opens (creates if absent) the sub-db; a read txn then looks
    // up the key. No write txn is held, so the open-during-RW deadlock
    // doesn't apply.
    LmdbDb  db(*env, kModelRegistryDb);
    LmdbTxn txn(*env, LmdbTxn::Mode::ReadOnly);
    auto    view = db.get(txn, ref);
    if (!view) {
      return out;
    }
    const std::string bytes(*view);   // copy before the txn ends
    txn.abort();
    FlexData rec = FlexData::from_binary(bytes);
    if (rec.is_object()) {
      auto obj = rec.as_object();
      if (obj.contains("local_path")) {
        local = std::string(obj.at("local_path").as_string(""));
      }
      if (obj.contains("model_type")) {
        mtype = std::string(obj.at("model_type").as_string(""));
      }
      if (obj.contains("files")) {
        const FlexData fl = obj.at("files");
        if (fl.is_array()) {
          const auto fa = fl.as_array();
          for (std::size_t i = 0; i < fa.size(); ++i) {
            const std::string f(fa[i].as_string(""));
            if (!f.empty()) { pinned.push_back(f); }
          }
        }
      }
    }
  } catch (...) {
    return out;
  }
  if (local.empty()) {
    return out;
  }
  // A record may hold a RELATIVE local_path -- a `base_path` given as
  // one. It was relative to the directory the DATABASE lives in, which
  // is the CWD for a session that opened the env there and the parent
  // for a CLI run that adopted the web-ui's database from inside
  // `sandbox`. Resolving it against the CWD instead would send that run
  // one level too deep, into a models tree that does not exist.
  if (std::filesystem::path(local).is_relative()) {
    local = (session_db_dir(session) / local).lexically_normal().string();
  }
  session->info(fmt("model registry: '{}' -> '{}'", ref, local));
  out.dir           = local;
  out.key           = ref;
  out.model_type    = mtype;
  out.files         = std::move(pinned);
  out.from_registry = true;
  return out;
}

std::string
resolved_subtree_dir(const ResolvedModel& rm)
{
  namespace fs = std::filesystem;
  if (rm.files.empty()) { return rm.dir; }
  // The common DIRECTORY prefix, component by component. A file's own
  // name never contributes -- two records pinning `a/x` and `a/y` share
  // `a`, and one pinning `a/x` alone shares `a` with itself.
  std::vector<std::string> pre;
  bool first = true;
  for (const std::string& f : rm.files) {
    std::vector<std::string> parts;
    const fs::path p(f);
    for (auto it = p.begin(); it != p.end(); ++it) {
      parts.push_back(it->string());
    }
    if (parts.empty()) { return rm.dir; }
    parts.pop_back();                       // drop the file name
    if (first) {
      pre = std::move(parts);
      first = false;
      continue;
    }
    std::size_t n = 0;
    while (n < pre.size() && n < parts.size() && pre[n] == parts[n]) { ++n; }
    pre.resize(n);
    if (pre.empty()) { return rm.dir; }
  }
  fs::path out(rm.dir);
  for (const std::string& c : pre) { out /= c; }
  return out.string();
}

RecordRepoDir
record_repo_dir(const std::filesystem::path& local_path,
                std::string_view             hf_path)
{
  namespace fs = std::filesystem;
  auto plain = [](const fs::path& q) {
    fs::path c = q.lexically_normal();
    if (!c.has_filename() && c != c.root_path()) { c = c.parent_path(); }
    return c;
  };
  std::error_code ec;
  const fs::path p = plain(local_path);
  // A file, or a link to one: anything there that is not a folder.
  const bool p_file = fs::exists(fs::symlink_status(p, ec)) &&
                      !fs::is_directory(p, ec);
  const fs::path repo = plain(fs::path(std::string(hf_path)));
  const std::vector<fs::path> want(repo.begin(), repo.end());
  if (!want.empty() && !repo.is_absolute()) {
    for (fs::path d = p; d.has_relative_path(); d = d.parent_path()) {
      const std::vector<fs::path> have(d.begin(), d.end());
      if (have.size() >= want.size() &&
          std::equal(want.begin(), want.end(),
                     have.end() - (std::ptrdiff_t)want.size())) {
        // A path-derived hf_path ("<folder>/<file>") names the file.
        if (d == p && p_file) { break; }
        return {d, true};
      }
    }
  }
  if (p_file) { return {p.parent_path(), false}; }
  return {p, false};
}

std::string
resolve_model_dir(const SessionContextIntf* session,
                  const std::string&        ref)
{
  return resolve_model(session, ref).dir;
}

std::string
resolve_adapter_file(const SessionContextIntf* session,
                     const std::string& ref, std::string* err)
{
  namespace fs = std::filesystem;
  auto fail = [&](std::string m) {
    if (err != nullptr) { *err = std::move(m); }
    return std::string();
  };
  if (ref.empty()) { return fail("no adapter named"); }
  std::error_code ec;
  // A path the web-ui's FILE BROWSER produced. Under the sandbox that
  // browser shows a chroot-like tree whose root is "/", so what it writes
  // into a LoRA field ("/loras/style.safetensors") names nothing on the
  // host until it is confined -- the field offers that browser beside the
  // model picker, and the pick has to open. Tried FIRST when sandboxed,
  // because that is the namespace the path was chosen in; a registry key
  // confines to a file that does not exist and falls through, and so
  // does a host path outside the sandbox, which the direct test below
  // still takes as it always did.
  if (session != nullptr && session->fs_sandboxed()) {
    std::string cerr;
    const fs::path c = session->confine_path(ref, false, &cerr);
    if (cerr.empty() && !c.empty() && fs::is_regular_file(c, ec) && !ec) {
      return c.string();
    }
  }
  if (fs::is_regular_file(fs::path(ref), ec) && !ec) { return ref; }

  const ResolvedModel rm = resolve_model(session, ref);
  if (!rm.from_registry && !fs::exists(fs::path(rm.dir), ec)) {
    return fail("'" + ref + "' is neither a file, a registered model, nor a "
                "directory");
  }
  // The record's OWN pinned file wins. Two records can share a directory
  // -- both MiniMax-H3 Turbo checkpoints are published from one repo --
  // and only the record says which of them this key meant.
  for (const std::string& f : rm.files) {
    const fs::path p = fs::path(rm.dir) / f;
    if (p.extension() == ".safetensors" && fs::is_regular_file(p, ec)) {
      return p.string();
    }
  }
  if (fs::is_regular_file(fs::path(rm.dir), ec)) { return rm.dir; }
  if (!fs::is_directory(fs::path(rm.dir), ec)) {
    return fail("'" + ref + "' resolves to '" + rm.dir + "', which is not a "
                "file or a directory");
  }
  // A bare directory. One .safetensors is an answer; several are not --
  // directory-iteration order is not a choice anybody made, so this
  // names them and refuses rather than picking.
  std::vector<std::string> hits;
  for (const auto& e : fs::directory_iterator(fs::path(rm.dir), ec)) {
    if (e.path().extension() == ".safetensors" &&
        !is_appledouble(e.path())) {
      hits.push_back(e.path().string());
    }
  }
  if (hits.empty()) {
    return fail("no .safetensors in '" + rm.dir + "'");
  }
  if (hits.size() > 1) {
    std::sort(hits.begin(), hits.end());
    std::string list;
    for (const std::string& h : hits) {
      list += "\n  - " + fs::path(h).filename().string();
    }
    return fail("'" + rm.dir + "' holds " + std::to_string(hits.size()) +
                " .safetensors and nothing says which one is meant; name the "
                "file, or use the registry key that pinned it:" + list);
  }
  return hits[0];
}

bool
model_dir_available(const SessionContextIntf* session,
                    const std::string&        ref)
{
  if (ref.empty()) {
    return false;
  }
  const std::string dir = resolve_model_dir(session, ref);
  std::error_code ec;
  return std::filesystem::exists(dir, ec) && !ec;
}

bool
apply_model_select_beat(const FlexData& beat,
                        std::string&    hf_dir)
{
  std::string ref;
  if (beat.is_string()) {
    ref = std::string(beat.as_string(""));
  } else if (beat.is_object()) {
    auto o = beat.as_object();
    if (o.contains(beat::kHfDir)) {
      ref = std::string(o.at(beat::kHfDir).as_string(""));
    } else if (o.contains("model")) {
      ref = std::string(o.at("model").as_string(""));
    }
  }
  if (ref.empty()) {
    return false;
  }
  hf_dir = ref;
  return true;
}

}
