#ifndef STAGES_MODEL_REPO_DIR_H
#define STAGES_MODEL_REPO_DIR_H

// NOT INSTALLED: libvpipe's own (model-fetch, model-remove), no plugin's.

#include <filesystem>
#include <string_view>

namespace vpipe {

// The folder a record's `files` are relative to: its REPO folder, the
// one model-fetch downloaded into (<base>/<owner>/<repo>). A record whose
// local_path names something INSIDE it -- a `local_subdir` (Comfy-Org's
// `split_files/diffusion_models`, two folders down), an unpacked
// archive's package, a split GGUF's first part -- pins its files from
// there, not from its local_path: that ancestor is the deepest one
// ending in `hf_path`, and `named` says it was found so (the folder is
// the record's own). Otherwise -- a folder registered from disk, no
// hf_path, an hf_path naming a file -- the files are the local_path's
// own: the folder, or the folder a file lies in, which is not `named`
// (a lone file's folder holds other things).
struct RecordRepoDir {
  std::filesystem::path dir;
  bool                  named = false;
};

RecordRepoDir
record_repo_dir(const std::filesystem::path& local_path,
                std::string_view             hf_path);

}  // namespace vpipe

#endif  // STAGES_MODEL_REPO_DIR_H
