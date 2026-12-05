#ifndef VPIPE_COMMON_FS_SCAN_H
#define VPIPE_COMMON_FS_SCAN_H

// INTERNAL (not installed): what a directory scan that picks files by
// name or extension must pass over.

#include <algorithm>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace vpipe {

// A macOS AppleDouble companion, "._<name>": what the OS writes beside
// every file it copies or creates on a volume that keeps no extended
// attributes (exFAT -- an external SSD as it ships -- FAT32, some network
// shares). It holds the file's attributes and resource fork, binary
// (first byte 0x00), and is never the file it is named after, though it
// carries the same extension: "._config.json" is not JSON,
// "._model-00001-of-00002.safetensors" not a shard. A scan by extension
// takes it unless told not to, and the order a directory lists in is
// unspecified, so it can come first.
inline bool
is_appledouble(const std::filesystem::path& p)
{
  const std::string n = p.filename().string();
  return n.size() > 2 && n[0] == '.' && n[1] == '_';
}

// The regular files of `dir` whose extension is `ext` (".json"; compared
// as written), AppleDouble companions passed over, in name order -- so a
// pick among them does not depend on the order the volume lists in.
inline std::vector<std::filesystem::path>
files_with_extension(const std::filesystem::path& dir, std::string_view ext)
{
  namespace fs = std::filesystem;
  std::vector<fs::path> out;
  std::error_code ec;
  for (fs::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    std::error_code fe;
    if (!it->is_regular_file(fe) || fe || is_appledouble(it->path())) {
      continue;
    }
    if (it->path().extension() == ext) { out.push_back(it->path()); }
  }
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace vpipe

#endif  // VPIPE_COMMON_FS_SCAN_H
