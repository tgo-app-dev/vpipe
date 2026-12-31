// MAGI-2's int8 ConvRot pack -- see magi2-quantize.h.

#include "generative-models/magi2/magi2-quantize.h"

#include "common/flex-data.h"
#include "common/fs-scan.h"
#include "common/vpipe-format.h"
#include "generative-models/llama3/metal-llama-weights.h"

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <vector>

namespace vpipe {
namespace genai {
namespace magi2 {

namespace fs = std::filesystem;

namespace {

constexpr const char* kRecord =
    "{\"format\": \"int8_tensorwise\", \"convrot\": true, "
    "\"convrot_groupsize\": 256}";

// A source piece read at a time: rows of a stack, about this many bytes.
constexpr std::uint64_t kPiece = 256ull << 20;

float
bf16_f32_(std::uint16_t b)
{
  const std::uint32_t u = (std::uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

bool
ends_(const std::string& s, const char* suf)
{
  const std::size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

bool
write_all_(int fd, const void* p, std::size_t n)
{
  const auto* b = static_cast<const std::uint8_t*>(p);
  while (n > 0) {
    const ssize_t w = ::write(fd, b, n);
    if (w < 0 && errno == EINTR) { continue; }
    if (w <= 0) { return false; }
    b += w;
    n -= (std::size_t)w;
  }
  return true;
}

// One tensor of an output shard: copied (`src` the source's name),
// quantized (`kind` 1 codes, 2 their scales, both from `src`), or the
// record (3).
struct Out {
  std::string name, src, dtype;
  std::vector<std::int64_t> shape;
  std::uint64_t bytes = 0, at = 0;
  int kind = 0;
};

std::string
pad16_(std::string s)
{
  s.append((16 - s.size() % 16) % 16, ' ');
  return s;
}

// The output shard's tensors, in data order: whole multiples of 16 first
// (a stack's codes, then its scales), the rest -- the records, small odd
// tensors -- after them, so nothing large is off the 16-byte grid.
std::vector<Out>
plan_shard_(const MetalLlamaWeights& w, int* quantized, bool trunk)
{
  std::vector<std::string> names = w.tensor_names();
  std::sort(names.begin(), names.end());
  std::vector<Out> big, small;
  const std::string rec = pad16_(kRecord);
  for (const std::string& nm : names) {
    const auto* ti = w.info(nm);
    if (ti == nullptr) { continue; }
    const std::int64_t k = ti->shape.empty() ? 0 : ti->shape.back();
    if (base_quantizes(nm, trunk) && ti->dtype == "BF16" && k > 0 &&
        k % kConvrotGroup == 0) {
      // The scale and record beside the codes: `<P>.weight` -> `<P>.`
      // (ComfyUI's spelling), a stack's own name as it is.
      const std::string base =
          ends_(nm, ".weight") ? nm.substr(0, nm.size() - 7) : nm;
      Out c;
      c.name = nm;
      c.src = nm;
      c.dtype = "I8";
      c.shape = ti->shape;
      c.bytes = ti->nbytes / 2;
      c.kind = 1;
      Out s;
      s.name = base + ".weight_scale";
      s.src = nm;
      s.dtype = "F32";
      s.shape = ti->shape;
      s.shape.back() = 1;
      s.bytes = c.bytes / (std::uint64_t)k * 4;
      s.kind = 2;
      Out r;
      r.name = base + ".comfy_quant";
      r.dtype = "U8";
      r.shape = {(std::int64_t)rec.size()};
      r.bytes = rec.size();
      r.kind = 3;
      (s.bytes % 16 == 0 ? big : small).push_back(c);
      (s.bytes % 16 == 0 ? big : small).push_back(s);
      small.push_back(r);
      if (quantized != nullptr) { ++*quantized; }
      continue;
    }
    Out o;
    o.name = nm;
    o.src = nm;
    o.dtype = ti->dtype;
    o.shape = ti->shape;
    o.bytes = ti->nbytes;
    (o.bytes % 16 == 0 ? big : small).push_back(o);
  }
  big.insert(big.end(), small.begin(), small.end());
  std::uint64_t at = 0;
  for (Out& o : big) {
    o.at = at;
    at += o.bytes;
  }
  return big;
}

std::string
header_(const std::vector<Out>& ts)
{
  std::string h = "{\"__metadata__\":{\"format\":\"pt\",\"quantization\":"
                  "\"int8_convrot\",\"convrot_groupsize\":\"256\"}";
  for (const Out& o : ts) {
    h += ",\"" + o.name + "\":{\"dtype\":\"" + o.dtype + "\",\"shape\":[";
    for (std::size_t i = 0; i < o.shape.size(); ++i) {
      if (i) { h += ','; }
      h += std::to_string(o.shape[i]);
    }
    h += "],\"data_offsets\":[" + std::to_string(o.at) + "," +
         std::to_string(o.at + o.bytes) + "]}";
  }
  h += '}';
  // The data from a 16-byte boundary (8 bytes of length before it).
  h.append((16 - (8 + h.size()) % 16) % 16, ' ');
  return h;
}

// A finished output shard: whole (its size its header's promise),
// marked as this pack, and -- given `want`, the header this run would
// write -- that header (a rerun with the trunk asked otherwise rewrites
// the shard rather than keeping the other pack's).
bool
shard_done_(const fs::path& p, const std::string* want = nullptr)
{
  std::error_code ec;
  if (!fs::is_regular_file(p, ec)) { return false; }
  std::ifstream in(p, std::ios::binary);
  std::uint64_t n = 0;
  in.read(reinterpret_cast<char*>(&n), 8);
  if (!in || n == 0 || n > (64u << 20)) { return false; }
  std::string h(n, '\0');
  in.read(h.data(), (std::streamsize)n);
  if (!in || h.find("\"int8_convrot\"") == std::string::npos) {
    return false;
  }
  if (want != nullptr && h != *want) { return false; }
  try {
    const FlexData j = FlexData::from_json(h);
    std::uint64_t end = 0;
    for (const auto& [k, v] : j.as_object()) {
      if (k == "__metadata__" || !v.is_object()) { continue; }
      const FlexData one = v;
      const FlexData off = one.as_object().at("data_offsets");
      end = std::max<std::uint64_t>(
          end, (std::uint64_t)off.as_array()[1].as_int(0));
    }
    return fs::file_size(p, ec) == 8 + n + end;
  } catch (...) {
    return false;
  }
}

}  // namespace

bool
base_quantizes(const std::string& name, bool trunk)
{
  if (ends_(name, ".moe_mlp.W_gate_up") || ends_(name, ".moe_mlp.W_down")) {
    return true;
  }
  if (!trunk || name.rfind("block.layers.", 0) != 0) { return false; }
  static const char* kProj[] = {
      ".attention.linear_qkv.weight", ".attention.linear_proj.weight",
      ".mlp.split_linear.weight", ".mlp.merge_linear.weight",
      ".mlp.shared_gate_up_proj.weight", ".mlp.shared_down_proj.weight",
      ".mlp.modality_gate_up_proj.weight",
      ".mlp.modality_down_proj.weight", ".mlp.gate_up_proj.weight",
      ".mlp.down_proj.weight"};
  for (const char* p : kProj) {
    if (ends_(name, p)) { return true; }
  }
  return false;
}

float
convrot_quantize_row(const std::uint16_t* w, std::size_t k,
                     std::int8_t* codes)
{
  // W * H, group by group: the regular Hadamard unnormalized (each radix-4
  // stage s - 2 * the mirror, fp8::convrot_unrotate's), then / 16 --
  // sqrt(256) -- for the orthonormal one.
  std::vector<float> x(k);
  for (std::size_t i = 0; i < k; ++i) { x[i] = bf16_f32_(w[i]); }
  const int g = kConvrotGroup;
  for (std::size_t g0 = 0; g0 + (std::size_t)g <= k; g0 += (std::size_t)g) {
    float* v = x.data() + g0;
    for (int st = 1; st < g; st *= 4) {
      for (int q = 0; q < g / 4; ++q) {
        const int base = (q / st) * st * 4 + q % st;
        const float a0 = v[base], a1 = v[base + st];
        const float a2 = v[base + 2 * st], a3 = v[base + 3 * st];
        const float s = a0 + a1 + a2 + a3;
        v[base] = s - 2.0f * a3;
        v[base + st] = s - 2.0f * a2;
        v[base + 2 * st] = s - 2.0f * a1;
        v[base + 3 * st] = s - 2.0f * a0;
      }
    }
  }
  float amax = 0.0f;
  for (float& v : x) {
    v *= 1.0f / 16.0f;
    amax = std::max(amax, std::fabs(v));
  }
  const float scale = amax / 127.0f;
  const float inv = scale > 0.0f ? 1.0f / scale : 0.0f;
  for (std::size_t i = 0; i < k; ++i) {
    const float q = std::nearbyint(x[i] * inv);
    codes[i] = (std::int8_t)std::clamp(q, -127.0f, 127.0f);
  }
  return scale;
}

bool
quantize_base_int8_convrot(
    const std::string& src_root, const std::string& out_root,
    BaseQuantizeReport* report, std::string* err,
    const std::function<bool()>& stop,
    const std::function<void(std::uint64_t, std::uint64_t)>& progress,
    const std::function<bool(const std::string&)>& convert, bool trunk)
{
  auto fail = [&](const std::string& why) {
    if (err != nullptr) { *err = why; }
    return false;
  };
  std::error_code ec;
  const fs::path src(src_root), out(out_root);
  if (fs::equivalent(src, out, ec)) {
    return fail("the output is the source");
  }
  // The shards: the index's files, or one model.safetensors.
  std::vector<std::string> files;
  FlexData index;
  const fs::path idx = src / "model.safetensors.index.json";
  if (fs::is_regular_file(idx, ec)) {
    std::ifstream in(idx);
    std::stringstream ss;
    ss << in.rdbuf();
    try {
      index = FlexData::from_json(ss.str());
    } catch (...) {
      return fail("cannot read " + idx.string());
    }
    std::map<std::string, int> seen;
    if (!index.is_object() || !index.as_object().contains("weight_map")) {
      return fail(idx.string() + " has no weight_map");
    }
    // as_object() is a view: keep what it views.
    const FlexData wm = index.as_object().at("weight_map");
    if (!wm.is_object()) { return fail(idx.string() + ": weight_map"); }
    for (const auto& [k, v] : wm.as_object()) {
      (void)k;
      const std::string f(v.as_string(""));
      if (seen.emplace(f, 1).second) { files.push_back(f); }
    }
    std::sort(files.begin(), files.end());
  } else if (fs::is_regular_file(src / "model.safetensors", ec)) {
    files.push_back("model.safetensors");
  } else {
    return fail("no safetensors under " + src_root);
  }
  fs::create_directories(out, ec);
  if (ec) { return fail("cannot make " + out_root + ": " + ec.message()); }

  BaseQuantizeReport rep;
  std::uint64_t total = 0, done = 0;
  for (const std::string& f : files) {
    total += fs::file_size(src / f, ec);
  }
  FlexData wmap = FlexData::make_object();
  std::uint64_t out_total = 0;
  std::vector<std::uint8_t> piece, codes;
  std::vector<float> scales;
  for (const std::string& f : files) {
    auto w = MetalLlamaWeights::open((src / f).string());
    if (!w) { return fail("cannot open " + (src / f).string()); }
    if (convert && !convert(f)) {
      // Kept as stored: linked, its tensors under their own names.
      std::uint64_t data = 0;
      for (const std::string& nm : w->tensor_names()) {
        const auto* ti = w->info(nm);
        data = std::max(data, ti->offset + ti->nbytes);
        wmap.as_object().insert_or_assign(nm, FlexData::make_string(f));
      }
      out_total += data;
      const fs::path d = out / f;
      if (!fs::exists(d, ec)) {
        fs::create_hard_link(src / f, d, ec);
        if (ec) {
          ec.clear();
          fs::copy_file(src / f, d, ec);
          if (ec) { return fail("cannot link " + (src / f).string()); }
        }
      }
      const std::uint64_t in_bytes = fs::file_size(src / f, ec);
      rep.bytes_in += in_bytes;
      rep.bytes_out += in_bytes;
      done += in_bytes;
      if (progress) { progress(done, total); }
      continue;
    }
    int nq = 0;
    const std::vector<Out> ts = plan_shard_(*w, &nq, trunk);
    std::uint64_t data = 0;
    for (const Out& o : ts) {
      data = std::max(data, o.at + o.bytes);
      wmap.as_object().insert_or_assign(o.name, FlexData::make_string(f));
    }
    out_total += data;
    const fs::path dst = out / f;
    const std::uint64_t in_bytes = fs::file_size(src / f, ec);
    rep.bytes_in += in_bytes;
    const std::string want_h = header_(ts);
    if (shard_done_(dst, &want_h)) {
      ++rep.shards_kept;
      rep.tensors_quantized += nq;
      rep.bytes_out += fs::file_size(dst, ec);
      done += in_bytes;
      if (progress) { progress(done, total); }
      continue;
    }
    const fs::path tmp = out / (f + ".partial");
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) { return fail("cannot write " + tmp.string()); }
    // Writes straight to the drive: a copy kept in the page cache is
    // memory the next shard's reads want.
    ::fcntl(fd, F_NOCACHE, 1);
    auto abort = [&](const std::string& why) {
      ::close(fd);
      fs::remove(tmp, ec);
      return fail(why);
    };
    const std::string h = header_(ts);
    const std::uint64_t hl = h.size();
    if (!write_all_(fd, &hl, 8) || !write_all_(fd, h.data(), h.size())) {
      return abort("cannot write " + tmp.string());
    }
    const std::string rec = pad16_(kRecord);
    const std::string* scales_of = nullptr;
    for (const Out& o : ts) {
      if (stop && stop()) { return abort("stopped"); }
      if (o.kind == 3) {
        if (!write_all_(fd, rec.data(), rec.size())) {
          return abort("cannot write " + tmp.string());
        }
        continue;
      }
      if (o.kind == 2) {
        // The scales the codes before them made.
        if (scales_of == nullptr || *scales_of != o.src ||
            scales.size() * 4 != o.bytes) {
          return abort("the scales of '" + o.src + "' out of order");
        }
        if (!write_all_(fd, scales.data(), o.bytes)) {
          return abort("cannot write " + tmp.string());
        }
        continue;
      }
      const auto* ti = w->info(o.src);
      if (o.kind == 0) {
        for (std::uint64_t a = 0; a < ti->nbytes; a += kPiece) {
          const std::uint64_t n = std::min(kPiece, ti->nbytes - a);
          piece.resize(n);
          if (!w->pread_range_into(o.src, a, n, piece.data()) ||
              !write_all_(fd, piece.data(), n)) {
            return abort("cannot copy '" + o.src + "'");
          }
          done += n;
          if (progress) { progress(done, total); }
          if (stop && stop()) { return abort("stopped"); }
        }
        continue;
      }
      // Codes: a piece of whole rows at a time, its rows across the cores.
      const std::uint64_t k = (std::uint64_t)ti->shape.back();
      const std::uint64_t rows = ti->nbytes / 2 / k;
      const std::uint64_t per = std::max<std::uint64_t>(1, kPiece / (k * 2));
      scales.assign(rows, 0.0f);
      for (std::uint64_t r0 = 0; r0 < rows; r0 += per) {
        const std::uint64_t nr = std::min(per, rows - r0);
        piece.resize(nr * k * 2);
        codes.resize(nr * k);
        if (!w->pread_range_into(o.src, r0 * k * 2, piece.size(),
                                 piece.data())) {
          return abort("cannot read '" + o.src + "'");
        }
        const auto* in = reinterpret_cast<const std::uint16_t*>(piece.data());
        auto* cd = reinterpret_cast<std::int8_t*>(codes.data());
        float* sc = scales.data() + r0;
        const std::size_t chunk = 64;
        dispatch_apply((nr + chunk - 1) / chunk,
                       DISPATCH_APPLY_AUTO, ^(std::size_t c) {
          const std::uint64_t a = c * chunk;
          const std::uint64_t b = std::min<std::uint64_t>(nr, a + chunk);
          for (std::uint64_t r = a; r < b; ++r) {
            sc[r] = convrot_quantize_row(in + r * k, k, cd + r * k);
          }
        });
        if (!write_all_(fd, codes.data(), codes.size())) {
          return abort("cannot write " + tmp.string());
        }
        done += piece.size();
        if (progress) { progress(done, total); }
        if (stop && stop()) { return abort("stopped"); }
      }
      scales_of = &o.src;
      ++rep.tensors_quantized;
    }
    ::close(fd);
    fs::rename(tmp, dst, ec);
    if (ec) { return fail("cannot rename " + tmp.string()); }
    ++rep.shards;
    rep.bytes_out += fs::file_size(dst, ec);
  }
  // The index, and the rest of the root linked (copied across devices).
  if (index.is_object()) {
    FlexData ix = FlexData::make_object();
    FlexData md = FlexData::make_object();
    md.as_object().insert_or_assign(
        "total_size", FlexData::make_int((std::int64_t)out_total));
    md.as_object().insert_or_assign("quantization",
                                    FlexData::make_string("int8_convrot"));
    ix.as_object().insert_or_assign("metadata", md);
    ix.as_object().insert_or_assign("weight_map", wmap);
    std::ofstream o(out / "model.safetensors.index.json");
    o << ix.to_json();
    if (!o) { return fail("cannot write the index"); }
  }
  for (const auto& e : fs::directory_iterator(src, ec)) {
    const std::string leaf = e.path().filename().string();
    if (leaf == "model.safetensors.index.json" || leaf == ".cache" ||
        is_appledouble(e.path()) || !e.is_regular_file(ec)) {
      continue;
    }
    if (std::find(files.begin(), files.end(), leaf) != files.end()) {
      continue;
    }
    const fs::path d = out / leaf;
    if (fs::exists(d, ec)) { continue; }
    fs::create_hard_link(e.path(), d, ec);
    if (ec) {
      ec.clear();
      fs::copy_file(e.path(), d, ec);
      if (ec) { return fail("cannot copy " + e.path().string()); }
    }
  }
  if (report != nullptr) { *report = rep; }
  return true;
}

}  // namespace magi2
}  // namespace genai
}  // namespace vpipe
